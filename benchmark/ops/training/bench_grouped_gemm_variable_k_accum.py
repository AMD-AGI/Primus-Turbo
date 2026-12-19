###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark beta = 1 on the Triton variable-K grouped wgrad: the expert dW added straight into main_grad, against
the bf16 dW plus Megatron's separate ``main_grad.add_``.

The presets are the expert layers one GPU sees under expert parallelism (``--model``):

  mistral-large-4  4 local experts (128, EP 32), top-4 of 1024 tokens on each of the 32 ranks,
                   fc1 dW [4, 12288, 6144], fc2 dW [4, 6144, 6144]
  gpt-oss-120b     16 local experts (128, EP 8), top-4 of 32768 tokens on each of the 8 ranks,
                   fc1 dW [16, 5760, 2880], fc2 dW [16, 2880, 2880]

Rows per local expert (those of the rank holding experts 0 to E/EP - 1) come from top-k routing of N(0, 1) logits
over all experts (``--skew`` adds a N(0, skew) bias per expert). The wgrad is called the way ``grouped_gemm``'s
backward calls it (dy and x over the permuted rows, ``out[g] = dy[rows_g].T @ x[rows_g]``). Per weight it times

  overwrite  the bf16 dW (beta = 0)
  add        main_grad.add_(dW) (Megatron's DDP hook)
  fused      beta = 1 into main_grad

each as the median of ``--iters`` launches (the separate path is the sum of two medians), and reports, without
asserting, how far the fused and the separate main_grad are from previous + dW computed in fp32 by torch. It also
prints which beta = 1 launch runs: on gfx950 an fp32 main_grad takes the two-CTA-per-CU launch, a bf16 one the
overwrite config.

Usage::

    python benchmark/ops/training/bench_grouped_gemm_variable_k_accum.py --model mistral-large-4
    python benchmark/ops/training/bench_grouped_gemm_variable_k_accum.py --model gpt-oss-120b --main-grad-dtype bf16
"""

import argparse

import pandas as pd
import torch
from tabulate import tabulate

import primus_turbo.pytorch  # noqa: F401
from primus_turbo.pytorch.core.utils import get_num_cus
from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import (
    _get_gg_bf16_vk_accum_launch,
    grouped_gemm_variable_k_triton_kernel,
)

ROUTING_CHUNK = 65536  # tokens routed per batch, to bound the logits' memory
MODELS = {
    "mistral-large-4": dict(experts=128, ep=32, topk=4, tokens=1024, hidden=6144, ffn=6144),
    "gpt-oss-120b": dict(experts=128, ep=8, topk=4, tokens=32768, hidden=2880, ffn=2880),
}


def routing(model, skew, seed):
    m = MODELS[model]
    local = m["experts"] // m["ep"]
    g = torch.Generator(device="cuda").manual_seed(seed)
    bias = torch.randn(m["experts"], device="cuda", generator=g) * skew
    counts = torch.zeros(m["experts"], dtype=torch.int64, device="cuda")
    total = m["ep"] * m["tokens"]
    for start in range(0, total, ROUTING_CHUNK):
        logits = (
            torch.randn(min(ROUTING_CHUNK, total - start), m["experts"], device="cuda", generator=g) + bias
        )
        experts = logits.topk(m["topk"], dim=-1).indices
        counts += torch.bincount(experts.flatten(), minlength=m["experts"])
    lens = counts[:local]
    offs = torch.zeros(local + 1, dtype=torch.int64, device="cuda")
    offs[1:] = lens.cumsum(0)
    return lens, offs


def median_ms(fn, iters, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def bench_weight(name, out_dim, in_dim, lens, offs, args):
    rows = int(offs[-1])
    g = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    dy = (torch.randn(rows, out_dim, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    x = torch.randn(rows, in_dim, device="cuda", generator=g).to(torch.bfloat16)
    main_grad = torch.randn(lens.numel(), out_dim, in_dim, device="cuda", generator=g).to(
        args.main_grad_dtype
    )
    previous = main_grad.clone()
    vk = grouped_gemm_variable_k_triton_kernel

    dw = vk(dy, x, offs)
    t_ow = median_ms(lambda: vk(dy, x, offs, out=dw), args.iters)
    t_add = median_ms(lambda: main_grad.add_(dw), args.iters)
    t_fused = median_ms(lambda: vk(dy, x, offs, beta=1.0, out=main_grad), args.iters)

    separate = previous + dw
    fused = previous.clone()
    vk(dy, x, offs, beta=1.0, out=fused)
    exact = previous.float()
    for e, (lo, hi) in enumerate(zip(offs[:-1].tolist(), offs[1:].tolist())):
        exact[e] += dy[lo:hi].float().T @ x[lo:hi].float()
    return {
        "weight": name,
        "dW": f"[{lens.numel()}, {out_dim}, {in_dim}]",
        "rows": rows,
        "overwrite_ms": t_ow,
        "add_ms": t_add,
        "separate_ms": t_ow + t_add,
        "fused_ms": t_fused,
        "fused/separate": t_fused / (t_ow + t_add),
        "fused_err": (fused.float() - exact).abs().max().item(),
        "separate_err": (separate.float() - exact).abs().max().item(),
    }


def main(args):
    m = MODELS[args.model]
    lens, offs = routing(args.model, args.skew, args.seed)
    print(
        f"{torch.cuda.get_device_name(0)} {args.model}: {lens.numel()} local experts, rows per expert "
        f"min / mean / max = {int(lens.min())} / {lens.float().mean():.0f} / {int(lens.max())}, "
        f"main_grad {args.main_grad_dtype}"
    )
    cus = get_num_cus()
    launch = _get_gg_bf16_vk_accum_launch(cus, cus, args.main_grad_dtype)
    print(
        "beta = 1 launch: "
        + (f"{launch[0]}x{launch[1]}x{launch[2]} tile, grid {launch[-1]}" if launch else "overwrite config")
    )
    weights = [("fc1", 2 * m["ffn"], m["hidden"]), ("fc2", m["hidden"], m["ffn"])]
    df = pd.DataFrame([bench_weight(name, o, i, lens, offs, args) for name, o, i in weights])
    print(tabulate(df, headers="keys", tablefmt="grid", showindex=False, floatfmt=".4g"))
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark beta=1 on the Triton variable-K grouped wgrad")
    parser.add_argument("--model", choices=sorted(MODELS), default="mistral-large-4")
    parser.add_argument("--skew", type=float, default=0.0, help="std of a per-expert routing bias")
    parser.add_argument("--main-grad-dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", "-o", type=str, default=None)
    args = parser.parse_args()
    args.main_grad_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.main_grad_dtype]
    main(args)
