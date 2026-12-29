###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One MoE expert layer (fc1, SwiGLU x probs, fc2) through the ZeroEP grouped GEMMs vs ZeroEP + Turbo grouped
GEMM, forward and forward + backward (gfx1250).

    HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_ep_grouped_gemm.py \
        [--tokens 2048 4096 8192] [--chunks 8]

Per T (max over ranks of the per-step time, median of the repeats; the paths run in turn within each
repeat so that clock drift hits them alike):
  fused fwd / fwd+bwd      zero_ep_dispatch_grouped_gemm -> act -> zero_ep_grouped_gemm_combine
  zeroep+turbo fwd / ...   zero_ep_dispatch -> turbo.ops.grouped_gemm -> act -> grouped_gemm -> zero_ep_combine
Uniform routing: each token's top-k of uniform random scores.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import (
    ZeroEPPool,
    zero_ep_combine,
    zero_ep_dispatch,
)
from primus_turbo.pytorch.ops.moe.zero_ep_grouped_gemm import (
    zero_ep_dispatch_grouped_gemm,
    zero_ep_grouped_gemm_combine,
)


def timed(fn, iters):
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for i in range(iters):
        fn(i)
    end.record()
    torch.cuda.synchronize()
    t = torch.tensor([start.elapsed_time(end) * 1e3 / iters], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def round_robin(paths, iters, warmup, repeats):
    """Median per path of ``repeats`` timings, each repeat running every path once."""
    for fn in paths.values():
        for i in range(warmup):
            fn(i)
    out = {name: [] for name in paths}
    for _ in range(repeats):
        for name, fn in paths.items():
            out[name].append(timed(fn, iters))
    return {name: sorted(v)[len(v) // 2] for name, v in out.items()}


def act(h, pp):
    f = h.shape[1] // 2
    return F.silu(h[:, :f]) * h[:, f:] * pp[:, None].to(h.dtype)


def bench_tokens(args, pool, w1, w2, T):
    """The four paths at T tokens per rank, printed by rank 0."""
    rank = dist.get_rank()
    E, K, H = args.experts, args.topk, args.hidden
    g = torch.Generator().manual_seed(rank + 17 * T)
    x = torch.randn(T, H, generator=g).bfloat16().cuda().requires_grad_()
    probs, idx = torch.rand(T, E, generator=g).topk(K, dim=1)
    probs = (probs / probs.sum(1, keepdim=True)).cuda().requires_grad_()
    idx = idx.cuda()
    gout = torch.randn(T, H, generator=g).bfloat16().cuda()

    def fused(i):
        h, pp, _, _, hd = zero_ep_dispatch_grouped_gemm(pool, x, idx, probs, w1, chunks=args.chunks)
        return zero_ep_grouped_gemm_combine(act(h, pp), w2, hd)

    def unfused(i):
        recv, pp, lens, offs, hd = zero_ep_dispatch(pool, x, idx, probs)
        h = turbo.ops.grouped_gemm(recv, w1, lens, offs, trans_b=True)
        y = turbo.ops.grouped_gemm(act(h, pp), w2, lens, offs, trans_b=True)
        return zero_ep_combine(y, hd)

    def fwd(layer):
        def fn(i):
            with torch.no_grad():
                layer(i)

        return fn

    def fwd_bwd(layer):
        def fn(i):
            x.grad = probs.grad = w1.grad = w2.grad = None
            layer(i).backward(gout)

        return fn

    res = round_robin(
        {
            "fused fwd": fwd(fused),
            "zeroep+turbo fwd": fwd(unfused),
            "fused fwd+bwd": fwd_bwd(fused),
            "zeroep+turbo fwd+bwd": fwd_bwd(unfused),
        },
        args.iters,
        args.warmup,
        args.repeats,
    )
    if pool.overflowed():
        res = {}
        if rank == 0:
            print(f"T={T:5d} OVERFLOW at capacity {pool.capacity}: no numbers", flush=True)
        pool.reset_overflow()
    if rank == 0:
        for name, us in res.items():
            print(f"T={T:5d} {name:24s} {us:9.1f} us", flush=True)
        for kind in ("fwd", "fwd+bwd"):
            if res:
                a, b = res[f"fused {kind}"], res[f"zeroep+turbo {kind}"]
                print(f"T={T:5d} fused / zeroep+turbo {kind:8s} {a / b:6.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[2048, 4096, 8192])
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--experts", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--ffn", type=int, default=2048, help="expert intermediate size; fc1 N = 2 * ffn")
    p.add_argument("--chunks", type=int, default=8)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    group = dist.group.WORLD
    E, K, H, Fh = args.experts, args.topk, args.hidden, args.ffn
    El = E // group.size()
    w1 = (torch.randn(El, 2 * Fh, H, device="cuda") * H**-0.5).bfloat16().requires_grad_()
    w2 = (torch.randn(El, H, Fh, device="cuda") * Fh**-0.5).bfloat16().requires_grad_()
    pool = ZeroEPPool(group, E, K, H, max(args.tokens))

    for T in args.tokens:
        bench_tokens(args, pool, w1, w2, T)
    torch.cuda.synchronize()
    pool.destroy()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
