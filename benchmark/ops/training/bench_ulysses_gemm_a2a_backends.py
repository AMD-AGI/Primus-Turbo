###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Time the four fused Ulysses GEMM + all-to-all ops through the public API, on either backend.

Cells: fwd QKV (``ulysses_qkv_gemm_a2a``), fwd o_proj (``ulysses_a2a_o_gemm``), bwd o_proj (with
HIPBLASLT once per ``o_wgrad`` mode) and bwd QKV; backward cells time only the backward. Every
iteration makes fresh random inputs (and, for a backward cell, runs the forward) outside the timed
region, aligns the ranks with a barrier and queues the op behind a GPU sleep so host time is hidden;
the result is the median over iterations, then the max over ranks, in microseconds. Both backends
are timed by this same code, so their numbers compare directly.

    torchrun --nproc_per_node 4 benchmark/ops/training/bench_ulysses_gemm_a2a_backends.py \\
        --model qwen3-30b-a3b --backend hipblaslt [--out result.json]

``--backend hipblaslt`` needs Primus-Turbo built with ``PRIMUS_TURBO_HIPBLASLT_A2A_PREFIX``
(see docs/features/ulysses_gemm_a2a.md).
"""

import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.ops.attention.ulysses_fused_a2a import (
    ulysses_a2a_o_gemm,
    ulysses_qkv_gemm_a2a,
)

# attention projection shapes: hidden size, q heads, kv heads, head dim
MODELS = {
    "qwen3-30b-a3b": dict(hidden=2048, hq=32, hkv=4, d=128),
    "llama3.1-70b": dict(hidden=8192, hq=64, hkv=8, d=128),
}
BACKENDS = {"flydsl": BackendType.FLYDSL, "hipblaslt": BackendType.HIPBLASLT}


def rnd(*shape, scale=1.0, grad=False):
    return (torch.randn(*shape, device="cuda") * scale).bfloat16().requires_grad_(grad)


def measure(prepare, op, warmup, iters):
    times = []
    for it in range(warmup + iters):
        state = prepare()
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)
        start.record()
        op(state)
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end) * 1e3)
    t = torch.tensor([statistics.median(times)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    p.add_argument("--tokens", type=int, default=8192, help="tokens per rank (sequence length / world size)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--out", default="", help="JSON file for the results (rank 0)")
    a = p.parse_args()
    cfg = MODELS[a.model]
    be = BACKENDS[a.backend]
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    rank, W, T = dist.get_rank(), dist.get_world_size(), a.tokens
    H, hq, hkv, d = cfg["hidden"], cfg["hq"], cfg["hkv"], cfg["d"]
    w_qkv = rnd((hq + 2 * hkv) * d, H, scale=0.02, grad=True)
    w_o = rnd(H, hq * d, scale=0.02, grad=True)
    args = (hq, hkv, d, group)
    res = {}

    def fwd_qkv(x):
        with torch.no_grad():
            ulysses_qkv_gemm_a2a(x, w_qkv, *args, backend=be)

    res["fwd QKV"] = measure(lambda: rnd(T, 1, H), fwd_qkv, a.warmup, a.iters)

    def fwd_o(s):
        with torch.no_grad():
            ulysses_a2a_o_gemm(s[0], w_o, s[1], group, backend=be)

    res["fwd o_proj"] = measure(lambda: (rnd(W * T, 1, hq // W, d), rnd(T, 1, H)), fwd_o, a.warmup, a.iters)

    # o_wgrad only matters for HIPBLASLT
    for mode in ("serial", "concurrent") if a.backend == "hipblaslt" else ("concurrent",):

        def prep_bwd_o(mode=mode):
            o, r = rnd(W * T, 1, hq // W, d, grad=True), rnd(T, 1, H)
            y = ulysses_a2a_o_gemm(o, w_o, r, group, backend=be, o_wgrad=mode)
            return y, rnd(T, 1, H)

        name = f"bwd o_proj (o_wgrad={mode})" if a.backend == "hipblaslt" else "bwd o_proj"
        res[name] = measure(prep_bwd_o, lambda s: s[0].backward(s[1]), a.warmup, a.iters)

    def prep_bwd_qkv():
        x = rnd(T, 1, H, grad=True)
        outs = ulysses_qkv_gemm_a2a(x, w_qkv, *args, backend=be)
        return outs, [rnd(*o.shape) for o in outs]

    res["bwd QKV"] = measure(prep_bwd_qkv, lambda s: torch.autograd.backward(s[0], s[1]), a.warmup, a.iters)

    if rank == 0:
        for k, v in res.items():
            print(f"{a.model} {a.backend} W={W} tokens/rank={T} {k}: {v:.1f} us", flush=True)
        if a.out:
            out = dict(
                model=a.model, backend=a.backend, world=W, tokens=T, warmup=a.warmup, iters=a.iters, us=res
            )
            with open(a.out, "w") as f:
                json.dump(out, f, indent=2)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
