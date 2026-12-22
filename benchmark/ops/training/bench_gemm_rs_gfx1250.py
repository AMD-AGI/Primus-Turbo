###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 tensor-parallel GEMM + reduce-scatter (``fused_collective_gemm.gfx1250``) against its parts:
``out = reduce_scatter(a @ w.T)`` with ``a`` ``[S, K]`` this rank's slice of the input features over all
``S`` tokens and ``w`` ``[N, K]`` this rank's weight columns (the row-parallel output / down
projections, sequence parallel after them).

Columns (us, ranks aligned by a barrier, the launch queued behind a GPU sleep so host time is hidden,
median of iterations, max over ranks):

    gemm      the GEMM alone (hipBLASLt)
    rs        RCCL ``reduce_scatter_tensor`` of its result alone (default algorithm)
    sum       gemm + rs
    serial    the GEMM, then the RCCL reduce-scatter
    fused     ``gemm_rs_sdma`` (the copies on the copy engines, issued by the host), with ``--op zero``
              ``zero_gemm_rs`` (issued by the GPU; FlyDSL GEMM), ``--op zero_hip`` the same with the
              HIP GEMM (``primus_turbo.pytorch.ops.zero_collective_gemm``) or, with ``--op cu``,
              ``gemm_rs_cu`` (the GEMM's tiles store the peers' partials themselves)
    speedup   serial / fused

With ``--breakdown`` also ``fgemm``, the fused launches with no waiting and no copies, and (sdma,
zero, zero_hip) ``fcomm``, the copies alone.

    torchrun --nproc_per_node 4 benchmark/ops/training/bench_gemm_rs_gfx1250.py
"""

import argparse
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist


def _fused_op(name):
    """The fused op of ``--op``; only ``zero_hip`` runs without FlyDSL."""
    if name == "zero_hip":
        from primus_turbo.pytorch.ops.zero_collective_gemm import zero_gemm_rs

        return zero_gemm_rs
    if name == "zero":
        from primus_turbo.flydsl.fused_collective_gemm.gfx1250.zero_collective_gemm import (
            zero_gemm_rs,
        )

        return zero_gemm_rs
    from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import gemm_rs_kernel

    return getattr(gemm_rs_kernel, f"gemm_rs_{name}")


# (name, hidden = output features, row-parallel input features before the TP split)
LAYERS = {
    "llama3-70b o_proj": (8192, 8192),
    "llama3-70b down": (8192, 28672),
    "llama3-8b o_proj": (4096, 4096),
    "llama3-8b down": (4096, 14336),
    "qwen2.5-32b down": (5120, 27648),
}


def timeit(fn, group, warmup=5, iters=30):
    times = []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end) * 1e3)
    t = torch.tensor([statistics.median(times)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return t.item()


def bench_shape(S, N, K, group, op, kwargs, breakdown, has_comm):
    n = group.size()
    a = (torch.randn(S, K, device="cuda") * 0.02).bfloat16()
    w = (torch.randn(N, K, device="cuda") * 0.02).bfloat16()
    partial = torch.empty(S, N, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(S // n, N, dtype=torch.bfloat16, device="cuda")
    # real data everywhere: a GEMM over zeros draws less power and runs up to 25% faster on MI455X
    torch.matmul(a, w.t(), out=partial)

    def serial():
        torch.matmul(a, w.t(), out=partial)
        dist.reduce_scatter_tensor(out, partial, group=group)

    def fused(parts="all"):
        op(a, w, group, out=out, parts=parts, **kwargs)

    t = dict(
        gemm=timeit(lambda: torch.matmul(a, w.t(), out=partial), group),
        rs=timeit(lambda: dist.reduce_scatter_tensor(out, partial, group=group), group),
    )
    t["sum"] = t["gemm"] + t["rs"]
    t["serial"] = timeit(serial, group)
    t["fused"] = timeit(fused, group)
    t["speedup"] = t["serial"] / t["fused"]
    if breakdown:
        t["fgemm"] = timeit(lambda: fused("gemm"), group)
        t["fcomm"] = timeit(lambda: fused("comm"), group) if has_comm else float("nan")
    return t


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--layers", nargs="+", default=list(LAYERS), choices=list(LAYERS))
    parser.add_argument(
        "--seq", nargs="+", type=int, default=[16384, 32768], help="tokens of the whole sequence"
    )
    parser.add_argument(
        "--op", choices=("sdma", "zero", "zero_hip", "cu"), default="sdma", help="the fused op"
    )
    parser.add_argument(
        "--chunks",
        type=int,
        default=None,
        help="sdma, zero, zero_hip: launches and copies per peer (default: the op's)",
    )
    parser.add_argument(
        "--num-queues",
        type=int,
        default=None,
        help="zero, zero_hip: SDMA queues per rank (default: the op's)",
    )
    parser.add_argument("--json", action="store_true", help="also print one JSON line per shape (rank 0)")
    parser.add_argument("--breakdown", action="store_true", help="also time the fused GEMM and copies alone")
    args = parser.parse_args()
    kwargs = {
        "sdma": dict(chunks=args.chunks),
        "zero": dict(chunks=args.chunks, num_queues=args.num_queues),
        "zero_hip": dict(chunks=args.chunks, num_queues=args.num_queues),
        "cu": {},
    }[args.op]
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    op = _fused_op(args.op)
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    n, rank = group.size(), group.rank()
    cols = COLS + (("fgemm", "fcomm") if args.breakdown else ())
    if rank == 0:
        print(f"{'layer':<22}{'seq':>7}{'M':>6}{'N':>7}{'K':>6}" + "".join(f"{c:>9}" for c in cols))
    for layer in args.layers:
        N, k_total = LAYERS[layer]
        K = k_total // n
        for seq in args.seq:
            M = seq // n
            t = bench_shape(seq, N, K, group, op, kwargs, args.breakdown, args.op != "cu")
            if rank == 0:
                row = "".join(f"{t[c]:>9.3f}" if c == "speedup" else f"{t[c]:>9.1f}" for c in cols)
                print(f"{layer:<22}{seq:>7}{M:>6}{N:>7}{K:>6}" + row)
                if args.json:
                    print("JSON " + json.dumps(dict(layer=layer, seq=seq, n=n, M=M, N=N, K=K, **t)))
            torch.cuda.empty_cache()
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL; skip the teardown
    os._exit(0)


COLS = ("gemm", "rs", "sum", "serial", "fused", "speedup")

if __name__ == "__main__":
    main()
