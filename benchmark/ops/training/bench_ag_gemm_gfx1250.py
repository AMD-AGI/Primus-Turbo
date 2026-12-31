###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 tensor-parallel all-gather + GEMM (``fused_collective_gemm.gfx1250``) against its parts:
``out = all_gather(a) @ w.T`` with ``a`` ``[M, K]`` per rank (sequence parallel), ``w`` ``[N, K]`` this
rank's weight rows (the column-parallel QKV / gate-up projections).

Columns (us, ranks aligned by a barrier, the launch queued behind a GPU sleep so host time is hidden,
median of iterations, max over ranks):

    gemm      the GEMM over the gathered rows alone (hipBLASLt, on the gathered data)
    ag        RCCL ``all_gather_into_tensor`` alone (default algorithm)
    sum       gemm + ag
    serial    RCCL all-gather, then the GEMM
    fused     ``ag_gemm_sdma`` (the all-gather on the copy engines, issued by the host), with
              ``--op zero`` ``zero_ag_gemm`` (issued by the GPU; FlyDSL GEMM), ``--op zero_hip`` the
              same with the HIP GEMM (``primus_turbo.pytorch.ops.zero_collective_gemm``) or, with
              ``--op cu``, ``ag_gemm_cu`` (on compute units of the GEMM's launch)
    speedup   serial / fused

With ``--breakdown`` also ``fgemm``, the fused launch with no tile waiting and no pushes, and ``fcomm``,
the pushes alone.

    torchrun --nproc_per_node 4 benchmark/ops/training/bench_ag_gemm_gfx1250.py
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
        from primus_turbo.pytorch.ops.zero_collective_gemm import zero_ag_gemm

        return zero_ag_gemm
    if name == "zero":
        from primus_turbo.flydsl.fused_collective_gemm.gfx1250.zero_collective_gemm import (
            zero_ag_gemm,
        )

        return zero_ag_gemm
    from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import ag_gemm_kernel

    return getattr(ag_gemm_kernel, f"ag_gemm_{name}")


# (name, hidden, column-parallel output features before the TP split)
LAYERS = {
    "llama3-70b qkv": (8192, (64 + 2 * 8) * 128),
    "llama3-70b gate_up": (8192, 2 * 28672),
    "llama3-8b qkv": (4096, (32 + 2 * 8) * 128),
    "llama3-8b gate_up": (4096, 2 * 14336),
    "qwen2.5-32b gate_up": (5120, 2 * 27648),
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


def bench_shape(M, N, K, group, op, kwargs, breakdown):
    n = group.size()
    a = (torch.randn(M, K, device="cuda") * 0.02).bfloat16()
    w = (torch.randn(N, K, device="cuda") * 0.02).bfloat16()
    gathered = torch.empty(n * M, K, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(n * M, N, dtype=torch.bfloat16, device="cuda")
    # the GEMM's speed depends on its data (a GEMM over zeros draws less power and runs up to 25% faster
    # on MI455X), so time it on the gathered rows, as in training
    dist.all_gather_into_tensor(gathered, a, group=group)

    def serial():
        dist.all_gather_into_tensor(gathered, a, group=group)
        torch.matmul(gathered, w.t(), out=out)

    def fused(parts="all"):
        op(a, w, group, out=out, parts=parts, **kwargs)

    t = dict(
        gemm=timeit(lambda: torch.matmul(gathered, w.t(), out=out), group),
        ag=timeit(lambda: dist.all_gather_into_tensor(gathered, a, group=group), group),
    )
    t["sum"] = t["gemm"] + t["ag"]
    t["serial"] = timeit(serial, group)
    t["fused"] = timeit(fused, group)
    t["speedup"] = t["serial"] / t["fused"]
    if breakdown:
        t["fgemm"] = timeit(lambda: fused("gemm"), group)
        t["fcomm"] = timeit(lambda: fused("comm"), group)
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
        help="sdma, zero, zero_hip: pieces per peer push (default: the op's)",
    )
    parser.add_argument(
        "--num-queues",
        type=int,
        default=None,
        help="zero, zero_hip: SDMA queues per rank (default: the op's)",
    )
    parser.add_argument("--num-push", type=int, default=None, help="pushing workgroups (default: the op's)")
    parser.add_argument(
        "--head",
        type=int,
        default=None,
        help="sdma: m-blocks per rank pushed by compute units (default: the op's)",
    )
    parser.add_argument("--json", action="store_true", help="also print one JSON line per shape (rank 0)")
    parser.add_argument("--breakdown", action="store_true", help="also time the fused GEMM and pushes alone")
    args = parser.parse_args()
    kwargs = {
        "sdma": dict(chunks=args.chunks, head=args.head, num_push=args.num_push),
        "zero": dict(chunks=args.chunks, num_queues=args.num_queues),
        "zero_hip": dict(chunks=args.chunks, num_queues=args.num_queues),
        "cu": dict(num_push=args.num_push),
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
        K, n_total = LAYERS[layer]
        N = n_total // n
        for seq in args.seq:
            M = seq // n
            t = bench_shape(M, N, K, group, op, kwargs, args.breakdown)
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


COLS = ("gemm", "ag", "sum", "serial", "fused", "speedup")

if __name__ == "__main__":
    main()
