###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 Ulysses all-to-all + GEMM: the Zero* ops (device-posted SDMA) against the unfused sequence.

    a2a_gemm  fwd o_proj: O [s, h/n * d] per rank (full sequence, own heads) -> the sequence owners,
              @ W_o^T [hidden, h * d]. Unfused: all_to_all_single (RCCL), the [n, s/n, h/n * d] ->
              [s/n, h * d] transpose, hipBLASLt.
    gemm_a2a  fwd QKV: X [s/n, hidden] @ W_qkv^T [(hq + 2 hkv) * d, hidden] -> each rank's heads over
              the full sequence. Unfused: hipBLASLt, the [s/n, n, N/n] -> [n, s/n, N/n] transpose,
              all_to_all_single.

Columns (us, median, max over ranks): ``gemm`` hipBLASLt alone, ``a2a`` RCCL alone, ``serial`` the
unfused sequence, ``zero`` the Zero* op, ``fgemm`` its GEMM alone (no waiting, no copies), ``fcomm``
its copies alone, ``speedup`` serial / zero. Set HSA_ENABLE_SDMA=0.

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 benchmark/ops/training/bench_zero_a2a_gemm.py
"""

import argparse
import json
import statistics

import torch
import torch.distributed as dist

from primus_turbo.pytorch.ops.zero_collective_gemm import zero_a2a_gemm, zero_gemm_a2a

MODELS = {
    "llama3.1-8b": dict(hidden=4096, hq=32, hkv=8, d=128),
    "llama3.1-70b": dict(hidden=8192, hq=64, hkv=8, d=128),
    "qwen3-30b-a3b": dict(hidden=2048, hq=32, hkv=4, d=128),
    "qwen3-235b-a22b": dict(hidden=4096, hq=64, hkv=4, d=128),
    "glm-4.7": dict(hidden=5120, hq=96, hkv=8, d=128),
    "minimax-m2.5": dict(hidden=3072, hq=48, hkv=8, d=128),
    # MLA: only the output projection is an all-to-all + GEMM
    "deepseek-v3": dict(hidden=7168, hq=128, hkv=0, d=128),
}
COLS = ("gemm", "a2a", "serial", "zero", "fgemm", "fcomm", "speedup")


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


def rnd(*shape):
    return (torch.randn(*shape, device="cuda") * 0.02).bfloat16()


def bench_a2a_gemm(cfg, seq, group, chunks):
    n = group.size()
    M, Kr, N = seq // n, cfg["hq"] * cfg["d"] // n, cfg["hidden"]
    o, w = rnd(n * M, Kr), rnd(N, n * Kr)
    recv, A = torch.empty_like(o), rnd(M, n * Kr)
    y = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")

    def gemm():
        torch.matmul(A, w.t(), out=y)

    def a2a():
        dist.all_to_all_single(recv, o, group=group)

    def serial():
        a2a()
        A.view(M, n, Kr).copy_(recv.view(n, M, Kr).transpose(0, 1))
        gemm()

    def zero(parts="all"):
        zero_a2a_gemm(o, w, group, out=y, chunks=chunks, parts=parts)

    return (M, N, n * Kr), gemm, a2a, serial, zero, y


def bench_gemm_a2a(cfg, seq, group, chunks):
    n = group.size()
    M, K, Nr = seq // n, cfg["hidden"], (cfg["hq"] + 2 * cfg["hkv"]) * cfg["d"] // n
    x, w = rnd(M, K), rnd(n * Nr, K)
    c, send = rnd(M, n * Nr), rnd(n * M, Nr)
    out = torch.empty(n * M, Nr, dtype=torch.bfloat16, device="cuda")

    def gemm():
        torch.matmul(x, w.t(), out=c)

    def a2a():
        dist.all_to_all_single(out, send, group=group)

    def serial():
        gemm()
        send.view(n, M, Nr).copy_(c.view(M, n, Nr).transpose(0, 1))
        a2a()

    def zero(parts="all"):
        zero_gemm_a2a(x, w, group, out=out, chunks=chunks, parts=parts)

    return (M, n * Nr, K), gemm, a2a, serial, zero, out


def check(serial, zero, result):
    """Relative max error of the Zero* op against the unfused sequence (both leave it in ``result``)."""
    zero()
    got = result.clone()
    serial()
    torch.cuda.synchronize()
    return ((got.float() - result.float()).abs().max() / result.float().abs().max().clamp_min(1e-6)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", choices=("a2a_gemm", "gemm_a2a"), default="a2a_gemm")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--seq", nargs="+", type=int, default=[32768])
    parser.add_argument("--chunks", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--check", action="store_true", help="also compare the Zero* op with the unfused one")
    args = parser.parse_args()
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    group = dist.group.WORLD
    n = group.size()
    if rank == 0:
        print(f"{args.op}, n={n}")
        print(
            f"{'model':<18}{'seq':>7}{'M':>7}{'N':>7}{'K':>7}"
            + "".join(f"{c:>9}" for c in COLS)
            + (f"{'err':>9}" if args.check else "")
        )
    for model in args.models:
        cfg = MODELS[model]
        if args.op == "gemm_a2a" and not cfg["hkv"]:
            continue
        for seq in args.seq:
            if seq % (n * 256) or cfg["hq"] % n or cfg["hkv"] % n:
                continue
            build = bench_a2a_gemm if args.op == "a2a_gemm" else bench_gemm_a2a
            (M, N, K), gemm, a2a, serial, zero, result = build(cfg, seq, group, args.chunks)
            err = check(serial, zero, result) if args.check else 0.0
            t = dict(
                gemm=timeit(gemm, group),
                a2a=timeit(a2a, group),
                serial=timeit(serial, group),
                zero=timeit(zero, group),
                fgemm=timeit(lambda z=zero: z("gemm"), group),
                fcomm=timeit(lambda z=zero: z("comm"), group),
            )
            t["speedup"] = t["serial"] / t["zero"]
            e = torch.tensor([err], device="cuda")
            dist.all_reduce(e, op=dist.ReduceOp.MAX, group=group)
            t["err"] = e.item()
            if rank == 0:
                row = "".join(f"{t[c]:>9.3f}" if c == "speedup" else f"{t[c]:>9.1f}" for c in COLS)
                tail = f"{t['err']:>9.2e}" if args.check else ""
                print(f"{model:<18}{seq:>7}{M:>7}{N:>7}{K:>7}" + row + tail, flush=True)
                if args.json:
                    print(
                        "JSON " + json.dumps(dict(op=args.op, model=model, seq=seq, n=n, M=M, N=N, K=K, **t))
                    )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
