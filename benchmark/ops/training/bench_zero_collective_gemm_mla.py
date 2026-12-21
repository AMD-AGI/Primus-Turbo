###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* AG / RS GEMMs on the GEMM shapes of the gfx950 CU MLA ops (benchmark/ops/training/
bench_ag_gemm.py and bench_gemm_rs.py, Ulysses over the group): the CU op gathers
``[q_latent | c_kv | k_pe]`` once and runs the q and kv up-projections in one launch (backward: both
latent dgrads, then one reduce-scatter); Zero* runs one op per projection.

Columns (us, the launch queued behind a GPU sleep, median of iterations, max over ranks): ``all``,
``gemm`` and ``comm`` of each op (``parts=``), and ``pair``, the two ops of a direction back to back in
one timed region (compare it with the CU op's ``fused``).

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 benchmark/ops/training/bench_zero_collective_gemm_mla.py [--seq 32768]
"""

import argparse
import os
import statistics
import sys

import torch
import torch.distributed as dist

from primus_turbo.pytorch.ops.zero_collective_gemm import zero_ag_gemm, zero_gemm_rs

DSV3 = dict(heads=128, cq=1536, ckv=512, dn=128, dr=64, dv=128)
MODELS = {"deepseek-v3": DSV3, "kimi-k2": dict(DSV3, heads=64)}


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


def bf16(*shape):
    return torch.empty(*shape, dtype=torch.bfloat16, device="cuda")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--seq", type=int, nargs="+", default=[32768])
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    g = dist.group.WORLD
    n = g.size()
    if g.rank() == 0:
        print(
            f"{'model':<12}{'seq':>6} {'op':<8}{'M':>6}{'N':>6}{'K':>6}"
            + "".join(f"{c:>9}" for c in ("all", "gemm", "comm", "pair"))
        )
    for model in args.models:
        c = MODELS[model]
        hl = c["heads"] // n
        for seq in args.seq:
            M = seq // n
            rows, pairs = [], {}
            # AG: the q up-projection (K = cq) and the kv up-projection (K = ckv) over the gathered rows
            ops = []
            for name, N, K in (
                ("ag q", hl * (c["dn"] + c["dr"]), c["cq"]),
                ("ag kv", hl * (c["dn"] + c["dv"]), c["ckv"]),
            ):
                a, w, out = rnd(M, K), rnd(N, K), bf16(n * M, N)
                op = lambda parts, a=a, w=w, out=out: zero_ag_gemm(a, w, g, out=out, parts=parts)
                ops.append(op)
                rows.append((name, M, N, K, [timeit(lambda: op(p), g) for p in ("all", "gemm", "comm")]))  # noqa: B023
            pairs[1] = timeit(lambda: (ops[0]("all"), ops[1]("all")), g)  # noqa: B023
            # RS: d_q_latent (N = cq) and d_kv_latent (N = ckv) of the whole sequence, reduce-scattered
            ops = []
            for name, N, K in (
                ("rs dq", c["cq"], hl * (c["dn"] + c["dr"])),
                ("rs dkv", c["ckv"], hl * (c["dn"] + c["dv"])),
            ):
                a, w, out = rnd(seq, K), rnd(N, K), bf16(M, N)
                op = lambda parts, a=a, w=w, out=out: zero_gemm_rs(a, w, g, out=out, parts=parts)
                ops.append(op)
                rows.append((name, seq, N, K, [timeit(lambda: op(p), g) for p in ("all", "gemm", "comm")]))  # noqa: B023
            pairs[3] = timeit(lambda: (ops[0]("all"), ops[1]("all")), g)  # noqa: B023
            if g.rank() == 0:
                for i, (name, m, N, K, t) in enumerate(rows):
                    pair = f"{pairs[i]:>9.1f}" if i in pairs else ""
                    print(
                        f"{model:<12}{seq:>6} {name:<8}{m:>6}{N:>6}{K:>6}"
                        + "".join(f"{x:>9.1f}" for x in t)
                        + pair
                    )
            torch.cuda.empty_cache()
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL; skip the teardown
    os._exit(0)


if __name__ == "__main__":
    main()
