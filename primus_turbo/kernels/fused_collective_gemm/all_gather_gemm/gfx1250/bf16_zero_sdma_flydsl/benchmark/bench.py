###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of all_gather_gemm/gfx1250/bf16_zero_sdma_flydsl against all_gather_into_tensor + torch.matmul (RCCL, then hipBLASLt), on every rank of
the group. The operator has no contract, so ``python -m primus_turbo.kernels bench`` does not time it; run this
file under torchrun (one JSON line per shape on rank 0):

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/all_gather_gemm/gfx1250/bf16_zero_sdma_flydsl/benchmark/bench.py

Timing as production's benchmark/ops/training/bench_zero_collective_gemm.py: the call queued behind a GPU sleep,
median of 30 iterations after 5, the maximum over the ranks.
"""

import json
import os
import statistics

import torch
import torch.distributed as dist

from primus_turbo import kernels

KERNEL = "all_gather_gemm/gfx1250/bf16_zero_sdma_flydsl"
# (m per rank, n, k)
SHAPES = [(512, 512, 576), (2048, 2048, 2048), (4096, 4096, 4096)]  # in the claimed range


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


def shape(ctx, run, group, m, n, k):
    """(Cell, baseline) times of one shape."""
    R = group.size()
    a = (torch.randn(m, k, device="cuda") * 0.02).bfloat16()
    b = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
    out = torch.empty(R * m, n, dtype=torch.bfloat16, device="cuda")
    ref = torch.empty(R * m, n, dtype=torch.bfloat16, device="cuda")
    gathered = torch.empty(R * m, k, dtype=torch.bfloat16, device="cuda")

    def baseline():
        dist.all_gather_into_tensor(gathered, a, group=group)
        torch.matmul(gathered, b.t(), out=ref)

    return timeit(lambda: run(ctx, a, b, out), group), timeit(baseline, group)


def main():
    local = int(os.environ.get("LOCAL_RANK", 0))  # envs: allow
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    group = dist.group.WORLD
    ctx = kernels.entry(KERNEL, "context")(group)
    run = kernels.entry(KERNEL, "run")
    for m, n, k in SHAPES:
        cell, base = shape(ctx, run, group, m, n, k)
        if group.rank() == 0:
            row = dict(kernel=KERNEL, ranks=group.size(), m=m, n=n, k=k, cell_us=cell, rccl_matmul_us=base)
            print(json.dumps(row), flush=True)
    ctx.release()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
