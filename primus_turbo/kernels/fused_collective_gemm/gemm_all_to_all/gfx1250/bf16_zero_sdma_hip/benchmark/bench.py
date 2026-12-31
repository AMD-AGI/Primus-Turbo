###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm_all_to_all/gfx1250/bf16_zero_sdma_hip against torch.matmul + all_to_all_single (hipBLASLt, then RCCL), on every rank of
the group. The operator has no contract, so ``python -m primus_turbo.kernels bench`` does not time it; run this
file under torchrun (one JSON line per shape on rank 0):

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/gemm_all_to_all/gfx1250/bf16_zero_sdma_hip/benchmark/bench.py

Timing as production's benchmark/ops/training/bench_zero_collective_gemm.py: the call queued behind a GPU sleep,
median of 30 iterations after 5, the maximum over the ranks.
"""

import json
import os
import statistics

import torch
import torch.distributed as dist

from primus_turbo import kernels

KERNEL = "gemm_all_to_all/gfx1250/bf16_zero_sdma_hip"
# (m = tokens per rank, n = output width per rank, k = hidden) at 32768 tokens on 4 ranks: production's Ulysses QKV
# (fwd) and o_proj (bwd) rows of benchmark/ops/training/bench_zero_collective_gemm.py, in its model order
# (Llama-3.1 8B, 70B, Qwen3-30B-A3B, Qwen3-235B-A22B, GLM-4.7, MiniMax-M2.5, DeepSeek-V3)
SHAPES = [(8192, 1536, 4096), (8192, 1024, 4096), (8192, 2560, 8192), (8192, 2048, 8192), (8192, 1280, 2048)]
SHAPES += [(8192, 1024, 2048), (8192, 2304, 4096), (8192, 2048, 4096), (8192, 3584, 5120), (8192, 3072, 5120)]
SHAPES += [(8192, 2048, 3072), (8192, 1536, 3072), (8192, 4096, 7168)]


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
    b = (torch.randn(R * n, k, device="cuda") * 0.02).bfloat16()
    out = torch.empty(R * m, n, dtype=torch.bfloat16, device="cuda")
    ref = torch.empty(R, m, n, dtype=torch.bfloat16, device="cuda")
    c = torch.empty(m, R * n, dtype=torch.bfloat16, device="cuda")

    def baseline():
        torch.matmul(a, b.t(), out=c)
        dist.all_to_all_single(ref, c.view(m, R, n).permute(1, 0, 2).contiguous(), group=group)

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
            row = dict(kernel=KERNEL, ranks=group.size(), m=m, n=n, k=k, cell_us=cell, matmul_rccl_us=base)
            print(json.dumps(row), flush=True)
    ctx.release()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
