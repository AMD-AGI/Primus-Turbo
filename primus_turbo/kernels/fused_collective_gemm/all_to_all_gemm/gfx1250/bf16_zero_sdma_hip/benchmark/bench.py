###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of all_to_all_gemm/gfx1250/bf16_zero_sdma_hip against all_to_all_single + torch.matmul (RCCL, then hipBLASLt), on every rank of
the group. The operator has no contract, so ``python -m primus_turbo.kernels bench`` does not time it; run this
file under torchrun (one JSON line per shape on rank 0):

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/all_to_all_gemm/gfx1250/bf16_zero_sdma_hip/benchmark/bench.py

Timing as production's benchmark/ops/training/bench_zero_collective_gemm.py: the call queued behind a GPU sleep,
median of 30 iterations after 5, the maximum over the ranks.
"""

import json
import os
import statistics

import torch
import torch.distributed as dist

from primus_turbo import kernels

KERNEL = "all_to_all_gemm/gfx1250/bf16_zero_sdma_hip"
# (m = tokens per rank, n = hidden, k = attention width per rank) at 32768 tokens on 4 ranks: production's Ulysses
# o_proj (fwd) and QKV (bwd) rows of benchmark/ops/training/bench_zero_collective_gemm.py, in its model order
# (Llama-3.1 8B, 70B, Qwen3-30B-A3B, Qwen3-235B-A22B, GLM-4.7, MiniMax-M2.5, DeepSeek-V3)
SHAPES = [(8192, 4096, 1024), (8192, 4096, 1536), (8192, 8192, 2048), (8192, 8192, 2560), (8192, 2048, 1024)]
SHAPES += [(8192, 2048, 1280), (8192, 4096, 2048), (8192, 4096, 2304), (8192, 5120, 3072), (8192, 5120, 3584)]
SHAPES += [(8192, 3072, 1536), (8192, 3072, 2048), (8192, 7168, 4096)]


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
    a = (torch.randn(R * m, k, device="cuda") * 0.02).bfloat16()
    b = (torch.randn(n, R * k, device="cuda") * 0.02).bfloat16()
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    ref = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    recv = torch.empty(R * m, k, dtype=torch.bfloat16, device="cuda")

    def baseline():
        dist.all_to_all_single(recv, a, group=group)
        A = recv.view(R, m, k).permute(1, 0, 2).reshape(m, R * k)
        torch.matmul(A, b.t(), out=ref)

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
