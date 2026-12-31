###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm_reduce_scatter/gfx1250/bf16_nt_sdma_flydsl. ``gemm_reduce_scatter`` has no contract yet, so ``python -m primus_turbo.kernels bench`` cannot
time it: this script is run by torchrun itself on gfx1250 GPUs and records nothing. Not run in the migration of
this Cell (no gfx1250 node was reachable).

    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/gemm_reduce_scatter/gfx1250/bf16_nt_sdma_flydsl/benchmark/bench.py

Shapes: main's benchmark/ops/training/bench_gemm_rs_gfx1250.py sizes in the plain form, (m, n, k) per rank. Each
is timed (ranks aligned by a barrier, the launch queued behind a GPU sleep, median of 30 iterations, max over
ranks) beside ``torch``: the RCCL collective and ``torch.matmul`` one after the other.
"""

import os
import statistics

import torch
import torch.distributed as dist

SHAPES = [(4096, 4096, 4096), (8192, 8192, 8192), (4096, 1536, 2048), (2048, 3072, 1024)]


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


def main():
    from primus_turbo.kernels.fused_collective_gemm.gemm_reduce_scatter.gfx1250.bf16_nt_sdma_flydsl.src import (
        entry,
    )
    from primus_turbo.kernels.fused_collective_gemm.gemm_reduce_scatter.gfx1250.bf16_nt_sdma_flydsl.src.supports import (
        refusal,
    )

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    ctx = entry.context(group)
    for m, n, k in SHAPES:
        if refusal(m, n, k, R):
            continue
        a, b = torch.randn(R * m, k, device='cuda').bfloat16(), torch.randn(n, k, device='cuda').bfloat16()
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        scratch = torch.empty(R * m, n, dtype=torch.bfloat16, device="cuda")

        def base():
            torch.matmul(a, b.t(), out=scratch); dist.reduce_scatter_tensor(out, scratch, group=group)

        cell = timeit(lambda: entry.run(ctx, a, b, out), group)
        torch_us = timeit(base, group)
        if rank == 0:
            print(f"m={m} n={n} k={k} ranks={R}: cell {cell:.1f} us, torch {torch_us:.1f} us", flush=True)
    ctx.release()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
