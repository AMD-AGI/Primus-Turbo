###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of all_gather_gemm/generic/bf16_pipeline_torch against the unfused baseline
(torch.distributed.all_gather_into_tensor, then torch.mm), in one interleaved run, one process per GPU:

    torchrun --standalone --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/all_gather_gemm/generic/bf16_pipeline_torch/benchmark/bench.py

The operator has no contract yet, so ``python -m primus_turbo.kernels bench`` does not run it and nothing is recorded.
Every shape is checked first (the Cell against the baseline); the time is the median over 5 rounds of 20 calls, the
slowest rank. Shapes: main's tests (Llama-3 70B, 8192 gathered rows; and the small one), NN as main tests them.
"""

import os
import statistics

import torch
import torch.distributed as dist

from primus_turbo.kernels.fused_collective_gemm.all_gather_gemm.generic.bf16_pipeline_torch.src import entry


def shapes(R):  # (m rows per rank, n, k, num_splits)
    return [(8 * 64 // R, 16, 32, 2)] + [(8192 // R, n, 8192, 4) for n in (10240, 57344, 8192, 28672)]


def timed(fn, rounds=5, iters=20):
    times = []
    for _ in range(rounds):
        dist.barrier()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / iters)
    t = torch.tensor([statistics.median(times)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    R, rank = dist.get_world_size(), dist.get_rank()
    ctx = entry.context(dist.group.WORLD)
    if rank == 0:
        print(f"{R} x {torch.cuda.get_device_properties(local).gcnArchName}")
        print(f"{'m x n x k':>22} {'cell ms':>9} {'baseline ms':>12} {'speedup':>8}")
    for m, n, k, ns in shapes(R):
        torch.manual_seed(rank)
        a = (torch.randn(m, k, device="cuda") * 0.1).to(torch.bfloat16)
        torch.manual_seed(99)
        b = (torch.randn(k, n, device="cuda") * 0.1).to(torch.bfloat16)
        out = torch.empty(R * m, n, dtype=a.dtype, device="cuda")
        full = torch.empty(R * m, k, dtype=a.dtype, device="cuda")
        ref = torch.empty_like(out)

        def cell():
            entry.run(ctx, a, b, out, layout="NN", num_splits=ns)

        def baseline():
            dist.all_gather_into_tensor(full, a)
            torch.mm(full, b, out=ref)

        cell()
        baseline()
        torch.cuda.synchronize()
        err = (out.float() - ref.float()).abs().max().item() / max(ref.float().abs().max().item(), 1e-30)
        t_cell, t_base = timed(cell), timed(baseline)
        if rank == 0:
            print(f"{m:>6} x {n:>6} x {k:>5} {t_cell:9.3f} {t_base:12.3f} {t_base / t_cell:8.2f}  rel err {err:.2g}")
    ctx.release()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
