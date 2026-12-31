###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of all_to_all_gemm/gfx950/bf16_cu_flydsl. ``all_to_all_gemm`` has no contract yet, so ``python -m
primus_turbo.kernels bench`` cannot time it: this script is run by torchrun itself and records nothing.

    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/all_to_all_gemm/gfx950/bf16_cu_flydsl/benchmark/bench.py

Shapes: the attention output projection of Ulysses sequence parallelism (main's
benchmark/ops/training/bench_a2a_gemm.py models at a sequence of 32768, without the residual): m = 32768 /
ranks rows per rank, k = this rank's heads * 128, n = hidden. For each shape the Cell is checked against the
baseline and timed (ranks aligned by a barrier, the launch queued behind a GPU sleep, median of 30 iterations,
max over ranks), beside:

  torch       ``all_to_all_single`` (RCCL) of ``a``, the column reorder, then ``torch.matmul`` (hipBLASLt)
"""

import os
import statistics

import torch
import torch.distributed as dist

SEQ = 32768
MODELS = {  # hidden, heads (head dim 128)
    "llama3.1-8b": (4096, 32),
    "llama3.1-70b": (8192, 64),
    "qwen3-30b-a3b": (2048, 32),
    "qwen3-235b-a22b": (4096, 64),
    "glm-4.7": (5120, 96),
    "minimax-m2.5": (3072, 48),
    "deepseek-v3": (7168, 128),
}


def shapes(ranks):
    """(model, m, n, k) per rank."""
    return [(name, SEQ // ranks, hidden, heads // ranks * 128) for name, (hidden, heads) in MODELS.items()]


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


def torch_baseline(a, b, out, group):
    R = group.size()
    recv = torch.empty_like(a)
    dist.all_to_all_single(recv, a, group=group)
    m, k = a.shape[0] // R, a.shape[1]
    torch.matmul(recv.view(R, m, k).transpose(0, 1).reshape(m, R * k), b.t(), out=out)


def main():
    from primus_turbo.kernels.fused_collective_gemm.all_to_all_gemm.gfx950.bf16_cu_flydsl.src import entry

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    ctx = entry.context(group)
    if rank == 0:
        print(f"{'model':<17}{'m':>7}{'n':>6}{'k':>6}{'cell us':>10}{'torch us':>10}  max |cell - torch|")
    for name, m, n, k in shapes(R):
        g = torch.Generator(device="cuda").manual_seed(rank)
        a = torch.randn(R * m, k, device="cuda", generator=g).bfloat16()
        b = (torch.randn(n, R * k, device="cuda", generator=torch.Generator(device="cuda").manual_seed(9)) * 0.02).bfloat16()
        out, ref = (torch.empty(m, n, dtype=torch.bfloat16, device="cuda") for _ in range(2))
        entry.run(ctx, a, b, out)
        torch_baseline(a, b, ref, group)
        err = (out.float() - ref.float()).abs().max()
        dist.all_reduce(err, op=dist.ReduceOp.MAX, group=group)
        cell = timeit(lambda: entry.run(ctx, a, b, out), group)
        base = timeit(lambda: torch_baseline(a, b, ref, group), group)
        if rank == 0:
            print(f"{name:<17}{m:>7}{n:>6}{k:>6}{cell:>10.1f}{base:>10.1f}  {err.item():.3g}", flush=True)
    ctx.release()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
