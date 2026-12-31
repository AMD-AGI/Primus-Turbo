###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm_all_to_all/gfx950/bf16_cu_flydsl. ``gemm_all_to_all`` has no contract yet, so ``python -m
primus_turbo.kernels bench`` cannot time it: this script is run by torchrun itself and records nothing.

    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/gemm_all_to_all/gfx950/bf16_cu_flydsl/benchmark/bench.py

Shapes: the QKV projection of Ulysses sequence parallelism (main's benchmark/ops/training/bench_gemm_a2a.py
models at a sequence of 32768) in the plain form, one output block per rank: m = 32768 / ranks rows per rank,
n = (q heads + 2 kv heads) * 128 / ranks, k = hidden. For each shape the Cell is checked against the baseline and
timed (ranks aligned by a barrier, the launch queued behind a GPU sleep, median of 30 iterations, max over ranks),
beside:

  torch       ``torch.matmul`` (hipBLASLt), the column blocks made contiguous, ``all_to_all_single`` (RCCL)
"""

import os
import statistics

import torch
import torch.distributed as dist

SEQ = 32768
MODELS = {  # hidden, q heads, kv heads (head dim 128)
    "llama3.1-8b": (4096, 32, 8),
    "llama3.1-70b": (8192, 64, 8),
    "qwen3-30b-a3b": (2048, 32, 4),
    "qwen3-235b-a22b": (4096, 64, 4),
    "glm-4.7": (5120, 96, 8),
    "minimax-m2.5": (3072, 48, 8),
    "deepseek-v3": (7168, 128, 0),
}


def shapes(ranks):
    """(model, m, n, k) per rank."""
    return [(name, SEQ // ranks, (hq + 2 * hkv) * 128 // ranks, hidden) for name, (hidden, hq, hkv) in MODELS.items()]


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
    m, n = a.shape[0], b.shape[0] // R
    c = torch.matmul(a, b.t())
    send = c.view(m, R, n).transpose(0, 1).contiguous()
    dist.all_to_all_single(out, send.view(R * m, n), group=group)


def main():
    from primus_turbo.kernels.fused_collective_gemm.gemm_all_to_all.gfx950.bf16_cu_flydsl.src import entry

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    ctx = entry.context(group)
    if rank == 0:
        print(f"{'model':<17}{'m':>7}{'n':>6}{'k':>6}{'cell us':>10}{'torch us':>10}  max |cell - torch|")
    for name, m, n, k in shapes(R):
        g = torch.Generator(device="cuda").manual_seed(rank)
        a = torch.randn(m, k, device="cuda", generator=g).bfloat16()
        b = (torch.randn(R * n, k, device="cuda", generator=torch.Generator(device="cuda").manual_seed(9)) * 0.02).bfloat16()
        out, ref = (torch.empty(R * m, n, dtype=torch.bfloat16, device="cuda") for _ in range(2))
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
