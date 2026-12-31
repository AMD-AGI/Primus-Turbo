###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of mla_latent_gemm_reduce_scatter/gfx950/bf16_cu_flydsl. The operator has no contract yet, so ``python
-m primus_turbo.kernels bench`` cannot time it: this script is run by torchrun itself and records nothing.

    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/mla_latent_gemm_reduce_scatter/gfx950/bf16_cu_flydsl/benchmark/bench.py

Shapes: main's benchmark/ops/training/bench_gemm_rs.py, DeepSeek-V3 (128 heads) and Kimi-K2 (64 heads) at a sequence
of 32768: t = 32768 / ranks rows per rank, heads / ranks heads, cq 1536, ckv 512, dn 128, dr 64, dv 128, no weight
gradient. Timed (ranks aligned by a barrier, the launch queued behind a GPU sleep, median of 30 iterations, max over
ranks) beside:

  torch       the partial latent gradients by ``torch.matmul`` (hipBLASLt) and the k_pe head sum, then RCCL
              ``reduce_scatter_tensor``
"""

import os
import statistics

import torch
import torch.distributed as dist

SEQ = 32768
MODELS = {"deepseek-v3": 128, "kimi-k2": 64}
CQ, CKV, DN, DR, DV = 1536, 512, 128, 64, 128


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
    from primus_turbo.kernels.fused_collective_gemm.mla_latent_gemm_reduce_scatter.gfx950.bf16_cu_flydsl.src import (
        entry,
    )

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    ctx = entry.context(group)
    for name, heads in MODELS.items():
        t, h = SEQ // R, heads // R
        nk = h * (DN + DR)
        rnd = lambda *s, scale=1.0: (torch.randn(*s, device="cuda") * scale).bfloat16()  # noqa: E731
        gq, gk, gv = rnd(R * t, nk, scale=0.1), rnd(R * t, nk, scale=0.1), rnd(R * t, h * DV, scale=0.1)
        wq_t, wk_t, wv_t = rnd(CQ, nk, scale=0.05), rnd(CKV + DR, nk, scale=0.05), rnd(CKV, h * DV, scale=0.05)
        dq, dkv = torch.empty(t, CQ, dtype=torch.bfloat16, device="cuda"), torch.empty(t, CKV + DR, dtype=torch.bfloat16, device="cuda")
        part = torch.empty(R * t, CQ + CKV + DR, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(t, CQ + CKV + DR, dtype=torch.bfloat16, device="cuda")

        def torch_baseline():
            part[:, :CQ] = gq @ wq_t.t()
            part[:, CQ : CQ + CKV] = gk @ wk_t[:CKV].t() + gv @ wv_t.t()
            part[:, CQ + CKV :] = gk.view(R * t, h, DN + DR)[..., DN:].sum(dim=1)
            dist.reduce_scatter_tensor(out, part, group=group)

        cell = timeit(lambda: entry.run(ctx, gq, gk, gv, wq_t, wk_t, wv_t, dq, dkv, dn=DN, dr=DR, dv=DV), group)
        base = timeit(torch_baseline, group)
        if rank == 0:
            print(f"{name:<12} t={t} heads={h} ranks={R}: cell {cell:.1f} us, torch {base:.1f} us", flush=True)
    ctx.release()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
