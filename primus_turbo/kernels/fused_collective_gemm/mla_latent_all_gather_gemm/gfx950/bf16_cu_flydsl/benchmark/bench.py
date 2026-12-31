###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of mla_latent_all_gather_gemm/gfx950/bf16_cu_flydsl. The operator has no contract yet, so ``python -m
primus_turbo.kernels bench`` cannot time it: this script is run by torchrun itself and records nothing.

    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/mla_latent_all_gather_gemm/gfx950/bf16_cu_flydsl/benchmark/bench.py

Shapes: main's benchmark/ops/training/bench_ag_gemm.py, DeepSeek-V3 (128 heads) and Kimi-K2 (64 heads) at a sequence
of 32768: t = 32768 / ranks rows per rank, heads / ranks heads, cq 1536, ckv 512, dn 128, dr 64, dv 128, the
gathered latents kept. Timed (ranks aligned by a barrier, the launch queued behind a GPU sleep, median of 30
iterations, max over ranks) beside:

  torch       RCCL ``all_gather_into_tensor`` of [q_latent | c_kv | k_pe], then the q, k_nope and v GEMMs
              (``torch.matmul``, hipBLASLt) into the q / k / v layouts and the k_pe and latent copies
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
    from primus_turbo.kernels.fused_collective_gemm.mla_latent_all_gather_gemm.gfx950.bf16_cu_flydsl.src import (
        entry,
    )

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    ctx = entry.context(group)
    for name, heads in MODELS.items():
        t, h = SEQ // R, heads // R
        rnd = lambda *s, scale=1.0: (torch.randn(*s, device="cuda") * scale).bfloat16()  # noqa: E731
        x = rnd(t, CQ + CKV + DR)
        xq, xkv = x[:, :CQ].contiguous(), x[:, CQ:].contiguous()
        wq, wkv = rnd(h * (DN + DR), CQ, scale=0.02), rnd(h * (DN + DV), CKV, scale=0.02)
        q, k = (torch.empty(R * t, h, DN + DR, dtype=torch.bfloat16, device="cuda") for _ in range(2))
        v = torch.empty(R * t, h, DV, dtype=torch.bfloat16, device="cuda")
        lq, lc = torch.empty(R * t, CQ, dtype=torch.bfloat16, device="cuda"), torch.empty(R * t, CKV, dtype=torch.bfloat16, device="cuda")
        gx = torch.empty(R * t, CQ + CKV + DR, dtype=torch.bfloat16, device="cuda")

        def torch_baseline():
            dist.all_gather_into_tensor(gx, x, group=group)
            lq.copy_(gx[:, :CQ])
            lc.copy_(gx[:, CQ : CQ + CKV])
            q.copy_((lq @ wq.t()).view(R * t, h, DN + DR))
            k[..., :DN] = (lc @ wkv[: h * DN].t()).view(R * t, h, DN)
            k[..., DN:] = gx[:, None, CQ + CKV :]
            v.copy_((lc @ wkv[h * DN :].t()).view(R * t, h, DV))

        cell = timeit(lambda: entry.run(ctx, xq, xkv, wq, wkv, q, k, v, lq, lc, dn=DN, dr=DR, dv=DV), group)
        base = timeit(torch_baseline, group)
        if rank == 0:
            print(f"{name:<12} t={t} heads={h} ranks={R}: cell {cell:.1f} us, torch {base:.1f} us", flush=True)
    ctx.release()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
