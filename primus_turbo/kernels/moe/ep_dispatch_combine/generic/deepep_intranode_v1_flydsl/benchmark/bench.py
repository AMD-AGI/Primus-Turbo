###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Timing of ep_dispatch_combine/generic/deepep_intranode_v1_flydsl on the GPUs of one node.

    torchrun --nproc-per-node 2 primus_turbo/kernels/moe/ep_dispatch_combine/generic/deepep_intranode_v1_flydsl/benchmark/bench.py

The operator ep_dispatch_combine has no contract yet, so `python -m primus_turbo.kernels bench` does not run
this Cell and there are no records. This script times a dispatch (with top-k, non-cached: it includes the CPU
wait for the receive counts) and a combine on SHAPES with main's default configs, median of CUDA-event timings
on rank 0 after a barrier, the shapes on which the Cell was compared with main (see the migration report).
"""

import os

import torch
import torch.distributed as dist

KERNEL = "ep_dispatch_combine/generic/deepep_intranode_v1_flydsl"
SHAPES = [  # (tokens per rank, hidden, experts, topk)
    (4096, 7168, 256, 8),  # DeepSeek-V3
    (8192, 7168, 256, 8),
    (4096, 4096, 128, 8),
    (2048, 2048, 64, 6),
    (512, 7168, 256, 8),
    (128, 7168, 256, 8),
]


def time_ms(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        dist.barrier()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def main():
    from primus_turbo import kernels

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    context = kernels.entry(KERNEL, "context")(dist.group.WORLD, 1 << 30)
    dispatch, combine = kernels.entry(KERNEL, "dispatch"), kernels.entry(KERNEL, "combine")
    try:
        for tokens, hidden, experts, topk in SHAPES:
            x = torch.randn((tokens, hidden), device="cuda").to(torch.bfloat16)
            topk_idx = torch.topk(torch.rand((tokens, experts), device="cuda"), topk, dim=-1)[1]
            weights = torch.rand((tokens, topk), device="cuda")
            rank_of = topk_idx // (experts // world)
            in_rank = (rank_of.unsqueeze(-1) == torch.arange(world, device="cuda")).any(dim=1)
            per_rank = in_rank.sum(0).int()
            per_expert = torch.bincount(topk_idx.flatten(), minlength=experts).int()
            args = dict(
                num_tokens_per_rank=per_rank,
                is_token_in_rank=in_rank,
                num_tokens_per_expert=per_expert,
                topk_idx=topk_idx,
                topk_weights=weights,
            )
            recv, _, recv_w, _, handle, _ = dispatch(context, x, **args)
            d = time_ms(lambda: dispatch(context, x, **args))
            c = time_ms(lambda: combine(context, recv, handle, topk_weights=recv_w))
            if rank == 0:
                print(f"ranks={world} tokens={tokens} hidden={hidden} experts={experts} topk={topk}: "
                      f"dispatch {d * 1e3:.0f} us, combine {c * 1e3:.0f} us", flush=True)
    finally:
        context.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
