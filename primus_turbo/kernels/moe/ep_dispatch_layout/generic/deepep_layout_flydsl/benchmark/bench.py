###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Timing of ep_dispatch_layout/generic/deepep_layout_flydsl on one GPU.

    python primus_turbo/kernels/moe/ep_dispatch_layout/generic/deepep_layout_flydsl/benchmark/bench.py

The operator ep_dispatch_layout has no contract yet, so `python -m primus_turbo.kernels bench` does not run
this Cell and there are no records. This script times the Cell alone on SHAPES (median of CUDA-event
timings after warm-up), the shapes on which it was compared with main (see the migration report).
"""

import torch

KERNEL = "ep_dispatch_layout/generic/deepep_layout_flydsl"
SHAPES = [  # (tokens, topk, experts, ranks)
    (4096, 8, 256, 8),  # DeepSeek-V3 routing, 4096 tokens per rank
    (8192, 8, 256, 8),
    (4096, 8, 128, 4),
    (4096, 8, 64, 2),
    (32768, 8, 256, 8),
    (4096, 20, 256, 8),  # topk above 16: the block kernel
]


def time_ms(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def main():
    from primus_turbo import kernels

    entry = kernels.entry(KERNEL)
    for tokens, topk, experts, ranks in SHAPES:
        scores = torch.rand((tokens, experts), device="cuda")
        topk_idx = torch.topk(scores, topk, dim=-1)[1]
        ms = time_ms(lambda: entry(topk_idx, experts, ranks))
        print(f"tokens={tokens} topk={topk} experts={experts} ranks={ranks}: {ms * 1e3:.1f} us")


if __name__ == "__main__":
    main()
