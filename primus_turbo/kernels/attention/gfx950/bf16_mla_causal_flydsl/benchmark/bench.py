###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shapes on which attention/gfx950/bf16_mla_causal_flydsl is timed, and a timer for them.

    python primus_turbo/kernels/attention/gfx950/bf16_mla_causal_flydsl/benchmark/bench.py

No contract for attention exists yet, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and it has
no records. Run alone this file times the Cell's forward and backward per shape on the current GPU (median of
interleaved rounds, compilation outside the timed region) and prints TFLOP/s. The baseline, main's implementation
of the same kernels, is not importable from this tree: the comparison with it is run from outside (see the PR).
"""

import functools
import statistics

import torch

# (b, s, h, byte order): DeepSeek-V3 (128 heads; 16 / 32 / 64 per tensor-parallel rank) and Kimi-K2 (64 heads) at
# training lengths, in both byte orders Megatron (sbhd) and others (bshd) hand over.
SHAPES = [
    (1, 4096, 128, "sbhd"),
    (2, 4096, 128, "sbhd"),
    (1, 4096, 128, "bshd"),
    (1, 4096, 16, "sbhd"),
    (1, 4096, 32, "sbhd"),
    (1, 4096, 64, "bshd"),
    (2, 8192, 16, "sbhd"),
    (1, 16384, 16, "bshd"),
    (1, 32768, 16, "sbhd"),
    (4, 2048, 32, "bshd"),
]
BASELINES = {}  # main's implementation is timed from outside this tree (see the docstring)


def inputs(b, s, h, order, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def make(d):
        if order == "bshd":
            return torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16, generator=g)
        return torch.randn(s, b, h, d, device="cuda", dtype=torch.bfloat16, generator=g).permute(1, 0, 2, 3)

    return make(192), make(192), make(128), make(128)


def flops(b, s, h, backward=False):
    """Causal: half of the s x s scores; QK^T (192) and PV (128) in the forward, 2.5 times that in the backward."""
    fwd = 2.0 * b * h * s * s / 2 * (192 + 128)
    return fwd * 2.5 if backward else fwd


def time_ms(fn, rounds=20, calls=5):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(rounds):
        start.record()
        for _ in range(calls):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / calls)
    return statistics.median(times)


def main():
    from primus_turbo.kernels.attention.gfx950.bf16_mla_causal_flydsl.src.entry import bwd, fwd

    print(f"{'b':>3} {'s':>6} {'h':>4} {'order':>5} {'fwd ms':>8} {'TF/s':>6} {'bwd ms':>8} {'TF/s':>6}")
    for b, s, h, order in SHAPES:
        q, k, v, dout = inputs(b, s, h, order)
        out, lse = fwd(q, k, v)
        bwd(dout, q, k, v, out, lse)
        torch.cuda.synchronize()
        tf = time_ms(functools.partial(fwd, q, k, v))
        tb = time_ms(functools.partial(bwd, dout, q, k, v, out, lse))
        print(
            f"{b:>3} {s:>6} {h:>4} {order:>5} {tf:8.3f} {flops(b, s, h) / tf / 1e9:6.0f}"
            f" {tb:8.3f} {flops(b, s, h, True) / tb / 1e9:6.0f}"
        )


if __name__ == "__main__":
    main()
