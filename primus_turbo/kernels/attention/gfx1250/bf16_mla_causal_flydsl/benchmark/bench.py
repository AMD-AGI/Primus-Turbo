###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shapes on which attention/gfx1250/bf16_mla_causal_flydsl is timed, and a timer for them.

    python primus_turbo/kernels/attention/gfx1250/bf16_mla_causal_flydsl/benchmark/bench.py

No contract for attention exists yet, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and it has
no records. Run alone this file times the Cell's forward and backward per shape on the current GPU (median of
rounds, compilation outside the timed region) and prints TFLOP/s. The baseline, main's implementation of the same
kernels, is not importable from this tree: the comparison with it is run from outside (see the PR).
"""

import statistics

import torch

# (b, sq, sk, h, byte order): DeepSeek-V3 (128 heads; 16 / 32 per tensor-parallel rank) at training lengths, in
# Megatron's sbhd (folded) and in bshd; MBS 2 at 4096 is the shape main's HipKittens README times.
SHAPES = [
    (2, 4096, 4096, 128, "sbhd"),
    (1, 4096, 4096, 128, "bshd"),
    (1, 4096, 4096, 16, "sbhd"),
    (1, 4096, 4096, 32, "bshd"),
    (2, 8192, 8192, 16, "sbhd"),
    (1, 16384, 16384, 16, "bshd"),
    (1, 32768, 32768, 16, "sbhd"),
    (1, 2048, 4096, 32, "bshd"),
]
BASELINES = {}  # main's implementation is timed from outside this tree (see the docstring)


def inputs(b, sq, sk, h, order, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def make(s, d):
        if order == "bshd":
            return torch.randn(b, s, h, d, device="cuda", generator=g).to(torch.bfloat16)
        return torch.randn(s, b, h, d, device="cuda", generator=g).to(torch.bfloat16).transpose(0, 1)

    return make(sq, 192), make(sk, 192), make(sk, 128), make(sq, 128)


def flops(b, sq, sk, h, backward=False):
    """Bottom-right causal: the scores of sq queries over on average sk - sq / 2 keys; QK^T (192) and PV (128) in
    the forward, 2.5 times that in the backward."""
    fwd = 2.0 * b * h * sq * (sk - sq / 2) * (192 + 128)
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
    from primus_turbo.kernels.attention.gfx1250.bf16_mla_causal_flydsl.src.entry import bwd, fwd

    print(
        f"{'b':>3} {'sq':>6} {'sk':>6} {'h':>4} {'order':>5} {'fwd ms':>8} {'TF/s':>6} {'bwd ms':>8} {'TF/s':>6}"
    )
    for b, sq, sk, h, order in SHAPES:
        q, k, v, dout = inputs(b, sq, sk, h, order)
        out, lse = fwd(q, k, v)
        bwd(dout, q, k, v, out, lse)
        torch.cuda.synchronize()
        tf = time_ms(lambda: fwd(q, k, v))  # noqa: B023
        tb = time_ms(lambda: bwd(dout, q, k, v, out, lse))  # noqa: B023
        print(
            f"{b:>3} {sq:>6} {sk:>6} {h:>4} {order:>5} {tf:8.3f} {flops(b, sq, sk, h) / tf / 1e9:6.0f}"
            f" {tb:8.3f} {flops(b, sq, sk, h, True) / tb / 1e9:6.0f}"
        )


if __name__ == "__main__":
    main()
