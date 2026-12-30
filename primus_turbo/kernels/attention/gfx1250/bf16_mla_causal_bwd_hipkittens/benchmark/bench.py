###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shapes on which attention/gfx1250/bf16_mla_causal_bwd_hipkittens is timed, and a timer for them.

    python primus_turbo/kernels/attention/gfx1250/bf16_mla_causal_bwd_hipkittens/benchmark/bench.py

No contract for attention exists yet, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and it has
no records. Run alone this file times the Cell's backward per shape on the current GPU (median of rounds), beside the
FlyDSL backward of attention/gfx1250/bf16_mla_causal_flydsl, whose forward makes the out and lse both take.
"""

import statistics

import torch

# (b, sq, sk, h, byte order): DeepSeek-V3 MBS 2 at 4096 (the shape main's README times, 128 heads, sbhd), 16 / 32
# heads per tensor-parallel rank, and longer sequences within batch * heads * seqlen_kv <= 512 * 4096.
SHAPES = [
    (2, 4096, 4096, 128, "sbhd"),
    (1, 4096, 4096, 128, "bshd"),
    (1, 4096, 4096, 16, "sbhd"),
    (1, 8192, 8192, 32, "bshd"),
    (1, 16384, 16384, 16, "sbhd"),
]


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
    from primus_turbo.kernels import entry
    from primus_turbo.kernels.attention.gfx1250.bf16_mla_causal_flydsl.src import entry as flydsl

    hk = entry("attention/gfx1250/bf16_mla_causal_bwd_hipkittens", None)
    for b, sq, sk, h, order in SHAPES:
        g = torch.Generator(device="cuda").manual_seed(0)

        def make(s, d, b=b, h=h, order=order, g=g):
            if order == "bshd":
                return torch.randn(b, s, h, d, device="cuda", generator=g).to(torch.bfloat16)
            return torch.randn(s, b, h, d, device="cuda", generator=g).to(torch.bfloat16).transpose(0, 1)

        q, k, v, dout = make(sq, 192), make(sk, 192), make(sk, 128), make(sq, 128)
        out, lse = flydsl.fwd(q, k, v)
        hk(dout, q, k, v, out, lse)
        flydsl.bwd(dout, q, k, v, out, lse)
        torch.cuda.synchronize()
        t_hk = time_ms(lambda: hk(dout, q, k, v, out, lse))  # noqa: B023
        t_fly = time_ms(lambda: flydsl.bwd(dout, q, k, v, out, lse))  # noqa: B023
        print(f"b{b} sq{sq} sk{sk} h{h} {order}: hipkittens {t_hk:.3f} ms, flydsl {t_fly:.3f} ms")


if __name__ == "__main__":
    main()
