###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/gfx950/bf16_sbhd_causal_hipkittens against torch's scaled_dot_product_attention.

    python primus_turbo/kernels/attention/gfx950/bf16_sbhd_causal_hipkittens/benchmark/bench.py

The operator ``attention`` has no contract yet, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and
nothing is recorded: this script is standalone. Each shape is checked first (out against the baseline, for gross
errors only: two bf16 implementations differ by a few bf16 steps; the Cell's tests hold the accuracy), then the
forward and the backward of the Cell and of the baseline are timed in one interleaved run (median of CUDA-event times
after a warm-up), on the current GPU, which nothing else should use meanwhile. The baseline is torch SDPA on the
same tensors (causal, bottom-right aligned since sq == sk; GQA by enable_gqa); it has no left window, so the windowed
shape times the Cell alone. Times in ms.
"""

import statistics

import torch

from primus_turbo import kernels

KERNEL = "attention/gfx950/bf16_sbhd_causal_hipkittens"

# (b, s, hq, hk, d, window_left): Llama-3 8B and 70B heads, a head dim 64 GQA, about 16k tokens per batch; one window
SHAPES = [
    *[(16384 // s, s, 32, 8, 128, -1) for s in (1024, 2048, 4096, 8192)],
    *[(16384 // s, s, 64, 8, 128, -1) for s in (1024, 2048, 4096, 8192)],
    *[(16384 // s, s, 64, 8, 64, -1) for s in (1024, 2048, 4096, 8192)],
    (2, 8192, 32, 8, 128, 4096),
]
WARMUP, REPEAT, ROUNDS = 5, 20, 3


def _time(fn):
    for _ in range(WARMUP):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(REPEAT):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _sbhd(t):
    return t.transpose(0, 1).contiguous().transpose(0, 1)


def main():
    fwd, bwd = kernels.entry(KERNEL, "fwd"), kernels.entry(KERNEL, "bwd")
    sdpa = torch.nn.functional.scaled_dot_product_attention
    print(f"{'b':>3} {'s':>5} {'hq':>3} {'hk':>3} {'d':>3} {'win':>5} | {'fwd ms':>8} {'sdpa':>8} | {'bwd ms':>8} {'sdpa':>8}")
    for b, s, hq, hk, d, left in SHAPES:
        q, k, v, dout = (
            _sbhd(torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)) for h in (hq, hk, hk, hq)
        )
        out, lse = fwd(q, k, v, causal=True, window=(left, 0))
        if left < 0:
            q_, k_, v_ = (t.transpose(1, 2).detach().requires_grad_() for t in (q, k, v))
            ref = sdpa(q_, k_, v_, is_causal=True, enable_gqa=True)
            difference = (out.float() - ref.transpose(1, 2).float()).abs().max().item()
            assert difference < 0.1, ((b, s, hq, hk, d), difference)
        cell_f = lambda: fwd(q, k, v, causal=True, window=(left, 0))  # noqa: E731
        cell_b = lambda: bwd(dout, q, k, v, out, lse, causal=True, window=(left, 0))  # noqa: E731
        times = {"fwd": [], "bwd": [], "sdpa_fwd": [], "sdpa_bwd": []}
        for _ in range(ROUNDS):
            times["fwd"].append(_time(cell_f))
            times["bwd"].append(_time(cell_b))
            if left < 0:
                times["sdpa_fwd"].append(_time(lambda: sdpa(q_, k_, v_, is_causal=True, enable_gqa=True)))
                ref = sdpa(q_, k_, v_, is_causal=True, enable_gqa=True)
                g = dout.transpose(1, 2)
                times["sdpa_bwd"].append(_time(lambda: torch.autograd.grad(ref, (q_, k_, v_), g, retain_graph=True)))
        m = {key: statistics.median(value) if value else float("nan") for key, value in times.items()}
        print(
            f"{b:>3} {s:>5} {hq:>3} {hk:>3} {d:>3} {left:>5} | {m['fwd']:8.3f} {m['sdpa_fwd']:8.3f} | "
            f"{m['bwd']:8.3f} {m['sdpa_bwd']:8.3f}"
        )


if __name__ == "__main__":
    main()
