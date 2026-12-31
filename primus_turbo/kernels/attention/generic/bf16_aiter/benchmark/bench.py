###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/generic/bf16_aiter against torch's scaled_dot_product_attention, in one run.

    python primus_turbo/kernels/attention/generic/bf16_aiter/benchmark/bench.py

The operator attention has no contract yet, so this is not run by ``python -m primus_turbo.kernels bench`` and records
nothing: it prints, per shape, the median time of the forward and of the backward of the Cell and of the baseline
(CUDA events, after warm-up), on the current GPU, which nothing else should use meanwhile. Shapes are bshd bf16.
"""

import torch

from primus_turbo import kernels

KERNEL = "attention/generic/bf16_aiter"
SHAPES = [  # (name, b, s, hq, hk, dqk, dv, causal): about 16k tokens a batch
    *[(n, 16384 // s, s, hq, hk, 128, 128, c)
      for n, hq, hk in (("llama3-8b", 32, 8), ("llama3-70b", 64, 8))
      for s in (1024, 2048, 4096, 8192) for c in (True, False)],
    *[("deepseek-v3", 8192 // s, s, 128, 128, 192, 128, True) for s in (1024, 2048, 4096)],
]


def _median_ms(fn, warm=3, n=15):
    for _ in range(warm):
        fn()
    times = []
    for _ in range(n):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[n // 2]


def baseline(q, k, v, causal):
    """torch's SDPA on the [b, h, s, d] views (its causal mask is top-left aligned: the same for sq == sk)."""
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal, enable_gqa=True
    ).transpose(1, 2)


def main():
    fwd, bwd = kernels.entry(KERNEL, "fwd"), kernels.entry(KERNEL, "bwd")
    print(f"{'shape':<44} {'cell fwd':>9} {'cell bwd':>9} {'sdpa fwd':>9} {'sdpa bwd':>9}  (ms)")
    for name, b, s, hq, hk, dqk, dv, causal in SHAPES:
        gen = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randn((b, s, hq, dqk), generator=gen, device="cuda").bfloat16()
        k = torch.randn((b, s, hk, dqk), generator=gen, device="cuda").bfloat16()
        v = torch.randn((b, s, hk, dv), generator=gen, device="cuda").bfloat16()
        dout = torch.randn((b, s, hq, dv), generator=gen, device="cuda").bfloat16()
        out, lse = fwd(q, k, v, causal=causal)
        cell_fwd = _median_ms(lambda: fwd(q, k, v, causal=causal))
        cell_bwd = _median_ms(lambda: bwd(dout, q, k, v, out, lse, causal=causal))
        qr, kr, vr = (t.detach().requires_grad_() for t in (q, k, v))
        ref = baseline(qr, kr, vr, causal)
        sdpa_fwd = _median_ms(lambda: baseline(q, k, v, causal))
        sdpa_bwd = _median_ms(lambda: torch.autograd.grad(ref, (qr, kr, vr), dout, retain_graph=True))
        label = f"{name} b{b} s{s} h{hq}/{hk} d{dqk}/{dv}{' causal' if causal else ''}"
        print(f"{label:<44} {cell_fwd:9.3f} {cell_bwd:9.3f} {sdpa_fwd:9.3f} {sdpa_bwd:9.3f}", flush=True)


if __name__ == "__main__":
    main()
