###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/generic/bf16_sink_aiter_triton, in one run, against torch's scaled_dot_product_attention
without a sink (torch has no sink: a reference point for the cost of the attention itself, not the same computation).

    python primus_turbo/kernels/attention/generic/bf16_sink_aiter_triton/benchmark/bench.py

The operator attention has no contract yet, so this is not run by ``python -m primus_turbo.kernels bench`` and records
nothing: it prints, per shape, the median time of the forward and of the backward (CUDA events, after warm-up), on the
current GPU, which nothing else should use meanwhile. Shapes are GPT-OSS heads (64 query, 8 kv, head dim 64), bshd
bf16, about 16k tokens a batch.
"""

import torch

from primus_turbo import kernels

KERNEL = "attention/generic/bf16_sink_aiter_triton"
SHAPES = [  # (b, s, hq, hk, d, causal, window)
    (16384 // s, s, 64, 8, 64, causal, window)
    for s in (1024, 2048, 4096, 8192)
    for causal, window in ((True, (128, 0)), (True, (-1, -1)), (False, (-1, -1)))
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
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal, enable_gqa=True
    ).transpose(1, 2)


def main():
    fwd, bwd = kernels.entry(KERNEL, "fwd"), kernels.entry(KERNEL, "bwd")
    print(f"{'shape':<44} {'cell fwd':>9} {'cell bwd':>9} {'sdpa fwd':>9} {'sdpa bwd':>9}  (ms)")
    for b, s, hq, hk, d, causal, window in SHAPES:
        gen = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randn((b, s, hq, d), generator=gen, device="cuda").bfloat16()
        k = torch.randn((b, s, hk, d), generator=gen, device="cuda").bfloat16()
        v = torch.randn((b, s, hk, d), generator=gen, device="cuda").bfloat16()
        dout = torch.randn((b, s, hq, d), generator=gen, device="cuda").bfloat16()
        sink = torch.randn((hq,), generator=gen, device="cuda")
        opts = dict(causal=causal, window=window, sink=sink)
        out, lse = fwd(q, k, v, **opts)
        cell_fwd = _median_ms(lambda: fwd(q, k, v, **opts))
        cell_bwd = _median_ms(lambda: bwd(dout, q, k, v, out, lse, **opts))
        qr, kr, vr = (t.detach().requires_grad_() for t in (q, k, v))
        ref = baseline(qr, kr, vr, causal)
        sdpa_fwd = _median_ms(lambda: baseline(q, k, v, causal))
        sdpa_bwd = _median_ms(lambda: torch.autograd.grad(ref, (qr, kr, vr), dout, retain_graph=True))
        label = f"b{b} s{s} h{hq}/{hk} d{d}{' causal' if causal else ''} window {window}"
        print(f"{label:<44} {cell_fwd:9.3f} {cell_bwd:9.3f} {sdpa_fwd:9.3f} {sdpa_bwd:9.3f}", flush=True)


if __name__ == "__main__":
    main()
