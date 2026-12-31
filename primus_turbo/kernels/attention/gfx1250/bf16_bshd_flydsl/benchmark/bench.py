###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/gfx1250/bf16_bshd_flydsl: forward and backward times per shape.

    python -m primus_turbo.kernels.attention.gfx1250.bf16_bshd_flydsl.benchmark.bench

The attention operator has no contract yet, so ``python -m primus_turbo.kernels bench`` cannot time this
Cell and nothing is recorded. This script times it alone on the current GPU (one gfx1250), the shapes below,
and torch's scaled_dot_product_attention as the baseline where it computes the same thing (sq == sk, no
window): median of 20 launches after warm-up, compilation outside the timed region.
"""

import torch

from primus_turbo.kernels.attention.gfx1250.bf16_bshd_flydsl.src.entry import bwd, fwd

# (name, b, sq, sk, hq, hk, d, causal, window_left, deterministic)
SHAPES = [
    ("llama3-8b s4096 b2", 2, 4096, 4096, 32, 8, 128, True, -1, False),
    ("llama3-8b s8192 b1", 1, 8192, 8192, 32, 8, 128, True, -1, False),
    ("llama3-70b s4096 b1", 1, 4096, 4096, 64, 8, 128, True, -1, False),
    ("mha d128 s2048 b4", 4, 2048, 2048, 16, 16, 128, True, -1, False),
    ("mha d64 s2048 b8", 8, 2048, 2048, 16, 16, 64, True, -1, False),
    ("swa128 d64 s4096 b1", 1, 4096, 4096, 64, 8, 64, True, 128, False),
    ("full d128 s2048 b2", 2, 2048, 2048, 32, 8, 128, False, -1, False),
    ("llama3-8b s4096 b2 det", 2, 4096, 4096, 32, 8, 128, True, -1, True),
]
ITERS = 20


def _median_ms(fn):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) for s, e in zip(starts, ends))[ITERS // 2]


def _time_shape(name, b, sq, sk, hq, hk, d, causal, wl, det):
    q = torch.randn(b, sq, hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, sk, hk, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, sk, hk, d, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn_like(q)
    out, lse = fwd(q, k, v, causal=causal, window_left=wl)

    def cell_fwd():
        return fwd(q, k, v, causal=causal, window_left=wl)

    def cell_bwd():
        return bwd(dout, q, k, v, out, lse, causal=causal, deterministic=det, window_left=wl)

    for _ in range(3):
        cell_fwd()
        cell_bwd()
    line = f"{name:28s} cell fwd {_median_ms(cell_fwd):8.3f}  bwd {_median_ms(cell_bwd):8.3f}"
    if sq == sk and wl < 0:
        qb, kb, vb = (t.transpose(1, 2).detach().requires_grad_() for t in (q, k, v))

        def forward():
            return torch.nn.functional.scaled_dot_product_attention(
                qb, kb, vb, is_causal=causal, enable_gqa=hq != hk
            )

        def both():
            forward().backward(dout.transpose(1, 2))

        for _ in range(3):
            both()
        tf, tfb = _median_ms(forward), _median_ms(both)
        line += f"   torch_sdpa fwd {tf:8.3f}  bwd {tfb - tf:8.3f}"
    print(line, flush=True)


def main():
    print(f"# {torch.cuda.get_device_properties(0).gcnArchName}; ms, median of {ITERS}")
    for shape in SHAPES:
        _time_shape(*shape)


if __name__ == "__main__":
    main()
