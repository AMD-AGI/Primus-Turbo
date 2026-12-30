###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/gfx950/bf16_thd_causal_flydsl: forward and backward times per shape.

    python -m primus_turbo.kernels.attention.gfx950.bf16_thd_causal_flydsl.benchmark.bench

The attention operator has no contract yet, so ``python -m primus_turbo.kernels bench`` cannot time this
Cell and nothing is recorded. This script times it alone on the current GPU (one gfx950), the shapes below,
and torch's scaled_dot_product_attention as the baseline where it computes the same thing (sq == sk, no
window, no sink): median of 20 launches after warm-up, compilation outside the timed region.
"""

import torch

from primus_turbo.kernels.attention.gfx950.bf16_thd_causal_flydsl.src.entry import bwd, fwd

# (name, b, sq, sk, hq, hk, d, window_left, sink, deterministic)
SHAPES = [
    ("llama3-8b s4096 b2", 2, 4096, 4096, 32, 8, 128, -1, False, False),
    ("llama3-8b s8192 b1", 1, 8192, 8192, 32, 8, 128, -1, False, False),
    ("llama3-70b s4096 b1", 1, 4096, 4096, 64, 8, 128, -1, False, False),
    ("llama2-70b s8192 b1", 1, 8192, 8192, 64, 8, 128, -1, False, False),
    ("mha d128 s2048 b4", 4, 2048, 2048, 16, 16, 128, -1, False, False),
    ("mha d64 s2048 b8", 8, 2048, 2048, 16, 16, 64, -1, False, False),
    ("gpt-oss full s4096 b1", 1, 4096, 4096, 64, 8, 64, -1, True, False),
    ("gpt-oss swa128 s4096 b1", 1, 4096, 4096, 64, 8, 64, 128, True, False),
    ("gpt-oss swa128 s8192 b2", 2, 8192, 8192, 64, 8, 64, 128, True, False),
    ("mistral swa4096 s16384 b1", 1, 16384, 16384, 32, 8, 128, 4096, False, False),
    ("cross sq2048 sk8192 b1", 1, 2048, 8192, 32, 8, 128, -1, False, False),
    ("odd s1001 b2", 2, 1001, 1001, 32, 8, 128, -1, False, False),
    ("small s512 b1", 1, 512, 512, 8, 8, 128, -1, False, False),
    ("llama3-8b s4096 b2 det", 2, 4096, 4096, 32, 8, 128, -1, False, True),
    ("long s16384 b1", 1, 16384, 16384, 32, 8, 128, -1, False, False),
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


def _sdpa_pair(q, k, v, dout):
    """torch SDPA on [b, h, s, d] views of [s, b, h, d]-shaped tensors; forward, and forward + backward."""
    qb, kb, vb = (t.permute(1, 2, 0, 3).detach().requires_grad_() for t in (q, k, v))
    gqa = qb.shape[1] != kb.shape[1]

    def forward():
        return torch.nn.functional.scaled_dot_product_attention(qb, kb, vb, is_causal=True, enable_gqa=gqa)

    def both():
        forward().backward(dout.permute(1, 2, 0, 3))

    return forward, both


def _time_shape(name, b, sq, sk, hq, hk, d, wl, has_sink, det):
    q = torch.randn(b * sq, hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b * sk, hk, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b * sk, hk, d, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn_like(q)
    sink = torch.randn(hq, device="cuda") if has_sink else None
    ws = (wl, 0) if wl >= 0 else (-1, -1)
    cq = torch.arange(0, (b + 1) * sq, sq, device="cuda", dtype=torch.int32)
    ck = torch.arange(0, (b + 1) * sk, sk, device="cuda", dtype=torch.int32)
    out, lse = fwd(q, k, v, cq, ck, sq, sk, window_size=ws, return_lse=True, sink=sink)

    def cell_fwd():
        return fwd(q, k, v, cq, ck, sq, sk, window_size=ws, return_lse=True, sink=sink)

    def cell_bwd():
        return bwd(dout, q, k, v, out, lse, cq, ck, sq, sk, window_size=ws, sink=sink, deterministic=det)

    for _ in range(3):
        cell_fwd()
        cell_bwd()
    line = f"{name:28s} cell fwd {_median_ms(cell_fwd):8.3f}  bwd {_median_ms(cell_bwd):8.3f}"
    if sq == sk and wl < 0 and not has_sink:
        forward, both = _sdpa_pair(*(x.view(b, sq, x.shape[1], d).transpose(0, 1) for x in (q, k, v, dout)))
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
