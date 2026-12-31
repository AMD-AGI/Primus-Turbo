###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/gfx950/bf16_fwd_gluon against torch's scaled_dot_product_attention, in one run.

    python primus_turbo/kernels/attention/gfx950/bf16_fwd_gluon/benchmark/bench.py [--dtype bf16|fp16]

No contract exists for attention yet, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and it has no
records: this script is its benchmark until then. Every shape is checked against an fp32 reference first (the out of
the Cell within twice the error of SDPA's, plus 1e-3, on the first batch entry) and timed only when it passes; the
Cell and the baseline are timed back to back, median of CUDA-event timings after warm-up (the first call of a shape
compiles and autotunes, the second records a launch plan; both are outside the timing). Needs one gfx950 GPU that
nothing else uses.
"""

import argparse

import torch
import torch.nn.functional as F

from primus_turbo.kernels import entry

KERNEL = "attention/gfx950/bf16_fwd_gluon"
# (name, hq, hk, dqk, dv): Llama-3 8B and 70B heads, DeepSeek-V3 MLA-shaped heads; b * s = 16384
MODELS = [("llama3-8b", 32, 8, 128, 128), ("llama3-70b", 64, 8, 128, 128), ("dsv3-mla", 16, 16, 192, 128)]
SHAPES = [
    (name, 16384 // s, s, hq, hk, dqk, dv, causal)
    for name, hq, hk, dqk, dv in MODELS
    for s in (1024, 2048, 4096, 8192)
    for causal in (False, True)
]


def sdpa(q, k, v, causal):
    """torch's SDPA on [b, h, s, d] views, GQA by repeating k and v, and for dv < dqk by zero-padding v."""
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
    group = qh.shape[1] // kh.shape[1]
    if group > 1:
        kh, vh = kh.repeat_interleave(group, 1), vh.repeat_interleave(group, 1)
    dv = vh.shape[-1]
    if dv != qh.shape[-1]:
        vh = F.pad(vh, (0, qh.shape[-1] - dv))
    return F.scaled_dot_product_attention(qh, kh, vh, is_causal=causal)[..., :dv].transpose(1, 2)


def timed(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    args = parser.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    fwd = entry(KERNEL)
    print(f"{'shape':42s} {'cell ms':>9s} {'TF/s':>7s} {'sdpa ms':>9s} {'TF/s':>7s}  check")
    for name, b, s, hq, hk, dqk, dv, causal in SHAPES:
        gen = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randn(b, s, hq, dqk, device="cuda", dtype=dtype, generator=gen)
        k = torch.randn(b, s, hk, dqk, device="cuda", dtype=dtype, generator=gen)
        v = torch.randn(b, s, hk, dv, device="cuda", dtype=dtype, generator=gen)
        out, _ = fwd(q, k, v, causal=causal)
        base = sdpa(q, k, v, causal)
        # fp32 math on the first batch entry, eight query heads at a time
        qf, kf, vf = (t[:1].float().transpose(1, 2) for t in (q, k, v))
        group = hq // hk
        kf, vf = kf.repeat_interleave(group, 1), vf.repeat_interleave(group, 1)
        err = base_err = 0.0
        for h0 in range(0, hq, 8):
            sc = (qf[:, h0 : h0 + 8] @ kf[:, h0 : h0 + 8].transpose(-1, -2)) * dqk**-0.5
            if causal:
                sc = sc.masked_fill(torch.ones(s, s, device="cuda", dtype=torch.bool).triu(1), float("-inf"))
            ref = (torch.softmax(sc, -1) @ vf[:, h0 : h0 + 8]).transpose(1, 2)
            err = max(err, (out[:1, :, h0 : h0 + 8].float() - ref).abs().max().item())
            base_err = max(base_err, (base[:1, :, h0 : h0 + 8].float() - ref).abs().max().item())
        ok = err <= 2 * base_err + 1e-3
        flops = 2.0 * b * hq * s * s * (dqk + dv) / (2 if causal else 1)
        if ok:
            t_cell = timed(lambda: fwd(q, k, v, causal=causal))
            t_sdpa = timed(lambda: sdpa(q, k, v, causal))
            row = f"{t_cell:9.3f} {flops / t_cell / 1e9:7.1f} {t_sdpa:9.3f} {flops / t_sdpa / 1e9:7.1f}"
        else:
            row = f"{'-':>9s} {'-':>7s} {'-':>9s} {'-':>7s}"
        print(
            f"{name} b={b} s={s} causal={int(causal):d}".ljust(42)
            + f" {row}  {'pass' if ok else 'FAIL'} (err {err:.3g}, sdpa {base_err:.3g})",
            flush=True,
        )
        del q, k, v, out, base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
