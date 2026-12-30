###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/gfx950/bf16_bwd_gluon against the backward of torch's scaled_dot_product_attention.

    python primus_turbo/kernels/attention/gfx950/bf16_bwd_gluon/benchmark/bench.py [--dtype bf16|fp16]

No contract exists for attention yet, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and it has no
records: this script is its benchmark until then. out comes from SDPA and lse from fp32 math, so the Cell is timed
alone. Every shape is checked first: dk and dv of the first batch entry against fp32 autograd, within twice the error
of SDPA's backward plus 1e-3 of the largest gradient; timed only when it passes. The Cell and the baseline are timed
back to back, median of CUDA-event timings after warm-up (the first call compiles, the second records a
launch plan; both are outside the timing). Needs one gfx950 GPU that nothing else uses.
"""

import argparse

import torch
import torch.nn.functional as F

from primus_turbo.kernels import entry

KERNEL = "attention/gfx950/bf16_bwd_gluon"
# (name, hq, hk, dqk, dv): DeepSeek-V3 MLA-shaped heads at tensor parallel 8 and 4; b * s = 16384
MODELS = [("dsv3-mla-tp8", 16, 16, 192, 128), ("dsv3-mla-tp4", 32, 32, 192, 128)]
SHAPES = [
    (name, 16384 // s, s, hq, hk, dqk, dv, causal)
    for name, hq, hk, dqk, dv in MODELS
    for s in (1024, 2048, 4096, 8192)
    for causal in (False, True)
]


def sdpa(q, k, v, causal):
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
    group = qh.shape[1] // kh.shape[1]
    if group > 1:
        kh, vh = kh.repeat_interleave(group, 1), vh.repeat_interleave(group, 1)
    dv = vh.shape[-1]
    if dv != qh.shape[-1]:
        vh = F.pad(vh, (0, qh.shape[-1] - dv))
    return F.scaled_dot_product_attention(qh, kh, vh, is_causal=causal)[..., :dv].transpose(1, 2)


def lse_of(q, k, causal):
    """fp32 [b, hq, s] natural-log LSE of the scaled scores, a head at a time."""
    b, s, hq, dqk = q.shape
    group = hq // k.shape[2]
    lse = torch.empty((b, hq, s), device=q.device)
    mask = torch.ones(s, s, device=q.device, dtype=torch.bool).triu(1) if causal else None
    for h in range(hq):
        sc = (q[:, :, h].float() @ k[:, :, h // group].float().transpose(-1, -2)) * dqk**-0.5
        if causal:
            sc = sc.masked_fill(mask, float("-inf"))
        lse[:, h] = torch.logsumexp(sc, -1)
    return lse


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
    bwd = entry(KERNEL)
    print(f"{'shape':42s} {'cell ms':>9s} {'TF/s':>7s} {'sdpa ms':>9s} {'TF/s':>7s}  check")
    for name, b, s, hq, hk, dqk, dv, causal in SHAPES:
        gen = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randn(b, s, hq, dqk, device="cuda", dtype=dtype, generator=gen).requires_grad_()
        k = torch.randn(b, s, hk, dqk, device="cuda", dtype=dtype, generator=gen).requires_grad_()
        v = torch.randn(b, s, hk, dv, device="cuda", dtype=dtype, generator=gen).requires_grad_()
        dout = torch.randn(b, s, hq, dv, device="cuda", dtype=dtype, generator=gen)
        out = sdpa(q, k, v, causal)
        qd, kd, vd, od = q.detach(), k.detach(), v.detach(), out.detach()
        lse = lse_of(qd, kd, causal)
        _, dk, dv_, _ = bwd(dout, qd, kd, vd, od, lse, causal=causal)
        sdpa_dk, sdpa_dv = torch.autograd.grad(out, (k, v), dout, retain_graph=True)
        # fp32 autograd on the first batch entry
        q1, k1, v1 = (t[:1].detach().float().requires_grad_() for t in (q, k, v))
        ref_dk, ref_dv = torch.autograd.grad(sdpa(q1, k1, v1, causal), (k1, v1), dout[:1].float())
        ok = True
        for got, base, want in ((dk[:1], sdpa_dk[:1], ref_dk), (dv_[:1], sdpa_dv[:1], ref_dv)):
            err = (got.float() - want).abs().max().item()
            base_err = (base.float() - want).abs().max().item()
            ok &= err <= 2 * base_err + 1e-3 * want.abs().max().item()
        flops = 2.5 * 2.0 * b * hq * s * s * (dqk + dv) / (2 if causal else 1)
        if ok:
            t_cell = timed(lambda: bwd(dout, qd, kd, vd, od, lse, causal=causal))
            t_sdpa = timed(lambda: torch.autograd.grad(out, (q, k, v), dout, retain_graph=True))
            row = f"{t_cell:9.3f} {flops / t_cell / 1e9:7.1f} {t_sdpa:9.3f} {flops / t_sdpa / 1e9:7.1f}"
        else:
            row = f"{'-':>9s} {'-':>7s} {'-':>9s} {'-':>7s}"
        print(f"{name} b={b} s={s} causal={int(causal):d}".ljust(42) + f" {row}  {'pass' if ok else 'FAIL'}", flush=True)
        del q, k, v, dout, out, lse
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
