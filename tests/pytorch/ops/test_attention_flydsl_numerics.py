###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Numerics of the gfx950 FlyDSL attention against fp32 and against aiter.

The non-causal forward used to round Q*sm*log2e to bf16 before the QK MFMA (and the backward prescaled Q the
same way to match). That perturbs each score by up to 2^-8 relative per element, which O, the backward's P and
dK inherit. Non-causal scores are now formed from raw Q and scaled in fp32, as aiter does; the causal forward and
backward keep the prescaled Q (the all-gather-KV and Ulysses attentions pair with them), so the causal tests here
only check coverage, not aiter-class error.

The causal backward at the Flux shape runs q_split 1 with the heaviest kv bands dispatched first
(no bf16 dK/dV slot partials, no slot fold).
"""

import math

import pytest
import torch

from primus_turbo.common.flux import enabled as _flux_enabled
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (
    flash_attn_sbhd_flydsl_backward_impl,
    flash_attn_sbhd_flydsl_forward_impl,
)
from primus_turbo.pytorch.ops import flash_attn_func

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx950(), reason="gfx950 FlyDSL attention"
)


def _ref(q, k, v, causal):
    """fp32 reference on [B, S, H, D]; returns (out [B, S, Hq, D], lse [B, Hq, S])."""
    qf, kf, vf = (t.float().transpose(1, 2) for t in (q, k, v))
    rep = qf.shape[1] // kf.shape[1]
    kf, vf = kf.repeat_interleave(rep, 1), vf.repeat_interleave(rep, 1)
    s = qf @ kf.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal:
        sq, sk = s.shape[-2:]
        keep = torch.ones(sq, sk, dtype=torch.bool, device=s.device).tril(sk - sq)
        s = s.masked_fill(~keep, float("-inf"))
    return (torch.softmax(s, -1) @ vf).transpose(1, 2), torch.logsumexp(s, -1)


def _inputs(B, S, Hq, Hkv, D, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randn(B, S, h, D, device="cuda", dtype=torch.bfloat16, generator=g) for h in (Hq, Hkv, Hkv, Hq)
    ]


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _bwd_case(B, S, Hq, Hkv, D, seed=2):
    q, k, v, do = _inputs(B, S, Hq, Hkv, D, seed)
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    out, _ = _ref(qf, kf, vf, True)
    out.backward(do.float())
    return (q, k, v, do), (qf.grad, kf.grad, vf.grad)


def _flydsl_bwd(q, k, v, do):
    B, S, Hq, _ = q.shape
    qs, ks, vs, dos = (t.transpose(0, 1).contiguous() for t in (q, k, v, do))
    out_s, lse = flash_attn_sbhd_flydsl_forward_impl(qs, ks, vs, causal=True, return_lse=True)
    grads = flash_attn_sbhd_flydsl_backward_impl(
        dos, qs, ks, vs, out_s, lse.view(B, S, Hq).permute(0, 2, 1), causal=True
    )
    return [g.transpose(0, 1) for g in grads]


def _check_grads(grads, refs, what):
    """Whole-tensor rel L2, plus every row's error against the tensor's rms row norm.

    The row check is what catches a coverage bug (a q block missing or repeating a kv band's
    contribution puts O(1) of the rms on its rows). It must not divide by the row's OWN norm:
    causal row 0 sees one key, so its fp32 dQ is exactly 0 (dS = P (dP - P dP) with P = 1), and
    any kernel -- aiter included -- leaves ~1e-6 of rounding there (dP from the MFMA against
    D = rowsum(dO*O) summed in another order). A "worst row rel 3.2" seen earlier was that row 0
    over a 1e-6 floor, identical for every plan. A CPU model puts the rms-relative row error at 0.034-0.05 for aiter-like and the bf16-atomic dQ
    alike, and at 0.8-1.3 for a q block that lost half its contributions."""
    for name, got, ref in zip(("dq", "dk", "dv"), grads, refs):
        assert torch.isfinite(got).all(), f"{what} {name}: non-finite"
        e = _rel(got, ref)
        assert e < 2e-2, f"{what} {name}: rel {e:.3e}"
        rms = ref.norm(dim=-1).pow(2).mean().sqrt()
        rows = (got.float() - ref).norm(dim=-1) / rms
        worst = rows.max().item()
        at = (rows.argmax().item() // rows.shape[-1]) % rows.shape[1]  # rows: [B, S, H]
        assert worst < 0.1, f"{what} {name}: worst row error {worst:.3e} of the rms row norm (q row {at})"


@pytest.mark.parametrize(
    "shape", [(32, 512, 24, 24, 128), (2, 1024, 8, 8, 128), (1, 4096, 8, 8, 128), (2, 1024, 16, 2, 128)]
)
def test_flydsl_causal_backward_vs_fp32(shape):
    inputs, refs = _bwd_case(*shape)
    _check_grads(_flydsl_bwd(*inputs), refs, f"causal {shape}")


def _run(backend, q, k, v, do, causal):
    GlobalBackendManager.set_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    try:
        qq, kk, vv = (t.detach().clone().requires_grad_() for t in (q, k, v))
        out = flash_attn_func(qq, kk, vv, causal=causal)
        out.backward(do)
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    return out.detach(), qq.grad, kk.grad, vv.grad


# Per-tensor bounds of the peaky case: FlyDSL's error over aiter a16's. Measured (out / dq / dk / dv): 1.04x / 1.08x /
# 1.02x / 1.00x, with ~3 % of room for another toolchain. dq's gap is the bf16-band accumulation, out's the bf16 row
# sum that normalises it. Reverting the unscaled P / dS rounding (fp32 LSE sum kept) gives dv 1.10x, which the 1.03x
# bound catches; reverting the fp32 LSE sum fails the LSE bound first (rms 1.27e-3 against 1e-4).
_PEAKY_BOUNDS = {"out": 1.08, "dq": 1.12, "dk": 1.05, "dv": 1.03}


@pytest.mark.skipif(
    _flux_enabled("FLUX_ATTN_FLYDSL"), reason="FLUX_ATTN_FLYDSL=1 selects the fork, not these kernels"
)
def test_flydsl_peaky_inputs_within_aiter_band():
    """Peaky softmax (q, k scaled x3, logit std 9, one key takes most of a row's attention), non-causal D128:
    the LSE (forward) and dV / dK / dQ (backward) against fp64, FlyDSL vs aiter's a16 backward.
    Before the fp32 row sum and the unscaled P / dS rounding the LSE was off by ~1.3e-3 (aiter 1e-6) and dV
    was 1.27x aiter's error (2.69e-3 vs 2.13e-3); dV / dK / dQ / O now follow aiter's within _PEAKY_BOUNDS."""
    B, S, H, D = 4, 512, 24, 128
    g = torch.Generator(device="cuda").manual_seed(1)
    q, k, v, do = (
        (torch.randn(S, B, H, D, device="cuda", generator=g) * sc).to(torch.bfloat16).transpose(0, 1)
        for sc in (3.0, 3.0, 1.0, 1.0)
    )
    q64, k64, v64 = (t.detach().double().transpose(1, 2).requires_grad_() for t in (q, k, v))
    s = q64 @ k64.transpose(-1, -2) / math.sqrt(D)
    o64 = torch.softmax(s, -1) @ v64
    o64.backward(do.double().transpose(1, 2))
    lse64 = torch.logsumexp(s.detach(), -1)  # [B, H, S]
    ref = (
        o64.detach().transpose(1, 2),
        q64.grad.transpose(1, 2),
        k64.grad.transpose(1, 2),
        v64.grad.transpose(1, 2),
    )
    qs, ks, vs, dos = (t.transpose(0, 1).contiguous() for t in (q, k, v, do))
    _, lse = flash_attn_sbhd_flydsl_forward_impl(qs, ks, vs, causal=False, return_lse=True)
    lse_err = (lse.view(B, S, H).permute(0, 2, 1).double() - lse64).pow(2).mean().sqrt().item()
    assert lse_err < 1e-4, f"flydsl LSE rms error {lse_err:.3e} (bf16-rounded row sum gave ~1.3e-3)"
    got = _run(BackendType.FLYDSL, q, k, v, do, False)
    ait = _run(BackendType.AITER, q, k, v, do, False)
    for name, f, a, r in zip(("out", "dq", "dk", "dv"), got, ait, ref):
        ef, ea = _rel(f, r), _rel(a, r)
        print(f"peaky {name}: flydsl {ef:.3e} aiter {ea:.3e} ({ef / ea:.2f}x)")
        assert ef <= _PEAKY_BOUNDS[name] * ea, (
            f"{name}: flydsl rel {ef:.3e} outside {_PEAKY_BOUNDS[name]}x aiter's ({ea:.3e})"
        )


@pytest.mark.skipif(
    _flux_enabled("FLUX_ATTN_FLYDSL"), reason="FLUX_ATTN_FLYDSL=1 selects the fork, not these kernels"
)
@pytest.mark.parametrize("shape", [(2, 512, 8, 128), (2, 512, 8, 64)])
def test_flydsl_forward_without_lse_equals_forward_with_lse(shape):
    """A forward that nobody differentiates (no grad, no return_lse) is built without the fp32 LSE row sum
    (LSE_FP32_SUM needs emit_lse); O is normalised by the MFMA sum either way, so it must be bitwise the same."""
    B, S, H, D = shape
    # sbhd storage viewed as [B, S, H, D] (what the gfx950 FlyDSL kernels take)
    q, k, v = (t.transpose(0, 1).contiguous().transpose(0, 1) for t in _inputs(B, S, H, H, D, seed=5)[:3])
    GlobalBackendManager.set_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        with torch.no_grad():
            o_plain = flash_attn_func(q, k, v, causal=False)
        o_grad = flash_attn_func(*(t.detach().clone().requires_grad_() for t in (q, k, v)), causal=False)
        with torch.no_grad():
            o_lse, lse = flash_attn_func(q, k, v, causal=False, return_lse=True)
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    assert torch.equal(o_plain, o_grad.detach()) and torch.equal(o_plain, o_lse)
    assert torch.isfinite(lse).all()


@pytest.mark.parametrize("causal", [False])
def test_flydsl_flux_within_aiter_band(causal):
    """Public op on sbhd storage at the Flux shape (non-causal: the raw-Q path): FlyDSL vs aiter on the same
    inputs, both vs fp32. With the bf16-prescaled Q FlyDSL sat at 1.2-1.5x aiter's error (out 2.41e-3 vs 1.97e-3,
    dk 3.75e-3 vs 2.48e-3). dQ is the one output whose accumulation differs: aiter's backward is the
    a32 kernel (fp32 dQ atomics, one bf16 rounding), FlyDSL's a16 adds bf16 partials by packed-bf16
    atomics. Measured: dq 3.415e-3 vs 2.375e-3 (1.44x) non-causal, which a CPU model matches
    to 0.3% once the un-permute's x sm rounding is counted; with that rounding gone (ds_sm)
    the model gives 1.26x. dV / dK also match aiter's on peaky softmax inputs only when P / dS are rounded
    unscaled and the LSE is the fp32 row sum (see test_flydsl_peaky_inputs_within_aiter_band)."""
    B, S, H, D = 32, 512, 24, 128
    g = torch.Generator(device="cuda").manual_seed(3)
    q, k, v, do = (
        torch.randn(S, B, H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
        for _ in range(4)
    )
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    out, _ = _ref(qf, kf, vf, causal)
    out.backward(do.float())
    ref = (out.detach(), qf.grad, kf.grad, vf.grad)
    got_flydsl = _run(BackendType.FLYDSL, q, k, v, do, causal)
    ait = _run(BackendType.AITER, q, k, v, do, causal)
    for name, f, a, r in zip(("out", "dq", "dk", "dv"), got_flydsl, ait, ref):
        ef, ea = _rel(f, r), _rel(a, r)
        print(f"causal={causal} {name}: flydsl {ef:.3e} aiter {ea:.3e} ({ef / ea:.2f}x)")
        assert ef <= 1.3 * ea, f"{name}: flydsl rel {ef:.3e} outside 1.3x aiter's ({ea:.3e})"
