###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Non-causal (full) attention on the gfx950 FlyDSL kernels.

Forward: the dense drain used to gate the last two KV tiles' QK / P*V halves on the causal
diagonal even in the non-causal build, so every row group but the last 32 rows of each sequence
came out wrong (cosine ~0.92 against full attention). The checks are per row so a regression of
that shape cannot hide inside a whole-tensor norm.

Backward: the a16 body (dK, dV and dQ by bf16 atomics in one kernel) walking every q block of
its band unmasked. Checked against an fp32 reference, and against aiter's error on the same
inputs: FlyDSL's error may not exceed aiter's by more than a small factor.
"""

import math

import pytest
import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.attention import attention_impl
from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (
    flash_attn_sbhd_flydsl_backward_impl,
    flash_attn_sbhd_flydsl_forward_impl,
    flash_attn_varlen_flydsl_forward_impl,
    flydsl_noncausal_bwd_unsupported,
)
from primus_turbo.pytorch.ops import flash_attn_func

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx950(), reason="gfx950 FlyDSL attention"
)


def _ref_bshd(q, k, v, causal):
    """fp32 reference on [B, S, H, D] inputs; returns (out [B, Sq, Hq, D], lse [B, Hq, Sq])."""
    qf, kf, vf = (t.float().transpose(1, 2) for t in (q, k, v))
    rep = qf.shape[1] // kf.shape[1]
    kf, vf = kf.repeat_interleave(rep, 1), vf.repeat_interleave(rep, 1)
    s = qf @ kf.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal:
        sq, sk = s.shape[-2:]
        keep = torch.ones(sq, sk, dtype=torch.bool, device=s.device).tril(sk - sq)
        s = s.masked_fill(~keep, float("-inf"))
    lse = torch.logsumexp(s, -1)
    return (torch.softmax(s, -1) @ vf).transpose(1, 2), lse


def _check_rows(out, ref, what):
    """Per-row relative error and cosine; every row must pass, not just the tensor."""
    o, r = out.float(), ref.float()
    rel = (o - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(o, r, dim=-1)
    bad = (rel > 2e-2).nonzero()
    assert bad.numel() == 0, (
        f"{what}: {bad.shape[0]} bad rows, worst rel {rel.max().item():.3e}, min cos {cos.min().item():.5f}, "
        f"first bad (b, s, h) {bad[:4].tolist()}"
    )
    tot = ((o - r).norm() / r.norm()).item()
    assert tot < 1e-2, f"{what}: tensor rel {tot:.3e}"


SHAPES = [
    # (B, S_q, S_kv, Hq, Hkv, D)
    (32, 512, 512, 24, 24, 128),  # Flux
    (2, 384, 384, 8, 8, 128),  # the minimum dispatched length
    (2, 640, 640, 8, 8, 128),  # odd KV-tile count (10 -> even, all live)
    (2, 1000, 1000, 8, 8, 128),  # partial q block and partial last KV tile
    (1, 4096, 4096, 8, 8, 128),
    (2, 1024, 1024, 16, 2, 128),  # GQA
    (2, 512, 512, 8, 8, 64),
    (2, 1024, 1024, 64, 8, 64),  # GQA merge at D 64
    (2, 256, 1024, 8, 8, 128),  # query chunk against a longer KV context
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_flydsl_sbhd_forward(shape, causal):
    B, Sq, Skv, Hq, Hkv, D = shape
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(B, Sq, Hq, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(B, Skv, Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(B, Skv, Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
    qs, ks, vs = (t.transpose(0, 1).contiguous() for t in (q, k, v))
    out_s, lse = flash_attn_sbhd_flydsl_forward_impl(qs, ks, vs, causal=causal, return_lse=True)
    out = out_s.transpose(0, 1)
    ref, ref_lse = _ref_bshd(q, k, v, causal)
    _check_rows(out, ref, f"sbhd causal={causal} {shape}")
    # Kernel LSE is [B*Sq, Hq] batch-major, natural log.
    lse = lse.view(B, Sq, Hq).permute(0, 2, 1)
    # The causal path scores from the bf16-prescaled Q (it is shared with the all-gather-KV and Ulysses attentions): a
    # row with one or two live keys carries that rounding undiluted into its LSE (up to ~6e-3). Non-causal scores come
    # from the raw Q, scaled in fp32 (aiter's order): exact up to the bf16 rounding of P.
    torch.testing.assert_close(lse, ref_lse, atol=8e-3 if causal else 2e-3, rtol=1e-4)


@pytest.mark.parametrize("seqlens", [[512, 512, 512], [384, 1000, 640], [1024, 400]])
def test_flydsl_varlen_forward_noncausal(seqlens):
    Hq = Hkv = 8
    D = 128
    g = torch.Generator(device="cuda").manual_seed(1)
    cu = torch.zeros(len(seqlens) + 1, dtype=torch.int32, device="cuda")
    cu[1:] = torch.tensor(seqlens, device="cuda").cumsum(0)
    total = sum(seqlens)
    q = torch.randn(total, Hq, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(total, Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(total, Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
    out = flash_attn_varlen_flydsl_forward_impl(q, k, v, cu, cu, max(seqlens), max(seqlens), causal=False)
    for i, s in enumerate(seqlens):
        a, b = int(cu[i]), int(cu[i + 1])
        ref, _ = _ref_bshd(q[None, a:b], k[None, a:b], v[None, a:b], False)
        _check_rows(out[None, a:b], ref, f"varlen seg {i} (S {s})")


def test_flydsl_forward_noncausal_rejects_window():
    q = torch.zeros(512, 1, 8, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="non-causal takes no window"):
        flash_attn_sbhd_flydsl_forward_impl(q, q, q, causal=False, window_size=(128, -1))


BWD_SHAPES = [
    # (B, S, Hq, Hkv, D)
    (32, 512, 24, 24, 128),  # Flux
    (2, 1024, 8, 8, 128),
    (1, 4096, 8, 8, 128),
    (2, 1024, 16, 2, 128),  # GQA
    (4, 1024, 16, 16, 64),
    (2, 512, 64, 8, 64),
]


def _grads_fp32(q, k, v, do):
    """fp32 reference dq, dk, dv on [B, S, H, D] inputs (GQA folded back onto the kv heads)."""
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    out, _ = _ref_bshd(qf, kf, vf, False)
    out.backward(do.float())
    return out.detach(), qf.grad, kf.grad, vf.grad


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("shape", BWD_SHAPES)
def test_flydsl_sbhd_backward_noncausal(shape):
    B, S, Hq, Hkv, D = shape
    g = torch.Generator(device="cuda").manual_seed(2)
    q = torch.randn(B, S, Hq, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
    do = torch.randn(B, S, Hq, D, device="cuda", dtype=torch.bfloat16, generator=g)
    qs, ks, vs, dos = (t.transpose(0, 1).contiguous() for t in (q, k, v, do))
    assert flydsl_noncausal_bwd_unsupported(qs, ks) is None
    out_s, lse = flash_attn_sbhd_flydsl_forward_impl(qs, ks, vs, causal=False, return_lse=True)
    dq, dk, dv = flash_attn_sbhd_flydsl_backward_impl(
        dos, qs, ks, vs, out_s, lse.view(B, S, Hq).permute(0, 2, 1), causal=False
    )
    _, rdq, rdk, rdv = _grads_fp32(q, k, v, do)
    for name, got, ref in (("dq", dq, rdq), ("dk", dk, rdk), ("dv", dv, rdv)):
        got = got.transpose(0, 1)
        assert torch.isfinite(got).all(), f"{name}: non-finite"
        e = _rel(got, ref)
        assert e < 2e-2, f"{name}: rel {e:.3e} at {shape}"
        # Per kv / q row too: a band or q block that was skipped shows up here, not in the norm.
        rows = (got.float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)
        assert rows.max().item() < 0.1, f"{name}: worst row rel {rows.max().item():.3e} at {shape}"


def _run(backend, q, k, v, do):
    GlobalBackendManager.set_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    try:
        qq, kk, vv = (t.detach().clone().requires_grad_() for t in (q, k, v))
        out = flash_attn_func(qq, kk, vv, causal=False)
        out.backward(do)
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    return out.detach(), qq.grad, kk.grad, vv.grad


@pytest.mark.parametrize("shape", BWD_SHAPES[:2])
def test_flydsl_noncausal_within_aiter_band(shape):
    """Through the public op on sbhd storage: FlyDSL and aiter on the same inputs, both against fp32."""
    B, S, Hq, Hkv, D = shape
    g = torch.Generator(device="cuda").manual_seed(3)
    # [S, B, H, D] storage, [B, S, H, D] views: the layout the gfx950 FlyDSL kernels take.
    q, k, v, do = (
        torch.randn(S, B, h, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
        for h in (Hq, Hkv, Hkv, Hq)
    )
    # Dense non-causal FlyDSL is opt-in: unpinned the call stays on aiter, and a pinned FLYDSL takes the shape.
    assert _resolve(q, k, v) == BackendType.AITER
    assert _resolve(q, k, v, user_backend=BackendType.FLYDSL) == BackendType.FLYDSL
    ref = _grads_fp32(q, k, v, do)
    got_flydsl = _run(BackendType.FLYDSL, q, k, v, do)
    ait = _run(BackendType.AITER, q, k, v, do)
    for name, f, a, r in zip(("out", "dq", "dk", "dv"), got_flydsl, ait, ref):
        ef, ea = _rel(f, r), _rel(a, r)
        print(f"{shape} {name}: flydsl {ef:.3e} aiter {ea:.3e}")
        assert ef <= 1.5 * ea + 1e-3, f"{name}: flydsl rel {ef:.3e} outside aiter's band ({ea:.3e})"


def _fused_qkv_views(S, B, H, D, seed, pad=0):
    """q / k / v as the strided [B, S, H, D] views of one fused [S, B, H, 3 D (+ pad)] projection (Flux single
    blocks; ``pad`` makes the head stride odd, which no FlyDSL kernel can address)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv = torch.randn(S, B, H, 3 * D + pad, device="cuda", dtype=torch.bfloat16, generator=g)
    return tuple(t.transpose(0, 1) for t in qkv[..., : 3 * D].split(D, dim=-1))


def _resolve(q, k, v, user_backend=None):
    return attention_impl.resolve_flash_attn_backend(
        varlen=False,
        user_backend=user_backend,
        q=q,
        k=k,
        v=v,
        causal=False,
        qkv_format="sbhd",
        needs_backward=True,
    )


def _flydsl_takes(q, k, v):
    """Whether the FlyDSL gate accepts these views (what a pinned FLYDSL needs; an unpinned call stays on aiter)."""
    return attention_impl.DenseAttnFwdFlydslBackend.can_handle(
        q=q, k=k, v=v, causal=False, qkv_format="sbhd", needs_backward=True
    )


def test_flydsl_gate_strided_sbhd():
    """Strided sbhd the kernels cannot address (here: an odd head stride; the non-causal kernels take 16-byte aligned
    strided views, test_attention_flydsl_strided.py) goes to aiter; aligned strided views and contiguous sbhd
    are taken by FlyDSL when it is selected."""
    B, S, H, D = 2, 512, 8, 128
    q, k, v = _fused_qkv_views(S, B, H, D, 4, pad=1)
    assert not q.permute(1, 0, 2, 3).is_contiguous()
    assert not _flydsl_takes(q, k, v)
    assert _flydsl_takes(*_fused_qkv_views(S, B, H, D, 4))  # aligned: read in place
    qc, kc, vc = (t.transpose(0, 1).contiguous().transpose(0, 1) for t in (q, k, v))
    assert _flydsl_takes(qc, kc, vc)
