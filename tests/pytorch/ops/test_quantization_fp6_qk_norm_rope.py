###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP6 packer's QK-norm + RoPE backward prologue (``quantize_mxfp6_qk_norm_rope_bwd``).

Host only: operand checks, the fake op's sizes, the fused packer's refusal of the prologue, and the eager
reference (``tests/pytorch/ref/quantization_ref.py``) against ``torch.autograd`` through an eager RMSNorm +
RoPE, interleaved and half-split, head_dim 128 and 64. gfx950 (skipped elsewhere), for each RoPE kind and
head_dim:
  - with dq = dk = 0 the packed tensor is exactly [0, 0, dv] per head: byte for byte the dual pack of it, in
    every layout (AITER blob, tilescale A / B, MXFP4 A / B), and the norm-weight partials are zero;
  - otherwise the blobs are those of the dual pack of the eager fp32 reference rounded to the input dtype
    (bf16 and fp16) up to rounding of the reference (the kernel forms the same terms with fused
    multiply-adds), the norm-weight gradients and the column sums (the QKV bias gradient) match the reference
    to fp32 summation order;
  - the result does not depend on the run (fixed reduction order), and rows past M (M not a multiple of 256)
    pack exactly as zero rows.
"""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6_QK_NORM_ROPE_BACKWARD,
    _check_fused_operands,
    _check_qk_norm_rope_operands,
    _quantize_mxfp6_qk_norm_rope_bwd_impl_fake,
    mxfp6_col_sum_rows,
    mxfp6_data_region,
    mxfp6_pack_sizes,
    quantize_mxfp6_dual,
    quantize_mxfp6_qk_norm_rope_bwd,
)
from tests.pytorch.ref.quantization_ref import mxfp6_qk_norm_rope_backward_ref

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packer requires gfx950"
)

D = 128
# (head_dim, rotary_interleaved): the Flux case first.
VARIANTS = [(128, True), (128, False), (64, True), (64, False)]
VARIANT_IDS = ["d128_interleaved", "d128_half", "d64_interleaved", "d64_half"]


def _table(ang, interleaved):
    """A RoPE table from one angle per pair: pairs (2i, 2i + 1) (interleaved) or (i, i + d / 2)."""
    return ang.repeat_interleave(2, -1) if interleaved else torch.cat((ang, ang), -1)


def _operands(m, heads, device, seed=0, zero_qk=False, d=D, interleaved=True, dtype=torch.bfloat16):
    g = torch.Generator(device="cpu").manual_seed(seed)
    bf = dtype

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(bf).to(device)

    x = rnd(m, heads * 3 * d)
    dq, dk, dv = (rnd(m, heads * d) for _ in range(3))
    if zero_qk:
        dq.zero_()
        dk.zero_()
    ang = torch.rand(m, d // 2, generator=g) * 6.28
    cos = _table(torch.cos(ang), interleaved).to(bf).to(device)
    sin = _table(torch.sin(ang), interleaved).to(bf).to(device)
    wq, wk = rnd(d, scale=0.2) + 1, rnd(d, scale=0.2) + 1
    xv = x.float().view(m, heads, 3, d)
    rstd = [torch.rsqrt(xv[:, :, i].pow(2).mean(-1) + 1e-6).reshape(-1).contiguous() for i in (0, 1)]
    return x, dq, dk, dv, cos, sin, wq.to(bf), wk.to(bf), rstd[0], rstd[1]


def _zero_sign_free(blob):
    """MXFP4 codes with -0 (nibble 0x8) read as +0: the prologue's dx is a signed zero where the reference's
    is +0 (dq = dk = 0), and the MXFP4 emit keeps a zero's sign."""
    lo, hi = blob & 0xF, blob >> 4
    lo = torch.where(lo == 8, torch.zeros_like(lo), lo)
    hi = torch.where(hi == 8, torch.zeros_like(hi), hi)
    return lo | (hi << 4)


def _region(blob, rows, k, layout, is_scale=False):
    return mxfp6_data_region(blob, rows, k, is_scale=is_scale) if layout == "aiter" else blob


# ── host only ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_fake_sizes():
    m, heads = 768, 2
    ops = _operands(m, heads, "meta")
    out = _quantize_mxfp6_qk_norm_rope_bwd_impl_fake(*ops, True, "ts_a", "fp4_b")
    n = heads * 3 * D
    assert (out[0].numel(), out[1].numel()) == mxfp6_pack_sizes(m, n, "ts_a")
    assert (out[2].numel(), out[3].numel()) == mxfp6_pack_sizes(n, m, "fp4_b")
    assert tuple(out[4].shape) == (mxfp6_col_sum_rows(m), n)
    assert tuple(out[5].shape) == tuple(out[6].shape) == (mxfp6_col_sum_rows(m), heads, D)
    assert out[5].dtype == torch.float32


def test_fused_packer_rejects_the_prologue():
    x = torch.zeros(64, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unknown MXFP6 prologue"):
        _check_fused_operands(x, None, None, MXFP6_QK_NORM_ROPE_BACKWARD)


def test_operand_checks():
    ops = list(_operands(256, 2, "cpu"))
    assert _check_qk_norm_rope_operands(*ops) == (2, D)
    with pytest.raises(ValueError, match="head_dim must be one of"):
        _check_qk_norm_rope_operands(*ops[:6], ops[6][:96], ops[7][:96], *ops[8:])
    assert _check_qk_norm_rope_operands(*_operands(256, 4, "cpu", d=64)) == (4, 64)
    with pytest.raises(ValueError, match="multiple of 4 heads"):
        _check_qk_norm_rope_operands(*_operands(256, 2, "cpu", d=64))  # N = 384
    bad = list(ops)
    bad[4] = bad[4][:128]  # a batch-shared table
    with pytest.raises(ValueError, match="cos must have shape"):
        _check_qk_norm_rope_operands(*bad)
    odd = list(_operands(256, 3, "cpu"))  # N = 1152, not a multiple of 256
    with pytest.raises(ValueError, match="even head count"):
        _check_qk_norm_rope_operands(*odd)


@pytest.mark.parametrize("d,interleaved", VARIANTS, ids=VARIANT_IDS)
def test_reference_is_the_autograd_backward(d, interleaved):
    """The eager reference against ``torch.autograd`` through an eager RMSNorm (rstd recomputed in the graph)
    and a RoPE (interleaved, or half-split ``rotate_half``), in fp64 on the CPU: d(mixed_qkv), dwq and dwk."""
    m, heads, eps, D = 64, 2, 1e-6, d
    g = torch.Generator().manual_seed(7)
    x = torch.randn(m, heads * 3 * D, generator=g, dtype=torch.float64, requires_grad=True)
    wq = (torch.randn(D, generator=g, dtype=torch.float64) * 0.2 + 1).requires_grad_(True)
    wk = (torch.randn(D, generator=g, dtype=torch.float64) * 0.2 + 1).requires_grad_(True)
    ang = torch.rand(m, D // 2, generator=g, dtype=torch.float64) * 6.28
    cos, sin = _table(torch.cos(ang), interleaved), _table(torch.sin(ang), interleaved)
    dq, dk, dv = (torch.randn(m, heads * D, generator=g, dtype=torch.float64) for _ in range(3))

    def rope(t):
        if not interleaved:  # t * cos + rotate_half(t) * sin, rotate_half(t) = cat(-t2, t1)
            t = t.view(m, heads, D)
            half = torch.cat((-t[..., D // 2 :], t[..., : D // 2]), -1)
            return t * cos.view(m, 1, D) + half * sin.view(m, 1, D)
        # pairs (2i, 2i + 1): (a, b) -> (a cos - b sin, b cos + a sin)
        c, s_ = cos.view(m, 1, D // 2, 2), sin.view(m, 1, D // 2, 2)
        p = t.view(m, heads, D // 2, 2)
        a, b = p[..., 0], p[..., 1]
        rot = torch.stack((a * c[..., 0] - b * s_[..., 0], b * c[..., 1] + a * s_[..., 1]), -1)
        return rot.view(m, heads, D)

    xv = x.view(m, heads, 3, D)
    rstd = []
    loss = (xv[:, :, 2] * dv.view(m, heads, D)).sum()
    for slot, w, gq in ((0, wq, dq), (1, wk, dk)):
        t = xv[:, :, slot]
        r = torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
        rstd.append(r.detach().reshape(-1))
        loss = loss + (rope(t * r * w) * gq.view(m, heads, D)).sum()
    loss.backward()
    f32 = [t.detach().float() for t in (x, dq, dk, dv, cos, sin, wq, wk, rstd[0], rstd[1])]
    d_qkv, dwq, dwk = mxfp6_qk_norm_rope_backward_ref(*f32, rotary_interleaved=interleaved)
    for got, want in ((d_qkv, x.grad), (dwq, wq.grad), (dwk, wk.grad)):
        torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4 * want.abs().max().item())


# ── gfx950 ────────────────────────────────────────────────────────────────────────────────────────────────────

LAYOUTS = [("aiter", "aiter"), ("ts_a", "ts_a"), ("ts_b", "ts_a"), ("fp4_a", "fp4_a"), ("fp4_a", "fp4_b")]


@requires_gfx950
@pytest.mark.parametrize("d,interleaved", VARIANTS, ids=VARIANT_IDS)
@pytest.mark.parametrize("row_layout,col_layout", LAYOUTS)
@pytest.mark.parametrize("m,heads", [(512, 2), (2048, 24)])
def test_v_only_is_the_dual_pack_of_dv(m, heads, row_layout, col_layout, d, interleaved):
    heads = heads * D // d  # the same N at head_dim 64
    ops = _operands(m, heads, "cuda", zero_qk=True, d=d, interleaved=interleaved)
    x, dq, dk, dv = ops[:4]
    out = quantize_mxfp6_qk_norm_rope_bwd(*ops, True, row_layout, col_layout, rotary_interleaved=interleaved)
    n = x.shape[1]
    want = torch.zeros(m, heads, 3, d, dtype=x.dtype, device="cuda")
    want[:, :, 2] = dv.view(m, heads, d)
    ref = quantize_mxfp6_dual(want.view(m, n), row_layout, col_layout)
    dims = ((m, n, row_layout), (m, n, row_layout), (n, m, col_layout), (n, m, col_layout))
    for i, (rows, k, lay) in enumerate(dims):
        a = _region(out[i], rows, k, lay, is_scale=i % 2 == 1)
        b = _region(ref[i], rows, k, lay, is_scale=i % 2 == 1)
        if lay.startswith("fp4") and i % 2 == 0:
            a, b = _zero_sign_free(a), _zero_sign_free(b)
        assert torch.equal(a, b), f"blob {i}"
    # fp32 partials per 64-row tile, then summed: another order than torch's sum.
    torch.testing.assert_close(out[4].sum(0), want.float().view(m, n).sum(0), rtol=1e-5, atol=1e-4)
    assert not out[5].any() and not out[6].any()


@requires_gfx950
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d,interleaved", VARIANTS, ids=VARIANT_IDS)
@pytest.mark.parametrize("row_layout,col_layout", LAYOUTS)
@pytest.mark.parametrize("m,heads", [(512, 2), (4096, 24), (4064, 2)])
def test_matches_the_reference(m, heads, row_layout, col_layout, d, interleaved, dtype):
    heads = heads * D // d  # the same N at head_dim 64
    if m % 256 and col_layout != "aiter":
        pytest.skip("a tilescale column direction needs M a multiple of 256")
    ops = _operands(m, heads, "cuda", seed=1, d=d, interleaved=interleaved, dtype=dtype)
    assert ops[0].dtype == dtype
    x = ops[0]
    n = x.shape[1]
    out = quantize_mxfp6_qk_norm_rope_bwd(*ops, True, row_layout, col_layout, rotary_interleaved=interleaved)
    d_qkv, dwq, dwk = mxfp6_qk_norm_rope_backward_ref(*ops, rotary_interleaved=interleaved)
    ref = quantize_mxfp6_dual(d_qkv, row_layout, col_layout)
    dims = ((m, n, row_layout), (m, n, row_layout), (n, m, col_layout), (n, m, col_layout))
    for i, (rows, k, lay) in enumerate(dims):
        a = _region(out[i], rows, k, lay, is_scale=i % 2 == 1)
        b = _region(ref[i], rows, k, lay, is_scale=i % 2 == 1)
        same = (a == b).float().mean().item()
        # The reference rounds its own fp32 sums to bf16; a few values land one bf16 step away.
        assert same > (0.999 if i % 2 else 0.99), f"blob {i}: {same:.6f} of the bytes agree"
    torch.testing.assert_close(out[5].sum((0, 1)), dwq, rtol=1e-4, atol=1e-3 * dwq.abs().max().item())
    torch.testing.assert_close(out[6].sum((0, 1)), dwk, rtol=1e-4, atol=1e-3 * dwk.abs().max().item())
    col = out[4].sum(0)
    want = d_qkv.float().sum(0)
    torch.testing.assert_close(col, want, rtol=2e-2, atol=2e-2 * want.abs().max().item())
    # Run to run: the reductions have a fixed order.
    again = quantize_mxfp6_qk_norm_rope_bwd(
        *ops, True, row_layout, col_layout, rotary_interleaved=interleaved
    )
    dims = ((m, n, row_layout), (m, n, row_layout), (n, m, col_layout), (n, m, col_layout))
    for i, (rows, k, lay) in enumerate(dims):
        assert torch.equal(
            _region(out[i], rows, k, lay, i % 2 == 1), _region(again[i], rows, k, lay, i % 2 == 1)
        )
    for i in (4, 5, 6):
        assert torch.equal(out[i], again[i])


@requires_gfx950
@pytest.mark.parametrize("d,interleaved", VARIANTS, ids=VARIANT_IDS)
def test_rows_past_m_pack_as_zero(d, interleaved):
    """M not a multiple of 256: the last row tile is padded. With dq = dk = 0 the packed tensor is exactly
    [0, 0, dv], so every blob equals, byte for byte, the dual pack of it padded with zero rows to 4096."""
    m, heads = 4064, 2 * D // d
    ops = _operands(m, heads, "cuda", seed=2, zero_qk=True, d=d, interleaved=interleaved)
    out = quantize_mxfp6_qk_norm_rope_bwd(*ops, False, "aiter", "aiter", rotary_interleaved=interleaved)
    d_qkv, _, _ = mxfp6_qk_norm_rope_backward_ref(*ops, rotary_interleaved=interleaved)
    mp, n = 4096, ops[0].shape[1]
    ref = quantize_mxfp6_dual(torch.nn.functional.pad(d_qkv, (0, 0, 0, mp - m)))
    dims = ((m, mp, n, n), (m, mp, n, n), (n, n, m, mp), (n, n, m, mp))
    for i, (rows, rows_ref, k, k_ref) in enumerate(dims):
        got = mxfp6_data_region(out[i], rows, k, is_scale=i % 2 == 1)
        want = mxfp6_data_region(ref[i], rows_ref, k_ref, is_scale=i % 2 == 1)
        assert torch.equal(got, want), f"blob {i}"
    assert out[4].numel() == 0
