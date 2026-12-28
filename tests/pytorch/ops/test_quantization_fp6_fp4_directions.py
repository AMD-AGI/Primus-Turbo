###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP4 directions in the MXFP6 packers (``"fp4"``) and the A4W4 GEMM on them (``layout="fp4"``).

Host only: pack sizes, layout names, the per-direction precision of ``Float6QuantConfig`` and of the autograd
op's plan, the blob checks, and the call ``layout="fp4"`` makes into Turbo's MXFP4 GEMM. gfx950 (skipped
elsewhere):
  - an MXFP4 direction is AITER's MXFP4 quantization of that direction (normalised H32 first, bf16 rounding, RCEIL
    scale, round to nearest), codes and raw E8M0 scales row-major, byte for byte against a host reference;
  - the other direction of a mixed pack is unchanged, and every packer (row, column, dual) writes the same
    bytes for a direction;
  - ``layout="fp4"`` gives the fp64 product of the decoded operands, the out-variant writes the same bits in
    place;
  - ``gemm_fp6`` with an MXFP4 dgrad / wgrad keeps the MXFP6 forward and returns the gradients the manual
    composition of packers and GEMMs gives, eager and under ``torch.compile``.
"""

import pytest
import torch

from primus_turbo.common.mxfp6 import MXFP6_LAYOUTS, mxfp6_data_region, mxfp6_pack_sizes
from primus_turbo.dispatch.gemm import _fp4 as fp4
from primus_turbo.dispatch.gemm import _fp6 as fp6
from primus_turbo.dispatch.gemm import api as dispatch
from primus_turbo.dispatch.gemm import policies
from primus_turbo.pytorch.core import low_precision
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    Format,
    ScalingGranularity,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.ops.gemm_fp6 import (
    _gemm_fp6_out,
    gemm_fp6_impl,
    gemm_fp6_out_impl,
    mxfp6_linear_plan,
)
from primus_turbo.pytorch.ops.quantization_fp6 import (
    _quantize_mxfp6_dual_impl_fake,
    quantize_mxfp6_col,
    quantize_mxfp6_dual,
    quantize_mxfp6_row,
)

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packer requires gfx950"
)
# The host-logic tests view bytes as torch.float4_e2m1fn_x2, which Primus-Turbo aliases to None without MXFP4.
requires_mxfp4 = pytest.mark.skipif(
    low_precision.float4_e2m1fn_x2 is None, reason="no MXFP4 dtype on this device"
)

_GRAN = ScalingGranularity.MX_BLOCKWISE.value


def _plan(m, n, k, trans_a, trans_b, dgrad_fp4=False, wgrad_fp4=False):
    """The op's plan (``mxfp6_linear_plan``) as (fwd, dgrad, wgrad, packs)."""
    f4, f6 = Format.E2M1_X2, Format.E2M3
    cfg = Float6QuantConfig(dgrad_format=f4 if dgrad_fp4 else f6, wgrad_format=f4 if wgrad_fp4 else f6)
    return tuple(mxfp6_linear_plan(m, n, k, trans_a=trans_a, trans_b=trans_b, config=cfg))


# ── host only ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_fp4_layout_is_named_and_sized():
    assert MXFP6_LAYOUTS == {"aiter": 0, "fp4": 1}
    assert mxfp6_pack_sizes(300, 512, "fp4") == (512 * 512 // 2, 512 * 512 // 32)  # rows padded to 256
    with pytest.raises(ValueError, match="multiple of 256"):
        mxfp6_pack_sizes(256, 288, "fp4")
    with pytest.raises(ValueError, match="pack layout must be one of"):
        mxfp6_pack_sizes(256, 256, "tile")


@pytest.mark.parametrize("row_layout,col_layout", [("aiter", "fp4"), ("fp4", "fp4"), ("fp4", "aiter")])
def test_fake_sizes_follow_mixed_precision(row_layout, col_layout):
    m, n = 768, 1024
    x = torch.empty(m, n, dtype=torch.bfloat16, device="meta")
    row_p, row_s, col_p, col_s = _quantize_mxfp6_dual_impl_fake(x, row_layout, col_layout)
    assert (row_p.numel(), row_s.numel()) == mxfp6_pack_sizes(m, n, row_layout)
    assert (col_p.numel(), col_s.numel()) == mxfp6_pack_sizes(n, m, col_layout)


def test_fp4_gemm_supported_is_arithmetic():
    assert fp6.mxfp6_fp4_gemm_supported(16384, 3072, 12288)
    assert not fp6.mxfp6_fp4_gemm_supported(16384, 3072, 3000)
    assert not fp6.mxfp6_fp4_gemm_supported(1 << 16, 1 << 15, 256)  # output past 2 GiB


def test_float6_config_backward_formats():
    cfg = Float6QuantConfig(dgrad_format=Format.E2M1_X2)
    assert cfg.wgrad_format == Format.E2M3
    with pytest.raises(ValueError, match="dgrad_format"):
        Float6QuantConfig(dgrad_format=Format.E4M3)


def test_op_plan_puts_fp4_backward_gemms_on_fp4_packs():
    assert _plan(4096, 1024, 3072, False, True) == (
        "aiter",
        "aiter",
        "aiter",
        {"a_k": "aiter", "b_k": "aiter", "b_n": "aiter", "g_n": "aiter", "g_m": "aiter", "a_m": "aiter"},
    )
    fwd, dgrad, wgrad, packs = _plan(4096, 1024, 3072, False, True, True, True)
    assert (fwd, dgrad, wgrad) == ("aiter", "fp4", "fp4")
    assert packs == {"a_k": "aiter", "b_k": "aiter", "b_n": "fp4", "g_n": "fp4", "g_m": "fp4", "a_m": "fp4"}
    _, dgrad, wgrad, packs = _plan(4096, 1024, 3072, True, False, True, False)
    assert (dgrad, wgrad) == ("fp4", "aiter") and packs["b_n"] == packs["g_n"] == "fp4"
    assert packs["g_m"] == packs["a_m"] == "aiter"
    # dgrad writes [M, K] = [65536, 16384] in bf16: 2 GiB, past the MXFP4 GEMM's output range
    with pytest.raises(ValueError, match="no MXFP4 GEMM for the 65536x16384x256 GEMM"):
        _plan(65536, 256, 16384, False, True, True, False)


def test_fp4_blobs_must_be_aligned():
    m, n, k = 256, 512, 1024
    sizes = (*mxfp6_pack_sizes(m, k, "fp4"), *mxfp6_pack_sizes(n, k, "fp4"))
    blobs = [torch.zeros(x, dtype=torch.uint8) for x in sizes]
    fp6._validate_blobs(*blobs, m, n, k, layout="fp4")
    shifted = torch.zeros(blobs[1].numel() + 16, dtype=torch.uint8)[4 : 4 + blobs[1].numel()]
    with pytest.raises(ValueError, match="a_scale must start 16-byte aligned"):
        fp6._validate_blobs(blobs[0], shifted, *blobs[2:], m, n, k, layout="fp4")


@requires_mxfp4
def test_fp4_layout_runs_on_the_mxfp4_gemm(monkeypatch):
    """``layout="fp4"`` hands Turbo's MXFP4 GEMM the codes as ``[rows, K/2]`` E2M1 pairs and the raw E8M0
    scales as ``[rows, K/32]``, NT, HIPBLASLT first; a bias is added afterwards, and the out-variant copies
    the result into ``out``. Host logic on CPU tensors, with gfx950 pretended."""
    seen = []

    def gemm_fp4(a, a_scale, trans_a, b, b_scale, trans_b, out_dtype, trans_c, granularity):
        seen.append((a, a_scale, trans_a, b, b_scale, trans_b, out_dtype, trans_c, granularity))
        return torch.full((a.shape[0], b.shape[0]), 2.0, dtype=out_dtype)

    monkeypatch.setattr(dispatch, "gemm_fp4", gemm_fp4)
    monkeypatch.setattr(fp6, "_runs_on", lambda device: True)
    m, n, k = 512, 768, 3072
    a, a_s = (torch.zeros(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(m, k, "fp4"))
    b, b_s = (torch.zeros(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(n, k, "fp4"))
    bias = torch.arange(n, dtype=torch.bfloat16)
    got = dispatch.gemm_fp6(
        a, a_s, b, b_s, m, n, k, torch.bfloat16, ScalingGranularity.MX_BLOCKWISE, bias, "fp4"
    )
    ((qa, sa, ta, qb, sb, tb, out_dtype, tc, gran),) = seen
    assert qa.shape == (m, k // 2) and qa.dtype == torch.float4_e2m1fn_x2
    assert qb.shape == (n, k // 2) and qb.dtype == torch.float4_e2m1fn_x2
    assert sa.shape == (m, k // 32) and sb.shape == (n, k // 32) and sa.dtype == torch.float8_e8m0fnu
    assert (ta, tb, tc, out_dtype, gran) == (
        False,
        True,
        False,
        torch.bfloat16,
        ScalingGranularity.MX_BLOCKWISE,
    )
    assert policies.of("gfx950").backend[fp4.contract_of(False)] is BackendType.HIPBLASLT
    assert torch.equal(got, (2.0 + bias).expand(m, n))
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16)
    _gemm_fp6_out(a, a_s, b, b_s, out, m, n, k, _GRAN, bias, False, "fp4")
    assert torch.equal(out, got)


# ── gfx950 ─────────────────────────────────────────────────────────────────────────────────────────────────────

_HADAMARD_NORM = 0.17677669529663687  # fp32 1/sqrt(32)


def _f32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float32)


def mxfp4_aiter_ref(x: torch.Tensor):
    """AITER's MXFP4 quantization along the last dim, as the packers' FP4 emit does it: the normalised H32 with the
    normalisation folded into the first stage as fma(a, c, b * c) / fma(a, c, -(b * c)), then the fp32 butterflies
    h = 2..16; the rotated values rounded to bf16; amax (floored at 1e-10) of those; RCEIL scale
    ceil_pow2(amax * fp32(1/6)); round to nearest even on the E2M1 grid, the sign kept on a zero code.
    Returns (codes [R, K] uint8, scales [R, K/32] uint8)."""
    R, K = x.shape
    v = _f32(x).view(R, K // 32, 32)
    c = torch.tensor(_HADAMARD_NORM, dtype=torch.float32)
    a, b = v[..., 0::2], v[..., 1::2]
    bc = b * c
    s0 = _f32(a.double() * c.double() + bc.double())  # fma: one rounding (exact product in fp64)
    s1 = _f32(a.double() * c.double() - bc.double())
    g = torch.empty_like(v)
    g[..., 0::2], g[..., 1::2] = s0, s1
    for h in (2, 4, 8, 16):
        g = g.view(R, K // 32, 32 // (2 * h), 2, h)
        x0, x1 = g[..., 0, :].clone(), g[..., 1, :].clone()
        g[..., 0, :], g[..., 1, :] = x0 + x1, x0 - x1
        g = g.view(R, K // 32, 32)
    r = g.to(torch.bfloat16).to(torch.float32)
    amax = r.abs().amax(-1).clamp_min(1e-10)
    bits = (amax * torch.tensor(1.0 / 6.0, dtype=torch.float32)).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    exp = exp + ((exp < 0xFF) & ((bits & 0x7FFFFF) != 0)).to(torch.int32)
    scale = exp.to(torch.uint8)
    y = r.double().abs() / torch.exp2(exp.double() - 127).unsqueeze(-1)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64, device=x.device)
    y = y.clamp(max=6.0)
    hi = torch.searchsorted(grid, y.contiguous()).clamp(1, 7)
    lo = hi - 1
    dl, dh = y - grid[lo], grid[hi] - y
    idx = torch.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo)
    codes = idx | (torch.signbit(r).to(torch.int64) << 3)
    return codes.view(R, K).to(torch.uint8), scale.view(R, K // 32)


def _x(rows, cols, seed, scale=4.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (
        torch.randn(rows, cols, device="cuda", generator=gen)
        * torch.rand(rows, 1, device="cuda", generator=gen)
        * scale
    )
    x[: rows // 8, :64] = 0  # whole zero groups
    x[rows // 8 : rows // 4, 32:64] *= 1e4  # wide range across groups
    return x.to(torch.bfloat16)


_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _expected(x: torch.Tensor):
    """The MXFP4 pack of ``x``'s rows (contracting its last dim): codes two per byte, the even one in the low
    nibble, and the E8M0 scales, both row-major."""
    codes, scales = mxfp4_aiter_ref(x)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).reshape(-1), scales.reshape(-1)


def _decode(p, s, rows, k):
    """fp64 ``[rows, k]`` values of an MXFP4 pack."""
    b = p.view(rows, k // 2)
    codes = torch.stack((b & 15, b >> 4), -1).reshape(rows, k).to(torch.int64)
    grid = torch.tensor(_E2M1, dtype=torch.float64, device=p.device)
    values = torch.where(codes & 8 != 0, -grid[codes & 7], grid[codes & 7]).view(rows, k // 32, 32)
    return (values * torch.exp2(s.view(rows, k // 32).double() - 127).unsqueeze(-1)).view(rows, k)


@requires_gfx950
@pytest.mark.parametrize("shape", [(256, 256), (512, 1024), (768, 2048), (256, 3072)])
def test_fp4_row_matches_aiter_quantization(shape):
    x = _x(*shape, seed=1)
    p, s = quantize_mxfp6_row(x, "fp4")
    want_p, want_s = _expected(x)
    assert torch.equal(p, want_p), "codes"
    assert torch.equal(s, want_s), "scales"


@requires_gfx950
@pytest.mark.parametrize("shape", [(512, 256), (1024, 768), (2048, 512)])
def test_fp4_col_is_fp4_row_of_the_transpose(shape):
    x = _x(*shape, seed=2)
    p, s = quantize_mxfp6_col(x, "fp4")
    want_p, want_s = _expected(x.t().contiguous())
    assert torch.equal(p, want_p) and torch.equal(s, want_s)


@requires_gfx950
@pytest.mark.parametrize("row_layout,col_layout", [("aiter", "fp4"), ("fp4", "fp4"), ("fp4", "aiter")])
def test_mixed_dual_writes_each_direction_as_alone(row_layout, col_layout):
    m, n = 1024, 768
    x = _x(m, n, seed=3)
    rp, rs, cp, cs = quantize_mxfp6_dual(x, row_layout, col_layout)
    for (p, s), (wp, ws), layout, rows, k in (
        ((rp, rs), quantize_mxfp6_row(x, row_layout), row_layout, m, n),
        ((cp, cs), quantize_mxfp6_col(x, col_layout), col_layout, n, m),
    ):
        if layout == "aiter":  # the guard tiles are left unwritten
            p, wp = mxfp6_data_region(p, rows, k), mxfp6_data_region(wp, rows, k)
            s, ws = (
                mxfp6_data_region(s, rows, k, is_scale=True),
                mxfp6_data_region(ws, rows, k, is_scale=True),
            )
        assert torch.equal(p, wp) and torch.equal(s, ws)


@requires_gfx950
@pytest.mark.parametrize("mnk", [(512, 768, 1024), (1024, 512, 3072), (256, 1024, 2048), (512, 512, 768)])
def test_fp4_gemm_equals_decoded_product(mnk):
    m, n, k = mnk
    a, b = _x(m, k, seed=7, scale=1.0), _x(n, k, seed=8, scale=1.0)
    ap, as_ = quantize_mxfp6_row(a, "fp4")
    bp, bs = quantize_mxfp6_row(b, "fp4")
    out = gemm_fp6_impl(ap, as_, bp, bs, m, n, k, torch.bfloat16, _GRAN, layout="fp4")
    ref = _decode(ap, as_, m, k) @ _decode(bp, bs, n, k).t()
    torch.testing.assert_close(out.double(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item())
    # the out-variant, with a bias, into a row slice of a larger buffer
    bias = _x(1, n, seed=9).view(-1)
    buf = torch.full((m + 256, n), 7.0, dtype=torch.bfloat16, device="cuda")
    gemm_fp6_out_impl(ap, as_, bp, bs, buf[256:], m, n, k, _GRAN, bias, layout="fp4")
    assert torch.equal(buf[256:], out + bias) and (buf[:256] == 7.0).all()


@requires_gfx950
def test_fp4_gemm_rejects_unaligned_and_missized():
    a = _x(256, 512, seed=10)
    ap, as_ = quantize_mxfp6_row(a, "fp4")
    bp, bs = quantize_mxfp6_row(a, "fp4")
    with pytest.raises(ValueError, match="does not match"):
        gemm_fp6_impl(ap, as_, bp, bs, 256, 256, 768, torch.bfloat16, _GRAN, layout="fp4")
    a6, a6s = quantize_mxfp6_row(a)  # an MXFP6 pack in an fp4 slot: its layout tag is rejected
    with pytest.raises(ValueError, match="does not match|packed as 'aiter'"):
        gemm_fp6_impl(a6, a6s, bp, bs, 256, 256, 512, torch.bfloat16, _GRAN, layout="fp4")
    shifted = torch.empty(bp.numel() + 16, dtype=torch.uint8, device="cuda")[8 : 8 + bp.numel()]
    shifted.copy_(bp)
    with pytest.raises(ValueError, match="b must start 16-byte aligned"):
        gemm_fp6_impl(ap, as_, shifted, bs, 256, 256, 512, torch.bfloat16, _GRAN, layout="fp4")


@requires_gfx950
@pytest.mark.parametrize("dgrad_fp4,wgrad_fp4", [(True, True), (True, False), (False, True)])
def test_gemm_fp6_backward_precision(dgrad_fp4, wgrad_fp4):
    from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6

    m, n, k = 1024, 768, 2048
    a = _x(m, k, seed=11, scale=1.0).requires_grad_(True)
    w = (_x(n, k, seed=12, scale=1.0) * 0.05).requires_grad_(True)
    g = _x(m, n, seed=13, scale=1.0)
    f4, f6 = Format.E2M1_X2, Format.E2M3
    cfg = Float6QuantConfig(dgrad_format=f4 if dgrad_fp4 else f6, wgrad_format=f4 if wgrad_fp4 else f6)
    out = gemm_fp6(a, w, trans_b=True, config=cfg)
    out.backward(g)
    a6, w6 = a.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
    out6 = gemm_fp6(a6, w6, trans_b=True)
    out6.backward(g)
    assert torch.equal(out, out6), "the forward stays MXFP6"
    # the manual composition, on the op's plan: grad packed for dgrad / wgrad, the operands' backward directions
    ga, gw = a.grad, w.grad
    _, dgrad, wgrad, packs = _plan(m, n, k, False, True, dgrad_fp4, wgrad_fp4)
    assert (dgrad == "fp4") == dgrad_fp4 and (wgrad == "fp4") == wgrad_fp4
    g_n, g_n_s, g_m, g_m_s = quantize_mxfp6_dual(g, packs["g_n"], packs["g_m"])
    b_n, b_n_s = quantize_mxfp6_col(w.detach(), packs["b_n"])
    a_m, a_m_s = quantize_mxfp6_col(a.detach(), packs["a_m"])
    want_a = gemm_fp6_impl(g_n, g_n_s, b_n, b_n_s, m, k, n, torch.bfloat16, _GRAN, layout=dgrad)
    want_w = gemm_fp6_impl(g_m, g_m_s, a_m, a_m_s, n, k, m, torch.bfloat16, _GRAN, layout=wgrad)
    assert torch.equal(ga, want_a) and torch.equal(gw, want_w)
    # and it is a gradient: close to the MXFP6 one at MXFP4's resolution
    for got, ref in ((ga, a6.grad), (gw, w6.grad)):
        rel = (got.float() - ref.float()).norm() / ref.float().norm()
        assert rel < 0.2, rel


@requires_gfx950
def test_gemm_fp6_fp4_backward_compiles():
    """An MXFP4 dgrad and wgrad under ``torch.compile`` give the eager bits."""
    from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6

    m, n, k = 1024, 768, 2048
    a0 = _x(m, k, seed=21, scale=1.0)
    w0 = _x(n, k, seed=22, scale=1.0) * 0.05
    g = _x(m, n, seed=23, scale=1.0)
    cfg = Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)

    def fn(x, y):
        return gemm_fp6(x, y, trans_b=True, config=cfg)

    torch._dynamo.reset()
    grads = []
    for f in (fn, torch.compile(fn, fullgraph=True)):
        a, w = a0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        out = f(a, w)
        out.backward(g)
        grads.append((out, a.grad, w.grad))
    for name, eager, compiled in zip(("out", "grad_a", "grad_b"), *grads):
        assert torch.equal(eager, compiled), name
