###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP4 directions in the MXFP6 packers ("fp4_a" / "fp4_b") and the A4W4 GEMM on them (``layout="fp4"``).

Host only: pack sizes, layout names, the per-direction precision of ``Float6QuantConfig`` and of the autograd op's
plan. gfx950 (skipped elsewhere):
  - an MXFP4 direction is AITER's MXFP4 quantization of that direction (normalised H32 first, bf16 rounding, RCEIL
    scale, round to nearest) in the tilescale layout of its role, byte for byte against a host reference;
  - the other direction of a mixed pack is unchanged, and every packer (row, column, dual, fused) writes the same
    bytes for a direction;
  - ``layout="fp4"`` (FlyDSL's MXFP4 GEMM on the packed scales) gives the fp64 product of the decoded operands,
    the out-variant writes the same bits in place;
  - ``gemm_fp6`` with an MXFP4 dgrad / wgrad keeps the MXFP6 forward and returns the gradients the manual
    composition of packers and GEMMs gives; where the FlyDSL MXFP4 GEMM would tile a backward GEMM narrower than
    256 x 256 (pinned: the contention-aware N tile these GEMMs launch with never narrows), that GEMM raises a
    ``ValueError`` naming the format field (eager and under ``torch.compile``), and ``E2M3`` for it gives the MXFP6
    gradient.
"""

import pytest
import torch

import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    Format,
    ScalingGranularity,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as fp6_impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6_LAYOUTS,
    MXFP6Prologue,
    _quantize_mxfp6_dual_impl_fake,
    mxfp6_pack_sizes,
    quantize_mxfp6_col,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_row,
)
from tests.pytorch.ref.tilescale_ref import dequant_ref

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packer requires gfx950"
)

_GRAN = ScalingGranularity.MX_BLOCKWISE.value


def _gemm_layouts(m, n, k, trans_a, trans_b, tilescale, dgrad_fp4=False, wgrad_fp4=False):
    """The op's plan (``mxfp6_linear_plan``) as (fwd, dgrad, wgrad, packs)."""
    f4, f6 = Format.E2M1_X2, Format.E2M3
    cfg = Float6QuantConfig(
        dgrad_format=f4 if dgrad_fp4 else f6,
        wgrad_format=f4 if wgrad_fp4 else f6,
        operand_layout="auto" if tilescale else "aiter",
        default_backend=BackendType.FLYDSL_HYBRID if tilescale else None,  # only the hybrid reads tilescale
    )
    return tuple(fp6_impl.mxfp6_linear_plan(m, n, k, trans_a=trans_a, trans_b=trans_b, config=cfg))


# ── host only ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_fp4_layouts_are_named_and_sized():
    assert MXFP6_LAYOUTS["fp4_a"] == 3 and MXFP6_LAYOUTS["fp4_b"] == 4
    for layout in ("fp4_a", "fp4_b"):
        assert mxfp6_pack_sizes(300, 512, layout) == (512 * 512 // 2, 512 * 512 // 32)  # rows padded to 256
    with pytest.raises(ValueError, match="multiple of 256"):
        mxfp6_pack_sizes(256, 288, "fp4_a")


@pytest.mark.parametrize("row_layout,col_layout", [("ts_a", "fp4_b"), ("fp4_a", "fp4_a"), ("aiter", "fp4_b")])
def test_fake_sizes_follow_mixed_precision(row_layout, col_layout):
    m, n = 768, 1024
    x = torch.empty(m, n, dtype=torch.bfloat16, device="meta")
    row_p, row_s, col_p, col_s = _quantize_mxfp6_dual_impl_fake(x, row_layout, col_layout)
    assert (row_p.numel(), row_s.numel()) == mxfp6_pack_sizes(m, n, row_layout)
    assert (col_p.numel(), col_s.numel()) == mxfp6_pack_sizes(n, m, col_layout)


def test_fp4_gemm_supported_is_arithmetic():
    assert fp6_impl.mxfp6_fp4_gemm_supported(16384, 3072, 12288)
    assert not fp6_impl.mxfp6_fp4_gemm_supported(16384, 3072, 3000)
    assert not fp6_impl.mxfp6_fp4_gemm_supported(1 << 16, 1 << 15, 256)  # output past 2 GiB


def test_float6_config_backward_formats():
    cfg = Float6QuantConfig(dgrad_format=Format.E2M1_X2)
    assert cfg.wgrad_format == Format.E2M3
    with pytest.raises(ValueError, match="dgrad_format"):
        Float6QuantConfig(dgrad_format=Format.E4M3)


def test_op_plan_puts_fp4_backward_gemms_on_fp4_roles(monkeypatch):
    # FlyDSL's MXFP4 tile pinned to the packers' 256 x 256 (host test: no dependence on the device's CU count)
    monkeypatch.setattr(fp6_impl, "mxfp4_packed_scale_tile", lambda m, n, k, **kw: (256, 256, TS.ts_b_ilv(k)))
    monkeypatch.setattr(fp6_impl, "is_gfx950_device", lambda device: True)  # the plan resolves the backend
    fp6_impl._PLAN_BACKEND.clear()
    fp6_impl._flydsl_reads_tilescale.cache_clear()
    fwd, dgrad, wgrad, packs = _gemm_layouts(4096, 1024, 3072, False, True, True, True, True)
    assert (dgrad, wgrad) == ("fp4", "fp4")
    assert packs["g_n"] == "fp4_a" and packs["g_m"] == "fp4_a"
    assert packs["b_n"] == "fp4_b" and packs["a_m"] == "fp4_b"
    assert packs["a_k"] in ("ts_a", "aiter") and packs["b_k"] in ("ts_b", "aiter")
    # transposed operands: the GEMM roles swap
    _, _, _, packs_t = _gemm_layouts(4096, 1024, 3072, True, False, True, True, False)
    assert packs_t["b_n"] == "fp4_a" and packs_t["g_n"] == "fp4_b"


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


def _expected(x: torch.Tensor, is_b: bool):
    """The tilescale MXFP4 pack of ``x``'s rows (contracting its last dim) in role A / B."""
    codes, scales = mxfp4_aiter_ref(x)
    k = x.shape[1]
    ilv = TS.ts_b_ilv(k) if is_b else 0
    return TS.pack_fp4_codes(codes, "row"), TS.pack_scales(scales, is_b=is_b, ilv=ilv)


@requires_gfx950
@pytest.mark.parametrize("shape", [(256, 256), (512, 1024), (768, 2048), (256, 3072)])
@pytest.mark.parametrize("layout", ["fp4_a", "fp4_b"])
def test_fp4_row_matches_aiter_quantization(shape, layout):
    x = _x(*shape, seed=1)
    p, s = quantize_mxfp6_row(x, layout)
    want_p, want_s = _expected(x, layout == "fp4_b")
    assert torch.equal(p, want_p.view(-1)), "codes"
    assert torch.equal(s, want_s), "scales"


@requires_gfx950
@pytest.mark.parametrize("shape", [(512, 256), (1024, 768), (2048, 512)])
@pytest.mark.parametrize("layout", ["fp4_a", "fp4_b"])
def test_fp4_col_is_fp4_row_of_the_transpose(shape, layout):
    x = _x(*shape, seed=2)
    p, s = quantize_mxfp6_col(x, layout)
    want_p, want_s = _expected(x.t().contiguous(), layout == "fp4_b")
    assert torch.equal(p, want_p.view(-1)) and torch.equal(s, want_s)


@requires_gfx950
@pytest.mark.parametrize(
    "row_layout,col_layout",
    [("ts_a", "fp4_b"), ("ts_b", "fp4_b"), ("aiter", "fp4_b"), ("fp4_a", "fp4_a"), ("fp4_a", "ts_b")],
)
def test_mixed_dual_writes_each_direction_as_alone(row_layout, col_layout):
    x = _x(1024, 768, seed=3)
    rp, rs, cp, cs = quantize_mxfp6_dual(x, row_layout, col_layout)
    for (p, s), (wp, ws) in (
        ((rp, rs), quantize_mxfp6_row(x, row_layout)),
        ((cp, cs), quantize_mxfp6_col(x, col_layout)),
    ):
        if row_layout == "aiter" and p is rp:
            from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import mxfp6_data_region

            p, wp = mxfp6_data_region(p, 1024, 768), mxfp6_data_region(wp, 1024, 768)
            s, ws = (
                mxfp6_data_region(s, 1024, 768, is_scale=True),
                mxfp6_data_region(ws, 1024, 768, is_scale=True),
            )
        assert torch.equal(p, wp) and torch.equal(s, ws)


@requires_gfx950
@pytest.mark.parametrize(
    "prologue", [MXFP6Prologue.IDENTITY, MXFP6Prologue.BIAS_GELU, MXFP6Prologue.BIAS_GELU_BACKWARD]
)
def test_fused_fp4_directions_pack_the_prologue_output(prologue):
    m, n = 768, 1024
    x = _x(m, n, seed=4, scale=2.0)
    bias = None if prologue == MXFP6Prologue.IDENTITY else _x(1, n, seed=5).view(-1) * 0.25
    aux = _x(m, n, seed=6) if prologue == MXFP6Prologue.BIAS_GELU_BACKWARD else None
    fp6 = quantize_mxfp6_fused_dual(x, aux, bias, prologue, True, "ts_a", "ts_b")
    fp4 = quantize_mxfp6_fused_dual(x, aux, bias, prologue, True, "fp4_a", "fp4_b")
    mix = quantize_mxfp6_fused_dual(x, aux, bias, prologue, True, "ts_a", "fp4_b")
    assert torch.equal(fp6[4], fp4[4]) and torch.equal(fp6[4], mix[4]), (
        "column sums do not depend on the layout"
    )
    assert torch.equal(mix[0], fp6[0]) and torch.equal(mix[1], fp6[1]), (
        "MXFP6 rows unchanged next to FP4 columns"
    )
    assert torch.equal(mix[2], fp4[2]) and torch.equal(mix[3], fp4[3]), (
        "FP4 columns unchanged next to FP6 rows"
    )
    # the prologue output itself: the FP6 tilescale rows decode to it within FP6 rounding; the FP4 rows must be the
    # FP4 quantization of that same tensor -- recover it from the identity packer on the materialised output
    if prologue == MXFP6Prologue.IDENTITY:
        rp, rs, cp, cs = quantize_mxfp6_dual(x, "fp4_a", "fp4_b")
        assert torch.equal(fp4[0], rp) and torch.equal(fp4[1], rs)
        assert torch.equal(fp4[2], cp) and torch.equal(fp4[3], cs)


def _decode(p, s, rows, k, is_b):
    codes = TS.unpack_fp4_codes(p, rows, k, "row")
    scales = TS.unpack_scales(s, rows, k, is_b=is_b, ilv=TS.ts_b_ilv(k) if is_b else 0)
    return dequant_ref(codes, scales, TS.FP4)


@requires_gfx950
@pytest.mark.parametrize("mnk", [(512, 768, 1024), (1024, 512, 3072), (256, 1024, 2048), (512, 512, 768)])
def test_fp4_gemm_equals_decoded_product(mnk):
    m, n, k = mnk
    a, b = _x(m, k, seed=7, scale=1.0), _x(n, k, seed=8, scale=1.0)
    ap, as_ = quantize_mxfp6_row(a, "fp4_a")
    bp, bs = quantize_mxfp6_row(b, "fp4_b")
    out = fp6_impl.gemm_fp6_impl(ap, as_, bp, bs, m, n, k, torch.bfloat16, _GRAN, layout="fp4")
    ref = _decode(ap, as_, m, k, False) @ _decode(bp, bs, n, k, True).t()
    torch.testing.assert_close(out.double(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item())
    # the out-variant, with a bias, into a row slice of a larger buffer
    bias = _x(1, n, seed=9).view(-1)
    buf = torch.full((m + 256, n), 7.0, dtype=torch.bfloat16, device="cuda")
    fp6_impl.gemm_fp6_out_impl(ap, as_, bp, bs, buf[256:], m, n, k, _GRAN, bias, layout="fp4")
    assert torch.equal(buf[256:], out + bias) and (buf[:256] == 7.0).all()


@requires_gfx950
def test_fp4_gemm_rejects_unaligned_and_missized():
    a = _x(256, 512, seed=10)
    ap, as_ = quantize_mxfp6_row(a, "fp4_a")
    bp, bs = quantize_mxfp6_row(a, "fp4_b")
    with pytest.raises(ValueError, match="does not match"):
        fp6_impl.gemm_fp6_impl(ap, as_, bp, bs, 256, 256, 768, torch.bfloat16, _GRAN, layout="fp4")
    a6, a6s = quantize_mxfp6_row(a, "ts_a")  # a tilescale pack in an fp4 slot: its layout tag is rejected
    with pytest.raises(ValueError, match="does not match|packed as 'ts_a'"):
        fp6_impl.gemm_fp6_impl(a6, a6s, bp, bs, 256, 256, 512, torch.bfloat16, _GRAN, layout="fp4")
    shifted = torch.empty(bp.numel() + 16, dtype=torch.uint8, device="cuda")[8 : 8 + bp.numel()]
    shifted.copy_(bp)
    with pytest.raises(ValueError, match="b must start 16-byte aligned"):
        fp6_impl.gemm_fp6_impl(ap, as_, shifted, bs, 256, 256, 512, torch.bfloat16, _GRAN, layout="fp4")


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
    _, dgrad, wgrad, packs = _gemm_layouts(m, n, k, False, True, True, dgrad_fp4, wgrad_fp4)
    assert (dgrad == "fp4") == dgrad_fp4 and (wgrad == "fp4") == wgrad_fp4
    g_n, g_n_s, g_m, g_m_s = quantize_mxfp6_dual(g, packs["g_n"], packs["g_m"])
    b_n, b_n_s = quantize_mxfp6_col(w.detach(), packs["b_n"])
    a_m, a_m_s = quantize_mxfp6_col(a.detach(), packs["a_m"])
    want_a = fp6_impl.gemm_fp6_impl(g_n, g_n_s, b_n, b_n_s, m, k, n, torch.bfloat16, _GRAN, layout=dgrad)
    want_w = fp6_impl.gemm_fp6_impl(g_m, g_m_s, a_m, a_m_s, n, k, m, torch.bfloat16, _GRAN, layout=wgrad)
    assert torch.equal(ga, want_a) and torch.equal(gw, want_w)
    # and it is a gradient: close to the MXFP6 one at MXFP4's resolution
    for got, ref in ((ga, a6.grad), (gw, w6.grad)):
        rel = (got.float() - ref.float()).norm() / ref.float().norm()
        assert rel < 0.2, rel


@requires_gfx950
@pytest.mark.parametrize("compiled", [False, True])
def test_gemm_fp6_fp4_backward_raises_where_flydsl_tiles_narrower(compiled, monkeypatch):
    """A backward GEMM the FlyDSL MXFP4 GEMM tiles narrower than the packers' 256 x 256 raises in forward
    (``ValueError`` naming the GEMM and ``E2M3``; under ``torch.compile`` dynamo reports it as its own
    ``Unsupported`` error with that message), not in backward: it is not run in MXFP6, which would be a change
    of precision. ``E2M3`` for that GEMM runs, and its gradient is the MXFP6 one. With the contention-aware N
    tile the ``layout="fp4"`` GEMMs launch with, no shape tiles narrower on its own, so the plan's tile is
    pinned narrow for the dgrad here."""
    from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6

    # (m, n, k) of the forward; its dgrad is (m, k, n), its wgrad (n, k, m)
    m, n, k = 3072, 8192, 3072
    real = fp6_impl.mxfp4_packed_scale_tile
    monkeypatch.setattr(
        fp6_impl,
        "mxfp4_packed_scale_tile",
        lambda mm, nn, kk, **kw: (256, 192, 0) if (mm, nn, kk) == (m, k, n) else real(mm, nn, kk, **kw),
    )
    fp6_impl._flydsl_reads_tilescale.cache_clear()
    try:
        assert not fp6_impl._flydsl_reads_tilescale(m, k, n)
        wgrad_fp4 = fp6_impl._flydsl_reads_tilescale(n, k, m)
        a = _x(m, k, seed=21, scale=1.0).requires_grad_(True)
        w = (_x(n, k, seed=22, scale=1.0) * 0.05).requires_grad_(True)
        g = _x(m, n, seed=23, scale=1.0)
        f4, f6 = Format.E2M1_X2, Format.E2M3

        def run(cfg):
            def fn(x, y):
                return gemm_fp6(x, y, trans_b=True, config=cfg)

            if compiled:
                torch._dynamo.reset()
                fn = torch.compile(fn, fullgraph=True)
            return fn(a, w)

        err = (ValueError, torch._dynamo.exc.Unsupported) if compiled else ValueError
        with pytest.raises(err, match=r"(?s)dgrad GEMM .*dgrad_format.*E2M3"):
            run(Float6QuantConfig(dgrad_format=f4, wgrad_format=f4))
        # E2M3 for the narrow dgrad (wgrad MXFP4 as it tiles 256 x 256): the forward and backward run
        out = run(Float6QuantConfig(dgrad_format=f6, wgrad_format=f4))
        out.backward(g)
        a6, w6 = a.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
        gemm_fp6(a6, w6, trans_b=True).backward(g)
        assert torch.equal(a.grad, a6.grad), "the E2M3 dgrad is the MXFP6 one"
        assert torch.equal(w.grad, w6.grad) != wgrad_fp4, "the wgrad stayed MXFP4"
    finally:
        fp6_impl._flydsl_reads_tilescale.cache_clear()
