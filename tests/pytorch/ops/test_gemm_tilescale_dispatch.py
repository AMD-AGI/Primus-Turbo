###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tilescale dispatch in the MXFP6 GEMM path.

Host only: layout selection per GEMM and pack (Turbo's plan), pack sizes, argument checks, no TILESCALE backend
name. gfx950 (skipped elsewhere): the MXFP6 packer's tilescale output holds the AITER blob's values,
``gemm_fp6_impl`` on tilescale packs equals it on AITER blobs bit for bit (the tilescale kernels where they serve
the shape, the ``kblk`` entry elsewhere), and ``gemm_fp6``'s default plan equals the all-AITER one forward and
backward bit for bit (with the AITER-layout GEMMs where no tilescale kernel serves).
"""

import importlib

import pytest
import torch

import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, ScalingGranularity
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as fp6_impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    mxfp6_pack_sizes,
    quantize_mxfp6_dual,
)
from tests.pytorch.ref.quantization_ref import dequantize_mxfp6_ref
from tests.pytorch.ref.tilescale_ref import dequant_ref

# the module, not the function primus_turbo.pytorch.ops re-exports under the same name
gemm_fp6_module = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp6")

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="tilescale GEMMs require gfx950"
)


# ── host only ─────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _pretend_gfx950(monkeypatch):
    """The plan resolves the dispatcher's backend on placeholder operands, which every backend's ``can_handle``
    accepts only on a gfx950 device."""
    monkeypatch.setattr(fp6_impl, "is_gfx950_device", lambda device: True)
    fp6_impl._PLAN_BACKEND.clear()
    GlobalBackendManager.reset()
    yield
    fp6_impl._PLAN_BACKEND.clear()
    GlobalBackendManager.reset()


def _plan(m, n, k, trans_a=False, trans_b=True, **cfg):
    """The plan of a config that opts into the hybrid (``default_backend``): the only reader of the tilescale layout."""
    cfg.setdefault("default_backend", BackendType.FLYDSL_HYBRID)
    return fp6_impl.mxfp6_linear_plan(
        m, n, k, trans_a=trans_a, trans_b=trans_b, config=Float6QuantConfig(**cfg)
    )


def test_no_tilescale_backend_name():
    """The layout is a quant-config field, not a backend: ``fp6:tilescale`` is an unknown backend name."""
    assert not hasattr(BackendType, "TILESCALE")
    with pytest.raises(KeyError):
        GlobalBackendManager._parse_backend_choice("tilescale")


def test_auto_is_the_default_and_plans_aiters_layout_unless_the_hybrid_is_resolved():
    GlobalBackendManager.reset()
    assert Float6QuantConfig().operand_layout == "auto"
    # the built-in default is the native FLYDSL GEMM: AITER's layout; the hybrid is opt-in
    assert set(fp6_impl.mxfp6_linear_plan(8192, 3072, 3072, config=Float6QuantConfig()).packs.values()) == {
        "aiter"
    }
    assert set(_plan(8192, 3072, 3072).packs.values()) == {"ts_a", "ts_b"}
    # a pin beats the config's default, as in the dispatcher
    GlobalBackendManager.set_gemm_backend(BackendType.AITER, precision=PrecisionType.FP6)
    try:
        assert set(_plan(8192, 3072, 3072).packs.values()) == {"aiter"}
    finally:
        GlobalBackendManager.reset()


def test_layouts_all_aiter_when_asked():
    fwd, dgrad, wgrad, packs = _plan(8192, 3072, 3072, operand_layout="aiter")
    assert (fwd, dgrad, wgrad) == ("aiter",) * 3 and set(packs.values()) == {"aiter"}


@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
def test_layout_roles(trans_a, trans_b):
    """Every pack gets the role it has in its GEMM: the A operand of the call is role A."""
    fwd, dgrad, wgrad, packs = _plan(8192, 3072, 3072, trans_a, trans_b)
    assert (fwd, dgrad, wgrad) == ("tilescale",) * 3
    assert packs["a_k"] == "ts_a" and packs["b_k"] == "ts_b"
    assert packs["b_n"] == ("ts_a" if trans_a else "ts_b") and packs["g_n"] == ("ts_b" if trans_a else "ts_a")
    assert packs["g_m"] == ("ts_a" if trans_b else "ts_b") and packs["a_m"] == ("ts_b" if trans_b else "ts_a")


def test_layouts_off_the_tilescale_table(monkeypatch):
    """M = 768 tokens: forward (K 3072) and dgrad (K = N 3072) have tilescale kernels, wgrad (K = M = 768) has none
    and runs FlyDSL's kblk entry on the same layout. With the off-table rule off it packs AITER's blob instead."""
    assert _plan(768, 3072, 3072)[:3] == ("tilescale",) * 3
    monkeypatch.setattr(fp6_impl, "_AUTO_TILESCALE_OFF_TABLE", False)
    fwd, dgrad, wgrad, packs = _plan(768, 3072, 3072)
    assert (fwd, dgrad, wgrad) == ("tilescale", "tilescale", "aiter")
    assert packs["a_m"] == packs["g_m"] == "aiter"
    assert packs["a_k"] == "ts_a" and packs["g_n"] == "ts_a" and packs["b_n"] == "ts_b"
    assert _plan(768, 3072, 3072, operand_layout="tilescale")[:3] == ("tilescale",) * 3


def test_pack_sizes_and_layout_checks():
    assert mxfp6_pack_sizes(300, 1024, "ts_a") == (512 * 768, 512 * 32)
    assert mxfp6_pack_sizes(300, 1024, "ts_b") == (
        TS.ts_code_bytes(300, 1024, "fp6"),
        TS.ts_scale_bytes(300, 1024),
    )
    with pytest.raises(ValueError, match="multiple of 256"):
        mxfp6_pack_sizes(256, 1056, "ts_a")
    with pytest.raises(ValueError, match="layout"):
        mxfp6_pack_sizes(256, 1024, "kblk")


def test_mxfp6_tilescale_supported():
    assert fp6_impl.mxfp6_tilescale_supported(8192, 3072, 3072)
    assert fp6_impl.mxfp6_tilescale_supported(8192, 3072, 3072, bias=True)
    assert not fp6_impl.mxfp6_tilescale_supported(8192, 3072, 1024)  # below every class minimum
    assert not fp6_impl.mxfp6_tilescale_supported(8192, 3072, 3328)  # K not a multiple of 512
    assert fp6_impl.mxfp6_tilescale_supported(98304, 15360, 3072)  # a 2.8 GiB output
    assert not fp6_impl.mxfp6_tilescale_supported(131072, 16384, 3072)  # a 4 GiB output


def test_gemm_fp6_tilescale_validates_layout_sizes():
    m, n, k = 256, 256, 3072
    a = torch.zeros(mxfp6_pack_sizes(m, k, "ts_a")[0], dtype=torch.uint8)
    sa = torch.zeros(mxfp6_pack_sizes(m, k, "ts_a")[1], dtype=torch.uint8)
    b_blob, sb_blob = (torch.zeros(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(n, k))
    with pytest.raises(ValueError, match="operand b"):  # an AITER blob handed as a tilescale operand
        fp6_impl._validate_blobs(a, sa, b_blob, sb_blob, m, n, k, "tilescale")
    with pytest.raises(ValueError, match="layout"):
        fp6_impl._validate_blobs(a, sa, a, sa, m, n, k, "ts")
    fp6_impl._validate_blobs(a, sa, a, sa, m, n, k, "tilescale")


# ── gfx950 ─────────────────────────────────────────────────────────────────────────────────────────────────────


def _x(rows, cols, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(rows, cols, device="cuda", generator=g)
        * torch.rand(rows, 1, device="cuda", generator=g)
        * 4
    ).to(torch.bfloat16)


@requires_gfx950
@pytest.mark.parametrize("m,n", [(256, 512), (512, 3072), (288, 1024)])
def test_packer_tilescale_holds_the_blob_values(m, n):
    """Same codes and scales in either layout: row and column packs, both roles."""
    x = _x(m, n, m + n)
    blob = quantize_mxfp6_dual(x)
    rows_dir = (m, n)  # the row pack is [m, n] contracting n; the column pack [n, m] contracting m
    for role in ("ts_a", "ts_b"):
        row_layout = role if n % 256 == 0 else "aiter"
        col_layout = role if m % 256 == 0 else "aiter"
        ts = quantize_mxfp6_dual(x, row_layout, col_layout)
        for d, (rows, k), layout in ((0, rows_dir, row_layout), (2, rows_dir[::-1], col_layout)):
            ref = dequantize_mxfp6_ref(blob[d], blob[d + 1], rows, k)
            if layout == "aiter":  # a direction whose contraction extent is off 256 stays a blob
                assert torch.equal(dequantize_mxfp6_ref(ts[d], ts[d + 1], rows, k), ref)
                continue
            codes = TS.unpack_fp6_codes(ts[d], rows, k)
            scales = TS.unpack_scales(ts[d + 1], rows, k, is_b=role == "ts_b")
            got = dequant_ref(codes, scales, "fp6")
            assert torch.equal(got.to(ref.dtype), ref)


@requires_gfx950
@pytest.mark.parametrize("m,n,k", [(512, 768, 3072), (768, 512, 2048), (256, 1024, 2560)])
@pytest.mark.parametrize("bias", [False, True])
def test_gemm_fp6_impl_tilescale_equals_aiter(m, n, k, bias):
    x, w = _x(m, k, 1), _x(n, k, 2)
    bv = torch.randn(n, device="cuda").to(torch.bfloat16) if bias else None
    xa, xs = quantize_mxfp6_dual(x)[:2]
    wa, ws = quantize_mxfp6_dual(w)[:2]
    xt, xts = quantize_mxfp6_dual(x, "ts_a", "aiter")[:2]
    wt, wts = quantize_mxfp6_dual(w, "ts_b", "aiter")[:2]
    gran = ScalingGranularity.MX_BLOCKWISE.value
    ref = fp6_impl.gemm_fp6_impl(xa, xs, wa, ws, m, n, k, torch.bfloat16, gran, bv)
    got = fp6_impl.gemm_fp6_impl(xt, xts, wt, wts, m, n, k, torch.bfloat16, gran, bv, layout="tilescale")
    out = torch.empty_like(ref)
    fp6_impl.gemm_fp6_out_impl(xt, xts, wt, wts, out, m, n, k, gran, bv, layout="tilescale")
    assert torch.equal(out.view(torch.int16), got.view(torch.int16))
    if bv is None or fp6_impl.aiter_has_a6w6_bias_epilogue("gemm_a6w6"):
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    else:
        # This aiter adds the bias in a second pass (two bf16 roundings); the tilescale epilogue rounds once.
        nobias = fp6_impl.gemm_fp6_impl(xt, xts, wt, wts, m, n, k, torch.bfloat16, gran, layout="tilescale")
        ref_nobias = fp6_impl.gemm_fp6_impl(xa, xs, wa, ws, m, n, k, torch.bfloat16, gran)
        assert torch.equal(nobias.view(torch.int16), ref_nobias.view(torch.int16))
        # one bf16 step of the larger of the product and the result (the first rounding is of the product)
        mag = torch.maximum(got.float().abs(), nobias.float().abs()).clamp_min(2**-126)
        ulp = torch.finfo(torch.bfloat16).eps * mag
        assert bool(((got.float() - ref.float()).abs() <= ulp).all())


@requires_gfx950
@pytest.mark.parametrize("m,n,k", [(256, 256, 1024), (512, 768, 768), (768, 512, 3328)])
@pytest.mark.parametrize("bias", [False, True])
def test_gemm_fp6_impl_tilescale_off_table_runs_kblk(m, n, k, bias):
    """Shapes no tilescale kernel serves (K below its class minimum, K not a multiple of 512) still run on
    tilescale packs, on FlyDSL's kblk entry, with AITER-layout bits (FLYDSL's aiter entry)."""
    assert not fp6_impl.mxfp6_tilescale_supported(m, n, k) and fp6_impl.mxfp6_hybrid_reads_tilescale(m, n, k)
    x, w = _x(m, k, 7), _x(n, k, 8)
    bv = torch.randn(n, device="cuda").to(torch.bfloat16) if bias else None
    xa, xs = quantize_mxfp6_dual(x)[:2]
    wa, ws = quantize_mxfp6_dual(w)[:2]
    xt, xts = quantize_mxfp6_dual(x, "ts_a", "aiter")[:2]
    wt, wts = quantize_mxfp6_dual(w, "ts_b", "aiter")[:2]
    gran = ScalingGranularity.MX_BLOCKWISE.value
    ref = fp6_impl.gemm_fp6_impl(xa, xs, wa, ws, m, n, k, torch.bfloat16, gran, bv)
    got = fp6_impl.gemm_fp6_impl(xt, xts, wt, wts, m, n, k, torch.bfloat16, gran, bv, layout="tilescale")
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


def _autograd(m, n, k, trans_a, trans_b, backend=None, operand_layout="auto", default_backend=None):
    a = _x(k, m, 4) if trans_a else _x(m, k, 4)
    b = _x(n, k, 5) if trans_b else _x(k, n, 5)
    a.requires_grad_(True)
    b.requires_grad_(True)
    if backend is not None:
        GlobalBackendManager.set_gemm_backend(backend, precision=PrecisionType.FP6)
    try:
        cfg = Float6QuantConfig(operand_layout=operand_layout, default_backend=default_backend)
        out = gemm_fp6_module.gemm_fp6(a, b, trans_a=trans_a, trans_b=trans_b, config=cfg)
        out.backward(_x(m, n, 6))
    finally:
        GlobalBackendManager.reset()
    return out.detach(), a.grad, b.grad


@requires_gfx950
@pytest.mark.parametrize("m,n,k", [(1024, 768, 3072), (768, 3072, 2048)])
@pytest.mark.parametrize("trans_a,trans_b", [(False, True), (True, False)])
def test_gemm_fp6_default_plan_equals_aiter(m, n, k, trans_a, trans_b):
    """Forward, dgrad and wgrad bit for bit against all-AITER: the default plan (the native FLYDSL kernel on AITER's
    layout), the hybrid opted in through ``Float6QuantConfig.default_backend`` (the tilescale layout: the tilescale
    kernels where they serve, kblk elsewhere -- at (768, 3072, 2048) wgrad's K = M = 768; the explicit tilescale layout
    and the planned one), and the AITER layout on the hybrid."""
    ref = _autograd(m, n, k, trans_a, trans_b, backend=BackendType.AITER)
    hybrid = BackendType.FLYDSL_HYBRID
    for layout, default in (
        ("auto", None),
        ("aiter", None),
        ("auto", hybrid),
        ("aiter", hybrid),
        ("tilescale", hybrid),
    ):
        got = _autograd(m, n, k, trans_a, trans_b, operand_layout=layout, default_backend=default)
        for r, g in zip(ref, got):
            assert torch.equal(g.view(torch.int16), r.view(torch.int16)), (layout, default)
