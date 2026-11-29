###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Pack layouts on the fused MXFP6 packer (bias + GELU prologues).

Host only: the fake's sizes per layout and the layout checks. gfx950 (skipped elsewhere): with the identity
prologue the fused packer writes the plain dual packer's bytes in every layout; with each prologue its tilescale
packs hold the same codes and scales as its AITER blobs, its column sums do not depend on the layout, and a
tilescale GEMM on its tilescale packs equals the AITER GEMM on its blobs bit for bit.
"""

import pytest
import torch

import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as fp6_impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
    _quantize_mxfp6_fused_dual_impl_fake,
    mxfp6_col_sum_rows,
    mxfp6_pack_sizes,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
)
from tests.pytorch.ref.quantization_ref import dequantize_mxfp6_ref
from tests.pytorch.ref.tilescale_ref import dequant_ref

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packer requires gfx950"
)

_GRAN = ScalingGranularity.MX_BLOCKWISE.value


# ── host only ─────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("row_layout,col_layout", [("aiter", "aiter"), ("ts_a", "ts_b"), ("ts_b", "aiter")])
def test_fake_sizes_follow_the_layouts(row_layout, col_layout):
    m, n = 768, 1024
    x = torch.empty(m, n, dtype=torch.bfloat16, device="meta")
    row_p, row_s, col_p, col_s, col_sum = _quantize_mxfp6_fused_dual_impl_fake(
        x, None, None, int(MXFP6Prologue.IDENTITY), True, row_layout, col_layout
    )
    assert (row_p.numel(), row_s.numel()) == mxfp6_pack_sizes(m, n, row_layout)
    assert (col_p.numel(), col_s.numel()) == mxfp6_pack_sizes(n, m, col_layout)
    assert tuple(col_sum.shape) == (mxfp6_col_sum_rows(m), n)


def test_fake_rejects_a_tilescale_direction_off_256():
    x = torch.empty(288, 1024, dtype=torch.bfloat16, device="meta")  # the column direction contracts 288
    with pytest.raises(ValueError, match="multiple of 256"):
        _quantize_mxfp6_fused_dual_impl_fake(
            x, None, None, int(MXFP6Prologue.IDENTITY), False, "aiter", "ts_b"
        )
    with pytest.raises(ValueError, match="layout"):
        _quantize_mxfp6_fused_dual_impl_fake(x, None, None, int(MXFP6Prologue.IDENTITY), False, "ts", "aiter")


# ── gfx950 ─────────────────────────────────────────────────────────────────────────────────────────────────────


def _x(rows, cols, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(rows, cols, device="cuda", generator=g)
        * torch.rand(rows, 1, device="cuda", generator=g)
        * 4
    ).to(torch.bfloat16)


def _fused(x, prologue, layouts=("aiter", "aiter"), want_col_sum=True, seed=0):
    rows, cols = x.shape
    bias = None if prologue == MXFP6Prologue.IDENTITY else _x(1, cols, seed + 1).view(-1) * 0.25
    aux = _x(rows, cols, seed + 2) if prologue == MXFP6Prologue.BIAS_GELU_BACKWARD else None
    return quantize_mxfp6_fused_dual(x, aux, bias, prologue, want_col_sum, *layouts)


def _values(pack, scale, rows, k, layout):
    if layout == "aiter":
        return dequantize_mxfp6_ref(pack, scale, rows, k)
    codes = TS.unpack_fp6_codes(pack, rows, k)
    return dequant_ref(codes, TS.unpack_scales(scale, rows, k, is_b=layout == "ts_b"), "fp6")


@requires_gfx950
@pytest.mark.parametrize("m,n", [(256, 512), (768, 1024), (288, 1024)])
@pytest.mark.parametrize("role", ["ts_a", "ts_b"])
def test_identity_prologue_writes_the_dual_packers_bytes(m, n, role):
    x = _x(m, n, m + n)
    layouts = (role if n % 256 == 0 else "aiter", role if m % 256 == 0 else "aiter")
    fused = _fused(x, MXFP6Prologue.IDENTITY, layouts, want_col_sum=False)
    plain = quantize_mxfp6_dual(x, *layouts)
    for d, (rows, k), layout in ((0, (m, n), layouts[0]), (2, (n, m), layouts[1])):
        if layout == "aiter":  # the blob's guard tiles are never written: compare what the GEMM reads
            got = _values(fused[d], fused[d + 1], rows, k, layout)
            assert torch.equal(got, _values(plain[d], plain[d + 1], rows, k, layout))
        else:  # a tilescale pack has no unwritten bytes, padded rows included
            assert torch.equal(fused[d], plain[d]) and torch.equal(fused[d + 1], plain[d + 1])


@requires_gfx950
@pytest.mark.parametrize("prologue", list(MXFP6Prologue))
@pytest.mark.parametrize("m,n", [(512, 768), (768, 1536)])
@pytest.mark.parametrize("role", ["ts_a", "ts_b"])
def test_tilescale_packs_hold_the_blob_values(prologue, m, n, role):
    x = _x(m, n, 7 * m + n)
    blob = _fused(x, prologue, seed=m)
    ts = _fused(x, prologue, (role, role), seed=m)
    assert torch.equal(ts[4], blob[4])  # the column sums do not depend on the layout
    for d, (rows, k) in ((0, (m, n)), (2, (n, m))):
        ref = _values(blob[d], blob[d + 1], rows, k, "aiter")
        assert torch.equal(_values(ts[d], ts[d + 1], rows, k, role).to(ref.dtype), ref)


@requires_gfx950
@pytest.mark.parametrize("prologue", [MXFP6Prologue.BIAS_GELU, MXFP6Prologue.BIAS_GELU_BACKWARD])
def test_tilescale_gemm_on_fused_packs_equals_aiter(prologue):
    """The MLP's uses of the fused packs: fc2 forward (activation rows as A) and a wgrad (columns as B)."""
    m, f, h = 2048, 3072, 768
    act = _x(m, f, 11)
    w = _x(h, f, 12)
    blob = _fused(act, prologue, seed=3)
    ts = _fused(act, prologue, ("ts_a", "ts_b"), seed=3)
    w_blob = quantize_mxfp6_dual(w)
    w_ts = quantize_mxfp6_dual(w, "ts_b", "aiter")
    # forward [m, h] = act[m, f] @ w[h, f]^T
    ref = fp6_impl.gemm_fp6_impl(blob[0], blob[1], w_blob[0], w_blob[1], m, h, f, torch.bfloat16, _GRAN)
    got = fp6_impl.gemm_fp6_impl(
        ts[0], ts[1], w_ts[0], w_ts[1], m, h, f, torch.bfloat16, _GRAN, layout="tilescale"
    )
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    # wgrad-shaped [h', f] = g[m, h']^T @ act[m, f], contracting m: act's columns are B
    g = _x(m, h, 13)
    g_blob = quantize_mxfp6_dual(g)
    g_ts = quantize_mxfp6_dual(g, "aiter", "ts_a")
    ref = fp6_impl.gemm_fp6_impl(g_blob[2], g_blob[3], blob[2], blob[3], h, f, m, torch.bfloat16, _GRAN)
    got = fp6_impl.gemm_fp6_impl(
        g_ts[2], g_ts[3], ts[2], ts[3], h, f, m, torch.bfloat16, _GRAN, layout="tilescale"
    )
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
