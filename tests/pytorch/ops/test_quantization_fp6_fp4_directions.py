###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP4 directions in the MXFP6 packers (``"fp4"``).

Host only: pack sizes and layout names. gfx950 (skipped elsewhere):
  - an MXFP4 direction is AITER's MXFP4 quantization of that direction (normalised H32 first, bf16 rounding, RCEIL
    scale, round to nearest), codes and raw E8M0 scales row-major, byte for byte against a host reference;
  - the other direction of a mixed pack is unchanged, and every packer (row, column, dual) writes the same
    bytes for a direction.
"""

import pytest
import torch

from primus_turbo.common.mxfp6 import MXFP6_LAYOUTS, mxfp6_data_region, mxfp6_pack_sizes
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.ops.quantization.fp6 import (
    _quantize_mxfp6_dual_impl_fake,
    quantize_mxfp6_col,
    quantize_mxfp6_dual,
    quantize_mxfp6_row,
)

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packer requires gfx950"
)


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


def _expected(x: torch.Tensor):
    """The MXFP4 pack of ``x``'s rows (contracting its last dim): codes two per byte, the even one in the low
    nibble, and the E8M0 scales, both row-major."""
    codes, scales = mxfp4_aiter_ref(x)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).reshape(-1), scales.reshape(-1)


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
