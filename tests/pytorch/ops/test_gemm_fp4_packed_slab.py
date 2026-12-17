###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Packed-scale slab of the dense MXFP4 FlyDSL GEMM, seen from the backend's ``can_handle``.

The GEMM reads one 256-row region per tile of the packed slab, K rounded up to 256 and K/128 dwords
per row, and its N tile is 192 on the shapes where that fills the dispatch rounds. The launch
refuses a slab of any other size (``_check_packed_scale_tile``); ``can_handle`` must agree, or the
dispatch finds no backend for a correctly packed slab.

* CPU (FlyDSL and the MXFP4 dtype needed, the CU count is pinned; skipped on gfx942, where the dtype is
  None): ``can_handle`` takes the extent the launch reads and
  refuses the ``ceil256(dim) * K/128`` slab where it is short; it follows ``allow_narrow_n_tile``;
  the tuning slab passes both ``can_handle`` and the launch's own size check.
* gfx950: the tuning slab, with NaN scales right behind it, still gives a finite product.
"""

import pytest
import torch

pytest.importorskip("flydsl")

from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel_stock as G  # noqa: E402
from primus_turbo.pytorch.core.low_precision import ScalingGranularity  # noqa: E402
from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl_stock as S  # noqa: E402

B = S.GEMMFP4FlyDSLBackend


@pytest.fixture
def ncu_256(monkeypatch):
    """Pin the CU count the tile pick reads (MI355X: 256) so the shape tests need no device."""
    if S.float4_e2m1fn_x2 is None:
        pytest.skip("the MXFP4 dtype is unavailable on this arch (gfx942): can_handle cannot be probed")
    monkeypatch.setattr(G, "_MXFP4_NCU", [256])
    monkeypatch.setattr(S, "is_gfx950", lambda: True)


def _ceil256(x):
    return (x + 255) // 256 * 256


def _is_gfx950():
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (props.major, props.minor) == (9, 5)


def _extent(dim, tile, K):
    """Dwords of one packed slab: a 256-row region per tile, K rounded up to 256, K/128 per row."""
    return -(-dim // tile) * 256 * (_ceil256(K) // 128)


def _fp4(rows, K):
    return torch.empty((rows, K // 2), dtype=torch.uint8).view(S.float4_e2m1fn_x2)


def _can_handle(M, N, K, a_numel, b_numel, **kw):
    return B.can_handle(
        a=_fp4(M, K),
        a_scale_inv=torch.empty(a_numel, dtype=torch.int32),
        trans_a=False,
        b=_fp4(N, K),
        b_scale_inv=torch.empty(b_numel, dtype=torch.int32),
        trans_b=True,
        out_dtype=torch.bfloat16,
        trans_c=False,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        preshuffled=True,
        **kw,
    )


# (M, N, K, N tile on 256 CUs): 192 narrows the N tile (a 192-wide tile over N = 12288 reads 64
# regions, not 48), 256 keeps it; K = 3200 and 3136 are not multiples of 256.
_SHAPES = [
    (3072, 12288, 8192, 192),
    (8192, 3072, 12288, 192),
    (8192, 12288, 3072, 256),
    (8192, 3072, 3200, 256),
    (256, 6144, 3136, 256),
]


@pytest.mark.parametrize("M,N,K,bn", _SHAPES)
def test_can_handle_takes_the_extent_the_launch_reads(ncu_256, M, N, K, bn):
    assert G.mxfp4_packed_scale_block_n(M, N, K) == bn, "the tile pick moved: update the shape list"
    assert _can_handle(M, N, K, _extent(M, 256, K), _extent(N, bn, K))


# The shapes where ceil256(dim) * K/128 is not the extent: a 192 tile, or K % 256 != 0.
_SHORT = [s for s in _SHAPES if s[:3] != (8192, 12288, 3072)]


@pytest.mark.parametrize("M,N,K,bn", _SHORT)
def test_can_handle_refuses_the_ceil256_slab_where_it_is_short(ncu_256, M, N, K, bn):
    old_a, old_b = _ceil256(M) * (K // 128), _ceil256(N) * (K // 128)
    assert (old_a, old_b) != (_extent(M, 256, K), _extent(N, bn, K))
    assert not _can_handle(M, N, K, old_a, old_b)


def test_can_handle_keeps_the_ceil256_slab_on_a_256_tile_with_aligned_k(ncu_256):
    M, N, K = 8192, 12288, 3072
    assert _can_handle(M, N, K, _ceil256(M) * (K // 128), _ceil256(N) * (K // 128))


def test_can_handle_follows_allow_narrow_n_tile(ncu_256):
    M, N, K = 3072, 12288, 8192
    narrow, wide = _extent(N, 192, K), _extent(N, 256, K)
    assert narrow != wide
    assert _can_handle(M, N, K, _extent(M, 256, K), narrow)
    assert not _can_handle(M, N, K, _extent(M, 256, K), wide)
    assert _can_handle(M, N, K, _extent(M, 256, K), wide, allow_narrow_n_tile=False)
    assert not _can_handle(M, N, K, _extent(M, 256, K), narrow, allow_narrow_n_tile=False)


@pytest.mark.parametrize("M,N,K,bn", _SHAPES)
@pytest.mark.parametrize("narrow", [True, False])
def test_tuning_slab_passes_can_handle_and_the_launch_check(ncu_256, M, N, K, bn, narrow):
    kw = B.tuning_kwargs(a=_fp4(M, K), b=_fp4(N, K), preshuffled=False, allow_narrow_n_tile=narrow)
    a_sp, b_sp = kw["a_scale_inv"], kw["b_scale_inv"]
    assert _can_handle(M, N, K, a_sp.numel(), b_sp.numel(), allow_narrow_n_tile=narrow)
    tile = bn if narrow else 256
    G._check_packed_scale_tile(a_sp, b_sp, M, N, K, 256, tile, None, narrow)


@pytest.mark.skipif(
    not _is_gfx950() or S.float4_e2m1fn_x2 is None, reason="FlyDSL MXFP4 GEMM requires gfx950"
)
@pytest.mark.parametrize("M,N,K,bn", [(3072, 12288, 8192, 192), (4096, 4096, 3200, 256)])
def test_tuning_slab_is_read_inside_its_extent(M, N, K, bn):
    """The auto-tuner's tuning slab, with NaN scales right behind it, must give a finite product.

    The slab is a view of a larger buffer: its head holds E8M0 1.0, the tail behind its extent
    holds E8M0 NaN, so a scale read past the extent turns the columns of the tiles it feeds into NaN.
    The first shape takes the 192 tile, the second a K that is not a multiple of 256.
    """
    if G.mxfp4_packed_scale_block_n(M, N, K) != bn:
        pytest.skip("this device does not pick the tile under test (CU count differs)")
    guard = 4 * 1024 * 1024  # dwords of NaN scales behind each slab
    torch.manual_seed(0)
    a = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device="cuda").view(S.float4_e2m1fn_x2)
    b = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda").view(S.float4_e2m1fn_x2)
    kw = B.tuning_kwargs(
        a=a, b=b, a_scale_inv=None, b_scale_inv=None, out_dtype=torch.bfloat16, preshuffled=False
    )

    def guarded(slab):
        buf = torch.full((slab.numel() + guard,), -1, dtype=torch.int32, device="cuda")  # 0xFFFFFFFF
        buf[: slab.numel()] = 0x7F7F7F7F
        return buf[: slab.numel()]

    kw = {**kw, "a_scale_inv": guarded(kw["a_scale_inv"]), "b_scale_inv": guarded(kw["b_scale_inv"])}
    out = B.execute(
        **{
            **kw,
            "trans_a": False,
            "trans_b": True,
            "trans_c": False,
            "granularity": ScalingGranularity.MX_BLOCKWISE,
        }
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all(), "the GEMM read scales past the tuning slab"
