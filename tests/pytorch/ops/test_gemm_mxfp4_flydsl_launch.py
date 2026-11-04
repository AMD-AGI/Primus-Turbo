###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch shape of the FlyDSL MXFP4 dense GEMM: one tile per workgroup by default, the persistent
walk on request.

The policy tests need FlyDSL but no GPU (the CU count is pinned). The GEMM tests need gfx950:
every launch shape must give the same bits, with canonical and with prepacked scales.
"""

import pytest
import torch

pytest.importorskip("flydsl")

from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel as G  # noqa: E402
from primus_turbo.pytorch.core.low_precision import (  # noqa: E402
    ScalingGranularity,
    ScalingRecipe,
)
from primus_turbo.pytorch.ops.quantization import quantize_fp4  # noqa: E402

# The launch before the one-tile default: the persistent walk.
_LEGACY = dict(max_tiles_per_wg=G._MXFP4_TPW_MAX)


@pytest.fixture
def ncu_256(monkeypatch):
    """Pin the CU count the pickers read (MI355X: 256) so the policy tests need no device."""
    monkeypatch.setattr(G, "_MXFP4_NCU", [256])


# 8192x3072x12288 is the shape the narrow tile was introduced for: 32x12 = 384 tiles of 256 are
# 1.5 dispatch rounds on 256 CUs, 32x16 = 512 tiles of 192 are two full ones.
_NARROW_PICK = (8192, 3072, 12288)


def test_tiles_per_wg_cap(ncu_256):
    n_pids = (64, 16)  # 1024 tiles = 4 rounds of 256
    assert G._mxfp4_tiles_per_wg(n_pids, 3072, True) == G._MXFP4_TPW_MAX
    assert G._mxfp4_tiles_per_wg(n_pids, 3072, True, 2) == 2
    assert G._mxfp4_tiles_per_wg(n_pids, 3072, True, G._MXFP4_GEMM_TPW_DEFAULT) == 1
    assert G._MXFP4_GEMM_TPW_DEFAULT == 1


def test_cap_is_part_of_the_fused_launch_key():
    # The fused launch cache keys on every `_compile_mxfp4_fused` option, the cap included.
    assert dict(G._MXFP4_FUSED_OPTS)["tpw_max"] == G._MXFP4_TPW_MAX


class _KeySeen(Exception):
    pass


@pytest.mark.parametrize(
    "kw",
    [{}, {"max_tiles_per_wg": 2}, _LEGACY],
    ids=["default", "tpw2", "legacy"],
)
def test_engine_key_carries_the_launch_shape(kw, ncu_256, monkeypatch):
    """The engine caches one compiled launch per key, so the key must carry every launch-shape
    input the shape does not imply: the tiles-per-WG cap. Host-side: the key is captured at the
    engine, nothing is compiled or run."""
    seen = []

    class _Engine:
        @staticmethod
        def entry(key, make):
            seen.append(key)
            raise _KeySeen

    monkeypatch.setattr(G, "_GEMM_MXFP4", _Engine)
    monkeypatch.setattr(G, "_MXFP4_SCALE_WS", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    M, N, K = _NARROW_PICK
    a = torch.empty((M, K // 2), dtype=torch.uint8)
    b = torch.empty((N, K // 2), dtype=torch.uint8)
    a_s = torch.empty((M, K // 32), dtype=torch.uint8)
    b_s = torch.empty((N, K // 32), dtype=torch.uint8)
    with pytest.raises(_KeySeen):
        G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, **kw)
    assert seen[0][-1] == kw.get("max_tiles_per_wg", G._MXFP4_GEMM_TPW_DEFAULT)


def _require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor) != (9, 5):
        pytest.skip("FlyDSL MXFP4 GEMM requires gfx950")


def _quant(x, two_d):
    recipe = ScalingRecipe(
        use_2d_block=two_d, use_sr=False, use_rht=False, shuffle_scale=False, shuffle_out=False
    )
    return quantize_fp4(
        x,
        torch.float4_e2m1fn_x2,
        ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        axis=1,
        scaling_recipe=recipe,
    )


# (M, N, K): the narrow-N shape, a grid the persistent walk takes four tiles per WG on
# (64 x 16 = 1024 tiles), and a small one that takes neither.
_SHAPES = [_NARROW_PICK, (16384, 4096, 3072), (1024, 1024, 1024)]
_ARMS = ({}, _LEGACY)


@pytest.mark.parametrize("M,N,K", _SHAPES)
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_every_launch_shape_is_bit_identical(M, N, K, out_dtype):
    _require_gfx950()
    torch.manual_seed(1234)
    a, a_s = _quant(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"), False)
    b, b_s = _quant(torch.randn((N, K), dtype=torch.bfloat16, device="cuda"), True)

    out = G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, out_dtype=out_dtype)
    assert torch.isfinite(out.float()).all()
    for kw in _ARMS[1:]:
        assert torch.equal(out, G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, out_dtype=out_dtype, **kw)), kw
    assert torch.equal(out, G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, out_dtype=out_dtype))

    # Prepacked scales must be packed for the launch shape they are read with.
    for kw in _ARMS:
        a_sp, b_sp = G.preshuffle_mxfp4_scales(a_s, b_s, M, N, K, out_dtype=out_dtype)
        packed = G.gemm_mxfp4_flydsl_kernel(
            a, a_sp, b, b_sp, out_dtype=out_dtype, scales_prepacked=True, k=K, **kw
        )
        assert torch.equal(out, packed), kw


@pytest.mark.parametrize("tpw", [0, G._MXFP4_TPW_MAX + 1])
def test_max_tiles_per_wg_is_validated(tpw):
    # Host-side: the argument check runs before anything touches a device, so CPU tensors do.
    a = torch.zeros((256, 128), dtype=torch.uint8)
    a_s = torch.zeros((256, 8), dtype=torch.uint8)
    with pytest.raises(AssertionError, match="max_tiles_per_wg"):
        G.gemm_mxfp4_flydsl_kernel(a, a_s, a, a_s, max_tiles_per_wg=tpw)
