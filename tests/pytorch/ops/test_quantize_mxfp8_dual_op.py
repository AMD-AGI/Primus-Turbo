###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo::quantize_mxfp8_dual_impl``: the registered FlyDSL dual-cast MXFP8 quantize. Its fake must describe
the real outputs exactly (shape, dtype, stride), including sizes that are not multiples of 128, 3D inputs and the
32x32-tile recipe, and ``quantize_mxfp8_impl`` must give the same bytes through it as the kernel itself."""

import pytest
import torch

from primus_turbo.pytorch.core.low_precision import (
    MXFP8_BLOCK_SIZE,
    ScalingRecipe,
    check_mxfp8_support,
    float8_e4m3,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.quantization import quantization_impl as qi

SHAPES = [(256, 512), (200, 300), (1, 32), (3, 160, 96)]


def _recipes(row_2d, col_2d):
    return ScalingRecipe(use_2d_block=row_2d), ScalingRecipe(use_2d_block=col_2d)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("row_2d, col_2d", [(False, False), (True, True)], ids=["1d", "2d"])
def test_the_fake_describes_the_shapes_on_meta(shape, row_2d, col_2d):
    """CPU-only: the fake's shapes follow the documented layout."""
    *lead, m, k = shape
    mp, kp = -(-m // 128) * 128, -(-k // 128) * 128
    x = torch.empty(shape, dtype=torch.bfloat16, device="meta")
    out = torch.ops.primus_turbo.quantize_mxfp8_dual_impl(x, float8_e4m3, *_recipes(row_2d, col_2d))
    assert [tuple(t.shape) for t in out] == [
        (*lead, m, kp),
        (*lead, m, kp // MXFP8_BLOCK_SIZE),
        (*lead, k, mp),
        (*lead, k, mp // MXFP8_BLOCK_SIZE),
    ]
    assert out[0].dtype == out[2].dtype == float8_e4m3
    assert out[1].dtype == out[3].dtype == torch.float8_e8m0fnu


def _gpu_ok():
    if not torch.cuda.is_available():
        return False, "needs a GPU"
    ok, why = check_mxfp8_support()
    if not ok:
        return False, why
    if is_gfx1250():
        return False, "the FlyDSL dual quantize is CDNA4-only"
    return True, ""


_GPU, _WHY = _gpu_ok()
gpu = pytest.mark.skipif(not _GPU, reason=_WHY)


@gpu
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("row_2d, col_2d", [(False, False), (True, True)], ids=["1d", "2d"])
def test_the_fake_matches_the_real_outputs(shape, row_2d, col_2d):
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    real = torch.ops.primus_turbo.quantize_mxfp8_dual_impl(x, float8_e4m3, *_recipes(row_2d, col_2d))
    with FakeTensorMode() as mode:
        fake = torch.ops.primus_turbo.quantize_mxfp8_dual_impl(
            mode.from_tensor(x), float8_e4m3, *_recipes(row_2d, col_2d)
        )
    for r, f in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f.shape, f.dtype, f.stride())


@gpu
@pytest.mark.parametrize("row_2d, col_2d", [(False, False), (True, True)], ids=["1d", "2d"])
def test_quantize_mxfp8_impl_gives_the_bytes_of_the_flydsl_kernel(row_2d, col_2d):
    from primus_turbo.flydsl.quantization.mxfp8_quant_flydsl import quant_mxfp8_raw

    torch.manual_seed(1)
    x = torch.randn(384, 640, dtype=torch.bfloat16, device="cuda")
    row, col = _recipes(row_2d, col_2d)
    got = qi.quantize_mxfp8_impl(
        x,
        float8_e4m3,
        None,
        MXFP8_BLOCK_SIZE,
        with_trans=True,
        scaling_recipe=row,
        scaling_recipe_for_trans=col,
    )
    want = quant_mxfp8_raw(x, float8_e4m3, row_2d=row_2d, col_2d=col_2d)
    for g, w in zip(got, want):
        assert torch.equal(g.view(torch.uint8), w.view(torch.uint8))


@gpu
def test_the_dual_quantize_compiles_without_a_graph_break():
    torch._dynamo.reset()
    x = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
    row, col = _recipes(False, True)

    def f(t):
        return qi.quantize_mxfp8_impl(
            t,
            float8_e4m3,
            None,
            MXFP8_BLOCK_SIZE,
            with_trans=True,
            scaling_recipe=row,
            scaling_recipe_for_trans=col,
        )

    explained = torch._dynamo.explain(f)(x)
    assert explained.graph_break_count == 0
    for g, w in zip(torch.compile(f, fullgraph=True)(x), f(x)):
        assert torch.equal(g.view(torch.uint8), w.view(torch.uint8))
