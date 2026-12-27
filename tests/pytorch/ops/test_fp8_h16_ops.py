###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The two ops under the tensorwise FP8 forward with an MXFP4 H16 backward, on the host: registered with fakes (the backward
functionally, the pack mutating only its ``amax``), their output shapes under the fake mode and every shape refusal, before
any kernel.

``gemm_mxfp4_h16_bwd_impl``: the backward on packs a forward saved. ``quantize_fp8_mxfp4_h16_dual_impl``: an operand's FP8
row pack and MXFP4 H16 column pack. Nothing here launches a kernel; the GPU tests of the pack are in
``test_fp8_h16_dual_gfx950.py`` and of the route in ``test_gemm_fp8_tw_mxfp4_bwd.py``.
"""

import re

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.pytorch.kernels.gemm.gemm_mxfp4_h16_bwd_impl as bwd_impl
import primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_impl as dual_impl
from primus_turbo.pytorch.core.low_precision import float8_e4m3

BF16 = torch.bfloat16


def _t(*shape, dtype=BF16, device="cpu"):
    return torch.zeros(shape, dtype=dtype, device=device)


def test_the_ops_are_registered_with_fakes_under_the_primus_turbo_namespace():
    for name in ("gemm_mxfp4_h16_bwd_impl", "quantize_fp8_mxfp4_h16_dual_impl"):
        op = getattr(torch.ops.primus_turbo, name)
        assert "Tensor" in str(op.default._schema)
    # the backward is functional; the pack writes its ``amax`` argument in place and nothing else (quantize_fp8's convention)
    assert "!" not in str(torch.ops.primus_turbo.gemm_mxfp4_h16_bwd_impl.default._schema)
    schema = str(torch.ops.primus_turbo.quantize_fp8_mxfp4_h16_dual_impl.default._schema)
    assert re.search(r"Tensor\(a\d*!\)\? amax", schema) and schema.count("!") == 1, schema
    assert bwd_impl.gemm_mxfp4_h16_bwd_impl._abstract_fn is not None
    assert dual_impl.quantize_fp8_mxfp4_h16_dual_impl._abstract_fn is not None


@pytest.mark.parametrize("pack_col", [True, False])
@pytest.mark.parametrize(
    "scale_given, amax_given", [(True, True), (True, False), (False, True), (False, False)]
)
@pytest.mark.parametrize("m", [256, 384])
def test_dual_fake_shapes(m, scale_given, amax_given, pack_col):
    k = 1024
    with FakeTensorMode(allow_non_fake_inputs=True):
        x = _t(m, k)
        scale = _t(dtype=torch.float32) if scale_given else None
        amax = _t(dtype=torch.float32) if amax_given else None
        row, scale_inv, col, col_s = torch.ops.primus_turbo.quantize_fp8_mxfp4_h16_dual_impl(
            x, scale, amax, pack_col
        )
    assert (row.shape, row.dtype) == ((m, k), float8_e4m3)
    assert (scale_inv.shape, scale_inv.dtype) == ((), torch.float32)
    assert (col.shape, col.dtype) == (((k, m // 2) if pack_col else (0,)), torch.uint8)
    assert (col_s.shape, col_s.dtype) == (((k, m // 32) if pack_col else (0,)), torch.uint8)


@pytest.mark.parametrize(
    "x,scale,amax,pack_col,match",
    [
        (_t(256, 1024), _t(2, dtype=torch.float32), None, True, "scale must be a one-element"),
        (_t(256, 1024), _t(dtype=BF16), None, True, "scale must be a one-element"),
        (_t(256, 1024), None, _t(dtype=BF16), True, "amax must be a one-element"),
        (_t(256, 1024), None, _t(1, 2, dtype=torch.float32), True, "amax must be a one-element"),
        (_t(192, 1024), None, None, True, "multiple of 128"),
        (_t(256, 1000), None, None, True, "multiple of 128 and C of 256"),
        (_t(256, 1024, dtype=torch.float32), None, None, False, "contiguous bf16"),
        (_t(1024, 256).t(), None, None, False, "contiguous bf16"),
        (_t(8, 256, 1024), None, None, False, "must be 2D"),
        (_t(0, 1024), None, None, False, "must not be empty"),
    ],
)
def test_dual_op_refusals(x, scale, amax, pack_col, match):
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            torch.ops.primus_turbo.quantize_fp8_mxfp4_h16_dual_impl(x, scale, amax, pack_col)
    with pytest.raises(ValueError, match=match):  # and the body, as the real op runs it
        dual_impl._fp8_h16_dual(x, scale, amax, pack_col)


def test_the_tiles_matter_only_with_a_column_pack():
    """The column packer's tiles (128 rows, 256 columns) are not the cast's: a call without a pack takes any 2D bf16 tensor."""
    assert dual_impl.fp8_h16_dual_shape_error(_t(192, 1000), None, None, False) is None
    assert dual_impl.fp8_h16_dual_shape_error(_t(192, 1000), None, None, True) is not None
    assert (
        dual_impl.fp8_h16_dual_shape_error(
            _t(256, 1024), _t(dtype=torch.float32), _t(dtype=torch.float32), True
        )
        is None
    )


@pytest.mark.parametrize("want", [(True, True), (True, False), (False, True)])
def test_bwd_fake_shapes(want):
    want_dgrad, want_wgrad = want
    m, n, k = 300, 512, 1280
    mp = 512
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw = torch.ops.primus_turbo.gemm_mxfp4_h16_bwd_impl(
            _t(m, n),
            _t(k, n // 2, dtype=torch.uint8) if want_dgrad else _t(0, dtype=torch.uint8),
            _t(k, n // 32, dtype=torch.uint8) if want_dgrad else _t(0, dtype=torch.uint8),
            _t(k, mp // 2, dtype=torch.uint8) if want_wgrad else _t(0, dtype=torch.uint8),
            _t(k, mp // 32, dtype=torch.uint8) if want_wgrad else _t(0, dtype=torch.uint8),
            want_dgrad,
            want_wgrad,
        )
    assert gx.shape == ((m, k) if want_dgrad else (0,)) and gx.dtype == BF16
    assert gw.shape == ((n, k) if want_wgrad else (0,)) and gw.dtype == BF16


def test_bwd_op_refusals():
    m, n, k = 300, 512, 1280
    mp = 512
    args = dict(
        grad_out=_t(m, n),
        w_col=_t(k, n // 2, dtype=torch.uint8),
        w_col_s=_t(k, n // 32, dtype=torch.uint8),
        x_col=_t(k, mp // 2, dtype=torch.uint8),
        x_col_s=_t(k, mp // 32, dtype=torch.uint8),
    )
    assert bwd_impl.mxfp4_h16_bwd_shape_error(*args.values()) is None
    bad = {
        "nothing to compute": dict(want_dgrad=False, want_wgrad=False),
        "must be 2D": dict(grad_out=_t(2, m, n)),
        "contiguous bf16": dict(grad_out=_t(m, n, dtype=torch.float32)),
        "N a multiple of 256": dict(grad_out=_t(m, 384)),
        "w_col must be": dict(w_col=_t(k, n // 2 + 1, dtype=torch.uint8)),
        "w_col and w_col_s are the weight's uint8 packs": dict(w_col=_t(k, n // 2, dtype=BF16)),
        "x_col must be": dict(x_col=_t(k, mp // 2 + 2, dtype=torch.uint8)),
        "x_col and x_col_s are the forward's uint8 packs": dict(x_col_s=_t(k, mp // 32, dtype=BF16)),
        "K must be a multiple of 256": dict(
            w_col=_t(1000, n // 2, dtype=torch.uint8),
            w_col_s=_t(1000, n // 32, dtype=torch.uint8),
            x_col=_t(1000, mp // 2, dtype=torch.uint8),
            x_col_s=_t(1000, mp // 32, dtype=torch.uint8),
        ),
        "has K=": dict(
            x_col=_t(k + 256, mp // 2, dtype=torch.uint8), x_col_s=_t(k + 256, mp // 32, dtype=torch.uint8)
        ),
    }
    for match, change in bad.items():
        merged = {**args, **change}
        with FakeTensorMode(allow_non_fake_inputs=True):
            with pytest.raises(ValueError, match=match):
                torch.ops.primus_turbo.gemm_mxfp4_h16_bwd_impl(*merged.values())
    # without the wanted gradient the saved packs of the other one are empty and not read
    empty = _t(0, dtype=torch.uint8)
    assert (
        bwd_impl.mxfp4_h16_bwd_shape_error(
            args["grad_out"], args["w_col"], args["w_col_s"], empty, empty, True, False
        )
        is None
    )
    assert (
        bwd_impl.mxfp4_h16_bwd_shape_error(
            args["grad_out"], empty, empty, args["x_col"], args["x_col_s"], False, True
        )
        is None
    )
