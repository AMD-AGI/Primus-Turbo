###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which kernel quantizes a tensor (``pytorch/ops/quantization/dispatch/api.py``) and what torch.compile traces for it
(``pytorch/ops/quantization/fp8_fp4.py``). Host logic with the kernels stubbed: no gfx950 needed."""

import pytest
import torch
from torch._library import opaque_object

from primus_turbo.pytorch.core.low_precision import ScalingGranularity, ScalingRecipe
from primus_turbo.pytorch.ops import quantize_fp4_with_trans, quantize_fp8_with_trans
from primus_turbo.pytorch.ops.quantization.dispatch import api as dispatch

E4M3, E2M1 = torch.float8_e4m3fn, torch.float4_e2m1fn_x2
MX = dict(granularity=ScalingGranularity.MX_BLOCKWISE, block_size=32)
RAW, TILES = ScalingRecipe(), ScalingRecipe(use_2d_block=True)
SR, SHUFFLED = ScalingRecipe(use_sr=True), ScalingRecipe(shuffle_scale=True)


@pytest.fixture
def gfx950(monkeypatch):
    """The dispatch as on gfx950 (MX formats supported, not gfx1250)."""
    for check in ("check_mxfp8_support", "check_mxfp4_support"):
        monkeypatch.setattr(dispatch, check, lambda: (True, ""))
    monkeypatch.setattr(dispatch, "is_gfx1250", lambda: False)


@pytest.fixture
def ran(gfx950, monkeypatch):
    """The kernels that ran, by name; none of them does."""
    calls = []

    def stub(where, name):
        monkeypatch.setattr(
            where, name, lambda *args, **kwargs: calls.append(name) or (None,) * 4, raising=False
        )

    stub(dispatch, "flydsl_mxfp8_dual")
    stub(dispatch, "flydsl_mxfp4_dual")
    stub(torch.ops.primus_turbo_cpp_extension, "quantize_mxfp8_dual")
    stub(torch.ops.primus_turbo_cpp_extension, "quantize_mxfp4_dual")
    return calls


@pytest.mark.parametrize(
    "dtype, row, col, want",
    [
        (torch.bfloat16, RAW, RAW, "flydsl_mxfp8_dual"),
        (torch.float16, TILES, TILES, "flydsl_mxfp8_dual"),
        (torch.float32, RAW, RAW, "quantize_mxfp8_dual"),
        (torch.bfloat16, SHUFFLED, RAW, "quantize_mxfp8_dual"),
        (torch.bfloat16, RAW, SHUFFLED, "quantize_mxfp8_dual"),
    ],
)
def test_the_mxfp8_kernel(ran, dtype, row, col, want):
    x = torch.zeros(128, 256, dtype=dtype)
    quantize_fp8_with_trans(x, E4M3, **MX, scaling_recipe=row, scaling_recipe_for_trans=col)
    assert ran == [want]


@pytest.mark.parametrize(
    "dtype, shape, row, col, want",
    [
        (torch.bfloat16, (128, 256), RAW, TILES, "flydsl_mxfp4_dual"),
        (torch.bfloat16, (128, 256), SR, RAW, "flydsl_mxfp4_dual"),
        (torch.float16, (128, 256), RAW, RAW, "quantize_mxfp4_dual"),
        (torch.bfloat16, (100, 256), RAW, RAW, "quantize_mxfp4_dual"),
        (torch.bfloat16, (128, 256), SHUFFLED, RAW, "quantize_mxfp4_dual"),
    ],
)
def test_the_mxfp4_kernel(ran, dtype, shape, row, col, want):
    x = torch.zeros(shape, dtype=dtype)
    quantize_fp4_with_trans(x, E2M1, **MX, scaling_recipe=row, scaling_recipe_for_trans=col)
    assert ran == [want]


@pytest.mark.parametrize("name", ["mxfp8", "mxfp4"])
def test_compile_traces_a_flydsl_launch_as_one_op(gfx950, name):
    """A FlyDSL kernel is launched from Python: the traced graph holds the registered operator in its place, and its
    outputs have the shapes of the eager call. The graph is not run."""
    if hasattr(opaque_object, "MemberType") and not opaque_object.get_member_type(ScalingRecipe, "use_sr"):
        pytest.skip(
            "this torch traces no recipe: it wants the fields registered (register_opaque_type(members=...))"
        )
    graphs = []

    def record(module, inputs):
        graphs.append(module)
        outputs = module.graph.output_node().args[0]
        return lambda *args: tuple(torch.empty(o.meta["example_value"].shape) for o in outputs)

    def quantize(x):
        if name == "mxfp8":
            return quantize_fp8_with_trans(x, E4M3, **MX)
        return quantize_fp4_with_trans(x, E2M1, **MX)

    torch._dynamo.reset()
    x = torch.zeros(128, 384, dtype=torch.bfloat16, device="cuda" if torch.cuda.is_available() else "meta")
    out = torch.compile(quantize, backend=record, fullgraph=True)(x)
    targets = [str(n.target) for n in graphs[0].graph.nodes if n.op == "call_function"]
    assert f"primus_turbo.quantize_{name}_dual_flydsl_impl.default" in targets
    assert not [t for t in targets if "cpp_extension" in t]
    codes = {"mxfp8": [(128, 384), (384, 128)], "mxfp4": [(128, 192), (384, 64)]}[name]
    assert [tuple(t.shape) for t in out] == [codes[0], (128, 12), codes[1], (384, 4)]


def test_blockwise_weight_runs_on_hip_for_blocks_of_128(monkeypatch):
    calls = []
    native = lambda w, dtype, block_size: calls.append(block_size) or ("codes", "scales")  # noqa: E731
    monkeypatch.setattr(
        torch.ops.primus_turbo_cpp_extension, "quantize_fp8_blockwise_for_weight", native, raising=False
    )

    class Triton:
        def __getitem__(self, grid):
            return lambda *args: calls.append(("triton", grid))

    monkeypatch.setattr(dispatch, "quant_fp8_blockwise_for_weight_kernel", Triton())
    w = torch.zeros(256, 384)
    assert dispatch.quant_fp8_blockwise_for_weight(w, E4M3, 128) == ("codes", "scales")
    codes, scales = dispatch.quant_fp8_blockwise_for_weight(w, E4M3, 64)
    assert calls == [128, ("triton", (1, 4, 6))]
    assert codes.shape == (256, 384) and scales.shape == (4, 6)
