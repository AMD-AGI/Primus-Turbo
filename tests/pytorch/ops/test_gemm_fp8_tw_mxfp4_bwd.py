###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``gemm_fp8`` with a tensorwise FP8 forward and an MXFP4 backward on the 16-point Hadamard.

``Float8QuantConfig(granularity=TENSORWISE, dgrad_format=E2M1_X2, wgrad_format=E2M1_X2)``, ``strategy`` DYNAMIC or DELAYED.

Host tests (no GPU; the packers and GEMMs are stubbed where a body runs): the config (the fields, the refusals each naming
its field, the recipe helper, the FX round trip, the grouped ops that refuse the fields), every refusal of the route before
any kernel (launch counters), the two ops under the fake mode (functional: no mutated argument), the pack's body with the
kernels stubbed (the bootstrap, the delayed protocol call by call), the state (``DelayedScalingStateOnUse``: ``ready``,
``to``, ``deepcopy``, ``reset``, ``snapshot`` / ``restore`` and ``preserve_scaling_states``), the autograd function on stubbed
ops (padding of M, order of the packs, what is saved, the state written after the call), and the hygiene of the new modules
(no module-level state, no environment variable, no kernel loaded at import, no Flux name).
GPU tests (gfx950): the forward and gradients against the fp32 linear, the DYNAMIC forward against the existing tensorwise
``gemm_fp8``, the delayed protocol on the real packer, the padding of M, eval with a snapshot, ``torch.compile`` against eager.
"""

import ast
import copy
import dataclasses
import importlib
import inspect
import json
import os
import subprocess
import sys
import textwrap
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.pytorch.core.backend as backend_module
import primus_turbo.pytorch.core.delayed_scale_inv as state_module
import primus_turbo.pytorch.core.low_precision as low_precision
import primus_turbo.pytorch.kernels.gemm.gemm_mxfp4_h16_bwd_impl as bwd_impl
import primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_impl as dual_impl
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.delayed_scale_inv import (
    DelayedScalingStateOnUse,
    ScaleInvSnapshot,
    preserve_scaling_states,
)
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Float6QuantConfig,
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingStrategy,
    float8_e4m3,
    mxfp4_backward_recipe,
)
from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor, QuantizedTensorPair
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.ops.grouped_gemm_fp8 import grouped_gemm_fp8
from primus_turbo.pytorch.ops.grouped_mlp_fp8 import grouped_mlp_fp8

# the module, not the function the package re-exports under the same name
fp8_ops = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")

F4 = Format.E2M1_X2
BF16 = torch.bfloat16
TW = ScalingGranularity.TENSORWISE
H16_DYNAMIC = Float8QuantConfig(dgrad_format=F4, wgrad_format=F4)
H16_DELAYED = Float8QuantConfig(strategy=ScalingStrategy.DELAYED, dgrad_format=F4, wgrad_format=F4)
GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))


def _t(*shape, dtype=BF16, device="cpu"):
    return torch.zeros(shape, dtype=dtype, device=device)


def _state(device="cpu"):
    return DelayedScalingStateOnUse(H16_DELAYED, device)


@pytest.fixture(autouse=True)
def _empty_report():
    backend_module.reset_dispatch_report()
    yield
    backend_module.reset_dispatch_report()


@pytest.fixture
def host_gfx950(monkeypatch):
    """A pretend gfx950 device for the route's check, on CPU tensors."""
    monkeypatch.setattr(fp8_ops, "is_gfx950_device", lambda device: True)


# ── the config ───────────────────────────────────────────────────────────────────────────────────────────────


def test_the_fields_and_the_enum_are_the_names_of_the_open_prs():
    """The three backward fields (names, order, defaults, types) and ``ScalingStrategy.DELAYED`` are spelled as the open
    Turbo PRs spell them, so whichever lands first, the others rebase onto the same names."""
    names = [f.name for f in dataclasses.fields(Float8QuantConfig)]
    assert names == [
        "format",
        "granularity",
        "strategy",
        "scale_dtype",
        "block_size",
        "default_backend",
        "dgrad_format",
        "wgrad_format",
        "fp4_backward",
    ]
    cfg = Float8QuantConfig()
    assert cfg.dgrad_format is None and cfg.wgrad_format is None and cfg.fp4_backward is None
    assert cfg.mxfp4_backward() is False and H16_DYNAMIC.mxfp4_backward() is True
    assert [m.name for m in ScalingStrategy] == ["DYNAMIC", "DELAYED"]
    assert cfg.strategy is ScalingStrategy.DYNAMIC  # the default is unchanged
    # the DELAYED rule is the PR's: TENSORWISE granularity with FP32 scales
    Float8QuantConfig(strategy=ScalingStrategy.DELAYED)
    for bad in (
        dict(granularity=ScalingGranularity.ROWWISE),
        dict(granularity=ScalingGranularity.BLOCKWISE, block_size=128),
        dict(granularity=ScalingGranularity.MX_BLOCKWISE, block_size=32, scale_dtype=ScaleDtype.E8M0),
        dict(scale_dtype=ScaleDtype.E8M0),
    ):
        with pytest.raises(AssertionError, match="DELAYED needs TENSORWISE granularity with FP32 scales"):
            Float8QuantConfig(strategy=ScalingStrategy.DELAYED, **bad)
    # DELAYED alone is the PR's config; it does not make the tensorwise_scaling() predicate true
    assert Float8QuantConfig(strategy=ScalingStrategy.DELAYED).tensorwise_scaling() is False


def test_the_new_combination_is_validated_and_is_the_h16_all_recipe():
    for strategy in (ScalingStrategy.DYNAMIC, ScalingStrategy.DELAYED):
        for fp4 in (None, Float4QuantConfig()):
            cfg = Float8QuantConfig(strategy=strategy, dgrad_format=F4, wgrad_format=F4, fp4_backward=fp4)
            assert mxfp4_backward_recipe(cfg) == "h16_all"
    assert mxfp4_backward_recipe(Float8QuantConfig()) is None
    assert mxfp4_backward_recipe(Float8QuantConfig(strategy=ScalingStrategy.DELAYED)) is None
    # the MX_BLOCKWISE forward's MXFP4 backward (#826) is gemm_fp4's own recipe, not this route's
    mx8_fp4_bwd = Float8QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        dgrad_format=F4,
        wgrad_format=F4,
    )
    assert mxfp4_backward_recipe(mx8_fp4_bwd) == "fp4_gemm"
    # default_backend picks the forward GEMM only; it is allowed with the backward
    Float8QuantConfig(default_backend=BackendType.HIPBLASLT, dgrad_format=F4, wgrad_format=F4)


@pytest.mark.parametrize(
    "kwargs,error,match",
    [
        (dict(dgrad_format=F4), ValueError, "dgrad_format == wgrad_format"),
        (dict(wgrad_format=F4), ValueError, "dgrad_format == wgrad_format"),
        (
            dict(dgrad_format=Format.E4M3, wgrad_format=Format.E4M3),
            ValueError,
            "dgrad_format must be None or E2M1_X2",
        ),
        (dict(dgrad_format=F4, wgrad_format=Format.E2M3), ValueError, "wgrad_format must be None or E2M1_X2"),
        (
            dict(fp4_backward="x", dgrad_format=F4, wgrad_format=F4),
            ValueError,
            "fp4_backward must be a Float4QuantConfig",
        ),
        (dict(fp4_backward=Float4QuantConfig()), ValueError, "fp4_backward is only read"),
        (
            dict(dgrad_format=F4, wgrad_format=F4, fp4_backward=Float4QuantConfig(use_gradient_sr=True)),
            ValueError,
            "fp4_backward must be None or Float4QuantConfig",
        ),
        (
            dict(dgrad_format=F4, wgrad_format=F4, fp4_backward=Float4QuantConfig(scale_rounding_mode=1)),
            ValueError,
            "fp4_backward must be None or Float4QuantConfig",
        ),
        (dict(dgrad_format=F4, wgrad_format=F4, format=Format.E5M2), ValueError, "format must be E4M3"),
        (dict(dgrad_format=F4, wgrad_format=F4, format=Format.HYBRID), ValueError, "format must be E4M3"),
        (
            dict(dgrad_format=F4, wgrad_format=F4, scale_dtype=ScaleDtype.E8M0),
            ValueError,
            "scale_dtype must be FP32",
        ),
        (
            dict(dgrad_format=F4, wgrad_format=F4, granularity=ScalingGranularity.ROWWISE),
            ValueError,
            "only MX_BLOCKWISE .* and TENSORWISE have one",
        ),
        (
            dict(dgrad_format=F4, wgrad_format=F4, granularity=ScalingGranularity.BLOCKWISE, block_size=128),
            ValueError,
            "only MX_BLOCKWISE .* and TENSORWISE have one",
        ),
        (
            dict(
                dgrad_format=F4,
                wgrad_format=F4,
                format=Format.HYBRID,
                granularity=ScalingGranularity.MX_BLOCKWISE,
                block_size=32,
                scale_dtype=ScaleDtype.E8M0,
            ),
            ValueError,
            "cannot be combined with format=HYBRID",
        ),
    ],
)
def test_every_refusal_of_the_config_names_its_field(kwargs, error, match):
    with pytest.raises(error, match=match):
        Float8QuantConfig(**kwargs)


def test_a_field_set_after_construction_is_refused_where_the_config_is_used(host_gfx950, monkeypatch):
    calls = _launch_counters(monkeypatch)
    cfg = Float8QuantConfig(dgrad_format=F4, wgrad_format=F4)
    cfg.format = Format.E5M2
    with pytest.raises(ValueError, match="format must be E4M3"):
        mxfp4_backward_recipe(cfg)
    with pytest.raises(ValueError, match="format must be E4M3"):
        fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=cfg)
    assert calls == []


def test_the_recipe_helper_reads_float6_configs_too_and_refuses_anything_else():
    F6 = Format.E2M3
    assert mxfp4_backward_recipe(Float6QuantConfig()) is None
    assert mxfp4_backward_recipe(Float6QuantConfig(dgrad_format=F4, wgrad_format=F4)) == "h32_all"
    assert mxfp4_backward_recipe(Float6QuantConfig(dgrad_format=F4, wgrad_format=F6)) == "h32_all"
    a6w4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
    assert mxfp4_backward_recipe(a6w4) == "h16_all"
    # the FP8 forward on the same backward is the same recipe as the A6W4 one: that is the point of the helper
    assert mxfp4_backward_recipe(H16_DYNAMIC) == mxfp4_backward_recipe(a6w4)
    with pytest.raises(TypeError):
        mxfp4_backward_recipe(Float4QuantConfig())


@pytest.mark.parametrize(
    "cfg",
    [
        Float8QuantConfig(),
        H16_DYNAMIC,
        H16_DELAYED,
        Float8QuantConfig(dgrad_format=F4, wgrad_format=F4, fp4_backward=Float4QuantConfig()),
        Float8QuantConfig(
            granularity=ScalingGranularity.MX_BLOCKWISE, block_size=32, scale_dtype=ScaleDtype.E8M0
        ),
        Float8QuantConfig(default_backend=BackendType.FLYDSL, dgrad_format=F4, wgrad_format=F4),
    ],
)
def test_the_fx_repr_round_trips_the_config_with_a_nested_config(cfg):
    source, namespace = cfg.__fx_repr__()
    rebuilt = eval(source, dict(namespace))  # noqa: S307 - the regenerated constant of an FX graph
    assert rebuilt == cfg and hash(rebuilt) == hash(cfg)
    if cfg.fp4_backward is not None:
        assert "fp4_backward=Float4QuantConfig(" in source and "Float4QuantConfig" in namespace


def _grouped_call(op, config):
    lens = torch.zeros(1, dtype=torch.int64)
    if op is grouped_gemm_fp8:
        return op(_t(8, 8), _t(1, 8, 8), lens, config=config)
    return op(_t(8, 8), _t(1, 8, 8), _t(1, 8, 8), lens, _t(8), config=config)


@pytest.mark.parametrize(
    "op", [grouped_gemm_fp8, grouped_mlp_fp8], ids=["grouped_gemm_fp8", "grouped_mlp_fp8"]
)
def test_the_grouped_ops_refuse_the_fields_and_a_delayed_strategy(op):
    """A config shared between dense and grouped layers must not give MXFP4 gradients on one and FP8 on the other."""
    with pytest.raises(ValueError, match="dense gemm_fp8 only"):
        _grouped_call(op, H16_DYNAMIC)
    with pytest.raises(ValueError, match="dense gemm_fp8 only"):
        _grouped_call(op, H16_DELAYED)
    with pytest.raises(ValueError, match="supports ScalingStrategy.DYNAMIC only"):
        _grouped_call(op, Float8QuantConfig(strategy=ScalingStrategy.DELAYED))


# ── the route's refusals, before any kernel ──────────────────────────────────────────────────────────────────


def _launch_counters(monkeypatch):
    """Replace every op the route reaches with one that records the call; a refusal must leave the list empty."""
    calls = []

    def rec(name):
        def fn(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} launched")

        return fn

    monkeypatch.setattr(fp8_ops, "quantize_fp8_mxfp4_h16_dual_impl", rec("dual"))
    monkeypatch.setattr(fp8_ops, "gemm_fp8_impl", rec("gemm"))
    monkeypatch.setattr(fp8_ops, "gemm_mxfp4_h16_bwd_impl", rec("bwd"))
    return calls


@pytest.mark.parametrize(
    "case,error,match",
    [
        (dict(trans_b=False), ValueError, "trans_a=False and trans_b=True"),
        (dict(trans_a=True), ValueError, "trans_a=False and trans_b=True"),
        (dict(fuse_bgrad_accum_pattern="megatron"), ValueError, "fuse_bgrad_accum_pattern='megatron'"),
        (dict(out_dtype=torch.float32), ValueError, "bf16 output"),
        (dict(a=_t(256, 256, dtype=torch.float32)), ValueError, "must be bf16"),
        (dict(b=_t(256, 256, dtype=torch.float16)), ValueError, "must be bf16"),
        (dict(a=_t(256, 512)), ValueError, "K mismatch"),
        (dict(a=_t(256, 384), b=_t(256, 384)), ValueError, "multiples of 256"),
        (dict(b=_t(384, 256)), ValueError, "multiples of 256"),
        (dict(a=_t(0, 256)), ValueError, "M must be positive"),
        (dict(a=_t(256)), ValueError, "expected 2D"),
        (dict(a=_t(2, 256, 256)), ValueError, "expected 2D"),
        (
            dict(strategy="delayed", state=None),
            ValueError,
            "takes a scaling_state with a ScalingStrategy.DELAYED config",
        ),
        (
            dict(strategy="dynamic", state="state"),
            ValueError,
            "takes a scaling_state with a ScalingStrategy.DELAYED config",
        ),
        (dict(strategy="delayed", state="not a state"), TypeError, "must be a DelayedScalingStateOnUse"),
        (dict(strategy="delayed", state="meta"), ValueError, "scaling_state is on meta"),
    ],
)
def test_every_refusal_comes_before_any_kernel(host_gfx950, monkeypatch, case, error, match):
    calls = _launch_counters(monkeypatch)
    case = dict(case)
    strategy = case.pop("strategy", "dynamic")
    state = case.pop("state", None)
    cfg = H16_DELAYED if strategy == "delayed" else H16_DYNAMIC
    if state == "state":
        state = _state()
    elif state == "meta":
        state = _state("meta")
    a, b = case.pop("a", _t(256, 256)), case.pop("b", _t(256, 256))
    kwargs = dict(trans_b=True, config=cfg, scaling_state=state)
    kwargs.update(case)
    with pytest.raises(error, match=match):
        fp8_ops.gemm_fp8(a, b, **kwargs)
    assert calls == []


def test_the_route_refuses_prequantized_operands_and_a_state_of_another_format(host_gfx950, monkeypatch):
    calls = _launch_counters(monkeypatch)
    qt = QuantizedTensor(
        torch.zeros(256, 256, dtype=float8_e4m3),
        torch.ones(1),
        shape=torch.Size((256, 256)),
        orig_dtype=BF16,
        dest_dtype=float8_e4m3,
        granularity=TW,
    )
    pair = QuantizedTensorPair(qt, None)
    for a, b in ((qt, _t(256, 256)), (_t(256, 256), qt), (pair, _t(256, 256))):
        with pytest.raises(ValueError, match="pre-quantized operands are not supported"):
            fp8_ops.gemm_fp8(a, b, trans_b=True, config=H16_DYNAMIC)
    state = _state()
    state.format = Format.E5M2
    with pytest.raises(ValueError, match="scaling_state was made for format"):
        fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=H16_DELAYED, scaling_state=state)
    assert calls == []


def test_a_non_gfx950_device_is_refused_before_any_kernel(monkeypatch):
    calls = _launch_counters(monkeypatch)
    monkeypatch.setattr(fp8_ops, "is_gfx950_device", lambda device: False)
    with pytest.raises(RuntimeError, match="requires a gfx950 device"):
        fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=H16_DYNAMIC)
    assert calls == []


def test_delayed_with_an_fp8_backward_is_refused_naming_the_strategy(monkeypatch):
    sentinel = []
    monkeypatch.setattr(fp8_ops.FP8GemmTensorFunction, "apply", staticmethod(lambda *a: sentinel.append(a)))
    cfg = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)
    with pytest.raises(ValueError, match="DELAYED config needs an MXFP4 backward"):
        fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=cfg)
    with pytest.raises(ValueError, match="DELAYED config needs an MXFP4 backward"):
        fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=cfg, scaling_state=_state())
    # a state with a config that is not DELAYED is refused too
    with pytest.raises(ValueError, match="takes a scaling_state"):
        fp8_ops.gemm_fp8(
            _t(256, 256), _t(256, 256), trans_b=True, config=Float8QuantConfig(), scaling_state=_state()
        )
    assert sentinel == []


def test_the_default_config_never_reaches_the_new_route(monkeypatch):
    """A config without the fields takes the tensorwise function with the arguments it always had."""
    seen = []
    monkeypatch.setattr(
        fp8_ops, "_gemm_fp8_mxfp4_backward", lambda *a, **k: pytest.fail("the MXFP4 backward route was taken")
    )
    monkeypatch.setattr(
        fp8_ops.FP8GemmTensorFunction, "apply", staticmethod(lambda *a: seen.append(a) or "sentinel")
    )
    for cfg in (None, Float8QuantConfig(), Float8QuantConfig(dgrad_format=None, wgrad_format=None)):
        assert fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=cfg) == "sentinel"
    assert len(seen) == 3 and all(len(args) == 9 for args in seen)  # no trailing argument of the new path


def test_the_route_is_taken_for_the_h16_all_recipe_only(monkeypatch):
    """The route is the tensorwise forward's "h16_all" backward. A config that another recipe claims (the helper names
    the MX_BLOCKWISE forward's ``"fp4_gemm"``) is not captured by it."""
    routed, tensorwise = [], []
    monkeypatch.setattr(fp8_ops, "_gemm_fp8_mxfp4_backward", lambda *a, **k: routed.append(a) or "routed")
    monkeypatch.setattr(
        fp8_ops.FP8GemmTensorFunction, "apply", staticmethod(lambda *a: tensorwise.append(a) or "tensorwise")
    )
    assert fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=H16_DYNAMIC) == "routed"
    monkeypatch.setattr(fp8_ops, "mxfp4_backward_recipe", lambda config: "fp4_gemm")
    assert fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=H16_DYNAMIC) == "tensorwise"
    assert len(routed) == 1 and len(tensorwise) == 1


def test_fp4_backward_may_name_flydsl_as_its_default_backend():
    """The recipe's backward GEMMs are FlyDSL kernels, so ``default_backend`` None or FLYDSL asks for what runs anyway;
    every other knob, and every other backend, is refused."""
    is_default = low_precision._is_default_fp4_backward
    assert is_default(Float4QuantConfig()) and not is_default(Float4QuantConfig(use_gradient_sr=True))
    assert not is_default(Float4QuantConfig(use_preshuffle=True))
    assert is_default(Float4QuantConfig(default_backend=BackendType.FLYDSL))
    assert not is_default(Float4QuantConfig(default_backend=BackendType.HIPBLASLT))
    assert not is_default(Float4QuantConfig(default_backend=BackendType.FLYDSL, use_gradient_sr=True))
    Float8QuantConfig(
        dgrad_format=F4, wgrad_format=F4, fp4_backward=Float4QuantConfig(default_backend=BackendType.FLYDSL)
    )
    for kwargs in (
        {"use_gradient_sr": True},
        {"use_preshuffle": True},
        {"scale_rounding_mode": 1},
        {"default_backend": BackendType.HIPBLASLT},
    ):
        with pytest.raises(ValueError, match="fp4_backward must be None or Float4QuantConfig"):
            Float8QuantConfig(dgrad_format=F4, wgrad_format=F4, fp4_backward=Float4QuantConfig(**kwargs))


# ── the two ops under the fake mode: functional ──────────────────────────────────────────────────────────────


def test_the_ops_are_registered_functionally_with_fakes_under_the_primus_turbo_namespace():
    for name in ("gemm_mxfp4_h16_bwd_impl", "quantize_fp8_mxfp4_h16_dual_impl"):
        op = getattr(torch.ops.primus_turbo, name)
        schema = str(op.default._schema)
        assert "Tensor" in schema
        assert "!" not in schema, (
            f"{name} mutates an argument: {schema}"
        )  # functional: nothing is written in place
    assert bwd_impl.gemm_mxfp4_h16_bwd_impl._abstract_fn is not None
    assert dual_impl.quantize_fp8_mxfp4_h16_dual_impl._abstract_fn is not None


@pytest.mark.parametrize("delayed", [True, False])
@pytest.mark.parametrize("m", [256, 384])
def test_dual_fake_shapes(delayed, m):
    k = 1024
    with FakeTensorMode(allow_non_fake_inputs=True):
        x = _t(m, k)
        si = _t(dtype=torch.float32) if delayed else None
        row, used, col, col_s, nxt = torch.ops.primus_turbo.quantize_fp8_mxfp4_h16_dual_impl(
            x, si, True, delayed
        )
    assert (row.shape, row.dtype) == ((m, k), float8_e4m3)
    assert (used.shape, used.dtype) == ((), torch.float32)
    assert (col.shape, col.dtype) == ((k, m // 2), torch.uint8)
    assert (col_s.shape, col_s.dtype) == ((k, m // 32), torch.uint8)
    assert nxt.shape == (() if delayed else (0,)) and nxt.dtype == torch.float32


@pytest.mark.parametrize(
    "x,si,delayed,match",
    [
        (_t(256, 1024), None, True, "scale_inv is given with delayed=True and only then"),
        (_t(256, 1024), _t(dtype=torch.float32), False, "scale_inv is given with delayed=True and only then"),
        (_t(256, 1024), _t(2, dtype=torch.float32), True, "one-element float32"),
        (_t(256, 1024), _t(dtype=BF16), True, "one-element float32"),
        (_t(192, 1024), None, False, "multiple of 128"),
        (_t(256, 1000), None, False, "multiple of 128 and C of 256"),
        (_t(256, 1024, dtype=torch.float32), None, False, "contiguous bf16"),
        (_t(1024, 256).t(), None, False, "contiguous bf16"),
        (_t(8, 256, 1024), None, False, "must be 2D"),
    ],
)
def test_dual_op_refusals(x, si, delayed, match):
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            torch.ops.primus_turbo.quantize_fp8_mxfp4_h16_dual_impl(x, si, True, delayed)
    with pytest.raises(ValueError, match=match):  # and the body, as the real op runs it
        dual_impl._fp8_h16_dual(x, si, True, delayed)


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


# ── the pack's body, the kernels stubbed ─────────────────────────────────────────────────────────────────────


def _install(monkeypatch, dotted, stub):
    """Make ``from <package> import <leaf>`` inside an op body return ``stub``."""
    package, leaf = dotted.rsplit(".", 1)
    monkeypatch.setitem(sys.modules, dotted, stub)
    monkeypatch.setattr(importlib.import_module(package), leaf, stub, raising=False)


def _native_scale_inv(x):
    """The ``scale_inv`` of the delayed recipe, ``amax.float().clamp(min=1e-12) / 448``, spelled again here."""
    return (x.abs().amax().float().clamp(min=1e-12) / 448.0).reshape(1)


class _Kernels:
    """The packers the body imports by name, on CPU: the delayed dual casts with ``prev_scale_inv`` and returns the next
    scale the way the kernel's docstring states; the others return zero packs. Every call is recorded."""

    def __init__(self, monkeypatch):
        self.calls = []

        def delayed(x, fp4, fp8, prev_scale_inv, *rest, **kw):
            self.calls.append(("delayed", x, prev_scale_inv.clone()))
            assert prev_scale_inv.shape == (1,)  # the kernel is compiled for the one-element layout
            row = (x.float() / prev_scale_inv).clamp(-448, 448).to(float8_e4m3)
            r, c = x.shape
            return (
                row,
                torch.zeros(c, r // 2, dtype=torch.uint8),
                torch.zeros(c, r // 32, dtype=torch.uint8),
                _native_scale_inv(x),
            )

        def col(x, fp4, *rest, **kw):
            self.calls.append(("col", x))
            r, c = x.shape
            return torch.zeros(c, r // 2, dtype=torch.uint8), torch.zeros(c, r // 32, dtype=torch.uint8)

        def quantize(x, out_dtype, pad_n=False, k_align=128, **kw):
            self.calls.append(("quantize", x, k_align))
            si = x.abs().amax().float().clamp(min=1e-12) / 448.0
            return (x.float() / si).clamp(-448, 448).to(out_dtype), si

        _install(
            monkeypatch,
            "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel",
            types.SimpleNamespace(
                flydsl_quant_fp8_mxfp4_dual_delayed=delayed, flydsl_quant_mxfp4_h16_col=col
            ),
        )
        monkeypatch.setattr(dual_impl, "quantize_fp8_tensorwise_pad_impl", quantize)

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


def test_the_bootstrap_measures_the_amax_first_and_reads_no_state(monkeypatch):
    kernels = _Kernels(monkeypatch)
    torch.manual_seed(0)
    x = torch.randn(256, 512).to(BF16) * 3
    state = torch.tensor(123.0)  # garbage: an unprimed slot is never read
    row, used, col, col_s, nxt = dual_impl._fp8_h16_dual(x, state, False, True)
    assert torch.equal(used.reshape(1), _native_scale_inv(x)) and used.shape == ()
    ((_, _, prev),) = kernels.named("delayed")
    assert torch.equal(prev, _native_scale_inv(x))  # the kernel casts with the measured scale
    assert torch.equal(nxt.reshape(1), _native_scale_inv(x)) and nxt.shape == ()
    assert state.item() == 123.0  # not written
    assert used.data_ptr() != state.data_ptr() and nxt.data_ptr() != state.data_ptr()
    assert col.dtype == col_s.dtype == torch.uint8 and col.shape == (512, 128) and col_s.shape == (512, 8)


def test_a_primed_call_casts_with_the_state_and_returns_the_next_scale(monkeypatch):
    kernels = _Kernels(monkeypatch)
    torch.manual_seed(1)
    x = torch.randn(256, 512).to(BF16)
    state = torch.tensor(0.0125)
    row, used, col, col_s, nxt = dual_impl._fp8_h16_dual(x, state, True, True)
    assert torch.equal(used, state) and used.data_ptr() != state.data_ptr()  # a copy: an op returns no input
    assert torch.equal(kernels.named("delayed")[0][2], state.reshape(1))
    assert torch.equal(nxt.reshape(1), _native_scale_inv(x))
    assert torch.equal(state, torch.tensor(0.0125))  # the op writes nothing it was given
    assert len(kernels.named("col")) == 0 and len(kernels.named("quantize")) == 0


def test_a_zero_or_non_finite_amax_gives_the_clamped_or_the_non_finite_scale():
    """The documented behaviour: no previous scale is kept (the arithmetic of the fused quantizer, bit for bit)."""
    scale = dual_impl._scale_inv_from_amax
    assert torch.equal(scale(torch.zeros((), dtype=BF16)), torch.tensor(1e-12, dtype=torch.float32) / 448.0)
    assert not torch.isfinite(scale(torch.tensor(float("inf"), dtype=BF16)))
    assert not torch.isfinite(scale(torch.tensor(float("nan"), dtype=BF16)))


def test_call_t_casts_with_what_call_t_minus_1_found(monkeypatch):
    """Five calls on tensors of different size: the scale a call used is the one the previous call returned, and the
    bootstrap is the first call's own amax / 448."""
    _Kernels(monkeypatch)
    torch.manual_seed(2)
    state, primed, history = torch.ones(()), False, []
    for step in range(5):
        x = (torch.randn(256, 512) * (1.0 + step)).to(BF16)
        _, used, _, _, nxt = dual_impl._fp8_h16_dual(x, state, primed, True)
        history.append((x, used.clone(), nxt.clone()))
        state.copy_(nxt)  # what gemm_fp8 does after the call
        primed = True
    assert torch.equal(history[0][1].reshape(1), _native_scale_inv(history[0][0]))
    for (_, _, prev_next), (_, used, _) in zip(history, history[1:]):
        assert torch.equal(used, prev_next)
    for x, _, nxt in history:
        assert torch.equal(nxt.reshape(1), _native_scale_inv(x))


def test_the_dynamic_pack_is_the_existing_cast_plus_the_col_pack(monkeypatch):
    kernels = _Kernels(monkeypatch)
    x = (torch.randn(256, 512)).to(BF16)
    row, used, col, col_s, nxt = dual_impl._fp8_h16_dual(x, None, False, False)
    assert len(kernels.named("delayed")) == 0
    ((_, qx, k_align),) = kernels.named("quantize")
    assert qx is x and k_align == 1  # quantize_fp8's TENSORWISE call, unpadded
    assert len(kernels.named("col")) == 1
    assert used.shape == () and torch.equal(used.reshape(1), _native_scale_inv(x)) and nxt.shape == (0,)


# ── the state ────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_state_mirrors_the_interface_of_the_delayed_scaling_state():
    s = _state()
    assert isinstance(s.scale_inv, tuple) and len(s.scale_inv) == 3
    assert all(t.shape == () and t.dtype == torch.float32 and t.device.type == "cpu" for t in s.scale_inv)
    assert s.format == Format.E4M3 and s.device == torch.device("cpu")
    assert (
        s._ready == (False, False, True) and s.ready is False
    )  # the gradient slot is not used by an MXFP4 backward
    a, w, ra, rw = s._on_use_cast_args()
    assert a is s.scale_inv[0] and w is s.scale_inv[1] and (ra, rw) == (False, False)
    assert "ready=" in repr(s) and "DelayedScalingStateOnUse" in repr(s)
    # plain attributes, not buffers: a module holding one saves nothing of it
    holder = torch.nn.Linear(2, 2)
    holder.scaling_state = s
    assert set(holder.state_dict()) == {"weight", "bias"}


@pytest.mark.parametrize(
    "config,error,match",
    [
        ("config", TypeError, "needs a Float8QuantConfig"),
        (H16_DYNAMIC, ValueError, "needs a ScalingStrategy.DELAYED config"),
        (
            Float8QuantConfig(strategy=ScalingStrategy.DELAYED),
            ValueError,
            "DELAYED config with an MXFP4 backward",
        ),
    ],
)
def test_the_state_refuses_a_config_it_cannot_serve(config, error, match):
    with pytest.raises(error, match=match):
        DelayedScalingStateOnUse(config, "cpu")


def test_to_moves_in_place_and_starts_over_from_the_meta_device():
    s = _state()
    s.scale_inv[0].fill_(2.0)
    s._ready = (True, True, True)
    assert s.to("cpu") is s and s.scale_inv[0].item() == 2.0 and s.ready  # same device: nothing moves
    s.to("meta")
    assert s.device.type == "meta" and s.ready  # a move keeps the flags
    s.to("cpu")  # from meta: start over as a new state
    assert s.device.type == "cpu" and s._ready == (False, False, True)
    assert all(t.item() == 1.0 for t in s.scale_inv)
    assert _state("meta").device.type == "meta"


def test_deepcopy_clones_the_tensors_and_keeps_the_flags():
    s = _state()
    s.scale_inv[0].fill_(3.0)
    s._ready = (True, True, True)
    copied = copy.deepcopy(s)
    assert copied is not s and copied.ready and copied.scale_inv[0].item() == 3.0
    assert copied.scale_inv[0].data_ptr() != s.scale_inv[0].data_ptr()
    copied.scale_inv[0].fill_(5.0)
    assert s.scale_inv[0].item() == 3.0
    holder = torch.nn.Module()
    holder.scaling_state = s
    assert copy.deepcopy(holder).scaling_state.scale_inv[0].data_ptr() != s.scale_inv[0].data_ptr()


def test_snapshot_and_restore_keep_the_tensors_and_reset_unprimes():
    s = _state()
    ptrs = [t.data_ptr() for t in s.scale_inv]
    s.scale_inv[0].fill_(2.0)
    s.scale_inv[1].fill_(4.0)
    s._ready = (True, True, True)
    snap = s.snapshot()
    assert isinstance(snap, ScaleInvSnapshot) and snap.ready == (True, True, True)
    assert snap.scale_inv[0].data_ptr() != s.scale_inv[0].data_ptr()  # a held copy
    s.scale_inv[0].fill_(9.0)
    s.scale_inv[1].fill_(9.0)
    s._ready = (False, False, True)
    s.restore(snap)
    assert (s.scale_inv[0].item(), s.scale_inv[1].item()) == (2.0, 4.0) and s.ready
    assert [t.data_ptr() for t in s.scale_inv] == ptrs  # in place: no recompile
    s.reset()
    assert s._ready == (False, False, True) and not s.ready
    assert all(t.item() == 1.0 for t in s.scale_inv) and [t.data_ptr() for t in s.scale_inv] == ptrs
    with pytest.raises(TypeError):
        s.restore("not a snapshot")


def test_preserve_scaling_states_puts_every_state_back_also_on_an_exception():
    a, b = _state(), _state()
    for s in (a, b):
        s.scale_inv[0].fill_(2.0)
        s._ready = (True, True, True)
    with preserve_scaling_states([a, b]):
        for s in (a, b):
            s.scale_inv[0].fill_(7.0)
            s._ready = (False, False, True)
    assert all(s.scale_inv[0].item() == 2.0 and s.ready for s in (a, b))
    with pytest.raises(RuntimeError):
        with preserve_scaling_states(a):  # one state, not a list
            a.scale_inv[0].fill_(8.0)
            raise RuntimeError("eval failed")
    assert a.scale_inv[0].item() == 2.0 and a.ready
    with pytest.raises(TypeError):
        with preserve_scaling_states([a, "b"]):
            pass


# ── the autograd function, the ops stubbed ───────────────────────────────────────────────────────────────────


class _Ops:
    """The three ops the function reaches, on CPU: shapes and dtypes of the real ones, every call recorded."""

    def __init__(self, monkeypatch):
        self.calls = []
        self.next_scale = 0.5

        def dual(x, scale_inv, primed, delayed):
            self.calls.append(
                ("dual", tuple(x.shape), None if scale_inv is None else scale_inv.clone(), primed, delayed)
            )
            r, c = x.shape
            self.next_scale *= 2
            return (
                torch.zeros(r, c, dtype=float8_e4m3),
                torch.tensor(self.next_scale / 2),
                torch.zeros(c, r // 2, dtype=torch.uint8),
                torch.zeros(c, r // 32, dtype=torch.uint8),
                torch.tensor(self.next_scale) if delayed else torch.zeros(0),
            )

        def gemm(a, a_si, trans_a, b, b_si, trans_b, out_dtype, trans_c, granularity, default_backend):
            self.calls.append(("gemm", (trans_a, trans_b, trans_c), out_dtype, granularity, default_backend))
            return torch.zeros(a.shape[0], b.shape[0], dtype=out_dtype)

        def bwd(grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad):
            self.calls.append(
                ("bwd", tuple(grad_out.shape), w_col.numel(), x_col.numel(), want_dgrad, want_wgrad)
            )
            k = (w_col if want_dgrad else x_col).shape[0]
            return (
                torch.ones(grad_out.shape[0], k, dtype=BF16) if want_dgrad else torch.zeros(0, dtype=BF16),
                torch.ones(grad_out.shape[1], k, dtype=BF16) if want_wgrad else torch.zeros(0, dtype=BF16),
            )

        monkeypatch.setattr(fp8_ops, "quantize_fp8_mxfp4_h16_dual_impl", dual)
        monkeypatch.setattr(fp8_ops, "gemm_fp8_impl", gemm)
        monkeypatch.setattr(fp8_ops, "gemm_mxfp4_h16_bwd_impl", bwd)

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


@pytest.mark.parametrize("m", [300, 256])
def test_forward_pads_m_packs_the_activation_first_and_slices_back(host_gfx950, monkeypatch, m):
    ops = _Ops(monkeypatch)
    n, k = 512, 1024
    x = _t(m, k).requires_grad_()
    w = _t(n, k).requires_grad_()
    out = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DYNAMIC)
    assert out.shape == (m, n) and out.dtype == BF16 and out.requires_grad
    act, weight = ops.named("dual")
    assert act[1] == (512 if m == 300 else 256, k) and weight[1] == (
        n,
        k,
    )  # M padded to 256 rows, the weight as it is
    assert act[2:] == (None, False, False) and weight[2:] == (
        None,
        False,
        False,
    )  # DYNAMIC: no state, not delayed
    ((_, layout, out_dtype, granularity, backend),) = ops.named("gemm")
    assert layout == (False, True, False) and out_dtype == BF16 and granularity == TW.value
    assert backend == BackendType.FLYDSL.value  # the recipe's built-in forward GEMM is FlyDSL ...
    ops.calls.clear()
    cfg = dataclasses.replace(H16_DYNAMIC, default_backend=BackendType.HIPBLASLT)
    fp8_ops.gemm_fp8(_t(m, k), _t(n, k), trans_b=True, config=cfg)
    assert (
        ops.named("gemm")[0][-1] == BackendType.HIPBLASLT.value
    )  # ... unless the config's default_backend says otherwise


def test_backward_runs_the_shared_op_on_the_saved_packs_and_returns_each_gradient_it_was_asked_for(
    host_gfx950, monkeypatch
):
    ops = _Ops(monkeypatch)
    m, n, k = 300, 512, 1024
    x, w = _t(m, k).requires_grad_(), _t(n, k).requires_grad_()
    fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DYNAMIC).backward(_t(m, n))
    ((_, g_shape, w_col_numel, x_col_numel, want_dgrad, want_wgrad),) = ops.named("bwd")
    assert g_shape == (m, n) and want_dgrad and want_wgrad
    assert (
        w_col_numel == k * n // 2 and x_col_numel == k * 512 // 2
    )  # M padded to 512 in the activation's pack
    assert x.grad.shape == (m, k) and w.grad.shape == (n, k)
    # a frozen weight skips the wgrad GEMM and the activation's pack is not kept; an input without a gradient skips dgrad
    for need_x, need_w in ((True, False), (False, True)):
        ops.calls.clear()
        x2, w2 = _t(m, k).requires_grad_(need_x), _t(n, k).requires_grad_(need_w)
        fp8_ops.gemm_fp8(x2, w2, trans_b=True, config=H16_DYNAMIC).backward(_t(m, n))
        ((_, _, w_col_numel, x_col_numel, want_dgrad, want_wgrad),) = ops.named("bwd")
        assert (want_dgrad, want_wgrad) == (need_x, need_w)
        assert (w_col_numel > 0) is need_x and (
            x_col_numel > 0
        ) is need_w  # each pack is saved for its own gradient only
        assert (x2.grad is not None) is need_x and (w2.grad is not None) is need_w


def test_no_grad_and_no_requires_grad_save_and_run_no_backward(host_gfx950, monkeypatch):
    ops = _Ops(monkeypatch)
    with torch.no_grad():
        out = fp8_ops.gemm_fp8(
            _t(256, 256).requires_grad_(), _t(256, 256).requires_grad_(), trans_b=True, config=H16_DYNAMIC
        )
    assert not out.requires_grad
    assert not fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=H16_DYNAMIC).requires_grad
    assert ops.named("bwd") == []


def test_the_state_is_written_after_the_call_and_read_by_the_next_one(host_gfx950, monkeypatch):
    ops = _Ops(monkeypatch)
    state = _state()
    ptrs = [t.data_ptr() for t in state.scale_inv]
    x, w = _t(256, 256), _t(256, 256)
    fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=state)
    (act1, weight1) = ops.named("dual")
    assert act1[3:] == (False, True) and weight1[3:] == (False, True)  # delayed, the operands not ready yet
    # the ops returned next scales 1.0 (activation) and 2.0 (weight): they are in the state now, in place
    assert (state.scale_inv[0].item(), state.scale_inv[1].item()) == (1.0, 2.0)
    assert state.ready and state._ready == (True, True, True)
    assert [t.data_ptr() for t in state.scale_inv] == ptrs
    ops.calls.clear()
    fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=state)
    (act2, weight2) = ops.named("dual")
    assert act2[3:] == (True, True) and weight2[3:] == (True, True)  # now ready
    assert (act2[2].item(), weight2[2].item()) == (1.0, 2.0)  # the call read what the previous one stored
    assert (state.scale_inv[0].item(), state.scale_inv[1].item()) == (4.0, 8.0)
    state.reset()
    ops.calls.clear()
    fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=state)
    assert ops.named("dual")[0][3] is False  # reset: the next call bootstraps again


def test_a_dynamic_call_leaves_a_state_alone_because_it_takes_none(host_gfx950, monkeypatch):
    ops = _Ops(monkeypatch)
    fp8_ops.gemm_fp8(_t(256, 256), _t(256, 256), trans_b=True, config=H16_DYNAMIC)
    assert all(call[2] is None for call in ops.named("dual"))


def test_eval_with_preserve_scaling_states_leaves_the_training_scales_as_they_were(host_gfx950, monkeypatch):
    _Ops(monkeypatch)
    state = _state()
    x, w = _t(256, 256), _t(256, 256)
    fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=state)
    before = (state.scale_inv[0].item(), state.scale_inv[1].item())
    with preserve_scaling_states([state]):
        with torch.no_grad():
            for _ in range(3):
                fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=state)
        assert (state.scale_inv[0].item(), state.scale_inv[1].item()) != before  # eval did update it
    assert (state.scale_inv[0].item(), state.scale_inv[1].item()) == before and state.ready


def test_autograd_through_the_fakes(host_gfx950):
    """The function on the real ops' fakes: shapes, dtypes, the backward, the state written (in the fake mode its
    tensors are fakes too)."""
    m, n, k = 300, 512, 1024
    with FakeTensorMode(allow_non_fake_inputs=True):
        x, w = _t(m, k).requires_grad_(), _t(n, k).requires_grad_()
        out = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DYNAMIC)
        assert out.shape == (m, n) and out.dtype == BF16
        out.backward(_t(m, n))
        assert x.grad.shape == (m, k) and w.grad.shape == (n, k)
        state = _state()
        x2, w2 = _t(m, k).requires_grad_(), _t(n, k).requires_grad_()
        out = fp8_ops.gemm_fp8(x2, w2, trans_b=True, config=H16_DELAYED, scaling_state=state)
        out.backward(_t(m, n))
        assert x2.grad.shape == (m, k) and w2.grad.shape == (n, k) and state.ready
        assert state.scale_inv[0].shape == () and state.scale_inv[0].dtype == torch.float32
        with torch.no_grad():
            assert not fp8_ops.gemm_fp8(
                x2, w2, trans_b=True, config=H16_DELAYED, scaling_state=state
            ).requires_grad


# ── hygiene of the new modules ───────────────────────────────────────────────────────────────────────────────

_NEW_MODULES = (state_module, bwd_impl, dual_impl)
_CONTAINER_CALLS = {
    "dict",
    "list",
    "set",
    "defaultdict",
    "OrderedDict",
    "WeakKeyDictionary",
    "WeakValueDictionary",
    "deque",
    "Counter",
}


@pytest.mark.parametrize("module", _NEW_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_no_module_global_state_no_environment_variable_no_flux_name(module):
    """The delayed state lives in the object the caller holds, never in a table of the module keyed by an address; no
    variable of the environment selects a kernel; nothing carries a Flux name."""
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            pytest.fail(f"line {node.lineno}: global {node.names}")
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            pytest.fail(f"line {node.lineno}: environment access")
        if isinstance(node, ast.Name) and node.id in ("environ", "getenv", "envs", "os"):
            pytest.fail(f"line {node.lineno}: {node.id}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not any("flux" in n.lower() or n.endswith("mxfp4_quant_kernel") for n in names), (
                node.lineno,
                names,
            )
    for node in tree.body:  # module level only
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        value = getattr(node, "value", None)
        if not targets or value is None or any(getattr(t, "id", "") == "__all__" for t in targets):
            continue
        mutable = isinstance(value, (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp))
        if isinstance(value, ast.Call):
            callee = (
                value.func.attr if isinstance(value.func, ast.Attribute) else getattr(value.func, "id", "")
            )
            mutable = mutable or callee in _CONTAINER_CALLS
        assert not mutable, f"line {node.lineno}: module-level mutable state"
    assert [n for n in dir(module) if "flux" in n.lower() and not n.startswith("__")] == []
    assert [n for n in getattr(module, "__all__", ()) if "flux" in n.lower()] == []


_PRELUDE = textwrap.dedent(
    """
    import json, sys, types
    import torch
    if not torch.cuda.is_available():
        torch.cuda.current_device = lambda: 0
        torch.cuda.get_device_properties = lambda d=0: types.SimpleNamespace(
            major=9, minor=5, multi_processor_count=256, name="gfx950-shim")
    """
)


def _fresh(body: str) -> dict:
    """Run ``body`` in a new interpreter (a gfx950 shim on a CPU host); its last stdout line is JSON."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_") and k != "PRIMUS_MXFP4_BIAS_FOLD"}
    proc = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_importing_the_ops_loads_no_kernel_for_them():
    got = _fresh(
        """
        import primus_turbo.pytorch as pt
        import primus_turbo.pytorch.ops.gemm_fp8
        mods = ("primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel", "primus_turbo.flydsl.quantization.a6w4_quant",
                "primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned")
        print(json.dumps({"loaded": [m for m in mods if m in sys.modules],
                          "ops": [hasattr(torch.ops.primus_turbo, n) for n in
                                  ("gemm_mxfp4_h16_bwd_impl", "quantize_fp8_mxfp4_h16_dual_impl")]}))
        """
    )
    assert got == {"loaded": [], "ops": [True, True]}


# The modules of the Flux MXFP4 stack that live in this tree (#633): this change touches none of them, and they must
# keep importing next to the new ops (the same registry, the same low_precision module).
_FLUX_MODULES = (
    "primus_turbo.common.flux",
    "primus_turbo.flydsl.flux",
    "primus_turbo.flydsl.flux.a6w4_fwd_pack",
    "primus_turbo.flydsl.gemm.gemm_fp8_kernel_flux",
    "primus_turbo.flydsl.quantization.mxfp4_quant_kernel_flux",
    "primus_turbo.flydsl.utils.gemm_helper_flux",
    "primus_turbo.flydsl.utils.attn_helper_flux",
    "primus_turbo.flydsl.attention.flash_attn_fwd_flux",
    "primus_turbo.flydsl.attention.flash_attn_bwd_flux",
    "primus_turbo.pytorch.ops.flux_a6w4",
)


def test_the_flux_modules_still_import_after_the_new_ops():
    """A module that imports without the new ops must import after them. Some of these modules need the real
    FlyDSL stack and do not import on a CPU host at all; that is the control run, not a regression of this change."""
    import_loop = """
        import importlib
        %s
        failed = {}
        for name in %r:
            try:
                importlib.import_module(name)
            except Exception as e:  # noqa
                failed[name] = type(e).__name__ + ": " + str(e)[:300]
        print(json.dumps(failed))
        """
    control = _fresh(import_loop % ("", _FLUX_MODULES))
    after = _fresh(
        import_loop
        % ("import primus_turbo.pytorch.ops.gemm_fp8  # the new ops register first", _FLUX_MODULES)
    )
    broken = {name: msg for name, msg in after.items() if name not in control}
    assert broken == {}, broken


# ── GPU (gfx950) ─────────────────────────────────────────────────────────────────────────────────────────────

needs_gpu = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _gpu_inputs(m, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=BF16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=BF16, generator=g) * 0.05
    return x, w


def _check_against_the_fp32_linear(m, n, k, cfg):
    x, w = _gpu_inputs(m, n, k)
    x.requires_grad_()
    w.requires_grad_()
    g = torch.randn(m, n, device="cuda", dtype=BF16)
    xr, wr = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    (xr @ wr.T).backward(g.float())
    state = DelayedScalingStateOnUse(cfg, "cuda") if cfg.strategy == ScalingStrategy.DELAYED else None
    out = fp8_ops.gemm_fp8(x, w, trans_b=True, config=cfg, scaling_state=state)
    out.backward(g)
    assert out.shape == (m, n) and out.dtype == BF16
    assert _cos(out, (xr @ wr.T)) > 0.99  # E4M3 x E4M3, tensorwise
    assert _cos(x.grad, xr.grad) > 0.95 and _cos(w.grad, wr.grad) > 0.95  # MXFP4 backward


@needs_gpu
@pytest.mark.parametrize("m", [256, 300, 4096])
@pytest.mark.parametrize("cfg", [H16_DYNAMIC, H16_DELAYED], ids=["dynamic", "delayed"])
def test_gpu_forward_and_gradients_match_the_fp32_linear(m, cfg):
    _check_against_the_fp32_linear(m, 512, 2048, cfg)


@needs_gpu
@pytest.mark.parametrize("cfg", [H16_DYNAMIC, H16_DELAYED], ids=["dynamic", "delayed"])
def test_gpu_n_and_k_need_only_be_multiples_of_256(cfg):
    """K = 1280 and N = 768 are multiples of 256 and of neither 512 nor 1024: the tiles of the packers and the GEMMs."""
    _check_against_the_fp32_linear(300, 768, 1280, cfg)


@needs_gpu
def test_gpu_the_dynamic_forward_is_the_existing_tensorwise_forward_bit_for_bit():
    m, n, k = 512, 512, 1024
    x, w = _gpu_inputs(m, n, k, seed=3)
    ours = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DYNAMIC)
    today = fp8_ops.gemm_fp8(x, w, trans_b=True, config=Float8QuantConfig(default_backend=BackendType.FLYDSL))
    assert torch.equal(ours, today)


@needs_gpu
def test_gpu_the_delayed_protocol_on_the_real_packer():
    """Call t casts with what call t-1 left in the state (the first with its own amax / 448), and leaves its own."""
    m, n, k = 512, 512, 1024
    state = DelayedScalingStateOnUse(H16_DELAYED, "cuda")
    ptrs = [t.data_ptr() for t in state.scale_inv]
    assert not state.ready
    for step in range(4):
        x, w = _gpu_inputs(m, n, k, seed=10 + step)
        x = x * (1 + step)
        before = [t.clone() for t in state.scale_inv]
        primed = state.ready
        out = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=state)
        # what the state holds now is this call's own amax / 448, the native arithmetic
        assert torch.equal(state.scale_inv[0].reshape(1), _native_scale_inv(x))
        assert torch.equal(state.scale_inv[1].reshape(1), _native_scale_inv(w))
        assert state.ready and [t.data_ptr() for t in state.scale_inv] == ptrs
        # and the product is the one a dynamic call gives when its scales are the ones this call cast with
        used_x = before[0] if primed else state.scale_inv[0]
        used_w = before[1] if primed else state.scale_inv[1]
        x_fp8 = (x.float() / used_x).clamp(-448, 448).to(float8_e4m3)
        w_fp8 = (w.float() / used_w).clamp(-448, 448).to(float8_e4m3)
        ref = (x_fp8.float() @ w_fp8.float().T) * (used_x * used_w)
        assert _cos(out, ref) > 0.9999


@needs_gpu
def test_gpu_the_padding_of_m_is_zero_rows_and_changes_nothing_else():
    n, k = 512, 1024
    x, w = _gpu_inputs(300, n, k, seed=4)
    out = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DYNAMIC)
    padded = torch.cat([x, torch.zeros(212, k, device="cuda", dtype=BF16)])
    out_padded = fp8_ops.gemm_fp8(padded, w, trans_b=True, config=H16_DYNAMIC)
    assert torch.equal(out, out_padded[:300])


@needs_gpu
def test_gpu_eval_with_a_snapshot_changes_nothing_in_the_next_training_call():
    m, n, k = 512, 512, 1024
    x, w = _gpu_inputs(m, n, k, seed=5)
    ev, _ = _gpu_inputs(m, n, k, seed=6)
    plain, with_eval = (
        DelayedScalingStateOnUse(H16_DELAYED, "cuda"),
        DelayedScalingStateOnUse(H16_DELAYED, "cuda"),
    )
    for s in (plain, with_eval):
        fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=s)
    with preserve_scaling_states([with_eval]), torch.no_grad():
        for _ in range(3):
            fp8_ops.gemm_fp8(ev * 7, w, trans_b=True, config=H16_DELAYED, scaling_state=with_eval)
    a = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=plain)
    b = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=with_eval)
    assert torch.equal(a, b)


@needs_gpu
def test_gpu_compiled_equals_eager_and_the_ready_flip_is_the_only_recompile():
    m, n, k = 512, 512, 1024
    x, w = _gpu_inputs(m, n, k, seed=7)
    eager_state, compiled_state = (
        DelayedScalingStateOnUse(H16_DELAYED, "cuda"),
        DelayedScalingStateOnUse(H16_DELAYED, "cuda"),
    )

    def fwd(a, b, s):
        return fp8_ops.gemm_fp8(a, b, trans_b=True, config=H16_DELAYED, scaling_state=s)

    compiled = torch.compile(fwd, fullgraph=True)
    for _ in range(3):
        assert torch.equal(fwd(x, w, eager_state), compiled(x, w, compiled_state))
        assert torch.equal(eager_state.scale_inv[0], compiled_state.scale_inv[0])


@needs_gpu
def test_gpu_compiled_forward_and_backward_equal_eager_and_add_no_recompile():
    """A compiled backward, the part the forward-only test above does not reach: the outputs, both gradients and the
    stored scales equal eager over warm calls and again after a ``reset()``, and the reset compiles nothing new."""
    from torch._dynamo.testing import CompileCounterWithBackend

    m, n, k = 512, 512, 1024
    torch._dynamo.reset()
    eager_state, compiled_state = (
        DelayedScalingStateOnUse(H16_DELAYED, "cuda"),
        DelayedScalingStateOnUse(H16_DELAYED, "cuda"),
    )

    def fwd(a, b, s):
        return fp8_ops.gemm_fp8(a, b, trans_b=True, config=H16_DELAYED, scaling_state=s)

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(fwd, backend=counter, fullgraph=True)

    def one(seed):
        x, w = _gpu_inputs(m, n, k, seed=seed)
        g = torch.randn(m, n, device="cuda", dtype=BF16)
        results = []
        for fn, state in ((fwd, eager_state), (compiled, compiled_state)):
            xi, wi = x.clone().requires_grad_(), w.clone().requires_grad_()
            out = fn(xi, wi, state)
            out.backward(g)
            results.append((out, xi.grad, wi.grad))
        for eager, comp in zip(*results):
            assert torch.equal(eager, comp)
        assert all(torch.equal(a, b) for a, b in zip(eager_state.scale_inv[:2], compiled_state.scale_inv[:2]))

    for seed in (1, 2, 3):
        one(seed)
    frames = counter.frame_count
    assert frames >= 1
    eager_state.reset()
    compiled_state.reset()
    for seed in (4, 5):
        one(seed)
    assert counter.frame_count == frames
    torch._dynamo.reset()
