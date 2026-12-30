###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``Float6QuantConfig.fprop_weight_format``: the A6W4 forward of ``gemm_fp6``.

Host tests (no GPU; the packers and GEMMs are stubbed where a call is traced): the field and its refusals (each names its
field), the default being byte-equal to a config without the field, the plan's re-check and its dispatch-report row, the
two custom ops under the fake mode, the padding and operand order of their bodies, the autograd function, the ``gemm_fp6``
route (what it refuses, that the default never reaches it), the plan under ``torch.compile``, and the import hygiene of the
new module (no kernel loaded, no environment variable, no public ``gemm_a6w4`` / ``quantize_mxfp4_h16``, no Flux name).
GPU tests (gfx950): the forward, dgrad, wgrad and bias gradient against an fp32 reference of the unquantized linear, the
zero padding of M, the route against the ops, ``torch.compile`` against eager, and the backward GEMMs against
``primus_turbo::gemm_fp4_impl``.
"""

import ast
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

import primus_turbo.common.envs as envs
import primus_turbo.pytorch.core.backend as backend_module
import primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl as impl
from primus_turbo.pytorch.core.backend import (
    BackendEntry,
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_FPROP_WEIGHT_FORMATS,
    Float6QuantConfig,
    Format,
    ScalingGranularity,
    mxfp6_fprop_is_a6w4,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as plan_impl

# the module, not the function the package re-exports under the same name
fp6_ops = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp6")

F6, F4 = Format.E2M3, Format.E2M1_X2
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
BF16 = torch.bfloat16
GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))


def _t(*shape, dtype=BF16, device="cpu"):
    return torch.zeros(shape, dtype=dtype, device=device)


@pytest.fixture(autouse=True)
def _empty_report():
    backend_module.reset_dispatch_report()
    yield
    backend_module.reset_dispatch_report()


@pytest.fixture
def host_gfx950(monkeypatch):
    """A pretend gfx950 device for the route's check, on CPU tensors."""
    monkeypatch.setattr(fp6_ops, "is_gfx950_device", lambda device: True)


def _plan_rows():
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in backend_module.dispatch_report()
        if r["dispatcher"] == "MXFP6PlanReport"
    }


# ── the field ────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_field_is_appended_and_defaults_to_the_a6w6_forward():
    names = [f.name for f in dataclasses.fields(Float6QuantConfig)]
    assert names[-1] == "fprop_weight_format" and names.count("fprop_weight_format") == 1
    assert names[:-1] == [
        "format",
        "granularity",
        "strategy",
        "scale_dtype",
        "block_size",
        "dgrad_format",
        "wgrad_format",
        "operand_layout",
        "default_backend",
    ]
    cfg = Float6QuantConfig()
    assert cfg.fprop_weight_format is F6 and cfg.format is F6
    assert MXFP6_FPROP_WEIGHT_FORMATS == (F6, F4)
    # the default spelled out is the same config
    spelled = Float6QuantConfig(fprop_weight_format=F6)
    assert spelled == cfg and hash(spelled) == hash(cfg)
    assert mxfp6_fprop_is_a6w4(cfg) is False and mxfp6_fprop_is_a6w4(A6W4) is True


def test_no_second_field_and_no_recipe_method():
    """One field names the recipe: the Hadamard size is implied, there is no ``fprop_format``, no ``rotation`` /
    ``hadamard_size`` and no ``fprop_recipe()``."""
    cfg = Float6QuantConfig()
    for gone in ("fprop_format", "hadamard_size", "rotation", "fprop_recipe"):
        assert not hasattr(cfg, gone), gone
    with pytest.raises(TypeError):
        Float6QuantConfig(hadamard_size=16)


@pytest.mark.parametrize("cfg", [Float6QuantConfig(), A6W4], ids=["a6w6", "a6w4"])
def test_both_recipes_hash_compare_and_round_trip_through_the_fx_codegen(cfg):
    assert cfg == dataclasses.replace(cfg) and hash(cfg) == hash(dataclasses.replace(cfg))
    text, globals_ = cfg.__fx_repr__()
    assert eval(text, globals_) == cfg  # noqa: S307 - the FX codegen round trip of an opaque value
    assert len({Float6QuantConfig(), A6W4}) == 2


@pytest.mark.parametrize("value", [Format.E4M3, Format.E5M2, "E2M1_X2", None, 4])
def test_a_value_outside_the_two_formats_raises_naming_the_field(value):
    with pytest.raises(ValueError, match="fprop_weight_format must be E2M3 or E2M1_X2"):
        Float6QuantConfig(fprop_weight_format=value, dgrad_format=F4, wgrad_format=F4)


@pytest.mark.parametrize(
    "kwargs,field",
    [
        # the backward of the A6W4 forward is MXFP4: the backward field that is not names itself
        (dict(), "dgrad_format"),
        (dict(dgrad_format=F4), "wgrad_format"),
        (dict(wgrad_format=F4), "dgrad_format"),
        (dict(dgrad_format=F4, wgrad_format=F6), "wgrad_format"),
        (dict(dgrad_format=F6, wgrad_format=F4), "dgrad_format"),
        # one A6W4 layout, one FlyDSL kernel
        (dict(dgrad_format=F4, wgrad_format=F4, operand_layout="aiter"), "operand_layout"),
        (dict(dgrad_format=F4, wgrad_format=F4, operand_layout="tilescale"), "operand_layout"),
        (
            dict(dgrad_format=F4, wgrad_format=F4, default_backend=BackendType.FLYDSL_HYBRID),
            "default_backend",
        ),
        (dict(dgrad_format=F4, wgrad_format=F4, default_backend=BackendType.AITER), "default_backend"),
    ],
)
def test_the_refused_a6w4_combinations_name_their_field(kwargs, field):
    with pytest.raises(ValueError) as exc:
        Float6QuantConfig(fprop_weight_format=F4, **kwargs)
    assert field in str(exc.value) and "A6W4" in str(exc.value), str(exc.value)


@pytest.mark.parametrize("backend", [None, BackendType.FLYDSL])
def test_the_supported_a6w4_configs_are_accepted(backend):
    cfg = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4, default_backend=backend)
    assert mxfp6_fprop_is_a6w4(cfg)


def test_the_a6w6_default_constrains_no_other_field():
    """The old validation is untouched: every A6W6 combination that was valid still is (the layout, the backends, MXFP4
    backward formats)."""
    for kwargs in (
        dict(operand_layout="aiter"),
        dict(operand_layout="tilescale", default_backend=BackendType.FLYDSL_HYBRID),
        dict(default_backend=BackendType.AITER),
        dict(dgrad_format=F4),
        dict(wgrad_format=F4),
    ):
        assert Float6QuantConfig(**kwargs).fprop_weight_format is F6


def test_a_field_set_after_construction_is_refused_where_it_is_used(host_gfx950):
    """A config is a plain dataclass: ``__post_init__`` cannot see an assignment, so the plan and the route check again."""
    cfg = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
    cfg.operand_layout = "aiter"
    for call in (
        lambda: plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=cfg),
        lambda: plan_impl.mxfp6_linear_plan(8192, 3072, 3072, config=cfg),
        lambda: fp6_ops.gemm_fp6(_t(8, 1024), _t(256, 1024), trans_b=True, config=cfg),
    ):
        with pytest.raises(ValueError, match="operand_layout"):
            call()
    cfg = Float6QuantConfig()
    cfg.fprop_weight_format = F4  # the A6W6 config's MXFP6 backward is not the A6W4 recipe's MXFP4 one
    with pytest.raises(ValueError, match="dgrad_format"):
        fp6_ops.gemm_fp6(_t(8, 1024), _t(256, 1024), trans_b=True, config=cfg)
    cfg.fprop_weight_format = Format.E4M3
    with pytest.raises(ValueError, match="fprop_weight_format"):
        fp6_ops.gemm_fp6(_t(8, 1024), _t(256, 1024), trans_b=True, config=cfg)
    assert backend_module.dispatch_report() == []


# ── the plan and its row ─────────────────────────────────────────────────────────────────────────────────────


def test_the_a6w4_plan_adds_one_row_per_plan_and_the_default_adds_none():
    plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
    assert _plan_rows() == {("A6W4", "default"): 1}
    plan_impl.mxfp6_a6w4_plan(8192, 12288, 3072, config=A6W4)
    assert _plan_rows() == {("A6W4", "default"): 2}
    backend_module.reset_dispatch_report()
    # the default plan: no row, and the report is the one it always was
    plan_impl.mxfp6_linear_plan(8192, 3072, 3072, config=None)
    plan_impl.mxfp6_linear_plan(8192, 3072, 3072, config=Float6QuantConfig())
    plan_impl.mxfp6_linear_plan(8192, 3072, 3072, config=Float6QuantConfig(fprop_weight_format=F6))
    assert backend_module.dispatch_report() == []


def test_the_plan_rows_are_per_shape_with_the_report_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PRIMUS_TURBO_DISPATCH_REPORT", str(tmp_path / "unused.json"))
    envs.reset_cache("PRIMUS_TURBO_DISPATCH_REPORT")
    try:
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        plan_impl.mxfp6_a6w4_plan(8192, 12288, 3072, config=A6W4)
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        rows = {r["shape"]: r["calls"] for r in backend_module.dispatch_report(by_shape=True)}
        assert rows == {"(8192, 3072, 3072)": 2, "(8192, 12288, 3072)": 1}
    finally:
        monkeypatch.delenv("PRIMUS_TURBO_DISPATCH_REPORT")
        envs.reset_cache("PRIMUS_TURBO_DISPATCH_REPORT")


def test_the_a6w4_plan_refuses_the_a6w6_config_and_the_layout_plan_refuses_a6w4():
    with pytest.raises(ValueError, match="fprop_weight_format is .*E2M3"):
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=Float6QuantConfig())
    with pytest.raises(ValueError, match="fprop_weight_format=E2M1_X2.*A6W4"):
        plan_impl.mxfp6_linear_plan(8192, 3072, 3072, config=A6W4)
    assert backend_module.dispatch_report() == []


def test_the_plan_refuses_an_mxfp4_backend_setting_other_than_flydsl():
    """The backward GEMMs pin FlyDSL, so a setting for another MXFP4 backend is refused in the plan, not overridden."""
    GlobalBackendManager.reset()
    try:
        GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP4)
        with pytest.raises(ValueError, match="MXFP4 GEMM backend is set to HIPBLASLT.*FLYDSL"):
            plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        assert backend_module.dispatch_report() == []
        # FlyDSL itself, another precision's setting and no setting are fine
        GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP4)
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        GlobalBackendManager.reset()
        GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP8)
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        GlobalBackendManager.reset()
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
    finally:
        GlobalBackendManager.reset()


@pytest.mark.parametrize("backend", [BackendType.AITER, BackendType.FLYDSL_HYBRID])
def test_the_plan_refuses_an_explicit_mxfp6_backend_the_forward_cannot_honour(backend):
    """The A6W4 forward runs its own FlyDSL kernel and dispatches no MXFP6 backend: a pin for another one (``fp6:aiter``,
    ``fp6:flydsl_hybrid``) is refused, naming it, instead of being ignored."""
    GlobalBackendManager.reset()
    try:
        GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP6)
        with pytest.raises(
            ValueError, match=f"MXFP6 GEMM backend is set to {backend.name}.*{backend.name} would be ignored"
        ):
            plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        assert backend_module.dispatch_report() == []
        # FlyDSL (what the forward runs on), autotune on its own, another precision's pin and no pin are fine
        GlobalBackendManager.reset()
        GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP6)
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        GlobalBackendManager.reset()
        GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        GlobalBackendManager.reset()
        GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP8)
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
    finally:
        GlobalBackendManager.reset()


def test_the_plan_traces_without_a_graph_break_and_keeps_its_row():
    """``mxfp6_a6w4_plan`` runs in traced code: no graph break, and the row is recorded while tracing (once per trace)."""
    torch._dynamo.reset()

    def fn():
        plan_impl.mxfp6_a6w4_plan(8192, 3072, 3072, config=A6W4)
        return torch.zeros(1)

    torch.compile(fn, backend="eager", fullgraph=True)()
    assert _plan_rows() == {("A6W4", "default"): 1}
    torch._dynamo.reset()


@pytest.mark.parametrize("requires_grad", [False, True], ids=["no_grad_needed", "grad"])
def test_the_route_exports_with_the_forward_op_in_the_graph_and_one_plan_row(host_gfx950, requires_grad):
    """``gemm_fp6`` with the A6W4 config traces end to end (fake tensors, nothing runs): the graph holds the forward op, and
    the plan's row was recorded once, at trace time."""
    torch._dynamo.reset()
    x = torch.zeros(300, 1024, dtype=BF16, requires_grad=requires_grad)
    w = torch.zeros(256, 1024, dtype=BF16, requires_grad=requires_grad)
    gm, _ = torch._dynamo.export(lambda a, b: fp6_ops.gemm_fp6(a, b, trans_b=True, config=A6W4))(x, w)
    assert "gemm_fp6_a6w4_fwd_impl" in gm.print_readable(print_output=False)
    assert _plan_rows() == {("A6W4", "default"): 1}
    torch._dynamo.reset()


def test_the_default_gemm_fp6_validation_traces_without_a_graph_break():
    """The config check ``gemm_fp6`` makes on every call traces for the default config and the A6W4 one."""
    torch._dynamo.reset()
    for cfg in (Float6QuantConfig(), A6W4):

        def fn(c=cfg):
            return torch.tensor(1.0) if mxfp6_fprop_is_a6w4(c) else torch.tensor(0.0)

        out = torch.compile(fn, backend="eager", fullgraph=True)()
        assert out.item() == (1.0 if cfg is A6W4 else 0.0)
    torch._dynamo.reset()


# ── operand rules ────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "x,w,bias,match",
    [
        (_t(8, 1024, 2), _t(256, 1024), None, "2D"),
        (_t(8, 1024), _t(256, 1024, dtype=torch.float16), None, "bf16"),
        (_t(8, 1024, dtype=torch.float16), _t(256, 1024), None, "bf16"),
        (_t(8, 1024), _t(256, 1024, device="meta"), None, "one device"),
        (_t(8, 1024), _t(256, 2048), None, "K mismatch"),
        (_t(0, 1024), _t(256, 1024), None, "M must be positive"),
        (_t(8, 1024), _t(0, 1024), None, "positive multiples of 256 and 1024.*N=0"),
        (_t(8, 0), _t(256, 0), None, "positive multiples of 256 and 1024.*K=0"),
        (_t(8, 1024), _t(300, 1024), None, "N must be a multiple of 256.*N=300"),
        (_t(8, 1000), _t(256, 1000), None, "K of 1024.*K=1000"),
        (_t(8, 1536), _t(256, 1536), None, "K=1536"),
        (_t(8, 1024), _t(256, 1024), _t(255), "bias must be"),
        (_t(8, 1024), _t(256, 1024), _t(256, 1), "bias must be"),
    ],
)
def test_operand_rules_name_the_operand(x, w, bias, match):
    assert impl.a6w4_shape_error(x, w, bias) is not None
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.gemm_fp6_a6w4_fwd_impl(x, w, bias, False)


@pytest.mark.parametrize("n,k", [(0, 1024), (256, 0), (0, 0)])
def test_a_zero_n_or_k_is_refused_before_any_kernel_or_packer_is_loaded(monkeypatch, n, k):
    """A zero N or K passed the ``%`` checks; the packers then failed on a stride or the launch on an invalid argument. The check
    refuses it with the A6W6 wording, and the tripwires show that no FlyDSL kernel or packer module was reached."""

    class Tripwire(types.ModuleType):
        def __getattr__(self, name):
            raise AssertionError(f"{self.__name__}.{name} reached for a zero-sized operand")

    for name in ("primus_turbo.flydsl.gemm", "primus_turbo.flydsl.quantization"):
        monkeypatch.setitem(sys.modules, name, Tripwire(name))
    x, w = _t(8, k), _t(n, k)
    err = impl.a6w4_shape_error(x, w, _t(n))
    assert err is not None and "positive multiples of 256 and 1024" in err and f"N={n} K={k}" in err
    for want_wgrad in (False, True):
        with pytest.raises(ValueError, match=f"positive multiples of 256 and 1024.*N={n} K={k}"):
            impl._a6w4_fwd(x, w, _t(n), want_wgrad)


def test_valid_operands_have_no_error_and_m_is_free():
    for m in (1, 255, 256, 300, 16384):
        assert impl.a6w4_shape_error(_t(m, 1024), _t(256, 1024), _t(256)) is None
    assert (impl.A6W4_N_ALIGN, impl.A6W4_K_ALIGN, impl.A6W4_M_ALIGN) == (256, 1024, 256)


def test_a_non_contiguous_operand_is_refused():
    assert "contiguous" in impl.a6w4_shape_error(_t(1024, 8).t(), _t(256, 8).t())


@pytest.mark.parametrize(
    "args,match",
    [
        (
            lambda: (
                _t(8, 300),
                _t(1024, 1024),
                _t(1024, 128, dtype=torch.uint8),
                _t(1024, 8, dtype=torch.uint8),
            ),
            "grad_out",
        ),
        (
            lambda: (
                _t(256, 256),
                _t(256, 1000),
                _t(1000, 128, dtype=torch.uint8),
                _t(1000, 8, dtype=torch.uint8),
            ),
            "K of 1024",
        ),
        (
            lambda: (
                _t(256, 256),
                _t(300, 1024),
                _t(1024, 128, dtype=torch.uint8),
                _t(1024, 8, dtype=torch.uint8),
            ),
            "N a multiple of 256",
        ),
        (
            lambda: (
                _t(256, 256),
                _t(256, 1024),
                _t(1024, 64, dtype=torch.uint8),
                _t(1024, 4, dtype=torch.uint8),
            ),
            "padded to 128",
        ),
        (
            lambda: (_t(256, 256), _t(256, 1024), _t(1024, 128, dtype=BF16), _t(1024, 8, dtype=torch.uint8)),
            "uint8",
        ),
        (
            lambda: (
                _t(256, 256),
                _t(256, 1024),
                _t(1024, 128, dtype=torch.uint8),
                _t(1024, 4, dtype=torch.uint8),
            ),
            "x_col_s",
        ),
        (
            lambda: (
                _t(256, 256, dtype=torch.float16),
                _t(256, 1024),
                _t(1024, 128, dtype=torch.uint8),
                _t(1024, 8, dtype=torch.uint8),
            ),
            "bf16",
        ),
    ],
)
def test_the_backward_op_refuses_operands_that_do_not_fit(args, match):
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.gemm_fp6_a6w4_bwd_impl(*args(), False)


def _bwd_operands(m, n, k):
    """``(grad_out, w, x_col, x_col_s)``: the backward's operands for the forward of ``x [m, k]`` and ``w [n, k]``."""
    mp = -(-m // 256) * 256
    return (_t(m, n), _t(n, k), _t(k, mp // 2, dtype=torch.uint8), _t(k, mp // 32, dtype=torch.uint8))


@pytest.mark.parametrize(
    "m,n,k,match",
    [
        (256, 0, 1024, r"positive multiples of 256 and 1024.*N=0 K=1024"),
        (256, 256, 0, r"positive multiples of 256 and 1024.*N=256 K=0"),
        (256, 0, 0, r"positive multiples of 256 and 1024.*N=0 K=0"),
        (0, 256, 1024, r"M must be positive.*M=0"),
    ],
    ids=["N=0", "K=0", "N=0-K=0", "M=0"],
)
def test_a_zero_size_is_refused_by_the_backward_before_any_kernel_or_packer_is_loaded(
    monkeypatch, m, n, k, match
):
    """A zero N or K passed the ``%`` checks of the backward (0 is a multiple of everything); a direct call then failed in the
    packers on a stride (N=0) or returned empty gradients without an error (K=0). The check refuses both with the forward's
    wording, for every combination of wanted gradients, and the tripwires show that no FlyDSL kernel or packer module was reached."""

    class Tripwire(types.ModuleType):
        def __getattr__(self, name):
            raise AssertionError(f"{self.__name__}.{name} reached for a zero-sized operand")

    for name in ("primus_turbo.flydsl.gemm", "primus_turbo.flydsl.quantization"):
        monkeypatch.setitem(sys.modules, name, Tripwire(name))
    monkeypatch.setattr(
        impl, "_mxfp4_gemm", lambda *a, **kw: pytest.fail("a GEMM was reached for a zero-sized operand")
    )
    grad_out, w, x_col, x_col_s = _bwd_operands(m, n, k)
    for want_dgrad, want_wgrad, want_bias_grad in (
        (True, True, False),
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ):
        with pytest.raises(ValueError, match=match):
            impl._check_bwd(grad_out, w, x_col, x_col_s, want_dgrad, want_wgrad, want_bias_grad)
        with pytest.raises(ValueError, match=match):
            impl._a6w4_bwd(grad_out, w, x_col, x_col_s, want_bias_grad, want_dgrad, want_wgrad)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.gemm_fp6_a6w4_bwd_impl(grad_out, w, x_col, x_col_s, True)


@pytest.mark.parametrize("m,n,k", [(1, 256, 1024), (256, 256, 1024), (300, 512, 2048)])
def test_the_backward_check_still_takes_positive_aligned_sizes(m, n, k):
    grad_out, w, x_col, x_col_s = _bwd_operands(m, n, k)
    mp = -(-m // 256) * 256
    assert impl._check_bwd(grad_out, w, x_col, x_col_s) == mp
    assert impl._check_bwd(grad_out, w, x_col, x_col_s, want_wgrad=False) == mp
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw, gb = impl.gemm_fp6_a6w4_bwd_impl(grad_out, w, x_col, x_col_s, True)
    assert (gx.shape, gw.shape, gb.shape) == ((m, k), (n, k), (n,))


# ── the two ops under the fake mode ──────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("m,mp", [(300, 512), (256, 256), (1, 256), (512, 512)])
def test_fwd_fake_shapes(m, mp):
    k, n = 2048, 512
    with FakeTensorMode(allow_non_fake_inputs=True):
        out, xc, xs = impl.gemm_fp6_a6w4_fwd_impl(_t(m, k), _t(n, k), _t(n), True)
        assert (out.shape, out.dtype) == ((m, n), BF16)
        assert (xc.shape, xc.dtype) == ((k, mp // 2), torch.uint8)
        assert (xs.shape, xs.dtype) == ((k, mp // 32), torch.uint8)
        out, xc, xs = impl.gemm_fp6_a6w4_fwd_impl(_t(m, k), _t(n, k), None, False)
        assert out.shape == (m, n) and xc.numel() == 0 and xs.numel() == 0


@pytest.mark.parametrize("bias", [True, False])
def test_bwd_fake_shapes(bias):
    m, n, k = 300, 512, 2048
    with FakeTensorMode(allow_non_fake_inputs=True):
        xc, xs = _t(k, 256, dtype=torch.uint8), _t(k, 16, dtype=torch.uint8)
        gx, gw, gb = impl.gemm_fp6_a6w4_bwd_impl(_t(m, n), _t(n, k), xc, xs, bias)
        assert (gx.shape, gw.shape) == ((m, k), (n, k)) and gx.dtype == gw.dtype == BF16
        assert gb.shape == ((n,) if bias else (0,))


def test_the_ops_are_registered_with_fakes_under_the_primus_turbo_namespace():
    for name in ("gemm_fp6_a6w4_fwd_impl", "gemm_fp6_a6w4_bwd_impl"):
        assert hasattr(torch.ops.primus_turbo, name), name
        assert "Tensor" in str(getattr(torch.ops.primus_turbo, name).default._schema)
    assert impl.gemm_fp6_a6w4_fwd_impl._abstract_fn is not None
    assert impl.gemm_fp6_a6w4_bwd_impl._abstract_fn is not None


def test_autograd_through_the_fakes(host_gfx950):
    """The autograd function: forward saves the col packs and the weight, backward returns the gradients (the bias
    gradient only when a bias was given)."""
    m, n, k = 300, 256, 1024
    with FakeTensorMode(allow_non_fake_inputs=True):
        x = _t(m, k).requires_grad_()
        w = _t(n, k).requires_grad_()
        b = _t(n).requires_grad_()
        out = fp6_ops.A6W4GemmFunction.apply(x, w, b, True)
        out.backward(_t(m, n))
        assert x.grad.shape == (m, k) and w.grad.shape == (n, k) and b.grad.shape == (n,)
        x2 = _t(m, k).requires_grad_()
        w2 = _t(n, k).requires_grad_()
        out = fp6_ops.gemm_fp6(x2, w2, trans_b=True, config=A6W4)  # through the route: no bias
        assert out.shape == (m, n) and out.requires_grad
        out.backward(_t(m, n))
        assert x2.grad.shape == (m, k) and w2.grad.shape == (n, k)
        with torch.no_grad():
            assert not fp6_ops.gemm_fp6(x2, w2, trans_b=True, config=A6W4).requires_grad
        assert not fp6_ops.gemm_fp6(_t(m, k), _t(n, k), trans_b=True, config=A6W4).requires_grad


# ── the bodies, with the packers and the GEMMs stubbed ───────────────────────────────────────────────────────


def _install(monkeypatch, dotted, stub):
    """Make ``from <package> import <leaf>`` inside an op body return ``stub``."""
    package, leaf = dotted.rsplit(".", 1)
    monkeypatch.setitem(sys.modules, dotted, stub)
    monkeypatch.setattr(importlib.import_module(package), leaf, stub, raising=False)


class _Spy:
    """Replaces the kernels the op bodies import by name and the MXFP4 GEMM, and records each call's arguments."""

    def __init__(self, monkeypatch, m, n, k):
        self.calls = []
        self.mp = mp = (m + 255) // 256 * 256

        def rec(name, ret):
            def fn(*args, **kwargs):
                self.calls.append((name, args, kwargs))
                return ret()

            return fn

        u8 = lambda *s: torch.zeros(s, dtype=torch.uint8)  # noqa: E731
        _install(
            monkeypatch,
            "primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned",
            types.SimpleNamespace(gemm_a6w4=rec("gemm_a6w4", lambda: _t(mp, n))),
        )
        _install(
            monkeypatch,
            "primus_turbo.flydsl.quantization.a6w4_quant",
            types.SimpleNamespace(
                quant_w_a6w4=rec("quant_w", lambda: (u8(n, k // 2), u8(n, k // 32))),
                quant_act_a6w4=rec("quant_act", lambda: (u8(mp, k), u8(mp, k // 32))),
            ),
        )
        _install(
            monkeypatch,
            "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel",
            types.SimpleNamespace(
                flydsl_quant_a6w4_act_dual=rec(
                    "act_dual", lambda: (u8(mp, k), u8(mp, k // 32), u8(k, mp // 2), u8(k, mp // 32))
                ),
                flydsl_quant_mxfp4_h16_dual_bias=rec(
                    "dual_bias",
                    lambda: (u8(mp, n // 2), u8(mp, n // 32), u8(n, mp // 2), u8(n, mp // 32), _t(n)),
                ),
                flydsl_quant_mxfp4_h16_dual=rec(
                    "dual", lambda: (u8(mp, n // 2), u8(mp, n // 32), u8(n, mp // 2), u8(n, mp // 32))
                ),
                flydsl_quant_mxfp4_h16_col=rec("w_col", lambda: (u8(k, n // 2), u8(k, n // 32))),
            ),
        )
        self.gemm_out = iter([_t(mp, k), _t(n, k)])
        monkeypatch.setattr(impl, "_mxfp4_gemm", rec("gemm_fp4", lambda: next(self.gemm_out)))

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


@pytest.mark.parametrize("m", [300, 256])
@pytest.mark.parametrize("want_grad", [True, False])
def test_fwd_body_pads_packs_and_slices(monkeypatch, m, want_grad):
    n, k = 256, 1024
    spy = _Spy(monkeypatch, m, n, k)
    x = torch.ones(m, k, dtype=BF16)
    w, bias = _t(n, k), _t(n)
    out, xc, xs = impl._a6w4_fwd(x, w, bias, want_grad)
    assert out.shape == (m, n)
    assert len(spy.named("quant_w")) == 1
    # one read of x gives the forward pack and the col pack
    assert len(spy.named("act_dual")) == (1 if want_grad else 0)
    assert len(spy.named("quant_act")) == (0 if want_grad else 1)
    packed = (spy.named("act_dual") if want_grad else spy.named("quant_act"))[0][1][0]
    assert packed.shape == (spy.mp, k)  # M padded to 256 rows, zeros below the last row
    assert torch.equal(packed[:m], x) and not packed[m:].any()
    ((_, gargs, _),) = spy.named("gemm_a6w4")
    assert gargs[4:6] == (n, k) and gargs[6] is bias  # the bias goes to the GEMM's epilogue
    if want_grad:
        assert xc.dtype == xs.dtype == torch.uint8
        assert xc.shape == (k, spy.mp // 2) and xs.shape == (k, spy.mp // 32)
    else:
        assert xc.numel() == xs.numel() == 0


def test_bwd_body_operand_order(monkeypatch):
    m, n, k = 300, 256, 1024
    spy = _Spy(monkeypatch, m, n, k)
    g = torch.ones(m, n, dtype=BF16)
    xc, xs = _t(k, 256, dtype=torch.uint8), _t(k, 16, dtype=torch.uint8)
    w = _t(n, k)
    gx, gw, gb = impl._a6w4_bwd(g, w, xc, xs, True)
    assert (gx.shape, gw.shape, gb.shape) == ((m, k), (n, k), (n,))
    ((_, dargs, dkw),) = spy.named("dual_bias")
    assert dargs[0].shape == (spy.mp, n) and torch.equal(dargs[0][:m], g) and not dargs[0][m:].any()
    assert dargs[1] is torch.float4_e2m1fn_x2 and dkw == dict(
        bias_fold=True
    )  # the switch is passed, not defaulted
    assert len(spy.named("dual")) == 0
    ((_, wargs, _),) = spy.named("w_col")
    assert wargs[0].shape == (n, k)
    dgrad, wgrad = spy.named("gemm_fp4")
    # dgrad contracts N: A = the row pack of g, B = the col pack of w; wgrad contracts M: A = the col pack of g, B = x's col pack
    assert dgrad[1][0].shape == (spy.mp, n // 2) and dgrad[1][2].shape == (k, n // 2)
    assert wgrad[1][0].shape == (n, spy.mp // 2) and wgrad[1][2].shape == (k, spy.mp // 2)
    assert wgrad[1][2].dtype == torch.float4_e2m1fn_x2 and wgrad[1][3].dtype == torch.float8_e8m0fnu


def test_bwd_body_without_bias_uses_the_plain_dual_pack(monkeypatch):
    spy = _Spy(monkeypatch, 256, 256, 1024)
    _, _, gb = impl._a6w4_bwd(
        _t(256, 256), _t(256, 1024), _t(1024, 128, dtype=torch.uint8), _t(1024, 8, dtype=torch.uint8), False
    )
    assert gb.numel() == 0 and len(spy.named("dual")) == 1 and len(spy.named("dual_bias")) == 0


@pytest.mark.parametrize("want_dgrad,want_wgrad", [(True, False), (False, True)])
def test_bwd_body_skips_the_gemm_nobody_asked_for(monkeypatch, want_dgrad, want_wgrad):
    m, n, k = 300, 256, 1024
    spy = _Spy(monkeypatch, m, n, k)
    # without the weight gradient the forward saved no col packs: they are empty and not read
    xc, xs = (
        (_t(k, 256, dtype=torch.uint8), _t(k, 16, dtype=torch.uint8))
        if want_wgrad
        else (_t(0, dtype=torch.uint8), _t(0, dtype=torch.uint8))
    )
    gx, gw, gb = impl._a6w4_bwd(torch.ones(m, n, dtype=BF16), _t(n, k), xc, xs, False, want_dgrad, want_wgrad)
    assert len(spy.named("gemm_fp4")) == 1
    assert len(spy.named("w_col")) == (1 if want_dgrad else 0)  # the weight's col pack is the dgrad's alone
    assert len(spy.named("dual")) == 1  # one read of g still gives both packs
    assert (gx.numel() > 0) is want_dgrad and (gw.numel() > 0) is want_wgrad and gb.numel() == 0


def test_bwd_body_with_both_gradients_is_the_unchanged_order(monkeypatch):
    """The defaults of the two flags: pack g, pack w, dgrad GEMM, wgrad GEMM, as before the flags."""
    spy = _Spy(monkeypatch, 256, 256, 1024)
    impl._a6w4_bwd(
        _t(256, 256), _t(256, 1024), _t(1024, 128, dtype=torch.uint8), _t(1024, 8, dtype=torch.uint8), False
    )
    assert [c[0] for c in spy.calls] == ["dual", "w_col", "gemm_fp4", "gemm_fp4"]


def test_bwd_refuses_when_there_is_nothing_to_compute():
    args = (
        _t(256, 256),
        _t(256, 1024),
        _t(1024, 128, dtype=torch.uint8),
        _t(1024, 8, dtype=torch.uint8),
        False,
    )
    with pytest.raises(ValueError, match="nothing to compute"):
        impl._a6w4_bwd(*args, False, False)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match="nothing to compute"):
            impl.gemm_fp6_a6w4_bwd_impl(*args, False, False)


def test_bwd_with_only_a_bias_gradient_is_the_column_sum_and_runs_no_kernel(monkeypatch):
    """A frozen weight and an input that needs no gradient leave the bias gradient: no pack, no GEMM, the saved packs
    (empty, as the forward saves them without the weight gradient) are not read."""
    m, n, k = 300, 256, 1024
    spy = _Spy(monkeypatch, m, n, k)
    g = torch.randn(m, n, dtype=BF16)
    empty = _t(0, dtype=torch.uint8)
    gx, gw, gb = impl._a6w4_bwd(g, _t(n, k), empty, empty, True, False, False)
    assert spy.calls == []
    assert gx.numel() == 0 and gw.numel() == 0
    assert gb.shape == (n,) and gb.dtype == BF16
    torch.testing.assert_close(gb.float(), g.double().sum(0).float(), rtol=1e-2, atol=1e-2)
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw, gb = impl.gemm_fp6_a6w4_bwd_impl(_t(m, n), _t(n, k), empty, empty, True, False, False)
        assert gx.shape == (0,) and gw.shape == (0,) and gb.shape == (n,) and gb.dtype == BF16


def test_autograd_returns_the_bias_gradient_when_only_the_bias_needs_one(host_gfx950):
    """``needs_input_grad == (False, False, True)``: the backward used to raise (nothing to compute)."""
    m, n, k = 300, 256, 1024
    with FakeTensorMode(allow_non_fake_inputs=True):
        x, w = _t(m, k), _t(n, k)
        b = _t(n).requires_grad_()
        fp6_ops.A6W4GemmFunction.apply(x, w, b, True).backward(_t(m, n))
        assert b.grad.shape == (n,)


def test_bwd_fake_shapes_follow_the_flags():
    m, n, k = 300, 512, 2048
    with FakeTensorMode(allow_non_fake_inputs=True):
        xc, xs = _t(k, 256, dtype=torch.uint8), _t(k, 16, dtype=torch.uint8)
        gx, gw, _ = impl.gemm_fp6_a6w4_bwd_impl(_t(m, n), _t(n, k), xc, xs, False, True, False)
        assert gx.shape == (m, k) and gw.numel() == 0
        gx, gw, _ = impl.gemm_fp6_a6w4_bwd_impl(_t(m, n), _t(n, k), xc, xs, False, False, True)
        assert gx.numel() == 0 and gw.shape == (n, k)
        empty = _t(0, dtype=torch.uint8)
        # the weight gradient is not wanted: the saved packs are not looked at
        gx, gw, _ = impl.gemm_fp6_a6w4_bwd_impl(_t(m, n), _t(n, k), empty, empty, False, True, False)
        assert gx.shape == (m, k) and gw.numel() == 0


@pytest.mark.parametrize(
    "x_grad,w_grad", [(True, False), (False, True), (True, True)], ids=["frozen_w", "frozen_x", "both"]
)
def test_autograd_computes_only_the_gradients_an_input_needs(host_gfx950, monkeypatch, x_grad, w_grad):
    m, n, k = 300, 256, 1024
    calls = {}

    def spy(name):
        real = getattr(fp6_ops, f"gemm_fp6_a6w4_{name}_impl")

        def call(*args):
            calls[name] = args
            return real(*args)

        monkeypatch.setattr(fp6_ops, f"gemm_fp6_a6w4_{name}_impl", call)

    spy("fwd")
    spy("bwd")
    with FakeTensorMode(allow_non_fake_inputs=True):
        x = _t(m, k).requires_grad_(x_grad)
        w = _t(n, k).requires_grad_(w_grad)
        fp6_ops.gemm_fp6(x, w, trans_b=True, config=A6W4).backward(_t(m, n))
        assert (x.grad is not None) is x_grad and (w.grad is not None) is w_grad
    assert calls["fwd"][3] is w_grad  # the activation's col pack is for the weight gradient only
    assert calls["bwd"][-2:] == (x_grad, w_grad)


def test_the_mxfp4_gemm_calls_the_stock_dispatcher_with_the_arguments_of_gemm_fp4_impl(monkeypatch):
    """The backward GEMMs go to the stock MXFP4 dispatcher directly, FLYDSL pinned (as the default and as the user
    backend), canonical scales, NT (the arguments the registered op passes for these operands), whichever FP4 module
    registered the op."""
    seen = {}

    def dispatch(default_choice, user_choice, **kwargs):
        seen.update(default=default_choice, user=user_choice, kwargs=kwargs)
        return "out"

    monkeypatch.setattr(impl.GEMMFP4KernelDispatcher, "dispatch", staticmethod(dispatch))
    a, a_s, b, b_s = _t(256, 128), _t(256, 8), _t(512, 128), _t(512, 8)
    assert impl._mxfp4_gemm(a, a_s, b, b_s) == "out"
    for choice in (seen["default"], seen["user"]):
        assert choice.backend is BackendType.FLYDSL and not choice.auto_tune
    kw = seen["kwargs"]
    assert (
        kw.pop("a") is a
        and kw.pop("b") is b
        and kw.pop("a_scale_inv") is a_s
        and kw.pop("b_scale_inv") is b_s
    )
    assert kw == dict(
        out_dtype=BF16,
        trans_a=False,
        trans_b=True,
        trans_c=False,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        preshuffled=False,
        allow_narrow_n_tile=True,
    )


def test_the_backward_gemms_run_flydsl_whatever_autotune_or_the_other_backends_say(monkeypatch):
    """With the process-wide autotune on, the dispatcher would race every backend that can take the operands; the pin
    sends the call to the FlyDSL one and runs no race."""
    ran = []

    def backend(name):
        return type(
            name,
            (),
            dict(
                can_handle=staticmethod(lambda **kw: True),
                execute=staticmethod(lambda **kw: ran.append(name) or "out"),
            ),
        )

    entries = {
        BackendType.AITER: BackendEntry(backend("aiter")),
        BackendType.FLYDSL: BackendEntry(backend("flydsl")),
    }
    monkeypatch.setattr(impl.GEMMFP4KernelDispatcher, "_backends", entries)
    monkeypatch.setattr(
        impl.GEMMFP4KernelDispatcher, "tune", classmethod(lambda cls, **kw: pytest.fail("autotune ran"))
    )
    monkeypatch.setattr(GlobalBackendManager, "_auto_tune", True)
    a, a_s, b, b_s = _t(256, 128), _t(256, 8), _t(512, 128), _t(512, 8)
    assert impl._mxfp4_gemm(a, a_s, b, b_s) == "out"
    assert ran == ["flydsl"]


# ── the route ────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs,shapes,error,match",
    [
        (dict(trans_b=False), ((256, 1024), (1024, 256)), ValueError, "trans_a=False and trans_b=True"),
        (dict(trans_a=True), ((1024, 256), (256, 1024)), ValueError, "trans_a=False and trans_b=True"),
        (
            dict(fuse_bgrad_accum_pattern="megatron"),
            ((256, 1024), (256, 1024)),
            ValueError,
            "fuse_bgrad_accum_pattern='megatron'",
        ),
        (
            dict(fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=True),
            ((256, 1024), (256, 1024)),
            ValueError,
            "fuse_bgrad_accum_pattern='megatron'",
        ),
        (
            dict(wgrad_overwrite=False),
            ((256, 1024), (256, 1024)),
            ValueError,
            "wgrad_overwrite is not supported by the A6W4 forward",
        ),
        (dict(out_dtype=torch.float32), ((256, 1024), (256, 1024)), ValueError, "bf16 output"),
    ],
)
def test_the_route_refuses_before_any_work_naming_the_argument(
    host_gfx950, monkeypatch, kwargs, shapes, error, match
):
    ran = []
    monkeypatch.setattr(fp6_ops.A6W4GemmFunction, "apply", staticmethod(lambda *a: ran.append(a)))
    call = dict(trans_b=True, config=A6W4) | kwargs
    with pytest.raises(error, match=match):
        fp6_ops.gemm_fp6(_t(*shapes[0]), _t(*shapes[1]), **call)
    assert not ran and _plan_rows() == {}


@pytest.mark.parametrize("grad", [False, True])
def test_the_main_grad_arguments_are_refused_with_or_without_a_gradient_to_compute(
    host_gfx950, monkeypatch, grad
):
    """The same call raises whether or not the weight needs a gradient, and a refused call leaves the weight unmarked."""
    ran = []
    monkeypatch.setattr(fp6_ops.A6W4GemmFunction, "apply", staticmethod(lambda *a: ran.append(a)))
    a, b = _t(256, 1024), _t(256, 1024).requires_grad_(grad)
    b.main_grad = _t(*b.shape)
    b.grad_added_to_main_grad = False
    for kwargs in (
        dict(fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=True),
        dict(fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=False),
        dict(fuse_bgrad_accum_pattern="megatron"),
    ):
        with pytest.raises(ValueError, match="not supported by the A6W4 forward"):
            fp6_ops.gemm_fp6(a, b, trans_b=True, config=A6W4, **kwargs)
    assert not ran and _plan_rows() == {}
    assert b.grad_added_to_main_grad is False


def test_the_route_refuses_the_main_grad_pattern_before_it_claims_main_grad(host_gfx950):
    """A weight without a ``main_grad`` and ``wgrad_overwrite``: the refusal names the A6W4 forward, not the main_grad contract."""
    b = _t(256, 1024).requires_grad_(True)
    with pytest.raises(ValueError, match="not supported by the A6W4 forward"):
        fp6_ops.gemm_fp6(
            _t(256, 1024),
            b,
            trans_b=True,
            config=A6W4,
            fuse_bgrad_accum_pattern="megatron",
            wgrad_overwrite=True,
        )


def test_the_route_refuses_fp16_a_non_gfx950_device_and_unfit_shapes(monkeypatch):
    monkeypatch.setattr(fp6_ops, "is_gfx950_device", lambda device: True)
    with pytest.raises(TypeError, match="bf16"):
        fp6_ops.gemm_fp6(
            _t(256, 1024, dtype=torch.float16), _t(256, 1024, dtype=torch.float16), trans_b=True, config=A6W4
        )
    with pytest.raises(ValueError, match="N must be a multiple of 256"):
        fp6_ops.gemm_fp6(_t(256, 1024), _t(300, 1024), trans_b=True, config=A6W4)
    with pytest.raises(ValueError, match="K of 1024"):
        fp6_ops.gemm_fp6(_t(256, 1536), _t(256, 1536), trans_b=True, config=A6W4)
    monkeypatch.setattr(fp6_ops, "is_gfx950_device", lambda device: False)
    with pytest.raises(RuntimeError, match="gfx950"):
        fp6_ops.gemm_fp6(_t(256, 1024), _t(256, 1024), trans_b=True, config=A6W4)
    assert _plan_rows() == {}


def test_the_route_takes_any_m_where_a6w6_needs_multiples_of_256(host_gfx950, monkeypatch):
    seen = []
    monkeypatch.setattr(
        fp6_ops.A6W4GemmFunction, "apply", staticmethod(lambda *a: seen.append(a) or _t(a[0].shape[0], 256))
    )
    out = fp6_ops.gemm_fp6(_t(300, 1024), _t(256, 1024), trans_b=True, config=A6W4)
    assert out.shape == (300, 256) and len(seen) == 1
    assert seen[0][2] is None  # gemm_fp6 has no bias
    assert _plan_rows() == {("A6W4", "default"): 1}
    # the default recipe keeps its rule
    with pytest.raises(ValueError, match="multiples of 256.*M=300"):
        fp6_ops.gemm_fp6(_t(300, 1024), _t(256, 1024), trans_b=True)


def test_the_default_config_never_reaches_the_a6w4_route(host_gfx950, monkeypatch):
    called = []
    monkeypatch.setattr(fp6_ops, "_gemm_fp6_a6w4", lambda *a, **k: called.append("a6w4"))
    monkeypatch.setattr(
        fp6_ops.FP6GemmMXFunction, "apply", staticmethod(lambda *a: called.append("a6w6") or "sentinel")
    )
    for cfg in (None, Float6QuantConfig(), Float6QuantConfig(fprop_weight_format=F6, dgrad_format=F4)):
        assert fp6_ops.gemm_fp6(_t(256, 1024), _t(256, 1024), trans_b=True, config=cfg) == "sentinel"
    assert called == ["a6w6"] * 3 and backend_module.dispatch_report() == []


# ── import hygiene ───────────────────────────────────────────────────────────────────────────────────────────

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


def _fresh(body: str, env_extra=None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_") and k != "PRIMUS_MXFP4_BIAS_FOLD"}
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_importing_the_ops_loads_no_a6w4_kernel_and_a_default_config_never_does():
    """The ops register at import; the FlyDSL A6W4 kernels and the H16 packers load when an op first runs."""
    got = _fresh(
        """
        import primus_turbo.pytorch as pt
        import primus_turbo.pytorch.ops.gemm_fp6
        mods = ("primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned", "primus_turbo.flydsl.quantization.a6w4_quant",
                "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel")
        print(json.dumps({"loaded": [m for m in mods if m in sys.modules],
                          "ops": [hasattr(torch.ops.primus_turbo, n) for n in
                                  ("gemm_fp6_a6w4_fwd_impl", "gemm_fp6_a6w4_bwd_impl")]}))
        """
    )
    assert got == {"loaded": [], "ops": [True, True]}


def test_the_new_module_reads_no_environment_variable_and_loads_no_selector():
    src = inspect.getsource(impl)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            pytest.fail(f"line {node.lineno}: environment access")
        if isinstance(node, ast.Name) and node.id in ("environ", "getenv", "envs", "os"):
            pytest.fail(f"line {node.lineno}: {node.id}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not any("flux" in n or n.endswith("mxfp4_quant_kernel") for n in names), (
                node.lineno,
                names,
            )


def test_no_public_gemm_a6w4_no_public_h16_quantizer_and_no_flux_name():
    import primus_turbo.pytorch as pt
    import primus_turbo.pytorch.ops as ops

    public = set(dir(pt)) | set(dir(ops)) | set(getattr(ops, "__all__", ()))
    for name in ("gemm_a6w4", "quantize_mxfp4_h16", "quantize_mxfp4_h16_impl", "mxfp4_h16_pack"):
        assert name not in public, name
    for module in (impl, fp6_ops, plan_impl):
        assert not [n for n in dir(module) if "flux" in n.lower() and not n.startswith("__")], module.__name__
    assert not hasattr(torch.ops.primus_turbo, "gemm_a6w4_fwd_impl")
    assert not hasattr(torch.ops.primus_turbo, "quantize_mxfp4_h16_impl")
    assert [n for n in impl.__all__ if "flux" in n.lower()] == []
    # the A6W4 ops: gemm_fp6's route ops and the two that read the flat-sharded planes, mlp_fp6's and mlp_proj_fp6's route ops
    # (test_mlp_fp6_a6w4.py, test_mlp_proj_fp6_a6w4.py) and the two each that read pre-quantized weights
    # (test_mxfp6_a6w4_fused_prequant.py), the two mlp_proj_fp6 has for a pending activation and linear_act_fp6's two
    # (test_linear_act_fp6.py) with the two each that read pre-quantized weights (test_linear_act_fp6_a6w4_prequant.py), the owner
    # pack, the per-rank shard pack, and no other; the H16 ops of other branches (the tensorwise FP8 + MXFP4 ones) have no "a6w4" in
    # their names and are not this test's to list, so a registered H16 quantizer is guarded by name above
    registered = [n for n in dir(torch.ops.primus_turbo) if "a6w4" in n]
    assert sorted(registered) == [
        "gemm_fp6_a6w4_bwd_impl",
        "gemm_fp6_a6w4_fwd_impl",
        "gemm_fp6_a6w4_planes_bwd_impl",
        "gemm_fp6_a6w4_planes_fwd_impl",
        "linear_act_fp6_a6w4_bwd_impl",
        "linear_act_fp6_a6w4_fwd_impl",
        "linear_act_fp6_a6w4_planes_bwd_impl",
        "linear_act_fp6_a6w4_planes_fwd_impl",
        "mlp_fp6_a6w4_bwd_impl",
        "mlp_fp6_a6w4_fwd_impl",
        "mlp_fp6_a6w4_planes_bwd_impl",
        "mlp_fp6_a6w4_planes_fwd_impl",
        "mlp_proj_fp6_a6w4_act_bwd_impl",
        "mlp_proj_fp6_a6w4_act_fwd_impl",
        "mlp_proj_fp6_a6w4_act_planes_bwd_impl",
        "mlp_proj_fp6_a6w4_act_planes_fwd_impl",
        "mlp_proj_fp6_a6w4_bwd_impl",
        "mlp_proj_fp6_a6w4_fwd_impl",
        "mlp_proj_fp6_a6w4_planes_bwd_impl",
        "mlp_proj_fp6_a6w4_planes_fwd_impl",
        "quantize_a6w4_weight_shard_impl",
        "quantize_a6w4h16_dual_out_impl",
    ], registered


# ── GPU (gfx950) ─────────────────────────────────────────────────────────────────────────────────────────────

needs_gpu = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


@needs_gpu
@pytest.mark.parametrize("m", [256, 300, 4096])
@pytest.mark.parametrize("bias", [False, True])
def test_gpu_forward_and_gradients_match_the_fp32_linear(m, bias):
    torch.manual_seed(0)
    n, k = 512, 2048
    dev = "cuda"
    x = torch.randn(m, k, device=dev, dtype=BF16).requires_grad_()
    w = (torch.randn(n, k, device=dev, dtype=BF16) * 0.05).requires_grad_()
    b = torch.randn(n, device=dev, dtype=BF16).requires_grad_() if bias else None
    g = torch.randn(m, n, device=dev, dtype=BF16)
    xr, wr = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    ref = xr @ wr.T
    if bias:
        ref = ref + b.detach().float()
    ref.backward(g.float())
    if bias:
        out, xc, xs = impl.gemm_fp6_a6w4_fwd_impl(x.detach(), w.detach(), b.detach(), True)
        gx, gw, gb = impl.gemm_fp6_a6w4_bwd_impl(g, w.detach(), xc, xs, True)
        assert _cos(gb, g.float().sum(0)) > 0.999
    else:
        out = fp6_ops.gemm_fp6(x, w, trans_b=True, config=A6W4)
        out.backward(g)
        gx, gw = x.grad, w.grad
    assert out.shape == (m, n) and out.dtype == BF16
    # E2M3 activation x E2M1 weight: a coarse grid, the cosine to the fp32 product is the check
    assert _cos(out, ref) > 0.98
    assert _cos(gx, xr.grad) > 0.95 and _cos(gw, wr.grad) > 0.95


@needs_gpu
def test_gpu_the_padding_of_m_is_zero_rows_and_changes_nothing_else():
    torch.manual_seed(1)
    n, k = 256, 1024
    x = torch.randn(300, k, device="cuda", dtype=BF16)
    w = torch.randn(n, k, device="cuda", dtype=BF16)
    out, *_ = impl.gemm_fp6_a6w4_fwd_impl(x, w, None, False)
    padded = torch.cat([x, torch.zeros(212, k, device="cuda", dtype=BF16)])
    out_padded, *_ = impl.gemm_fp6_a6w4_fwd_impl(padded, w, None, False)
    assert torch.equal(out, out_padded[:300])


@needs_gpu
def test_gpu_grad_and_no_grad_forward_agree_bitwise():
    torch.manual_seed(2)
    x = torch.randn(512, 1024, device="cuda", dtype=BF16)
    w = torch.randn(256, 1024, device="cuda", dtype=BF16)
    a, *_ = impl.gemm_fp6_a6w4_fwd_impl(x, w, None, True)
    b, *_ = impl.gemm_fp6_a6w4_fwd_impl(x, w, None, False)
    assert torch.equal(a, b)


@needs_gpu
def test_gpu_the_route_runs_the_ops_and_compiled_equals_eager():
    torch.manual_seed(3)
    m, n, k = 512, 512, 1024
    x = torch.randn(m, k, device="cuda", dtype=BF16, requires_grad=True)
    w = torch.randn(n, k, device="cuda", dtype=BF16, requires_grad=True)
    g = torch.randn(m, n, device="cuda", dtype=BF16)
    out = fp6_ops.gemm_fp6(x, w, trans_b=True, config=A6W4)
    ref, *_ = impl.gemm_fp6_a6w4_fwd_impl(x.detach(), w.detach(), None, False)
    assert torch.equal(out, ref)
    out.backward(g)
    gx_e, gw_e = x.grad.clone(), w.grad.clone()
    x.grad = w.grad = None
    backend_module.reset_dispatch_report()
    torch._dynamo.reset()
    compiled = torch.compile(lambda a, b: fp6_ops.gemm_fp6(a, b, trans_b=True, config=A6W4), fullgraph=True)
    out_c = compiled(x, w)
    out_c.backward(g)
    assert torch.equal(out_c, out) and torch.equal(x.grad, gx_e) and torch.equal(w.grad, gw_e)
    assert _plan_rows().get(("A6W4", "default"), 0) >= 1  # the plan was made at trace time
    torch._dynamo.reset()


@needs_gpu
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("frozen", ["x", "w"])
def test_gpu_the_gradient_of_one_input_is_the_full_backwards_bitwise(frozen, compiled):
    """An input that needs no gradient skips its GEMM; the other input's gradient is the same bytes as with both."""
    torch.manual_seed(5)
    m, n, k = 512, 512, 1024
    x0 = torch.randn(m, k, device="cuda", dtype=BF16)
    w0 = torch.randn(n, k, device="cuda", dtype=BF16)
    g = torch.randn(m, n, device="cuda", dtype=BF16)

    def run(x_grad, w_grad):
        x, w = x0.clone().requires_grad_(x_grad), w0.clone().requires_grad_(w_grad)
        f = lambda a, b: fp6_ops.gemm_fp6(a, b, trans_b=True, config=A6W4)  # noqa: E731
        if compiled:
            torch._dynamo.reset()
            f = torch.compile(f, fullgraph=True)
        out = f(x, w)
        out.backward(g)
        return out, x.grad, w.grad

    out, gx, gw = run(True, True)
    out_f, gx_f, gw_f = run(frozen != "x", frozen != "w")
    assert torch.equal(out, out_f)
    assert (gx_f is None) == (frozen == "x") and (gw_f is None) == (frozen == "w")
    if frozen == "x":
        assert torch.equal(gw, gw_f)
    else:
        assert torch.equal(gx, gx_f)
    torch._dynamo.reset()


@needs_gpu
def test_gpu_the_backward_gemms_equal_the_registered_fp4_op_bitwise():
    torch.manual_seed(4)
    m, n, k = 1024, 512, 2048
    x = torch.randn(m, k, device="cuda", dtype=BF16)
    w = torch.randn(n, k, device="cuda", dtype=BF16)
    g = torch.randn(m, n, device="cuda", dtype=BF16)
    _, xc, xs = impl.gemm_fp6_a6w4_fwd_impl(x, w, None, True)
    gx, gw, _ = impl.gemm_fp6_a6w4_bwd_impl(g, w, xc, xs, False)
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    fp4 = torch.float4_e2m1fn_x2
    g_row, g_row_s, g_col, g_col_s = h16.flydsl_quant_mxfp4_h16_dual(g, fp4)
    w_col, w_col_s = h16.flydsl_quant_mxfp4_h16_col(w, fp4)
    mx = ScalingGranularity.MX_BLOCKWISE.value
    op = torch.ops.primus_turbo.gemm_fp4_impl
    gx_op = op(g_row, g_row_s, False, w_col, w_col_s, True, BF16, False, mx, BackendType.FLYDSL.value)
    gw_op = op(
        g_col,
        g_col_s,
        False,
        xc.view(fp4),
        xs.view(torch.float8_e8m0fnu),
        True,
        BF16,
        False,
        mx,
        BackendType.FLYDSL.value,
    )
    assert torch.equal(gx, gx_op) and torch.equal(gw, gw_op)
