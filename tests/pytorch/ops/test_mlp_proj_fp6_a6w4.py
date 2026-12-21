###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 branch of ``mlp_proj_fp6`` (``Float6QuantConfig.fprop_weight_format=E2M1_X2``).

Host tests (no GPU; the packers and GEMMs are stubbed where a body runs): the two custom ops and their fakes (against the
bodies' shapes, dtypes and strides), the composition of the forward (b1 in fc1's bias epilogue, ONE legs pack of
``[o | activation]`` with no bias, ONE out-projection GEMM over Ko + F) and of the backward (the dGELU pack on the saved
biased pre-activation, ``grad_o`` and the activation's gradient as column views of one result), the autograd function, the
``mlp_proj_fp6`` route (what it refuses, the plan rows, the unsplit ``w_2=None`` form, that the default config never
reaches it) and the import hygiene of the new module (no kernel loaded, no environment variable, no selector, no model
name).
GPU tests (gfx950): forward and gradients against an fp32 MLP with out-projection at a small and at a single-block shape,
the grad and no-grad forwards, the saved pre-activation against the plain GEMM plus ``b1``, the merged against the
per-leg pack, the kernels one call runs, ``grad_o``'s layout, ``torch.compile`` against eager, and the gradients of a
subset of the inputs.
Every bitwise check leaves fc1's bias gradient out: the dGELU pack accumulates it with f32 atomics, so two calls differ in
the last bf16 place of a few elements.
"""

import ast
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
import primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl as t3_impl
import primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_a6w4_impl as impl
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.core.utils import is_gfx950_device

# the module, not the function the package re-exports under the same name
OPS = importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6")

F4 = Format.E2M1_X2
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
BF16 = torch.bfloat16
FP4 = torch.float4_e2m1fn_x2
GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))
needs_gpu = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")

# the smallest shape the A6W4 op takes: M and H multiples of 256, K, F and Ko multiples of 1024
M, K, F, KO, H = 256, 1024, 1024, 1024, 256
KP = KO + F  # the out-projection's input width


def _t(*shape, dtype=BF16, device="cpu"):
    return torch.zeros(shape, dtype=dtype, device=device)


def _u8(*shape):
    return torch.zeros(shape, dtype=torch.uint8)


@pytest.fixture(autouse=True)
def _empty_report():
    backend_module.reset_dispatch_report()
    yield
    backend_module.reset_dispatch_report()


@pytest.fixture
def host_gfx950(monkeypatch):
    """A pretend gfx950 device for the route's check, on CPU tensors."""
    monkeypatch.setattr(OPS, "is_gfx950_device", lambda device: True)


def _plan_rows():
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in backend_module.dispatch_report()
        if r["dispatcher"] == "MXFP6PlanReport"
    }


def _operands(m=M, k=K, f=F, ko=KO, h=H, bias=True):
    """``(x, w1, b1, o, w_o)``: ``w_o`` is the whole ``[H, Ko + F]`` weight."""
    return _t(m, k), _t(f, k), (_t(f) if bias else None), _t(m, ko), _t(h, ko + f)


# ── the ops and their fakes ──────────────────────────────────────────────────────────────────────────────────


def test_the_ops_are_registered_with_fakes_under_the_primus_turbo_namespace():
    for name in ("mlp_proj_fp6_a6w4_fwd_impl", "mlp_proj_fp6_a6w4_bwd_impl"):
        assert hasattr(torch.ops.primus_turbo, name), name
        assert "Tensor" in str(getattr(torch.ops.primus_turbo, name).default._schema)
    assert impl.mlp_proj_fp6_a6w4_fwd_impl._abstract_fn is not None
    assert impl.mlp_proj_fp6_a6w4_bwd_impl._abstract_fn is not None
    schema = str(torch.ops.primus_turbo.mlp_proj_fp6_a6w4_fwd_impl.default._schema)
    assert "Tensor? b1" in schema and "bool merged_act_pack" in schema and "bool want_grad" in schema


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("merged", [True, False])
def test_fwd_fake_shapes(merged, want_grad, bias):
    m, k, f, ko, h = 512, 2048, 3072, 2048, 768
    with FakeTensorMode(allow_non_fake_inputs=True):
        out, preact, xc, xcs, cc, ccs = impl.mlp_proj_fp6_a6w4_fwd_impl(
            *_operands(m, k, f, ko, h, bias), merged, want_grad
        )
    assert out.shape == (m, h) and out.dtype == BF16
    if want_grad:
        assert preact.shape == (m, f) and preact.dtype == BF16
        assert xc.shape == (k, m // 2) and xcs.shape == (k, m // 32)
        assert cc.shape == (ko + f, m // 2) and ccs.shape == (ko + f, m // 32)
        assert all(t.dtype == torch.uint8 for t in (xc, xcs, cc, ccs))
    else:
        assert all(t.numel() == 0 for t in (preact, xc, xcs, cc, ccs))


def _bwd_args(m=M, k=K, f=F, ko=KO, h=H):
    kp = ko + f
    return [
        _t(m, h),
        _t(m, f),
        _u8(k, m // 2),
        _u8(k, m // 32),
        _u8(kp, m // 2),
        _u8(kp, m // 32),
        _t(f, k),
        _t(h, kp),
    ]


def test_bwd_fake_shapes_and_grad_o_is_the_column_view_of_the_projections_input_gradient():
    m, k, f, ko, h = 512, 2048, 3072, 2048, 768
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw1, gb1, go, gwo = impl.mlp_proj_fp6_a6w4_bwd_impl(*_bwd_args(m, k, f, ko, h))
    assert (gx.shape, gw1.shape, gb1.shape, go.shape, gwo.shape) == (
        (m, k),
        (f, k),
        (f,),
        (m, ko),
        (h, ko + f),
    )
    assert all(t.dtype == BF16 for t in (gx, gw1, gb1, go, gwo))
    assert go.stride() == (ko + f, 1)  # a [M, Ko] column view of a [M, Ko + F] result


@pytest.mark.parametrize(
    "shapes,match",
    [
        (dict(m=300), "M must be a positive multiple of 256"),
        (dict(h=384), "H must be a multiple of 256"),
        (dict(k=1536), "K, F and Ko must be multiples of 1024"),
        (dict(f=1536), "K, F and Ko must be multiples of 1024"),
        (dict(ko=1536), "K, F and Ko must be multiples of 1024"),
        (dict(h=0), r"H must be a positive multiple of 256.*H=0"),
        (dict(k=0), r"K, F and Ko must be positive multiples of 1024.*K=0"),
        (dict(f=0), r"K, F and Ko must be positive multiples of 1024.*F=0"),
        (dict(ko=0), r"K, F and Ko must be positive multiples of 1024.*Ko=0"),
    ],
)
def test_the_ops_and_their_fakes_refuse_shapes_the_a6w4_linears_do_not_take(shapes, match):
    with pytest.raises(ValueError, match=match):
        impl._check(*_operands(**shapes))
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.mlp_proj_fp6_a6w4_fwd_impl(*_operands(**shapes), True, True)


@pytest.mark.parametrize("zero", ["h", "k", "f", "ko"])
def test_a_zero_size_is_refused_before_a_kernel_set_is_built(monkeypatch, zero):
    """A zero H, K, F or Ko passed the ``%`` checks (0 is a multiple of everything); H=0 failed in a launch, K=0 on a stride in the
    packer, and F=0 or Ko=0 returned without an error until the stream was synchronized. The body refuses it first: no kernel
    set is built."""

    def tripwire(*args, **kwargs):
        raise AssertionError("a kernel set was built for a zero-sized operand")

    monkeypatch.setattr(impl, "A6W4KernelSet", tripwire)
    for want_grad in (False, True):
        with pytest.raises(ValueError, match="positive multiple"):
            impl._mlp_proj_fp6_a6w4_fwd(*_operands(**{zero: 0}), True, want_grad)


def test_operand_rules_name_the_operand():
    x, w1, b1, o, w_o = _operands()
    assert impl.mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o, w_o) is None
    assert impl.mlp_proj_fp6_a6w4_shape_error(x, w1, None, o, w_o) is None
    assert "bf16" in impl.mlp_proj_fp6_a6w4_shape_error(x.float(), w1, b1, o, w_o)
    assert "o=" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o.float(), w_o)
    assert "(w_o is not)" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o, _t(KP, H).t())
    assert "(w1 is not)" in impl.mlp_proj_fp6_a6w4_shape_error(x, _t(K, F).t(), b1, o, w_o)
    assert "K mismatch" in impl.mlp_proj_fp6_a6w4_shape_error(x, _t(F, K + 1024), b1, o, w_o)
    assert "M mismatch" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, b1, _t(M + 256, KO), w_o)
    # w_o is the WHOLE weight: the two column blocks of the split form are not it
    assert "Ko + F mismatch" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o, _t(H, KO))
    assert "Ko + F mismatch" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o, _t(H, F))
    assert "Ko + F mismatch" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o, _t(H, KP + 1024))
    assert "b1 must be [F]" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, _t(F + 1), o, w_o)
    assert "contiguous bf16" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, _t(F, dtype=torch.float32), o, w_o)
    assert "2D" in impl.mlp_proj_fp6_a6w4_shape_error(x[0], w1, b1, o, w_o)
    assert "one device" in impl.mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o, _t(H, KP, device="meta"))


def test_the_backward_op_refuses_operands_that_do_not_fit():
    ok = _bwd_args(512, 1024, 1024, 1024, 256)
    m, k, f, h = 512, 1024, 1024, 256
    impl._check_bwd(*ok)
    for index, bad, match in (
        (0, _t(m, h + 256), "not one forward's shapes"),
        (1, _t(m, f).float(), "preact must be bf16"),
        (2, _u8(k, m // 2 + 1), "x_col must be"),
        (4, _u8(KP, m // 4), "cat_col must be"),
        (5, _t(KP, m // 32), "uint8"),
        (6, _t(f, k + 1024), "x_col must be"),  # w1's K is not the K the forward packed x for
        (7, _t(h, KP + 1024), "cat_col must be"),  # w_o's width is not the Ko + F the forward packed
        (
            7,
            _t(h, f),
            "not one forward's shapes",
        ),  # Ko would be 0: the split form's w_2, not the whole weight
        (7, _t(h, f + 512), "multiple of 256, H of 256 and K, F and Ko"),
    ):
        args = list(ok)
        args[index] = bad
        with pytest.raises(ValueError, match=match):
            impl._check_bwd(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            with pytest.raises(ValueError, match=match):
                impl.mlp_proj_fp6_a6w4_bwd_impl(*args)


@pytest.mark.parametrize(
    "shapes,match",
    [
        (dict(m=0), r"M must be a positive multiple of 256.*M=0"),
        (dict(h=0), r"H must be a positive multiple of 256.*H=0"),
        (dict(k=0), r"K, F and Ko must be positive multiples of 1024.*K=0 F=1024 Ko=1024"),
        (dict(f=0), r"K, F and Ko must be positive multiples of 1024.*K=1024 F=0 Ko=1024"),
        # Ko = 0 makes w_o the split form's [H, F]: the backward has always refused it as not one forward's shapes
        (dict(ko=0), r"not one forward's shapes"),
    ],
    ids=["M=0", "H=0", "K=0", "F=0", "Ko=0"],
)
def test_a_zero_size_is_refused_by_the_backward_before_a_kernel_set_is_built(monkeypatch, shapes, match):
    """A zero M, K, F or H passed the ``%`` checks of the backward (0 is a multiple of everything); a direct call then failed in a
    launch with an invalid argument (M) or on a stride in the packer (F, H), or returned empty gradients without an error (K).
    The check refuses it with the forward's wording, and the body does so before a kernel set is built. A zero Ko was refused
    already."""

    def tripwire(*args, **kwargs):
        raise AssertionError("a kernel set was built for a zero-sized operand")

    monkeypatch.setattr(impl, "A6W4KernelSet", tripwire)
    args = _bwd_args(**shapes)
    with pytest.raises(ValueError, match=match):
        impl._check_bwd(*args)
    with pytest.raises(ValueError, match=match):
        impl._mlp_proj_fp6_a6w4_bwd(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.mlp_proj_fp6_a6w4_bwd_impl(*args)


@pytest.mark.parametrize("m,k,f,ko,h", [(M, K, F, KO, H), (512, 2048, 3072, 1024, 768)])
def test_the_backward_check_still_takes_positive_aligned_sizes(m, k, f, ko, h):
    args = _bwd_args(m, k, f, ko, h)
    impl._check_bwd(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw1, gb1, go, gwo = impl.mlp_proj_fp6_a6w4_bwd_impl(*args)
    assert (gx.shape, gw1.shape, gb1.shape, go.shape, gwo.shape) == (
        (m, k),
        (f, k),
        (f,),
        (m, ko),
        (h, ko + f),
    )


# ── the bodies, with the packers and the GEMMs stubbed ───────────────────────────────────────────────────────


def _install(monkeypatch, dotted, stub):
    """Make ``from <package> import <leaf>`` inside an op body return ``stub``."""
    package, leaf = dotted.rsplit(".", 1)
    monkeypatch.setitem(sys.modules, dotted, stub)
    monkeypatch.setattr(importlib.import_module(package), leaf, stub, raising=False)


class _Spy:
    """Replaces the kernels the op bodies import by name and the MXFP4 GEMM, and records each call's arguments."""

    def __init__(self, monkeypatch, m=M, k=K, f=F, ko=KO, h=H):
        self.calls = []
        self.m, self.k, self.f, self.ko, self.h = m, k, f, ko, h
        self.gemm_outs = []  # the outputs of gemm_a6w4: fc1's preactivation, then the projection's output
        self.fp4_outs = []  # the outputs of the MXFP4 GEMMs, in call order

        self.rets = {}  # name -> the returns of its calls, in order

        def rec(name, ret):
            def fn(*args, **kwargs):
                self.calls.append((name, args, kwargs))
                result = ret(*args, **kwargs)
                self.rets.setdefault(name, []).append(result)
                return result

            return fn

        def gemm(
            aq, wq, sa, sb, n, kk, bias=None, gelu=False, row_quant=None, keep_preact=False, act_rounded=False
        ):
            c = (
                torch.arange(aq.shape[0] * n, dtype=torch.float32)
                .remainder(7)
                .sub(3)
                .div(4)
                .to(BF16)
                .view(aq.shape[0], n)
            )
            self.gemm_outs.append(c)
            return c

        _install(
            monkeypatch,
            "primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned",
            types.SimpleNamespace(gemm_a6w4=rec("gemm_a6w4", gemm)),
        )
        _install(
            monkeypatch,
            "primus_turbo.flydsl.quantization.a6w4_quant",
            types.SimpleNamespace(
                quant_w_a6w4=rec(
                    "quant_w", lambda w: (_u8(w.shape[0], w.shape[1] // 2), _u8(w.shape[0], w.shape[1] // 32))
                ),
                quant_act_a6w4=rec(
                    "quant_act", lambda x: (_u8(x.shape[0], x.shape[1]), _u8(x.shape[0] * x.shape[1] // 32))
                ),
            ),
        )
        act_dual = lambda x: (  # noqa: E731
            _u8(x.shape[0], x.shape[1]),
            _u8(x.shape[0] * x.shape[1] // 32),
            _u8(x.shape[1], x.shape[0] // 2),
            _u8(x.shape[1], x.shape[0] // 32),
        )
        act_dual_legs = lambda xs, gelus, biases=None: act_dual(  # noqa: E731
            torch.empty((xs[0].shape[0], sum(x.shape[1] for x in xs)))
        )

        def fp4_gemm(*a):
            shapes = [(m, ko + f), (h, ko + f), (m, k), (f, k)]  # grad_cat, grad_w_o, grad_x, grad_w1
            out = _t(*shapes[len(self.fp4_outs)])
            self.fp4_outs.append(out)
            return out

        _install(
            monkeypatch,
            "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel",
            types.SimpleNamespace(
                flydsl_quant_a6w4_act_dual=rec("act_dual", act_dual),
                flydsl_quant_a6w4_act_dual_legs=rec("act_dual_legs", act_dual_legs),
                flydsl_quant_a6w4_act_dual_legs_merged=rec("act_dual_legs_merged", act_dual_legs),
                flydsl_quant_mxfp4_h16_dual=rec(
                    "dual",
                    lambda g, dt: (
                        _u8(g.shape[0], g.shape[1] // 2),
                        _u8(g.shape[0], g.shape[1] // 32),
                        _u8(g.shape[1], g.shape[0] // 2),
                        _u8(g.shape[1], g.shape[0] // 32),
                    ),
                ),
                flydsl_quant_mxfp4_h16_col=rec(
                    "w_col",
                    lambda w, dt: (_u8(w.shape[1], w.shape[0] // 2), _u8(w.shape[1], w.shape[0] // 32)),
                ),
                flydsl_quant_mxfp4_h16_dual_bias_dgelu=rec(
                    "dgelu",
                    lambda d, p, dt: (
                        _u8(d.shape[0], d.shape[1] // 2),
                        _u8(d.shape[0], d.shape[1] // 32),
                        _u8(d.shape[1], d.shape[0] // 2),
                        _u8(d.shape[1], d.shape[0] // 32),
                        _t(d.shape[1]),
                    ),
                ),
            ),
        )
        monkeypatch.setattr(t3_impl, "_mxfp4_gemm", rec("gemm_fp4", fp4_gemm))

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("want_grad", [True, False])
def test_fwd_body_composition(monkeypatch, want_grad, bias, merged):
    spy = _Spy(monkeypatch)
    x, w1, b1, o, w_o = _operands(bias=bias)
    out, preact, xc, xcs, cc, ccs = impl._mlp_proj_fp6_a6w4_fwd(x, w1, b1, o, w_o, merged, want_grad)
    assert out.shape == (M, H)
    # both weights are packed in the forward layout (w1, then the whole w_o); x once (the dual pack for the wgrad, else the row pack)
    quant_w = spy.named("quant_w")
    assert len(quant_w) == 2 and quant_w[0][1][0] is w1 and quant_w[1][1][0] is w_o
    assert len(spy.named("act_dual")) == (1 if want_grad else 0)
    assert len(spy.named("quant_act")) == (0 if want_grad else 1)
    # exactly two GEMMs: fc1 with b1 in its bias epilogue (no GELU, nothing else asked of it), and ONE projection over Ko + F
    fc1, proj = spy.named("gemm_a6w4")
    assert len(spy.named("gemm_a6w4")) == 2
    assert fc1[1][4:6] == (F, K) and fc1[1][6] is b1 and fc1[2] == {}
    assert proj[1][4:6] == (H, KP) and proj[1][6] is None and proj[2] == {}
    # ONE legs pack of [o | preact]: the merged launch or the per-leg one, never both, GELU on the second leg only, no bias
    pack_name, other = (
        ("act_dual_legs_merged", "act_dual_legs") if merged else ("act_dual_legs", "act_dual_legs_merged")
    )
    assert spy.named(other) == []
    (legs,) = spy.named(pack_name)
    xs, gelus, biases = legs[1]
    assert (
        len(xs) == 2
        and xs[0] is o
        and xs[1] is spy.gemm_outs[0]
        and gelus == (False, True)
        and biases is None
    )
    assert legs[2] == {}
    # fc1 reads x's row pack and w1's pack; the projection reads the legs pack's row pack and the pack of the whole w_o
    assert fc1[1][1] is spy.rets["quant_w"][0][0] and fc1[1][3] is spy.rets["quant_w"][0][1]
    assert proj[1][1] is spy.rets["quant_w"][1][0] and proj[1][3] is spy.rets["quant_w"][1][1]
    legs_pack = spy.rets[pack_name][0]
    assert proj[1][0] is legs_pack[0] and proj[1][2] is legs_pack[1] and proj[1][0].shape == (M, KP)
    x_pack = spy.rets["act_dual"][0] if want_grad else spy.rets["quant_act"][0]
    assert fc1[1][0] is x_pack[0] and fc1[1][2] is x_pack[1]
    if want_grad:
        assert preact is spy.gemm_outs[0]  # the saved pre-activation is fc1's own output: the biased one
        assert (
            xc.data_ptr() == spy.rets["act_dual"][0][2].data_ptr()
            and cc.data_ptr() == legs_pack[2].data_ptr()
        )
        # ... and carries no attribute: one on a tensor saved for backward would keep a pack alive until then
        assert not hasattr(preact, "a6w4_dual") and "a6w4_dual" not in preact.__dict__
        assert xc.shape == (K, M // 2) and xcs.shape == (K, M // 32)
        assert cc.shape == (KP, M // 2) and ccs.shape == (KP, M // 32)
        assert all(t.dtype == torch.uint8 for t in (xc, xcs, cc, ccs))
    else:
        assert all(t.numel() == 0 for t in (preact, xc, xcs, cc, ccs))


def test_fwd_body_checks_before_any_work(monkeypatch):
    spy = _Spy(monkeypatch)
    x, w1, b1, o, w_o = _operands()
    for bad in (
        (x, w1, b1, o, _t(H, KO)),  # the split form's block, not the whole weight
        (x.float(), w1, b1, o, w_o),
        (_t(300, K), w1, b1, _t(300, KO), w_o),
    ):
        with pytest.raises(ValueError):
            impl._mlp_proj_fp6_a6w4_fwd(*bad, True, True)
    assert spy.calls == []


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("merged", [True, False])
def test_the_fwd_fake_matches_the_body(monkeypatch, want_grad, merged):
    """Same shapes, dtypes and strides from the fake as from the body (the body here runs on stubbed kernels)."""
    _Spy(monkeypatch)
    args = (*_operands(), merged, want_grad)
    real = impl._mlp_proj_fp6_a6w4_fwd(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = impl.mlp_proj_fp6_a6w4_fwd_impl(*args)
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())


def test_the_bwd_fake_matches_the_body_including_grad_o_strides(monkeypatch):
    _Spy(monkeypatch)
    args = _bwd_args()
    real = impl._mlp_proj_fp6_a6w4_bwd(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = impl.mlp_proj_fp6_a6w4_bwd_impl(*args)
    for name, r, f_ in zip(("grad_x", "grad_w1", "grad_b1", "grad_o", "grad_w_o"), real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride()), name


def test_bwd_body_composition(monkeypatch):
    spy = _Spy(monkeypatch)
    g, preact = _t(M, H), _t(M, F)
    xc, xcs, cc, ccs = _u8(K, M // 2), _u8(K, M // 32), _u8(KP, M // 2), _u8(KP, M // 32)
    w1, w_o = _t(F, K), _t(H, KP)
    gx, gw1, gb1, go, gwo = impl._mlp_proj_fp6_a6w4_bwd(g, preact, xc, xcs, cc, ccs, w1, w_o)
    assert (gx.shape, gw1.shape, gb1.shape, go.shape, gwo.shape) == ((M, K), (F, K), (F,), (M, KO), (H, KP))
    # one dual pack of the gradient, the whole w_o's col pack, the two projection GEMMs, the dGELU pack, fc1's weight col
    # pack and its two GEMMs: four MXFP4 GEMMs in all, none for a K split
    assert [c[0] for c in spy.calls] == [
        "dual",
        "w_col",
        "gemm_fp4",
        "gemm_fp4",
        "dgelu",
        "w_col",
        "gemm_fp4",
        "gemm_fp4",
    ]
    (
        (_, dual_args, _),
        (_, col_o, _),
        (_, dg, _),
        (_, wg_o, _),
        (_, dgelu_args, _),
        (_, col1, _),
        (_, dx, _),
        (_, wg1, _),
    ) = spy.calls
    assert dual_args[0] is g and dual_args[1] is FP4
    assert col_o[0] is w_o and col1[0] is w1
    # [grad_o | grad_act] contracts H: g's row pack x w_o's col pack, ONE GEMM with N = Ko + F
    assert dg[0].shape == (M, H // 2) and dg[2].shape == (KP, H // 2)
    # grad_w_o contracts M: g's col pack x the saved [o | activation] col pack, the whole [H, Ko + F]
    assert wg_o[0].shape == (H, M // 2) and wg_o[2].shape == (KP, M // 2)
    assert wg_o[2].dtype == FP4 and wg_o[3].dtype == torch.float8_e8m0fnu
    assert wg_o[2].data_ptr() == cc.data_ptr() and wg_o[3].data_ptr() == ccs.data_ptr()
    # grad_o and the activation's gradient are column views of the first GEMM's output: no copy, the row stride Ko + F
    grad_cat = spy.fp4_outs[0]
    assert go.data_ptr() == grad_cat.data_ptr() and go.stride() == (KP, 1)
    grad_act = dgelu_args[0]
    assert grad_act.shape == (M, F) and grad_act.stride() == (KP, 1)
    assert grad_act.data_ptr() == grad_cat.data_ptr() + KO * grad_cat.element_size()
    assert (
        dgelu_args[1] is preact and dgelu_args[2] is FP4
    )  # the saved BIASED pre-activation, no bias argument
    assert dx[0].shape == (M, F // 2) and dx[2].shape == (K, F // 2)  # grad_x contracts F
    assert wg1[0].shape == (F, M // 2) and wg1[2].shape == (
        K,
        M // 2,
    )  # grad_w1 contracts M: the dGELU pack x x_col
    assert wg1[2].dtype == FP4 and wg1[3].dtype == torch.float8_e8m0fnu
    assert wg1[2].data_ptr() == xc.data_ptr() and wg1[3].data_ptr() == xcs.data_ptr()
    assert gx is spy.fp4_outs[2] and gw1 is spy.fp4_outs[3] and gwo is spy.fp4_outs[1]


# ── the autograd function ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bias", [True, False])
def test_autograd_through_the_fakes(host_gfx950, bias):
    m, k, f, ko, h = 512, 2048, 3072, 2048, 768
    with FakeTensorMode(allow_non_fake_inputs=True):
        x, w1, b1, o, w_o = (
            t.requires_grad_() if t is not None else None for t in _operands(m, k, f, ko, h, bias)
        )
        out = OPS.A6W4MLPProjFunction.apply(x, w1, b1, o, w_o, True)
        assert out.shape == (m, h)
        out.backward(_t(m, h))
        assert x.grad.shape == (m, k) and w1.grad.shape == (f, k) and w_o.grad.shape == (h, ko + f)
        assert o.grad.shape == (m, ko)
        if bias:
            assert b1.grad.shape == (f,)
        # through the route, with a bias on the projection outside the ops
        out = OPS.mlp_proj_fp6(x, w1, b1, o, w_o, None, _t(h), A6W4)
        assert out.shape == (m, h) and out.requires_grad
        with torch.no_grad():
            assert not OPS.mlp_proj_fp6(x, w1, b1, o, w_o, None, config=A6W4).requires_grad


def test_autograd_returns_a_gradient_only_for_the_inputs_that_need_one(host_gfx950):
    with FakeTensorMode(allow_non_fake_inputs=True):
        x, w1, b1, o, w_o = _operands()
        w1.requires_grad_()
        OPS.mlp_proj_fp6(x, w1, b1, o, w_o, None, config=A6W4).backward(_t(M, H))
        assert w1.grad.shape == (F, K)
        assert all(t.grad is None for t in (x, b1, o, w_o))


# ── the route ────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (
            dict(fuse_bgrad_accum_pattern="megatron"),
            "fuse_bgrad_accum_pattern='megatron' is not supported by the A6W4",
        ),
        (
            dict(fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=(True, False, True, True)),
            "wgrad_overwrite is not supported by the A6W4",
        ),
        (dict(wgrad_overwrite=(False, False, False, False)), "wgrad_overwrite is not supported by the A6W4"),
        (dict(bgrad_into_main_grad=False), "bgrad_into_main_grad"),
        (dict(fuse_bgrad_accum_pattern="other"), "must be None or 'megatron'"),
    ],
)
def test_the_route_refuses_the_main_grad_arguments_before_any_work(host_gfx950, monkeypatch, kwargs, match):
    ran = []
    monkeypatch.setattr(OPS.A6W4MLPProjFunction, "apply", staticmethod(lambda *a: ran.append(a)))
    monkeypatch.setattr(OPS, "_claim_main_grads", lambda *a, **k: ran.append("claim"))
    x, w1, b1, o, w_o = _operands()
    w1.requires_grad_()
    with pytest.raises(ValueError, match=match):
        OPS.mlp_proj_fp6(x, w1, b1, o, w_o, None, None, A6W4, **kwargs)
    assert not ran and _plan_rows() == {} and not hasattr(w1, "grad_added_to_main_grad")


def test_the_route_refuses_the_split_weights_under_a6w4_and_the_unsplit_form_under_a6w6_off_tilescale(
    host_gfx950, monkeypatch
):
    # the unsplit A6W6 route checks the device before it plans (the CPU host has no GPU)
    monkeypatch.setattr(OPS, "check_mxfp6_support", lambda device: (True, ""))
    x, w1, b1, o, w_o = _operands()
    # the recipe takes the whole [H, Ko + F] weight: the two column blocks of the A6W6 form are refused, naming w_2=None
    with pytest.raises(ValueError, match="pass w_2=None and w_o as the whole"):
        OPS.mlp_proj_fp6(x, w1, b1, o, _t(H, KO), _t(H, F), None, A6W4)
    # the A6W6 recipe takes the unsplit form (one GEMM over Ko + F) only where its packs can be joined: these configs plan the aiter
    # layout, which has no joined pack, and the route says so before anything is packed
    for cfg in (
        None,
        Float6QuantConfig(),
        Float6QuantConfig(fprop_weight_format=Format.E2M3, dgrad_format=F4),
    ):
        with pytest.raises(ValueError, match=r"w_2=None .* is not available .* tilescale layout"):
            OPS.mlp_proj_fp6(x, w1, b1, o, w_o, None, None, cfg)
    assert _plan_rows() == {}


def test_the_route_refuses_unfit_operands_before_any_plan(host_gfx950, monkeypatch):
    x, w1, b1, o, w_o = _operands()
    with pytest.raises(TypeError, match="bf16"):
        OPS.mlp_proj_fp6(*(t.half() if t is not None else None for t in _operands()), None, None, A6W4)
    with pytest.raises(ValueError, match="multiple of 256.*M=300"):
        OPS.mlp_proj_fp6(*_operands(m=300), None, None, A6W4)
    with pytest.raises(ValueError, match="K, F and Ko must be multiples of 1024"):
        OPS.mlp_proj_fp6(*_operands(k=1536), None, None, A6W4)
    with pytest.raises(ValueError, match="b_out must have shape"):
        OPS.mlp_proj_fp6(x, w1, b1, o, w_o, None, _t(H + 1), A6W4)
    with pytest.raises(ValueError, match="Ko \\+ F mismatch"):
        OPS.mlp_proj_fp6(
            x, w1, b1, o, _t(H, KO), None, None, A6W4
        )  # the split form's block as the whole weight
    with pytest.raises(ValueError, match="contiguous"):
        OPS.mlp_proj_fp6(x, _t(K, F).t(), b1, o, w_o, None, None, A6W4)  # a [F, K] view of a [K, F] tensor
    monkeypatch.setattr(OPS, "is_gfx950_device", lambda device: False)
    with pytest.raises(RuntimeError, match="gfx950"):
        OPS.mlp_proj_fp6(*_operands(), None, None, A6W4)
    assert _plan_rows() == {}


def test_the_route_refuses_a_config_set_after_construction(host_gfx950):
    cfg = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
    cfg.operand_layout = "aiter"
    with pytest.raises(ValueError, match="operand_layout"):
        OPS.mlp_proj_fp6(*_operands(), None, None, cfg)
    assert _plan_rows() == {}


def test_the_route_plans_both_gemms_and_runs_the_ops(host_gfx950, monkeypatch):
    seen = []

    def fwd(*args):
        seen.append(args)
        return (_t(M, H),)

    monkeypatch.setattr(OPS, "mlp_proj_fp6_a6w4_fwd_impl", fwd)
    x, w1, b1, o, w_o = _operands()
    # triton_colsum is accepted and changes nothing (the dGELU pack finishes the bias gradient); merged_act_pack is the op's
    for triton_colsum, merged in ((False, False), (True, True)):
        out = OPS.mlp_proj_fp6(
            x, w1, b1, o, w_o, None, _t(H), A6W4, triton_colsum=triton_colsum, merged_act_pack=merged
        )
        assert out.shape == (M, H)
    assert [a[5:] for a in seen] == [
        (False, False),
        (True, False),
    ]  # no input needs a gradient: no saved packs
    assert all(
        a is b for a, b in zip(seen[0][:5], (x, w1, b1, o, w_o))
    )  # the operands go to the op as they are
    assert _plan_rows() == {("A6W4", "default"): 4}  # fc1 and the projection, twice
    # with a gradient wanted the autograd function runs
    monkeypatch.setattr(OPS.A6W4MLPProjFunction, "apply", staticmethod(lambda *a: ("autograd", a[5])))
    assert OPS.mlp_proj_fp6(x.requires_grad_(), w1, b1, o, w_o, None, None, A6W4, merged_act_pack=True) == (
        "autograd",
        True,
    )


def test_the_route_adds_b_out_outside_the_ops(host_gfx950, monkeypatch):
    monkeypatch.setattr(OPS, "mlp_proj_fp6_a6w4_fwd_impl", lambda *a: (torch.ones(M, H, dtype=BF16),))
    out = OPS.mlp_proj_fp6(*_operands(), None, torch.full((H,), 2.0, dtype=BF16), A6W4)
    assert torch.equal(out, torch.full((M, H), 3.0, dtype=BF16))


def test_the_default_config_never_reaches_the_a6w4_route(monkeypatch):
    called = []

    def a6w6(*args, **kwargs):
        called.append("a6w6")
        raise RuntimeError("a6w6 reached")

    monkeypatch.setattr(OPS, "_mlp_proj_fp6_a6w4", lambda *a, **k: called.append("a6w4"))
    monkeypatch.setattr(OPS, "_check_operands", a6w6)
    x, w1, b1, o, w_o = _operands()
    w_o_split, w_2 = _t(H, KO), _t(H, F)
    for cfg in (
        None,
        Float6QuantConfig(),
        Float6QuantConfig(fprop_weight_format=Format.E2M3, dgrad_format=F4),
    ):
        with pytest.raises(RuntimeError, match="a6w6 reached"):
            OPS.mlp_proj_fp6(x, w1, b1, o, w_o_split, w_2, None, cfg)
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


def _fresh(body: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_importing_the_ops_loads_no_a6w4_kernel():
    """The ops register at import; the FlyDSL A6W4 kernels and the H16 packers load when an op first runs."""
    got = _fresh(
        """
        import primus_turbo.pytorch as pt
        import primus_turbo.pytorch.ops.mlp_proj_fp6
        mods = ("primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned", "primus_turbo.flydsl.quantization.a6w4_quant",
                "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel")
        print(json.dumps({"loaded": [m for m in mods if m in sys.modules],
                          "ops": [hasattr(torch.ops.primus_turbo, n) for n in
                                  ("mlp_proj_fp6_a6w4_fwd_impl", "mlp_proj_fp6_a6w4_bwd_impl")]}))
        """
    )
    assert got == {"loaded": [], "ops": [True, True]}


def test_the_new_module_reads_no_environment_variable_and_loads_no_selector():
    tree = ast.parse(inspect.getsource(impl))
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
    assert not [n for n in dir(impl) if "flux" in n.lower() and not n.startswith("__")]
    assert [n for n in impl.__all__ if "flux" in n.lower()] == []
    assert "flux" not in inspect.getsource(impl).lower() and "flux" not in inspect.getsource(OPS).lower()


def test_no_new_public_name():
    import primus_turbo.pytorch as pt
    import primus_turbo.pytorch.ops as ops

    public = set(dir(pt)) | set(dir(ops)) | set(getattr(ops, "__all__", ()))
    for name in ("mlp_proj_fp6_a6w4", "A6W4MLPProjFunction", "mlp_proj_fp6_a6w4_fwd_impl"):
        assert name not in public, name
    assert OPS.__all__ == ["mlp_proj_fp6"]


# ── GPU (gfx950) ─────────────────────────────────────────────────────────────────────────────────────────────


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _proj_inputs(m, k, f, ko, h, bias=True, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    x = torch.randn(m, k, device=dev, dtype=BF16)
    w1 = torch.randn(f, k, device=dev, dtype=BF16) * 0.05
    b1 = torch.randn(f, device=dev, dtype=BF16) * 0.5 if bias else None
    o = torch.randn(m, ko, device=dev, dtype=BF16)
    w_o = torch.randn(h, ko + f, device=dev, dtype=BF16) * 0.05
    g = torch.randn(m, h, device=dev, dtype=BF16)
    return x, w1, b1, o, w_o, g


def _run(fn, x, w1, b1, o, w_o, g, grads=(True, True, True, True, True)):
    """Forward and backward of ``fn(x, w1, b1, o, w_o)`` on fresh leaves; returns the output and the gradients (None where a
    leaf needed none)."""
    leaves = [
        t.clone().requires_grad_(flag) if t is not None else None
        for t, flag in zip((x, w1, b1, o, w_o), grads)
    ]
    out = fn(*leaves)
    out.backward(g)
    return out.detach(), *(t.grad if t is not None else None for t in leaves)


def _equal(a, b):
    return torch.equal(a, b)


def _route(merged=False):
    return lambda x, w1, b1, o, w_o: OPS.mlp_proj_fp6(  # noqa: E731
        x, w1, b1, o, w_o, None, None, A6W4, merged_act_pack=merged
    )


@needs_gpu
@pytest.mark.parametrize(
    "shape", [(512, 1024, 2048, 1024, 1024), (8192, 3072, 12288, 3072, 3072)], ids=["small", "block"]
)
@pytest.mark.parametrize("bias", [True, False])
def test_gpu_forward_and_gradients_match_the_fp32_mlp_with_projection(shape, bias):
    m, k, f, ko, h = shape
    x, w1, b1, o, w_o, g = _proj_inputs(m, k, f, ko, h, bias)
    out, gx, gw1, gb1, go, gwo = _run(_route(True), x, w1, b1, o, w_o, g)
    xr, w1r, o_r, w_or = (t.float().requires_grad_() for t in (x, w1, o, w_o))
    b1r = b1.float().requires_grad_() if bias else None
    act = torch.nn.functional.gelu(xr @ w1r.T + (b1r if bias else 0.0), approximate="tanh")
    ref = torch.cat([o_r, act], 1) @ w_or.T
    ref.backward(g.float())
    assert out.shape == (m, h) and out.dtype == BF16
    # E2M3 activations by E2M1 weights, two linears and a GELU: a coarse grid, the cosine to the fp32 chain is the check
    assert _cos(out, ref) > 0.95
    assert _cos(gx, xr.grad) > 0.9 and _cos(gw1, w1r.grad) > 0.9
    assert _cos(go, o_r.grad) > 0.9 and _cos(gwo, w_or.grad) > 0.9
    assert gwo.shape == (h, ko + f) and go.shape == (m, ko)
    if bias:
        assert gb1.shape == (f,) and _cos(gb1, b1r.grad) > 0.9
    else:
        assert gb1 is None


@needs_gpu
def test_gpu_grad_and_no_grad_forward_agree_bitwise():
    x, w1, b1, o, w_o, _ = _proj_inputs(512, 1024, 2048, 1024, 1024)
    a, *_ = impl.mlp_proj_fp6_a6w4_fwd_impl(x, w1, b1, o, w_o, True, True)
    b, *_ = impl.mlp_proj_fp6_a6w4_fwd_impl(x, w1, b1, o, w_o, True, False)
    assert _equal(a, b)
    with torch.no_grad():
        assert _equal(_route(True)(x, w1, b1, o, w_o), a)


@needs_gpu
def test_gpu_the_saved_preactivation_is_the_biased_gemm_output():
    """``preact = bf16(bf16(x @ w1.T) + b1)``: the GEMM's own bias epilogue, the tensor the dGELU pack differentiates."""
    from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm
    from primus_turbo.flydsl.quantization import a6w4_quant

    x, w1, b1, o, w_o, _ = _proj_inputs(512, 1024, 2048, 1024, 1024)
    _, preact, *_ = impl.mlp_proj_fp6_a6w4_fwd_impl(x, w1, b1, o, w_o, True, True)
    aq, sa = a6w4_quant.quant_act_a6w4(x)
    wq, sb = a6w4_quant.quant_w_a6w4(w1)
    plain = gemm.gemm_a6w4(aq, wq, sa, sb, w1.shape[0], x.shape[1], None)
    assert _equal(preact, plain + b1)


@needs_gpu
def test_gpu_the_merged_and_the_per_leg_pack_change_no_bit():
    x, w1, b1, o, w_o, g = _proj_inputs(1024, 1024, 2048, 1024, 1024)
    merged = _run(_route(True), x, w1, b1, o, w_o, g)
    legs = _run(_route(False), x, w1, b1, o, w_o, g)
    for index, name in enumerate(("out", "grad_x", "grad_w1", "grad_b1", "grad_o", "grad_w_o")):
        if name == "grad_b1":
            assert _cos(merged[index], legs[index]) > 0.999  # f32 atomics
        else:
            assert _equal(merged[index], legs[index]), name


class _Tap:
    """Counts the GEMMs and the legs packs one call runs, and the shapes the GEMMs were asked for."""

    def __init__(self, monkeypatch):
        from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as module
        from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

        self.gemms, self.legs, self.merged = [], 0, 0
        real_gemm, real_legs, real_merged = (
            module.gemm_a6w4,
            h16.flydsl_quant_a6w4_act_dual_legs,
            h16.flydsl_quant_a6w4_act_dual_legs_merged,
        )

        def gemm(*args, **kwargs):
            self.gemms.append((args[4], args[5], args[6] is not None, kwargs))
            return real_gemm(*args, **kwargs)

        def legs(*args, **kwargs):
            self.legs += 1
            return real_legs(*args, **kwargs)

        def merged(*args, **kwargs):
            self.merged += 1
            return real_merged(*args, **kwargs)

        monkeypatch.setattr(module, "gemm_a6w4", gemm)
        monkeypatch.setattr(h16, "flydsl_quant_a6w4_act_dual_legs", legs)
        monkeypatch.setattr(h16, "flydsl_quant_a6w4_act_dual_legs_merged", merged)


@needs_gpu
@pytest.mark.parametrize("merged", [True, False])
def test_gpu_one_call_runs_one_pack_and_one_projection_gemm(monkeypatch, merged):
    m, k, f, ko, h = 1024, 1024, 2048, 1024, 1024
    x, w1, b1, o, w_o, _ = _proj_inputs(m, k, f, ko, h)
    tap = _Tap(monkeypatch)
    _route(merged)(x, w1, b1, o, w_o)
    # fc1 (N=F, K=K, with b1) and ONE projection GEMM (N=H, K=Ko+F, no bias)
    assert [(n, kk, bias) for n, kk, bias, _ in tap.gemms] == [(f, k, True), (h, ko + f, False)]
    assert (tap.merged, tap.legs) == ((1, 0) if merged else (0, 1))


@needs_gpu
def test_gpu_grad_o_is_a_column_view_of_the_projections_input_gradient():
    m, k, f, ko, h = 1024, 1024, 2048, 1024, 1024
    x, w1, b1, o, w_o, g = _proj_inputs(m, k, f, ko, h)
    _, preact, xc, xcs, cc, ccs = impl.mlp_proj_fp6_a6w4_fwd_impl(x, w1, b1, o, w_o, True, True)
    gx, gw1, gb1, go, gwo = impl.mlp_proj_fp6_a6w4_bwd_impl(g, preact, xc, xcs, cc, ccs, w1, w_o)
    assert go.shape == (m, ko) and go.stride() == (ko + f, 1)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = impl.mlp_proj_fp6_a6w4_bwd_impl(g, preact, xc, xcs, cc, ccs, w1, w_o)
    for real, f_ in zip((gx, gw1, gb1, go, gwo), fake):
        assert (real.shape, real.dtype, real.stride()) == (f_.shape, f_.dtype, f_.stride())


@needs_gpu
def test_gpu_compiled_equals_eager():
    x, w1, b1, o, w_o, g = _proj_inputs(512, 1024, 2048, 1024, 1024)
    fn = _route(True)
    eager = _run(fn, x, w1, b1, o, w_o, g)
    backend_module.reset_dispatch_report()
    torch._dynamo.reset()
    compiled = _run(torch.compile(fn, fullgraph=True), x, w1, b1, o, w_o, g)
    for index, name in ((0, "out"), (1, "grad_x"), (2, "grad_w1"), (4, "grad_o"), (5, "grad_w_o")):
        assert _equal(eager[index], compiled[index]), name
    assert _cos(eager[3], compiled[3]) > 0.999
    assert _plan_rows().get(("A6W4", "default"), 0) >= 2  # both GEMMs were planned at trace time
    torch._dynamo.reset()


@needs_gpu
@pytest.mark.parametrize(
    "grads",
    [(True, False, False, False, False), (False, True, True, True, True)],
    ids=["x_only", "params_and_o"],
)
def test_gpu_the_gradients_of_a_subset_of_the_inputs_are_the_full_backwards(grads):
    x, w1, b1, o, w_o, g = _proj_inputs(512, 1024, 2048, 1024, 1024)
    fn = _route(True)
    full = _run(fn, x, w1, b1, o, w_o, g)
    part = _run(fn, x, w1, b1, o, w_o, g, grads)
    assert _equal(full[0], part[0])
    for index, (flag, name) in enumerate(zip(grads, ("x", "w1", "b1", "o", "w_o")), start=1):
        assert (part[index] is not None) is flag, name
        if flag and name != "b1":
            assert _equal(full[index], part[index]), name
