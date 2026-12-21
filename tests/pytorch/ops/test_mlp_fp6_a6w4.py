###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 branch of ``mlp_fp6`` (``Float6QuantConfig.fprop_weight_format=E2M1_X2``).

Host tests (no GPU; the packers and GEMMs are stubbed where a body runs): the two custom ops and their fakes, the
composition of the forward (fc1 with the GELU-dual epilogue, the declined-store path, fc2 on the stored packs) and of
the backward (the dGELU pack on the saved biased pre-activation), the A6W4 kernel set's primitives (which kernel each one
calls with which arguments; its capabilities and refusals), the autograd function, the ``mlp_fp6`` route (what it
refuses, the plan rows, that the default config never reaches it), and the import hygiene of the new modules (no kernel
loaded, no environment variable, no selector, no model name). The halves and the interface over a stub kernel set are in
``test_fp6_halves.py``.
GPU tests (gfx950): forward and gradients against an fp32 MLP (also at a shape the epilogue cannot host), the GELU-dual
store taken against a declined store (the same pre-activation and input gradients), the grad and no-grad forwards, ``torch.compile`` against eager, and the gradients of a subset of the inputs.
Every bitwise check leaves fc1's bias gradient out: the dGELU pack accumulates it with f32 atomics, so two calls differ
in the last bf16 place of a few elements.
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

import primus_turbo.pytorch.core.backend as backend_module
import primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set as a6w4_set
import primus_turbo.pytorch.kernels.gemm.fp6_halves as halves
import primus_turbo.pytorch.kernels.gemm.fp6_kernel_set as interface
import primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl as t3_impl
import primus_turbo.pytorch.kernels.gemm.mlp_fp6_a6w4_impl as impl
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import (
    ActKind,
    ActLeg,
    GradLeg,
    Packed,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import Mxfp6Plan

# the module, not the function the package re-exports under the same name
OPS = importlib.import_module("primus_turbo.pytorch.ops.mlp_fp6")

F4 = Format.E2M1_X2
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
BF16 = torch.bfloat16
FP4 = torch.float4_e2m1fn_x2
GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))
needs_gpu = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")

# the smallest shape the A6W4 MLP takes: M, F and H multiples of 256, K and F multiples of 1024
M, K, F, H = 256, 1024, 1024, 256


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


def _operands(m=M, k=K, f=F, h=H, bias=True):
    return _t(m, k), _t(f, k), (_t(f) if bias else None), _t(h, f)


# ── the ops and their fakes ──────────────────────────────────────────────────────────────────────────────────


def test_the_ops_are_registered_with_fakes_under_the_primus_turbo_namespace():
    for name in ("mlp_fp6_a6w4_fwd_impl", "mlp_fp6_a6w4_bwd_impl"):
        assert hasattr(torch.ops.primus_turbo, name), name
        assert "Tensor" in str(getattr(torch.ops.primus_turbo, name).default._schema)
    assert impl.mlp_fp6_a6w4_fwd_impl._abstract_fn is not None
    assert impl.mlp_fp6_a6w4_bwd_impl._abstract_fn is not None
    assert "Tensor? b1" in str(torch.ops.primus_turbo.mlp_fp6_a6w4_fwd_impl.default._schema)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("want_grad", [True, False])
def test_fwd_fake_shapes(want_grad, bias):
    m, k, f, h = 512, 2048, 3072, 768
    with FakeTensorMode(allow_non_fake_inputs=True):
        x, w1, b1, w2 = _operands(m, k, f, h, bias)
        out, preact, xc, xcs, ac, acs = impl.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, want_grad)
    assert out.shape == (m, h) and out.dtype == BF16
    if want_grad:
        assert preact.shape == (m, f) and preact.dtype == BF16
        assert xc.shape == (k, m // 2) and xcs.shape == (k, m // 32)
        assert ac.shape == (f, m // 2) and acs.shape == (f, m // 32)
        assert all(t.dtype == torch.uint8 for t in (xc, xcs, ac, acs))
    else:
        assert all(t.numel() == 0 for t in (preact, xc, xcs, ac, acs))


def test_bwd_fake_shapes():
    m, k, f, h = 512, 2048, 3072, 768
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw1, gb1, gw2 = impl.mlp_fp6_a6w4_bwd_impl(
            _t(m, h),
            _t(m, f),
            _u8(k, m // 2),
            _u8(k, m // 32),
            _u8(f, m // 2),
            _u8(f, m // 32),
            _t(f, k),
            _t(h, f),
        )
    assert (gx.shape, gw1.shape, gb1.shape, gw2.shape) == ((m, k), (f, k), (f,), (h, f))
    assert all(t.dtype == BF16 for t in (gx, gw1, gb1, gw2))


@pytest.mark.parametrize(
    "shapes,match",
    [
        (dict(m=300), "M must be a positive multiple of 256"),
        (dict(k=1536), "K and F of 1024"),
        (dict(f=1536), "K and F of 1024"),
        (dict(h=384), "F and H must be multiples of 256"),
        (dict(k=0), r"K and F positive multiples of 1024.*K=0 F=\d+ H=\d+"),
        (dict(f=0), r"K and F positive multiples of 1024.*F=0"),
        (dict(h=0), r"F and H must be positive multiples of 256.*H=0"),
    ],
)
def test_the_ops_and_their_fakes_refuse_shapes_the_a6w4_linears_do_not_take(shapes, match):
    with pytest.raises(ValueError, match=match):
        impl._check(*_operands(**shapes))
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.mlp_fp6_a6w4_fwd_impl(*_operands(**shapes), True)


@pytest.mark.parametrize("zero", ["k", "f", "h"])
def test_a_zero_size_is_refused_before_a_kernel_set_is_built(monkeypatch, zero):
    """A zero K, F or H passed the ``%`` checks (0 is a multiple of everything) and then failed on a stride in the packer or in a
    launch with an invalid argument. The body refuses it first: the kernel set that holds every packer and GEMM is never built."""

    def tripwire(*args, **kwargs):
        raise AssertionError("a kernel set was built for a zero-sized operand")

    monkeypatch.setattr(impl, "A6W4KernelSet", tripwire)
    for want_grad in (False, True):
        with pytest.raises(ValueError, match="positive multiples"):
            impl._mlp_fp6_a6w4_fwd(*_operands(**{zero: 0}), want_grad)


def test_operand_rules_name_the_operand():
    x, w1, b1, w2 = _operands()
    assert impl.mlp_fp6_a6w4_shape_error(x, w1, b1, w2) is None
    assert "bf16" in impl.mlp_fp6_a6w4_shape_error(x.float(), w1, b1, w2)
    assert "w2 is not" in impl.mlp_fp6_a6w4_shape_error(x, w1, b1, _t(F, H).t())
    assert "w1 is not" in impl.mlp_fp6_a6w4_shape_error(x, _t(K, F).t(), b1, w2)
    assert "K mismatch" in impl.mlp_fp6_a6w4_shape_error(x, _t(F, K + 1024), b1, w2)
    assert "F mismatch" in impl.mlp_fp6_a6w4_shape_error(x, w1, b1, _t(H, F + 1024))
    assert "b1 must be [F]" in impl.mlp_fp6_a6w4_shape_error(x, w1, _t(F + 1), w2)
    assert "contiguous bf16" in impl.mlp_fp6_a6w4_shape_error(x, w1, _t(F, dtype=torch.float32), w2)
    assert "2D" in impl.mlp_fp6_a6w4_shape_error(x[0], w1, b1, w2)


def test_the_backward_op_refuses_operands_that_do_not_fit():
    m, k, f, h = 512, 1024, 1024, 256
    ok = [
        _t(m, h),
        _t(m, f),
        _u8(k, m // 2),
        _u8(k, m // 32),
        _u8(f, m // 2),
        _u8(f, m // 32),
        _t(f, k),
        _t(h, f),
    ]
    impl._check_bwd(*ok)
    for index, bad, match in (
        (0, _t(m, h + 256), "not one forward's shapes"),
        (1, _t(m, f).float(), "preact must be bf16"),
        (2, _u8(k, m // 2 + 1), "x_col must be"),
        (4, _u8(f, m // 4), "a_col must be"),
        (5, _t(f, m // 32), "uint8"),
        (6, _t(f, k + 1024), "x_col must be"),  # w1's K is not the K the forward packed x for
        (7, _t(h, f + 1024), "not one forward's shapes"),
    ):
        args = list(ok)
        args[index] = bad
        with pytest.raises(ValueError, match=match):
            impl._check_bwd(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            with pytest.raises(ValueError, match=match):
                impl.mlp_fp6_a6w4_bwd_impl(*args)


def _bwd_operands(m=M, k=K, f=F, h=H):
    """The backward's operands for the forward of ``x [m, k]``, ``w1 [f, k]`` and ``w2 [h, f]``."""
    return [
        _t(m, h),
        _t(m, f),
        _u8(k, m // 2),
        _u8(k, m // 32),
        _u8(f, m // 2),
        _u8(f, m // 32),
        _t(f, k),
        _t(h, f),
    ]


@pytest.mark.parametrize(
    "shapes,match",
    [
        (dict(m=0), r"M must be a positive multiple of 256.*M=0"),
        (dict(k=0), r"K and F positive multiples of 1024.*K=0 F=1024 H=256"),
        (dict(f=0), r"K and F positive multiples of 1024.*K=1024 F=0 H=256"),
        (dict(h=0), r"F and H must be positive multiples of 256.*K=1024 F=1024 H=0"),
    ],
    ids=["M=0", "K=0", "F=0", "H=0"],
)
def test_a_zero_size_is_refused_by_the_backward_before_a_kernel_set_is_built(monkeypatch, shapes, match):
    """A zero M, K, F or H passed the ``%`` checks of the backward (0 is a multiple of everything); a direct call then failed in a
    launch with an invalid argument (M) or on a stride in the packer (F, H), or returned empty gradients without an error (K).
    The check refuses it with the forward's wording, and the body does so before the kernel set that holds every packer and GEMM
    is built."""

    def tripwire(*args, **kwargs):
        raise AssertionError("a kernel set was built for a zero-sized operand")

    monkeypatch.setattr(impl, "A6W4KernelSet", tripwire)
    args = _bwd_operands(**shapes)
    with pytest.raises(ValueError, match=match):
        impl._check_bwd(*args)
    with pytest.raises(ValueError, match=match):
        impl._mlp_fp6_a6w4_bwd(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.mlp_fp6_a6w4_bwd_impl(*args)


@pytest.mark.parametrize("m,k,f,h", [(M, K, F, H), (512, 2048, 3072, 768)])
def test_the_backward_check_still_takes_positive_aligned_sizes(m, k, f, h):
    args = _bwd_operands(m, k, f, h)
    impl._check_bwd(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw1, gb1, gw2 = impl.mlp_fp6_a6w4_bwd_impl(*args)
    assert (gx.shape, gw1.shape, gb1.shape, gw2.shape) == ((m, k), (f, k), (f,), (h, f))


# ── the bodies, with the packers and the GEMMs stubbed ───────────────────────────────────────────────────────


def _install(monkeypatch, dotted, stub):
    """Make ``from <package> import <leaf>`` inside an op body return ``stub``."""
    package, leaf = dotted.rsplit(".", 1)
    monkeypatch.setitem(sys.modules, dotted, stub)
    monkeypatch.setattr(importlib.import_module(package), leaf, stub, raising=False)


class _Spy:
    """Replaces the kernels the op bodies import by name and the MXFP4 GEMM, and records each call's arguments.
    ``taken`` says whether the GELU-dual GEMM attaches the activation's packs (the store taken) or not (declined);
    ``eligible`` is what ``gelu_dual_eligible`` answers (default: the same as ``taken``; ``eligible=True, taken=False`` is
    a kernel that declines although it said it would host the store)."""

    def __init__(self, monkeypatch, m=M, k=K, f=F, h=H, taken=True, eligible=None):
        self.calls = []
        self.m, self.k, self.f, self.h, self.taken = m, k, f, h, taken
        eligible = taken if eligible is None else eligible
        self.fc1_out = None
        self.fc1_packs = None  # what the GELU-dual GEMM attached (the op pops the attribute off its output)
        self.plain_outs = []  # the outputs of the GEMM calls that are not the GELU-dual one

        def rec(name, ret):
            def fn(*args, **kwargs):
                self.calls.append((name, args, kwargs))
                return ret(*args, **kwargs)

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
            if gelu and taken:
                c.a6w4_dual = self.fc1_packs = (
                    _u8(aq.shape[0], n),
                    _u8(aq.shape[0] * n // 32),
                    _u8(n, aq.shape[0] // 2),
                    _u8(n, aq.shape[0] // 32),
                )
            if gelu:
                self.fc1_out = c
            else:
                self.plain_outs.append(c)
            return c

        _install(
            monkeypatch,
            "primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned",
            types.SimpleNamespace(
                gemm_a6w4=rec("gemm_a6w4", gemm),
                gelu_dual_eligible=rec("eligible", lambda m_, n_, k_, a_pack=1: eligible),
            ),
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
        _install(
            monkeypatch,
            "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel",
            types.SimpleNamespace(
                flydsl_quant_a6w4_act_dual=rec("act_dual", act_dual),
                flydsl_quant_a6w4_act_dual_legs=rec("act_dual_legs", act_dual_legs),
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
        shapes = iter([(m, f), (h, f), (m, k), (f, k)])  # grad_act, grad_w2, grad_x, grad_w1
        monkeypatch.setattr(t3_impl, "_mxfp4_gemm", rec("gemm_fp4", lambda *a: _t(*next(shapes))))

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("want_grad", [True, False])
def test_fwd_body_composition(monkeypatch, want_grad, bias):
    spy = _Spy(monkeypatch)
    x, w1, b1, w2 = _operands(bias=bias)
    out, preact, xc, xcs, ac, acs = impl._mlp_fp6_a6w4_fwd(x, w1, b1, w2, want_grad)
    assert out.shape == (M, H)
    # both weights are packed in the forward layout; x once (the dual pack for the weight gradient, else the row pack)
    assert len(spy.named("quant_w")) == 2
    assert len(spy.named("act_dual")) == (1 if want_grad else 0)
    assert len(spy.named("quant_act")) == (0 if want_grad else 1)
    # fc1: ONE GEMM, the GELU-dual epilogue with the bias in it, and the packs come from it (the store was taken)
    fc1, fc2 = spy.named("gemm_a6w4")
    assert fc1[1][4:6] == (F, K) and fc1[1][6] is b1
    assert fc1[2] == dict(
        gelu=True, keep_preact=True, act_rounded=False
    )  # the switches are passed, not defaulted
    assert fc2[1][4:6] == (H, F) and fc2[1][6] is None and fc2[2] == {}  # fc2 reads the epilogue's row pack
    assert fc2[1][0] is spy.fc1_packs[0] and fc2[1][2] is spy.fc1_packs[1]
    assert len(spy.named("act_dual")) == (1 if want_grad else 0)  # nothing packs the activation a second time
    assert spy.named("act_dual_legs") == []
    if want_grad:
        assert preact is spy.fc1_out  # the saved pre-activation is the epilogue's own output (the biased one)
        # ... and carries no attribute: one on a tensor saved for backward would keep fc2's packs alive until then
        assert not hasattr(preact, "a6w4_dual") and "a6w4_dual" not in preact.__dict__
        assert xc.shape == (K, M // 2) and xcs.shape == (K, M // 32)
        assert ac.data_ptr() == spy.fc1_packs[2].data_ptr()
        assert acs.data_ptr() == spy.fc1_packs[3].data_ptr()
        assert all(t.dtype == torch.uint8 for t in (xc, xcs, ac, acs))
    else:
        assert all(t.numel() == 0 for t in (preact, xc, xcs, ac, acs))


@pytest.mark.parametrize("bias", [True, False])
def test_a_shape_the_store_cannot_host_builds_the_preactivation_and_the_packs_from_the_plain_gemm(
    monkeypatch, bias
):
    """The epilogue is a hint the kernel cannot honour for every shape. When ``gelu_dual_eligible`` says no, the epilogue GEMM
    never runs: the op takes the bias-free GEMM output ``y``, saves ``preact = y + b1`` (one bf16 rounding of
    ``f32(y) + b1``) and packs the activation with the legs packer (GELU and bias in the packer, one launch, no eager f32
    pass). The epilogue GEMM's output would hold the GELU, not the pre-activation."""
    spy = _Spy(monkeypatch, taken=False)
    x, w1, b1, w2 = _operands(bias=bias)
    if bias:
        b1 = torch.linspace(-1, 1, F).to(BF16)
    out, preact, xc, xcs, ac, acs = impl._mlp_fp6_a6w4_fwd(x, w1, b1, w2, True)
    gemms = spy.named("gemm_a6w4")
    assert [c for c in gemms if c[2].get("gelu")] == []  # a shape the tiles cannot host skips the epilogue
    plain_call, fc2 = gemms
    assert plain_call[1][6] is None and plain_call[1][4:6] == (F, K)
    y = spy.plain_outs[0]
    if bias:
        assert torch.equal(preact, (y.float() + b1.float()).to(BF16))
    else:
        assert preact is y
    # x's dual pack, then ONE legs pack of the activation: a single leg, GELU on, the bias in the packer, reading ``y``
    assert len(spy.named("act_dual")) == 1
    (legs,) = spy.named("act_dual_legs")
    xs, gelus, biases = legs[1]
    assert len(xs) == 1 and xs[0] is y and gelus == (True,)
    if bias:
        assert len(biases) == 1 and biases[0] is b1
    else:
        assert biases is None
    assert fc2[1][0].shape == (M, F) and (ac.shape, acs.shape) == ((F, M // 2), (F, M // 32))


def test_an_eligible_shape_whose_gemm_attaches_no_packs_raises_instead_of_running_fc1_twice(monkeypatch):
    """``gelu_dual_eligible`` and ``gemm_a6w4``'s own choice are one function of the shape. If they ever disagreed, falling
    through to the plain path would run fc1 a second time and drop the first GEMM's output: the op raises."""
    spy = _Spy(monkeypatch, taken=False, eligible=True)
    x, w1, b1, w2 = _operands()
    with pytest.raises(RuntimeError, match=r"gelu_dual_eligible.*attached no activation packs"):
        impl._mlp_fp6_a6w4_fwd(x, w1, b1, w2, True)
    assert [c[0] for c in spy.calls if c[0] in ("eligible", "gemm_a6w4", "act_dual_legs")] == [
        "eligible",
        "gemm_a6w4",
    ]  # the epilogue GEMM ran once, nothing after it


def test_fprop_needs_no_bias_and_returns_the_epilogues_own_when_it_stored(monkeypatch):
    ks = A6W4KernelSet()
    spy = _Spy(monkeypatch, taken=False)
    a = Packed(_u8(M, K), _u8(M * K // 32))
    w = Packed(_u8(F, K // 2), _u8(F, K // 32))
    # no bias, store declined: the pre-activation is the bias-free output itself, the leg is that output with no bias for the
    # packer to add, and fprop packs nothing (the consumer's pack does, with the legs packer: no bias argument)
    res = ks.fprop(a, w, n=F, k=K, bias=None, act=ActKind.GELU_TANH, alone=True)
    y = spy.plain_outs[-1]
    assert (
        res.out is y
        and res.grad_bias is None
        and res.leg.t is y
        and res.leg.bias is None
        and res.leg.ready is None
    )
    assert [c[0] for c in spy.calls] == ["eligible", "gemm_a6w4"] and spy.named("act_dual_legs") == []
    ks.pack_act((res.leg,), joined=False, want_col=True)
    (legs,) = spy.named("act_dual_legs")
    assert legs[1][0] == (y,) and legs[1][1] == (True,) and legs[1][2] is None
    # the store was taken: the epilogue's output and packs are returned as they are, nothing else runs, and the
    # pre-activation (saved for the backward) no longer carries the attribute that holds the packs
    spy = _Spy(monkeypatch, taken=True)
    bias = torch.linspace(-1, 1, F).to(BF16)
    res = ks.fprop(a, w, n=F, k=K, bias=bias, act=ActKind.GELU_TANH, alone=True)
    assert res.out is spy.fc1_out and res.leg.t is spy.fc1_out and res.leg.bias is None
    ready = res.leg.ready
    assert (ready.row.q, ready.row.s, ready.col.q, ready.col.s) == spy.fc1_packs
    assert not hasattr(res.out, "a6w4_dual") and "a6w4_dual" not in res.out.__dict__
    assert [c[0] for c in spy.calls] == ["eligible", "gemm_a6w4"]


def test_bwd_body_composition(monkeypatch):
    spy = _Spy(monkeypatch)
    g, preact = _t(M, H), _t(M, F)
    xc, xcs, ac, acs = _u8(K, M // 2), _u8(K, M // 32), _u8(F, M // 2), _u8(F, M // 32)
    w1, w2 = _t(F, K), _t(H, F)
    gx, gw1, gb1, gw2 = impl._mlp_fp6_a6w4_bwd(g, preact, xc, xcs, ac, acs, w1, w2)
    assert (gx.shape, gw1.shape, gb1.shape, gw2.shape) == ((M, K), (F, K), (F,), (H, F))
    # one dual pack of the gradient, fc2's weight col pack, dgrad, wgrad; the dGELU pack; fc1's weight col pack, dgrad, wgrad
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
        (_, col2, _),
        (_, dg, _),
        (_, wg2, _),
        (_, dgelu_args, _),
        (_, col1, _),
        (_, dx, _),
        (_, wg1, _),
    ) = spy.calls
    assert dual_args[0] is g and dual_args[1] is FP4
    assert col2[0] is w2 and col1[0] is w1
    assert dg[0].shape == (M, H // 2) and dg[2].shape == (
        F,
        H // 2,
    )  # grad_act contracts H: g's row pack x w2's col pack
    assert wg2[0].shape == (H, M // 2) and wg2[2].shape == (
        F,
        M // 2,
    )  # grad_w2 contracts M: g's col pack x the saved a_col
    assert wg2[2].dtype == FP4 and wg2[3].dtype == torch.float8_e8m0fnu
    assert (
        dgelu_args[1] is preact and dgelu_args[2] is FP4
    )  # the saved BIASED pre-activation, no bias argument
    assert dgelu_args[0].shape == (M, F)  # grad_act, the first GEMM's output
    assert dx[0].shape == (M, F // 2) and dx[2].shape == (K, F // 2)  # grad_x contracts F
    assert wg1[0].shape == (F, M // 2) and wg1[2].shape == (
        K,
        M // 2,
    )  # grad_w1 contracts M: the dGELU pack's col pack x x_col
    assert wg1[2].dtype == FP4 and wg1[3].dtype == torch.float8_e8m0fnu


# ── the A6W4 kernel set: what each primitive runs ────────────────────────────────────────────────────────────


def test_the_capabilities_are_what_the_set_implements():
    caps = A6W4KernelSet.caps
    assert (
        caps
        == interface.Caps(
            act_in_pack=frozenset({ActKind.GELU_TANH}),
            act_grad_in_pack=frozenset({ActKind.GELU_TANH}),
            joined_legs=True,
            segmented_legs=False,
            two_source_grad_pack=False,  # the dGELU legs pack exists in the kernel module; the set does not call it
            epilogue_act=True,
            wgrad_into=False,
        )
    )
    with pytest.raises(
        dataclasses.FrozenInstanceError
    ):  # a flag is set where the code behind it is, not by a caller
        caps.joined_legs = False
    assert A6W4KernelSet.name == "A6W4"


def test_pack_act_runs_the_packer_of_its_legs(monkeypatch):
    ks = A6W4KernelSet()
    spy = _Spy(monkeypatch)
    x = _t(M, K)
    # a plain leg: the dual pack with the column operand, the row pack without
    (got,) = ks.pack_act((ActLeg(x, ActKind.NONE, None),), joined=False, want_col=True)
    assert got.col is not None and got.row.q.shape == (M, K)
    (dual,) = spy.named("act_dual")
    assert dual[1] == (x,) and spy.named("quant_act") == []
    (got,) = ks.pack_act((ActLeg(x, ActKind.NONE, None),), joined=False, want_col=False)
    assert got.col is None
    assert [c[1] for c in spy.named("quant_act")] == [(x,)] and len(spy.named("act_dual")) == 1
    # a GELU leg with a bias: the legs packer, one tuple per argument, the bias in the packer
    b = _t(K)
    ks.pack_act((ActLeg(x, ActKind.GELU_TANH, b),), joined=False, want_col=False)
    (legs,) = spy.named("act_dual_legs")
    assert legs[1] == ((x,), (True,), (b,)) and legs[2] == {}
    # joined legs: one packer call over all of them, a leg's GELU flag and bias each; no bias anywhere is None
    o, pre = _t(M, K), _t(M, K)
    spy.calls.clear()
    (got,) = ks.pack_act(
        (ActLeg(o, ActKind.NONE, None), ActLeg(pre, ActKind.GELU_TANH, None)), joined=True, want_col=True
    )
    assert got.col is not None
    (legs,) = spy.named("act_dual_legs")
    assert legs[1] == ((o, pre), (False, True), None)
    spy.calls.clear()
    ks.pack_act(
        (ActLeg(o, ActKind.NONE, None), ActLeg(pre, ActKind.GELU_TANH, b)), joined=True, want_col=True
    )
    assert spy.named("act_dual_legs")[0][1] == ((o, pre), (False, True), (None, b))


def test_pack_weight_runs_the_forward_pack_and_the_backward_column_pack_waits_for_the_backward(monkeypatch):
    ks = A6W4KernelSet()
    spy = _Spy(monkeypatch)
    w = _t(F, K)
    # the dgrad operand is packed in the backward whatever the forward is asked
    for want_bwd in (False, True):
        spy.calls.clear()
        op = ks.pack_weight(w, want_bwd=want_bwd)
        assert [(c[0], c[1]) for c in spy.calls] == [("quant_w", (w,))] and op.fwd.q.shape == (F, K // 2)
        assert op.bwd is None
    # what the backward is handed is the caller's weight, and weight_bwd runs the column pack on it
    saved = ks.save_weight(w, op)
    assert len(saved) == 1 and saved[0] is w
    spy.calls.clear()
    bwd = ks.weight_bwd(saved)
    ((name, args, kwargs),) = spy.calls
    assert name == "w_col" and args == (w, FP4) and kwargs == {} and bwd.q.shape == (K, F // 2)


def test_fprop_runs_the_gemm_in_the_mode_the_consumer_needs(monkeypatch):
    ks = A6W4KernelSet()
    a = Packed(_u8(M, K), _u8(M * K // 32))
    w = Packed(_u8(F, K // 2), _u8(F, K // 32))
    b = _t(F)
    spy = _Spy(monkeypatch)
    # no activation: a plain GEMM with the bias in its epilogue (an argument, not a keyword), no leg
    res = ks.fprop(a, w, n=F, k=K, bias=b)
    (call,) = spy.calls
    assert call[0] == "gemm_a6w4" and call[1] == (a.q, w.q, a.s, w.s, F, K, b) and call[2] == {}
    assert res.leg is None and res.grad_bias is None and res.out is spy.plain_outs[0]
    # an activation the consumer joins with other legs (not alone): the same GEMM, and the biased output is the leg
    spy.calls.clear()
    res = ks.fprop(a, w, n=F, k=K, bias=b, act=ActKind.GELU_TANH, alone=False)
    assert [c[0] for c in spy.calls] == ["gemm_a6w4"] and spy.calls[0][1][6] is b and spy.calls[0][2] == {}
    assert res.leg.t is res.out and res.leg.kind is ActKind.GELU_TANH and res.leg.bias is None
    assert res.leg.ready is None and res.grad_bias is None
    # alone and the kernel can host the store: the epilogue, the switches passed by name
    spy = _Spy(monkeypatch, taken=True)
    res = ks.fprop(a, w, n=F, k=K, bias=b, act=ActKind.GELU_TANH, alone=True)
    assert [c[0] for c in spy.calls] == ["eligible", "gemm_a6w4"]
    assert spy.calls[0][1] == (M, F, K, 0)  # a_pack 0: the activation's row is K bytes
    assert spy.calls[1][2] == dict(gelu=True, keep_preact=True, act_rounded=False)
    assert res.leg.ready is not None and res.grad_bias is None
    # alone and the store is declined: plain GEMM without the bias, the leg carries it for the pack
    spy = _Spy(monkeypatch, taken=False)
    res = ks.fprop(a, w, n=F, k=K, bias=b, act=ActKind.GELU_TANH, alone=True)
    assert [c[0] for c in spy.calls] == ["eligible", "gemm_a6w4"]
    assert spy.calls[1][1][6] is None and spy.calls[1][2] == {}
    y = spy.plain_outs[0]
    assert res.leg.t is y and res.leg.bias is b and res.leg.ready is None
    assert torch.equal(res.out, (y.float() + b.float()).to(BF16))


def test_pack_grad_runs_the_plain_pack_or_the_dgelu_pack(monkeypatch):
    ks = A6W4KernelSet()
    spy = _Spy(monkeypatch)
    g, pre = _t(M, H), _t(M, F)
    got = ks.pack_grad((GradLeg(g, ActKind.NONE, None, None),), want_bias_grad=False)
    ((name, args, kwargs),) = spy.calls
    assert name == "dual" and args == (g, FP4) and kwargs == {} and got.bias_grads == ()
    spy.calls.clear()
    got = ks.pack_grad((GradLeg(g, ActKind.GELU_TANH, pre, None),), want_bias_grad=True)
    ((name, args, kwargs),) = spy.calls
    assert name == "dgelu" and args == (g, pre, FP4) and kwargs == {}
    assert len(got.bias_grads) == 1 and got.bias_grads[0].shape == (H,)  # the pack's own column sums


def test_dgrad_and_wgrad_run_the_mxfp4_gemm_on_the_operands_as_given(monkeypatch):
    ks = A6W4KernelSet()
    spy = _Spy(monkeypatch)
    g_row, g_col = Packed(_u8(M, H // 2), _u8(M, H // 32)), Packed(_u8(H, M // 2), _u8(H, M // 32))
    w_bwd, a_col = Packed(_u8(F, H // 2), _u8(F, H // 32)), Packed(_u8(F, M // 2), _u8(F, M // 32))
    ks.dgrad(g_row, w_bwd)
    ks.wgrad(g_col, a_col)
    dgrad, wgrad = spy.named("gemm_fp4")
    assert dgrad[1] == (g_row.q, g_row.s, w_bwd.q, w_bwd.s)
    assert wgrad[1] == (g_col.q, g_col.s, a_col.q, a_col.s)


def test_saved_returns_the_bytes_and_restore_types_them_back():
    ks = A6W4KernelSet()
    col = Packed(_u8(F, M // 2).view(FP4), _u8(F, M // 32).view(torch.float8_e8m0fnu))
    q, s = ks.saved(col)
    assert q.dtype == torch.uint8 and s.dtype == torch.uint8 and q.data_ptr() == col.q.data_ptr()
    back = ks.restore((q, s))
    assert back.q.dtype == FP4 and back.s.dtype == torch.float8_e8m0fnu and back.q.data_ptr() == q.data_ptr()


def test_the_set_refuses_what_it_does_not_implement_before_any_kernel_runs(monkeypatch):
    ks = A6W4KernelSet()
    spy = _Spy(monkeypatch)
    leg, other = ActLeg(_t(M, K), ActKind.NONE, None), ActLeg(_t(M, K), ActKind.GELU_TANH, None)
    with pytest.raises(NotImplementedError, match="A6W4 kernel set has no segmented_legs"):
        ks.pack_act((leg, other), joined=False, want_col=True)
    g = GradLeg(_t(M, H), ActKind.NONE, None, None)
    with pytest.raises(NotImplementedError, match="A6W4 kernel set has no two_source_grad_pack"):
        ks.pack_grad((g, g), want_bias_grad=False)
    mxfp4 = Packed(_u8(H, M // 2), _u8(H, M // 32))
    with pytest.raises(NotImplementedError, match="A6W4 kernel set has no wgrad_into"):
        ks.wgrad(mxfp4, mxfp4, into=_t(H, H))
    with pytest.raises(NotImplementedError, match="plain gradient pack with a bias gradient"):
        ks.pack_grad((g,), want_bias_grad=True)
    pre = _t(M, F)
    for bad in (
        GradLeg(_t(M, F), ActKind.GELU_TANH, None, None),
        GradLeg(_t(M, F), ActKind.GELU_TANH, pre, _t(F)),
    ):
        with pytest.raises(ValueError, match="takes no bias input"):
            ks.pack_grad((bad,), want_bias_grad=True)
    assert spy.calls == []  # nothing ran


# ── the autograd function ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bias", [True, False])
def test_autograd_through_the_fakes(host_gfx950, bias):
    m, k, f, h = 512, 2048, 3072, 768
    with FakeTensorMode(allow_non_fake_inputs=True):
        x, w1, b1, w2 = (t.requires_grad_() if t is not None else None for t in _operands(m, k, f, h, bias))
        out = OPS.A6W4MLPFunction.apply(x, w1, b1, w2)
        assert out.shape == (m, h)
        out.backward(_t(m, h))
        assert x.grad.shape == (m, k) and w1.grad.shape == (f, k) and w2.grad.shape == (h, f)
        if bias:
            assert b1.grad.shape == (f,)
        # through the route, with a bias on fc2 outside the ops
        out = OPS.mlp_fp6(x, w1, b1, w2, _t(h), A6W4)
        assert out.shape == (m, h) and out.requires_grad
        with torch.no_grad():
            assert not OPS.mlp_fp6(x, w1, b1, w2, config=A6W4).requires_grad


def test_autograd_returns_a_gradient_only_for_the_inputs_that_need_one(host_gfx950):
    with FakeTensorMode(allow_non_fake_inputs=True):
        x, w1, b1, w2 = _operands()
        w1.requires_grad_()
        OPS.mlp_fp6(x, w1, b1, w2, config=A6W4).backward(_t(M, H))
        assert w1.grad.shape == (F, K) and x.grad is None and b1.grad is None and w2.grad is None


# ── the route ────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (
            dict(fuse_bgrad_accum_pattern="megatron"),
            "fuse_bgrad_accum_pattern='megatron' is not supported by the A6W4",
        ),
        (
            dict(fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=(True, False, True)),
            "wgrad_overwrite is not supported by the A6W4",
        ),
        (dict(wgrad_overwrite=(False, False, False)), "wgrad_overwrite is not supported by the A6W4"),
        (dict(bgrad_into_main_grad=False), "bgrad_into_main_grad"),
        (dict(fuse_bgrad_accum_pattern="other"), "must be None or 'megatron'"),
    ],
)
def test_the_route_refuses_the_main_grad_arguments_before_any_work(host_gfx950, monkeypatch, kwargs, match):
    ran = []
    monkeypatch.setattr(OPS.A6W4MLPFunction, "apply", staticmethod(lambda *a: ran.append(a)))
    monkeypatch.setattr(OPS, "_claim_main_grads", lambda *a, **k: ran.append("claim"))
    w1 = _t(F, K).requires_grad_()
    with pytest.raises(ValueError, match=match):
        OPS.mlp_fp6(_t(M, K), w1, _t(F), _t(H, F), config=A6W4, **kwargs)
    assert not ran and _plan_rows() == {} and not hasattr(w1, "grad_added_to_main_grad")


def test_the_route_refuses_unfit_operands_before_any_plan(host_gfx950, monkeypatch):
    with pytest.raises(TypeError, match="bf16"):
        OPS.mlp_fp6(*(t.half() if t is not None else None for t in _operands()), config=A6W4)
    with pytest.raises(ValueError, match="multiples of 256.*M=300"):
        OPS.mlp_fp6(*_operands(m=300), config=A6W4)
    with pytest.raises(ValueError, match="K and F of 1024"):
        OPS.mlp_fp6(*_operands(k=1536), config=A6W4)
    with pytest.raises(ValueError, match="b2 must have shape"):
        OPS.mlp_fp6(*_operands(), _t(H + 1), A6W4)
    x, w1, b1, w2 = _operands()
    with pytest.raises(ValueError, match="contiguous"):
        OPS.mlp_fp6(x, _t(K, F).t(), b1, w2, config=A6W4)  # a [F, K] view of a [K, F] tensor
    monkeypatch.setattr(OPS, "is_gfx950_device", lambda device: False)
    with pytest.raises(RuntimeError, match="gfx950"):
        OPS.mlp_fp6(*_operands(), config=A6W4)
    assert _plan_rows() == {}


def test_the_route_refuses_a_config_set_after_construction(host_gfx950):
    cfg = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
    cfg.operand_layout = "aiter"
    with pytest.raises(ValueError, match="operand_layout"):
        OPS.mlp_fp6(*_operands(), config=cfg)
    assert _plan_rows() == {}


def test_the_route_plans_both_linears_and_runs_the_ops(host_gfx950, monkeypatch):
    seen = []

    def fwd(*args):
        seen.append(args)
        return (_t(M, H),)

    monkeypatch.setattr(OPS, "mlp_fp6_a6w4_fwd_impl", fwd)
    x, w1, b1, w2 = _operands()
    for triton_colsum in (
        False,
        True,
    ):  # accepted, and changes nothing (the dGELU pack finishes the bias gradient)
        out = OPS.mlp_fp6(x, w1, b1, w2, _t(H), A6W4, triton_colsum=triton_colsum)
        assert out.shape == (M, H)
    assert [a[4] for a in seen] == [False, False]  # no input needs a gradient: no saved packs
    assert all(a is b for a, b in zip(seen[0][:4], (x, w1, b1, w2)))  # the operands go to the op as they are
    assert _plan_rows() == {("A6W4", "default"): 4}  # fc1 and fc2, twice
    # with a gradient wanted the autograd function runs
    monkeypatch.setattr(OPS.A6W4MLPFunction, "apply", staticmethod(lambda *a: "autograd"))
    assert OPS.mlp_fp6(_t(M, K).requires_grad_(), w1, b1, w2, config=A6W4) == "autograd"


def test_the_default_config_never_reaches_the_a6w4_route(monkeypatch):
    called = []
    monkeypatch.setattr(OPS, "_mlp_fp6_a6w4", lambda *a, **k: called.append("a6w4"))
    monkeypatch.setattr(OPS, "check_mxfp6_support", lambda device: (True, ""))
    monkeypatch.setattr(OPS, "mxfp6_linear_plan", lambda *a, **k: Mxfp6Plan("aiter", "aiter", "aiter", {}))
    monkeypatch.setattr(OPS, "mlp_fp6_fwd_impl", lambda *a: called.append("a6w6") or ("sentinel",))
    x, w1, b1, w2 = _operands()
    with torch.no_grad():
        for cfg in (
            None,
            Float6QuantConfig(),
            Float6QuantConfig(fprop_weight_format=Format.E2M3, dgrad_format=F4),
        ):
            assert OPS.mlp_fp6(x, w1, b1, w2, config=cfg) == "sentinel"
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


def test_importing_the_ops_loads_no_a6w4_kernel():
    """The ops register at import; the FlyDSL A6W4 kernels and the H16 packers load when an op first runs."""
    got = _fresh(
        """
        import primus_turbo.pytorch as pt
        import primus_turbo.pytorch.ops.mlp_fp6
        import primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set
        import primus_turbo.pytorch.kernels.gemm.fp6_halves
        mods = ("primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned", "primus_turbo.flydsl.quantization.a6w4_quant",
                "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel")
        print(json.dumps({"loaded": [m for m in mods if m in sys.modules],
                          "ops": [hasattr(torch.ops.primus_turbo, n) for n in
                                  ("mlp_fp6_a6w4_fwd_impl", "mlp_fp6_a6w4_bwd_impl")]}))
        """
    )
    assert got == {"loaded": [], "ops": [True, True]}


def test_the_new_modules_read_no_environment_variable_and_load_no_selector():
    for module in (impl, a6w4_set, halves, interface):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                pytest.fail(f"{module.__name__} line {node.lineno}: environment access")
            if isinstance(node, ast.Name) and node.id in ("environ", "getenv", "envs", "os"):
                pytest.fail(f"{module.__name__} line {node.lineno}: {node.id}")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                assert not any("flux" in n or n.endswith("mxfp4_quant_kernel") for n in names), (
                    module.__name__,
                    node.lineno,
                    names,
                )
        assert not [n for n in dir(module) if "flux" in n.lower() and not n.startswith("__")]
        assert [n for n in module.__all__ if "flux" in n.lower()] == []
        assert "flux" not in inspect.getsource(module).lower()
    assert "flux" not in inspect.getsource(OPS).lower()


def test_no_new_public_name():
    import primus_turbo.pytorch as pt
    import primus_turbo.pytorch.ops as ops

    public = set(dir(pt)) | set(dir(ops)) | set(getattr(ops, "__all__", ()))
    for name in (
        "mlp_fp6_a6w4",
        "A6W4MLPFunction",
        "mlp_fp6_a6w4_fwd_impl",
        "A6W4KernelSet",
        "KernelSet",
        "compose_mlp_fwd",
        "produce_fwd",
        "ActKind",
    ):
        assert name not in public, name
    assert OPS.__all__ == ["mlp_fp6"]


# ── GPU (gfx950) ─────────────────────────────────────────────────────────────────────────────────────────────


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _mlp_inputs(m, k, f, h, bias=True, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    x = torch.randn(m, k, device=dev, dtype=BF16)
    w1 = torch.randn(f, k, device=dev, dtype=BF16) * 0.05
    b1 = torch.randn(f, device=dev, dtype=BF16) * 0.5 if bias else None
    w2 = torch.randn(h, f, device=dev, dtype=BF16) * 0.05
    g = torch.randn(m, h, device=dev, dtype=BF16)
    return x, w1, b1, w2, g


def _run(fn, x, w1, b1, w2, g, grads=(True, True, True, True)):
    """Forward and backward of ``fn(x, w1, b1, w2)`` on fresh leaves; returns the output and the gradients (None where a
    leaf needed none)."""
    leaves = [
        t.clone().requires_grad_(flag) if t is not None else None for t, flag in zip((x, w1, b1, w2), grads)
    ]
    out = fn(*leaves)
    out.backward(g)
    return out.detach(), *(t.grad if t is not None else None for t in leaves)


def _equal(a, b):
    return torch.equal(a, b)


@needs_gpu
@pytest.mark.parametrize("bias", [True, False])
def test_gpu_forward_and_gradients_match_the_fp32_mlp(bias):
    m, k, f, h = 512, 1024, 2048, 1024
    x, w1, b1, w2, g = _mlp_inputs(m, k, f, h, bias)
    out, gx, gw1, gb1, gw2 = _run(lambda *a: OPS.mlp_fp6(*a, config=A6W4), x, w1, b1, w2, g)
    xr, w1r, w2r = (t.float().requires_grad_() for t in (x, w1, w2))
    b1r = b1.float().requires_grad_() if bias else None
    ref = torch.nn.functional.gelu(xr @ w1r.T + (b1r if bias else 0.0), approximate="tanh") @ w2r.T
    ref.backward(g.float())
    assert out.shape == (m, h) and out.dtype == BF16
    # E2M3 activations by E2M1 weights, two linears and a GELU: a coarse grid, the cosine to the fp32 MLP is the check
    assert _cos(out, ref) > 0.95
    assert _cos(gx, xr.grad) > 0.9 and _cos(gw1, w1r.grad) > 0.9 and _cos(gw2, w2r.grad) > 0.9
    if bias:
        assert gb1.shape == (f,) and _cos(gb1, b1r.grad) > 0.9
    else:
        assert gb1 is None


@needs_gpu
def test_gpu_grad_and_no_grad_forward_agree_bitwise():
    x, w1, b1, w2, _ = _mlp_inputs(512, 1024, 2048, 1024)
    a, *_ = impl.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, True)
    b, *_ = impl.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, False)
    assert _equal(a, b)
    with torch.no_grad():
        assert _equal(OPS.mlp_fp6(x, w1, b1, w2, config=A6W4), a)


@needs_gpu
def test_gpu_the_saved_preactivation_is_the_biased_gemm_output():
    """``preact = bf16(bf16(x @ w1.T) + b1)``: the GEMM's own bias epilogue, the tensor the dGELU pack differentiates."""
    from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm
    from primus_turbo.flydsl.quantization import a6w4_quant

    x, w1, b1, w2, _ = _mlp_inputs(512, 1024, 2048, 1024)
    _, preact, *_ = impl.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, True)
    aq, sa = a6w4_quant.quant_act_a6w4(x)
    wq, sb = a6w4_quant.quant_w_a6w4(w1)
    plain = gemm.gemm_a6w4(aq, wq, sa, sb, w1.shape[0], x.shape[1], None)
    assert _equal(preact, plain + b1)


class _TapGemm:
    """Counts the GELU-dual GEMMs the A6W4 MLP runs, how many of them attached the activation's packs, and the legs packs
    it ran in their place. ``decline`` makes the kernel report that it cannot host the fused store
    (``gelu_dual_eligible`` False), which is what a shape its tiles cannot host gets: the op then runs the plain GEMM and
    the legs pack and never the epilogue GEMM."""

    def __init__(self, monkeypatch, decline=False):
        from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as module
        from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

        self.epilogue = self.taken = self.legs = 0
        real, real_legs = module.gemm_a6w4, h16.flydsl_quant_a6w4_act_dual_legs

        def gemm(*args, **kwargs):
            c = real(*args, **kwargs)
            if kwargs.get("gelu"):
                self.epilogue += 1
                self.taken += getattr(c, "a6w4_dual", None) is not None
            return c

        def legs(*args, **kwargs):
            self.legs += 1
            return real_legs(*args, **kwargs)

        monkeypatch.setattr(module, "gemm_a6w4", gemm)
        monkeypatch.setattr(h16, "flydsl_quant_a6w4_act_dual_legs", legs)
        if decline:
            monkeypatch.setattr(module, "gelu_dual_eligible", lambda *args, **kwargs: False)


@needs_gpu
def test_gpu_a_declined_gelu_dual_store_keeps_the_preactivation_and_the_gradients(monkeypatch):
    """At this shape (M=8192, K=3072, F=12288, H=3072) the epilogue's store is taken; with the kernel reporting that it
    cannot host it (``gelu_dual_eligible`` False, which is what a shape the tiles cannot host gets) the op builds the
    pre-activation and the packs from the plain GEMM. The pre-activation, and so ``grad_x`` and ``grad_w1``, are the same
    bytes as with the store taken; ``out`` and ``grad_w2`` read the activation's packs, which differ in a few bytes (the
    epilogue's GELU and torch's differ by one bf16 place on a small, input-dependent fraction of the f32 sums), so they
    agree to a cosine of 1 - 1e-6 and not bitwise."""
    from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm

    m, k, f, h = 8192, 3072, 12288, 3072
    if not gemm.gelu_dual_eligible(m, f, k):
        pytest.skip("the GELU-dual store is not eligible at this shape on this kernel")
    x, w1, b1, w2, g = _mlp_inputs(m, k, f, h)
    fn = lambda *a: OPS.mlp_fp6(*a, config=A6W4)  # noqa: E731
    tap = _TapGemm(monkeypatch)
    taken = _run(fn, x, w1, b1, w2, g)
    preact_taken = impl.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, True)[1]
    assert (tap.epilogue, tap.taken, tap.legs) == (2, 2, 0)
    assert not hasattr(preact_taken, "a6w4_dual")  # the saved tensor does not keep fc2's packs alive
    monkeypatch.undo()
    tap = _TapGemm(monkeypatch, decline=True)
    declined = _run(fn, x, w1, b1, w2, g)
    preact_declined = impl.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, True)[1]
    assert (tap.epilogue, tap.taken, tap.legs) == (0, 0, 2)
    assert _equal(preact_taken, preact_declined)
    for index, name in ((1, "grad_x"), (2, "grad_w1")):
        assert _equal(taken[index], declined[index]), name
    for index, name in ((0, "out"), (4, "grad_w2")):
        assert _cos(taken[index], declined[index]) > 1 - 1e-6, name
    assert _cos(taken[3], declined[3]) > 0.999  # grad_b1: f32 atomics


@needs_gpu
def test_gpu_a_shape_the_epilogue_cannot_host_runs_without_it_and_its_gradients_are_right():
    """(N, K) = (2048, 2048) is a shape whose tiles cannot host the fused store: fc1 runs as the plain GEMM, and the saved
    pre-activation is still ``bf16(bf16(x @ w1.T) + b1)``, so the gradients are the fp32 MLP's."""
    from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm
    from primus_turbo.flydsl.quantization import a6w4_quant

    m, k, f, h = 1024, 2048, 2048, 1024
    if gemm.gelu_dual_eligible(m, f, k):
        pytest.skip("this shape became eligible for the GELU-dual store; pick another one")
    x, w1, b1, w2, g = _mlp_inputs(m, k, f, h)
    out, preact, *_ = impl.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, True)
    aq, sa = a6w4_quant.quant_act_a6w4(x)
    wq, sb = a6w4_quant.quant_w_a6w4(w1)
    assert _equal(preact, gemm.gemm_a6w4(aq, wq, sa, sb, f, k, None) + b1)
    _, gx, gw1, gb1, gw2 = _run(lambda *a: OPS.mlp_fp6(*a, config=A6W4), x, w1, b1, w2, g)
    xr, w1r, w2r, b1r = (t.float().requires_grad_() for t in (x, w1, w2, b1))
    ref = torch.nn.functional.gelu(xr @ w1r.T + b1r, approximate="tanh") @ w2r.T
    ref.backward(g.float())
    assert _cos(out, ref) > 0.95
    assert _cos(gx, xr.grad) > 0.9 and _cos(gw1, w1r.grad) > 0.9 and _cos(gw2, w2r.grad) > 0.9
    assert _cos(gb1, b1r.grad) > 0.9


@needs_gpu
def test_gpu_compiled_equals_eager():
    x, w1, b1, w2, g = _mlp_inputs(512, 1024, 2048, 1024)
    fn = lambda *a: OPS.mlp_fp6(*a, config=A6W4)  # noqa: E731
    eager = _run(fn, x, w1, b1, w2, g)
    backend_module.reset_dispatch_report()
    torch._dynamo.reset()
    compiled = _run(torch.compile(fn, fullgraph=True), x, w1, b1, w2, g)
    for index, name in ((0, "out"), (1, "grad_x"), (2, "grad_w1"), (4, "grad_w2")):
        assert _equal(eager[index], compiled[index]), name
    assert _cos(eager[3], compiled[3]) > 0.999
    assert _plan_rows().get(("A6W4", "default"), 0) >= 2  # both linears were planned at trace time
    torch._dynamo.reset()


@needs_gpu
@pytest.mark.parametrize(
    "grads", [(True, False, False, False), (False, True, True, True)], ids=["x_only", "params_only"]
)
def test_gpu_the_gradients_of_a_subset_of_the_inputs_are_the_full_backwards(grads):
    x, w1, b1, w2, g = _mlp_inputs(512, 1024, 2048, 1024)
    fn = lambda *a: OPS.mlp_fp6(*a, config=A6W4)  # noqa: E731
    full = _run(fn, x, w1, b1, w2, g)
    part = _run(fn, x, w1, b1, w2, g, grads)
    assert _equal(full[0], part[0])
    for index, (flag, name) in enumerate(zip(grads, ("x", "w1", "b1", "w2")), start=1):
        assert (part[index] is not None) is flag, name
        if flag and name != "b1":
            assert _equal(full[index], part[index]), name
