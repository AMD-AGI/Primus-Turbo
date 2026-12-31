###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``linear_act_fp6`` (A6W4) and the consumer of its ``PendingActivation``, ``mlp_proj_fp6(act, None, None, o, w_o, None)``.

Host tests (no GPU) run the real public ops, autograd functions, custom ops, fakes, kernel set and halves over torch-only
stand-ins for the A6W4 kernels (``a6w4_host_kernels``: lossy deterministic E2M1 packs of the real byte shapes, torch's GELU and
its derivative), on CPU tensors. They pin:

* the ops and their fakes (shapes, dtypes, strides, the refusals before any work);
* the ONE weight (``linear1``: the QKV rows and the MLP's input rows as one ``[N, K]`` parameter), its gradient, and the
  activation's bias ``[act_features]`` (the one bias form: the head's columns get zeros, the whole ``[N]`` width is refused);
* the kernel sequence of a block: forward one activation dual, one GEMM over all ``N``, one legs pack, one GEMM over Ko + F;
  backward one dual pack, one dgrad over Ko + F, the dGELU two-source pack, one dgrad over all ``N`` and two wgrads;
* the whole block bit for bit against a reference with an explicit GELU and autograd (eager, activation checkpointing,
  ``torch.compile(fullgraph=True)`` on ``aot_eager``, and a graph break between producer and consumer), for every bias form,
  plus the gradient carrier, an activation with two consumers, one nobody consumes, ``materialize()``;
* the route (what ``linear_act_fp6`` and ``mlp_proj_fp6`` refuse, the plan rows) and the import hygiene of the new modules.

The GPU test (gfx950) runs the real kernels on a block-sized shape against an fp32 chain; bitwise rows against the kernels
composed by hand are in ``test_fp6_fused_ops_gfx950.py``.
"""

import ast
import functools
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

import primus_turbo.pytorch.core.backend as backend_module
import primus_turbo.pytorch.kernels.gemm.linear_act_fp6_a6w4_impl as impl
import primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_a6w4_impl as proj_impl
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.core.pending_activation import ActKind, PendingActivation
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import GradLeg
from tests.pytorch.ops import a6w4_host_kernels as kernels

# the modules, not the functions the package re-exports under the same names
LIN = importlib.import_module("primus_turbo.pytorch.ops.linear_act_fp6")
PROJ = importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6")

F4 = Format.E2M1_X2
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
BF16 = torch.bfloat16
GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))
needs_gpu = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")

# the smallest shapes the ops take: the weight [N, K] (N = NQ + F, the activation the last F), the head is as wide
# as the projection's attention leg (Ko = NQ), w_o [H, Ko + F]
M, K, NQ, F, H = 256, 1024, 1024, 1024, 256
KO = NQ
N, KP = NQ + F, KO + F


def attn(head):  # the attention stand-in between the producer and the consumer: exact and differentiable
    return head * 2


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    a, b = a.detach().contiguous(), b.detach().contiguous()
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.fixture(autouse=True)
def _empty_report():
    backend_module.reset_dispatch_report()
    yield
    backend_module.reset_dispatch_report()


@pytest.fixture
def host(monkeypatch):
    """The stand-in kernels installed, a pretend gfx950 device for the routes' checks; returns the call recorder."""
    calls = kernels.install(monkeypatch)
    monkeypatch.setattr(LIN, "is_gfx950_device", lambda device: True)
    monkeypatch.setattr(PROJ, "is_gfx950_device", lambda device: True)
    return calls


def _plan_rows():
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in backend_module.dispatch_report()
        if r["dispatcher"] == "MXFP6PlanReport"
    }


def _t(*shape, dtype=BF16):
    return torch.zeros(shape, dtype=dtype)


# ── operands ─────────────────────────────────────────────────────────────────────────────────────────────────

BIAS_FORMS = ("act_only", "none")


class Leaves:
    """Fresh leaves of one block (same values for the same seed): x, the ONE weight ``w`` ``[N, K]``, the bias in the form ``bias``
    (``act_only``: the activation's ``[F]``, the head's columns get zeros; ``none``) and ``w_o``."""

    def __init__(self, seed=0, bias="act_only"):
        torch.manual_seed(seed)
        self.x = torch.randn(M, K, dtype=BF16).requires_grad_()
        self.w = (torch.randn(N, K, dtype=BF16) * 0.05).requires_grad_()
        b_m = torch.randn(F, dtype=BF16) * 0.5
        self.bias_form = bias
        leaf = lambda t: t.clone().requires_grad_()  # noqa: E731
        self.bs = {
            "act_only": lambda: [leaf(b_m)],
            "none": lambda: [],
        }[bias]()
        self.w_o = (torch.randn(H, KP, dtype=BF16) * 0.05).requires_grad_()
        self.g = torch.randn(M, H, dtype=BF16)

    @property
    def bias_arg(self):
        """``bias`` as ``linear_act_fp6`` takes it."""
        return self.bs[0] if self.bs else None

    @property
    def joined_bias(self):
        """The bias ``[N]`` the op adds (the head's columns add zeros), for the reference; differentiable."""
        if self.bias_form == "none":
            return None
        return torch.cat([torch.zeros(NQ, dtype=BF16), self.bs[0]])

    def tensors(self):
        """Every leaf in a fixed order: x, the weight, the bias if there is one, w_o."""
        return [self.x, self.w, *self.bs, self.w_o]


def fused(leaves: Leaves, merged=True, config=A6W4, x=None):
    head, act = LIN.linear_act_fp6(
        leaves.x if x is None else x, leaves.w, leaves.bias_arg, config, act_features=F
    )
    return PROJ.mlp_proj_fp6(
        act, None, None, attn(head), leaves.w_o, None, None, config, merged_act_pack=merged
    )


def reference(leaves: Leaves):
    return kernels.reference_block(leaves.x, leaves.w, leaves.joined_bias, leaves.w_o, F, attn)


def run(block, leaves: Leaves):
    """Forward and backward of ``block(leaves)``: ``(out, [gradient of each leaf in leaves.tensors() order])``."""
    out = block(leaves)
    out.backward(leaves.g)
    return out.detach(), [t.grad for t in leaves.tensors()]


def assert_same(got, want, what):
    (out_a, grads_a), (out_b, grads_b) = got, want
    assert _bits_equal(out_a, out_b), f"{what}: output"
    for i, (a, b) in enumerate(zip(grads_a, grads_b)):
        assert a is not None and b is not None, f"{what}: leaf {i} has no gradient"
        assert _bits_equal(a, b), f"{what}: gradient of leaf {i} (shape {tuple(b.shape)})"


# ── the ops and their fakes ──────────────────────────────────────────────────────────────────────────────────


def test_the_ops_are_registered_with_fakes_under_the_primus_turbo_namespace():
    names = (
        "linear_act_fp6_a6w4_fwd_impl",
        "linear_act_fp6_a6w4_bwd_impl",
        "mlp_proj_fp6_a6w4_act_fwd_impl",
        "mlp_proj_fp6_a6w4_act_bwd_impl",
    )
    for name in names:
        assert hasattr(torch.ops.primus_turbo, name), name
    for op in (
        impl.linear_act_fp6_a6w4_fwd_impl,
        impl.linear_act_fp6_a6w4_bwd_impl,
        proj_impl.mlp_proj_fp6_a6w4_act_fwd_impl,
        proj_impl.mlp_proj_fp6_a6w4_act_bwd_impl,
    ):
        assert op._abstract_fn is not None
    schema = str(torch.ops.primus_turbo.linear_act_fp6_a6w4_fwd_impl.default._schema)
    assert "Tensor w" in schema and "Tensor? bias" in schema and "bool want_grad" in schema
    assert "act_features" in str(torch.ops.primus_turbo.linear_act_fp6_a6w4_bwd_impl.default._schema)
    assert "bool merged_act_pack" in str(
        torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl.default._schema
    )


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("want_grad", [True, False])
def test_producer_fwd_fake_shapes(want_grad, bias):
    m, k, n = 512, 2048, 4096
    with FakeTensorMode(allow_non_fake_inputs=True):
        out, xc, xcs = impl.linear_act_fp6_a6w4_fwd_impl(
            _t(m, k), _t(n, k), _t(n) if bias else None, want_grad
        )
    assert out.shape == (m, n) and out.dtype == BF16
    if want_grad:
        assert xc.shape == (k, m // 2) and xcs.shape == (k, m // 32) and xc.dtype == xcs.dtype == torch.uint8
    else:
        assert xc.numel() == 0 and xcs.numel() == 0


def test_producer_bwd_fake_shapes_and_the_activations_gradient_may_be_strided():
    m, k, n, f = 512, 2048, 4096, 3072
    out = _t(m, n)
    grad_act = torch.empty(m, f + 1024, dtype=BF16)[:, :f]  # a column view of a wider gradient
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw, gb = impl.linear_act_fp6_a6w4_bwd_impl(
            _t(m, n - f),
            grad_act,
            out,
            torch.zeros(k, m // 2, dtype=torch.uint8),
            torch.zeros(k, m // 32, dtype=torch.uint8),
            _t(n, k),
            f,
        )
    assert gx.shape == (m, k) and gw.shape == (n, k) and gb.shape == (n,)
    assert gx.dtype == gw.dtype == gb.dtype == BF16


@pytest.mark.parametrize("want_grad", [True, False])
def test_consumer_fwd_and_bwd_fake_shapes(want_grad):
    m, ko, f, h = 512, 2048, 3072, 768
    act = torch.empty(m, f + 2048, dtype=BF16)[:, :f]
    with FakeTensorMode(allow_non_fake_inputs=True):
        out, cc, ccs = proj_impl.mlp_proj_fp6_a6w4_act_fwd_impl(
            _t(m, ko), act, _t(h, ko + f), True, want_grad
        )
        gcat, gw = proj_impl.mlp_proj_fp6_a6w4_act_bwd_impl(
            _t(m, h),
            torch.zeros(ko + f, m // 2, dtype=torch.uint8),
            torch.zeros(ko + f, m // 32, dtype=torch.uint8),
            _t(h, ko + f),
        )
    assert out.shape == (m, h) and out.dtype == BF16
    if want_grad:
        assert cc.shape == (ko + f, m // 2) and ccs.shape == (ko + f, m // 32)
    else:
        assert cc.numel() == 0 and ccs.numel() == 0
    assert gcat.shape == (m, ko + f) and gw.shape == (h, ko + f)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda a: a.update(x=_t(M + 1, K)), "M must be a positive multiple of 256"),
        (
            lambda a: a.update(x=_t(M, K + 256), w=_t(N, K + 256)),
            "K must be a multiple of 1024",
        ),
        (lambda a: a.update(w=_t(N + 128, K)), "N must be a positive multiple of 256"),
        (lambda a: a.update(x=_t(M, 0), w=_t(N, 0)), r"K must be a positive multiple of 1024.*K=0"),
        (lambda a: a.update(w=_t(N, K * 2)), "K mismatch"),
        (lambda a: a.update(w=_t(N)), "expected 2D"),
        (lambda a: a.update(x=_t(M, K, dtype=torch.float32)), "must be bf16"),
        (lambda a: a.update(w=_t(N, K).t().contiguous().t()), "must be contiguous"),
        (lambda a: a.update(bias=_t(N + 1)), r"bias must be \[N\]"),
        (lambda a: a.update(act_features=0), r"act_features must be in \(0, N\)"),
        (lambda a: a.update(act_features=N), r"act_features must be in \(0, N\)"),
        (lambda a: a.update(act_features=F + 128), "multiple of 256"),
    ],
)
def test_the_shape_rules_name_what_does_not_fit(mutate, match):
    args = dict(x=_t(M, K), w=_t(N, K), bias=None, act_features=F)
    mutate(args)
    err = impl.linear_act_fp6_a6w4_shape_error(args["x"], args["w"], args["bias"], args["act_features"])
    assert err is not None and re.search(match, err), err


def test_the_producers_fake_and_body_raise_the_shape_error_before_any_work(host):
    x, w = _t(M + 1, K), _t(N, K)
    with (
        FakeTensorMode(allow_non_fake_inputs=True),
        pytest.raises(ValueError, match="A6W4 linear.*M must be"),
    ):
        impl.linear_act_fp6_a6w4_fwd_impl(x, w, None, True)
    with pytest.raises(ValueError, match="A6W4 linear.*M must be"):
        impl._linear_act_fp6_a6w4_fwd(x, w, None, True)
    assert host.log == []


def test_a_zero_k_is_refused_before_any_kernel_or_packer_runs(host):
    """K=0 passed the ``%`` check (0 is a multiple of 1024) and then failed on a stride inside the packer; N=0 was refused already.
    The check names it with the A6W6 wording, and no stand-in kernel or packer was called."""
    x, w = _t(M, 0), _t(N, 0)
    err = impl.linear_act_fp6_a6w4_shape_error(x, w, None, F)
    assert err is not None and "K must be a positive multiple of 1024" in err and "K=0" in err
    with (
        FakeTensorMode(allow_non_fake_inputs=True),
        pytest.raises(ValueError, match="A6W4 linear.*K must be a positive multiple of 1024"),
    ):
        impl.linear_act_fp6_a6w4_fwd_impl(x, w, None, True)
    with pytest.raises(ValueError, match="A6W4 linear.*K must be a positive multiple of 1024"):
        impl._linear_act_fp6_a6w4_fwd(x, w, None, True)
    assert host.log == []


def test_the_consumer_shape_rules_name_what_does_not_fit():
    o, act, w_o = _t(M, KO), _t(M, F), _t(H, KP)
    assert proj_impl.mlp_proj_fp6_a6w4_act_shape_error(o, act, w_o) is None
    strided = torch.empty(M, F + 1024, dtype=BF16)[:, :F]  # any row stride is fine
    assert proj_impl.mlp_proj_fp6_a6w4_act_shape_error(o, strided, w_o) is None
    cases = [
        (_t(M, KO), _t(M, F).t().contiguous().t(), w_o, "unit column stride"),
        (_t(M + 256, KO), act, w_o, "M mismatch"),
        (o, act, _t(H, KP + 1024), r"Ko \+ F mismatch"),
        (_t(M, KO + 256), _t(M, F), _t(H, KP + 256), "multiples of 1024"),
        (o, act, _t(H + 128, KP), "H must be a multiple of 256"),
        (o, act.float(), w_o, "must be bf16"),
        # a zero size passed the ``%`` checks (0 is a multiple of everything) and failed inside the kernels
        (o, act, _t(0, KP), r"H must be a positive multiple of 256.*H=0"),
        (_t(M, 0), act, _t(H, F), r"F and Ko must be positive multiples of 1024.*Ko=0"),
        (o, _t(M, 0), _t(H, KO), r"F and Ko must be positive multiples of 1024.*F=0"),
    ]
    for o_, a_, w_, match in cases:
        err = proj_impl.mlp_proj_fp6_a6w4_act_shape_error(o_, a_, w_)
        assert err is not None and re.search(match, err), (match, err)


def _linear_bwd_operands(m, k, n=N, f=F):
    """``(grad_head, grad_act, out, x_col, x_col_s, w)``: the producer backward's operands for the forward of ``x [m, k]`` and
    ``w [n, k]`` with ``act_features=f`` (``m`` a multiple of 256, so the saved packs are ``[k, m/2]`` and ``[k, m/32]``)."""
    u8 = torch.uint8
    return (_t(m, n - f), _t(m, f), _t(m, n), _t(k, m // 2, dtype=u8), _t(k, m // 32, dtype=u8), _t(n, k))


@pytest.mark.parametrize(
    "m,k,match",
    [
        (0, K, r"M must be a positive multiple of 256.*M=0"),
        (M, 0, r"K must be a positive multiple of 1024.*K=0"),
        (0, 0, r"M must be a positive multiple of 256.*M=0"),
    ],
    ids=["M=0", "K=0", "M=0-K=0"],
)
def test_a_zero_size_is_refused_by_the_producer_backward_before_any_kernel_or_packer_runs(host, m, k, match):
    """M=0 and K=0 passed the ``%`` checks of the backward (0 is a multiple of everything), so a direct call of the op reached the
    packers and the kernels. Autograd cannot reach it, because the forward refuses a zero M or K first, but the op can be called
    on its own. The check refuses both with the forward's wording; the op's fake runs it, and no stand-in kernel or packer was
    called."""
    args = _linear_bwd_operands(m, k)
    with pytest.raises(ValueError, match=match):
        impl._check_bwd(*args, F)
    with pytest.raises(ValueError, match=match):
        impl._linear_act_fp6_a6w4_bwd(*args, F)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.linear_act_fp6_a6w4_bwd_impl(*args, F)
    assert host.log == []


@pytest.mark.parametrize("m,k", [(M, K), (512, 2048)])
def test_the_producer_backward_check_still_takes_positive_aligned_sizes(m, k):
    args = _linear_bwd_operands(m, k)
    impl._check_bwd(*args, F)
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw, gb = impl.linear_act_fp6_a6w4_bwd_impl(*args, F)
    assert (gx.shape, gw.shape, gb.shape) == ((m, k), (N, k), (N,))


def _consumer_bwd_operands(m, h, kp):
    """``(grad_out, cat_col, cat_col_s, w_o)``: the consumer backward's operands for ``w_o [h, kp]`` (``kp = Ko + F``)."""
    u8 = torch.uint8
    return (_t(m, h), _t(kp, m // 2, dtype=u8), _t(kp, m // 32, dtype=u8), _t(h, kp))


@pytest.mark.parametrize(
    "m,h,kp,match",
    [
        (0, H, KP, r"M must be a positive multiple of 256.*M=0"),
        (M, 0, KP, r"H must be a positive multiple of 256.*H=0"),
        (M, H, 0, r"Ko \+ F must be a positive multiple of 1024.*Ko \+ F=0"),
        (0, 0, 0, r"M must be a positive multiple of 256.*M=0"),
    ],
    ids=["M=0", "H=0", "Ko+F=0", "M=0-H=0-Ko+F=0"],
)
def test_a_zero_size_is_refused_by_the_consumer_backward_before_a_kernel_set_is_built(
    host, monkeypatch, m, h, kp, match
):
    """M=0, H=0 and Ko + F=0 passed the ``%`` checks of the consumer's backward (0 is a multiple of everything), so a direct call
    reached the packers and the kernels. The check refuses them with the forward's wording, the body does so before a kernel set
    is built, and the op's fake runs the check."""

    def tripwire(*args, **kwargs):
        raise AssertionError("a kernel set was built for a zero-sized operand")

    monkeypatch.setattr(proj_impl, "A6W4KernelSet", tripwire)
    args = _consumer_bwd_operands(m, h, kp)
    with pytest.raises(ValueError, match=match):
        proj_impl._check_act_bwd(*args)
    with pytest.raises(ValueError, match=match):
        proj_impl._mlp_proj_fp6_a6w4_act_bwd(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            proj_impl.mlp_proj_fp6_a6w4_act_bwd_impl(*args)
    assert host.log == []


@pytest.mark.parametrize("m,h,kp", [(M, H, KP), (512, 768, 4096)])
def test_the_consumer_backward_check_still_takes_positive_aligned_sizes(m, h, kp):
    args = _consumer_bwd_operands(m, h, kp)
    proj_impl._check_act_bwd(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        gcat, gw = proj_impl.mlp_proj_fp6_a6w4_act_bwd_impl(*args)
    assert (gcat.shape, gw.shape) == ((m, kp), (h, kp))


# ── the one weight ───────────────────────────────────────────────────────────────────────────────────────────


def test_the_op_takes_one_weight_tensor_not_a_list_of_segments():
    leaves = Leaves()
    for segments in ([leaves.w[:NQ], leaves.w[NQ:]], (leaves.w,)):
        with pytest.raises(TypeError, match=r"weight must be ONE \[N, K\] tensor"):
            LIN.linear_act_fp6(leaves.x, segments, None, A6W4, act_features=F)


def test_the_whole_width_bias_is_refused(host):
    leaves = Leaves()
    with pytest.raises(
        ValueError, match=rf"under the A6W4 recipe bias is the activation's, \[act_features\] = \[{F}\]"
    ):
        LIN.linear_act_fp6(leaves.x, leaves.w, torch.zeros(N, dtype=BF16), A6W4, act_features=F)
    assert host.log == [] and backend_module.dispatch_report() == []


# ── the kernel sequence ──────────────────────────────────────────────────────────────────────────────────────


def test_the_producer_forward_body_packs_the_weight_and_x_and_runs_one_gemm_over_all_n(host):
    leaves = Leaves()
    out, xc, xcs = impl._linear_act_fp6_a6w4_fwd(leaves.x, leaves.w, leaves.joined_bias, True)
    assert host.names == ["quant_w", "act_dual", "gemm"]  # the weight, then x, then the one GEMM
    assert host.shapes("quant_w") == [((N, K),)]
    assert host.shapes("gemm") == [((M, K // 2), N, K)]
    assert out.shape == (M, N) and xc.shape == (K, M // 2) and xcs.shape == (K, M // 32)
    # the bias is in the GEMM's epilogue: the output is bf16(bf16(x @ w.T) + bias)
    plain = impl._linear_act_fp6_a6w4_fwd(leaves.x, leaves.w, None, False)[0]
    assert _bits_equal(out, plain + leaves.joined_bias)


def test_the_producer_forward_without_a_gradient_packs_x_without_its_column_pack(host):
    leaves = Leaves()
    out, xc, xcs = impl._linear_act_fp6_a6w4_fwd(leaves.x, leaves.w, leaves.joined_bias, False)
    assert host.names == ["quant_w", "quant_act", "gemm"] and xc.numel() == 0 and xcs.numel() == 0


def test_the_producer_backward_body_is_one_two_source_pack_one_dgrad_over_n_and_one_wgrad(host):
    leaves = Leaves()
    out, xc, xcs = impl._linear_act_fp6_a6w4_fwd(leaves.x, leaves.w, leaves.joined_bias, True)
    host.log.clear()
    grad_head = torch.randn(M, NQ, dtype=BF16)
    grad_act = torch.randn(M, F + 512, dtype=BF16)[:, :F]  # strided, as the consumer's input gradient is
    gx, gw, gb = impl._linear_act_fp6_a6w4_bwd(grad_head, grad_act, out, xc, xcs, leaves.w, F)
    assert host.names == ["legs_dgelu", "w_col", "fp4_gemm", "fp4_gemm"]
    assert host.shapes("legs_dgelu") == [((M, NQ), (M, F), (M, F))]
    assert host.shapes("w_col") == [((N, K),)]
    dgrad, wgrad = host.shapes("fp4_gemm")
    assert dgrad == ((M, N // 2), (K, N // 2))  # contract N: one dgrad over the whole width
    assert wgrad == ((N, M // 2), (K, M // 2))  # contract M: one wgrad for the whole weight
    assert gx.shape == (M, K) and gw.shape == (N, K) and gb.shape == (N,)


def test_the_producer_backward_body_takes_any_strides_of_the_gradients(host):
    """The pack reads a gradient in place at its row stride (an attention's q/k/v gradient is a column view of a wider buffer);
    one it cannot read so (a column stride other than 1) is copied inside the op, not by the autograd backward. Same bits for
    all three."""
    leaves = Leaves()
    out, xc, xcs = impl._linear_act_fp6_a6w4_fwd(leaves.x, leaves.w, leaves.joined_bias, True)
    wide = torch.randn(M, N, dtype=BF16)
    head, act = (
        wide[:, :NQ],
        wide[:, NQ:],
    )  # column views of one wider buffer: unit column stride, row stride N
    want = impl._linear_act_fp6_a6w4_bwd(head.contiguous(), act.contiguous(), out, xc, xcs, leaves.w, F)
    got = impl._linear_act_fp6_a6w4_bwd(head, act, out, xc, xcs, leaves.w, F)
    col_major = wide.t().contiguous().t()  # column stride M: the body copies it
    assert col_major.stride(1) != 1
    copied = impl._linear_act_fp6_a6w4_bwd(col_major[:, :NQ], col_major[:, NQ:], out, xc, xcs, leaves.w, F)
    for name, (a, b, c) in zip(("grad_x", "grad_w", "grad_bias"), zip(want, got, copied)):
        assert _bits_equal(a, b), f"{name}: a column view read in place"
        assert _bits_equal(a, c), f"{name}: a column-major gradient copied in the body"


def test_the_consumer_bodies_are_one_legs_pack_and_one_gemm_over_ko_plus_f(host):
    leaves = Leaves()
    o = torch.randn(M, KO, dtype=BF16)
    pre = torch.randn(M, N, dtype=BF16)[:, NQ:]
    for merged, name in ((True, "legs_merged"), (False, "legs")):
        host.log.clear()
        out, cc, ccs = proj_impl._mlp_proj_fp6_a6w4_act_fwd(o, pre, leaves.w_o, merged, True)
        assert host.names == ["quant_w", name, "gemm"]
        assert host.shapes(name) == [(((M, KO), (M, F)),)]  # the legs o and pre, packed as one operand
        assert host.shapes("gemm") == [((M, KP // 2), H, KP)]
        assert cc.shape == (KP, M // 2) and ccs.shape == (KP, M // 32)
    host.log.clear()
    gcat, gw = proj_impl._mlp_proj_fp6_a6w4_act_bwd(torch.randn(M, H, dtype=BF16), cc, ccs, leaves.w_o)
    assert host.names == ["dual", "w_col", "fp4_gemm", "fp4_gemm"]
    assert host.shapes("fp4_gemm") == [((M, H // 2), (KP, H // 2)), ((H, M // 2), (KP, M // 2))]
    assert gcat.shape == (M, KP) and gw.shape == (H, KP)


@pytest.mark.parametrize("merged", [True, False])
def test_a_block_runs_the_one_gemm_per_linear_and_one_dgrad_over_the_whole_width(host, merged):
    leaves = Leaves()
    run(functools.partial(fused, merged=merged), leaves)
    c = host.counts()
    want = dict(quant_w=2, act_dual=1, gemm=2, dual=1, w_col=2, legs_dgelu=1, fp4_gemm=4)
    want["legs_merged" if merged else "legs"] = (
        1  # the legs pack: one operand for both legs, or one pack per leg
    )
    assert c == want
    gemms = host.shapes("gemm")
    assert gemms == [((M, K // 2), N, K), ((M, KP // 2), H, KP)]  # N = 3H + F wide, then K = Ko + F
    # backward order: the projection (dual pack, w_o's column pack, its dgrad and wgrad), then the producer (the two-source
    # pack, the weight's column pack, the dgrad over K = N, the wgrad)
    backward = host.names[host.names.index("dual") :]
    assert backward == [
        "dual",
        "w_col",
        "fp4_gemm",
        "fp4_gemm",
        "legs_dgelu",
        "w_col",
        "fp4_gemm",
        "fp4_gemm",
    ]
    assert host.shapes("w_col") == [((H, KP),), ((N, K),)]
    assert host.shapes("fp4_gemm")[2] == ((M, N // 2), (K, N // 2))


def test_the_two_source_pack_refuses_what_it_does_not_implement_before_any_kernel_runs(host):
    ks = A6W4KernelSet()
    g, pre = _t(M, NQ), _t(M, F)
    plain, act = GradLeg(g, ActKind.NONE, None, None), GradLeg(_t(M, F), ActKind.GELU_TANH, pre, None)
    for legs, error, match in (
        ((act, plain), NotImplementedError, "two_source_grad_pack of these legs"),
        ((plain, plain), NotImplementedError, "two_source_grad_pack of these legs"),
        ((plain, plain, plain), NotImplementedError, "one or two sources"),
        ((GradLeg(g, ActKind.NONE, pre, None), act), ValueError, "plain source takes no pre-activation"),
        ((plain, GradLeg(_t(M, F), ActKind.GELU_TANH, None, None)), ValueError, "takes no bias input"),
        ((plain, GradLeg(_t(M, F), ActKind.GELU_TANH, pre, _t(F))), ValueError, "takes no bias input"),
    ):
        with pytest.raises(error, match=match):
            ks.pack_grad(legs, want_bias_grad=True)
    assert host.log == []


# ── the block against the reference ──────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bias", BIAS_FORMS)
@pytest.mark.parametrize("merged", [True, False])
def test_the_block_is_bitwise_the_reference_with_an_explicit_gelu(host, merged, bias):
    got = run(functools.partial(fused, merged=merged), Leaves(bias=bias))
    want = run(reference, Leaves(bias=bias))
    assert_same(got, want, f"merged={merged} bias={bias}")


@pytest.mark.parametrize("bias", BIAS_FORMS)
def test_the_weight_and_bias_gradients_are_the_parameters_own(host, bias):
    leaves = Leaves(bias=bias)
    run(fused, leaves)
    ref = Leaves(bias=bias)
    run(reference, ref)
    assert leaves.w.grad.shape == (N, K) and _bits_equal(leaves.w.grad, ref.w.grad)
    for got, want in zip(leaves.bs, ref.bs):
        assert got.grad.shape == got.shape and _bits_equal(got.grad, want.grad)


def test_a_gradient_only_for_the_inputs_that_need_one(host):
    leaves = Leaves()
    for t in (leaves.x, leaves.w):
        t.requires_grad_(False)
    out = fused(leaves)
    out.backward(leaves.g)
    assert leaves.x.grad is None and leaves.w.grad is None
    assert leaves.bs[0].grad is not None and leaves.w_o.grad is not None
    full = Leaves()
    run(fused, full)
    assert _bits_equal(leaves.bs[0].grad, full.bs[0].grad) and _bits_equal(leaves.w_o.grad, full.w_o.grad)
    only_w = Leaves()
    for t in (only_w.x, only_w.bs[0]):
        t.requires_grad_(False)
    fused(only_w).backward(only_w.g)
    assert only_w.x.grad is None and only_w.bs[0].grad is None and _bits_equal(only_w.w.grad, full.w.grad)


def test_triton_colsum_is_accepted_and_changes_nothing_under_a6w4(host):
    """``triton_colsum`` finishes the A6W6 bias gradient's column sum; the A6W4 recipe takes it and ignores it (its dGELU pack's
    column sums are the bias gradient), as ``mlp_fp6`` and ``mlp_proj_fp6`` do, so a caller passes one setting to all of them."""

    def block(colsum):
        leaves = Leaves()
        head, act = LIN.linear_act_fp6(
            leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F, triton_colsum=colsum
        )
        out = PROJ.mlp_proj_fp6(act, None, None, attn(head), leaves.w_o, None, None, A6W4)
        out.backward(leaves.g)
        return out.detach(), [t.grad for t in leaves.tensors()]

    assert_same(block(True), block(False), "triton_colsum")


def test_the_forward_without_autograd_is_the_forward_with_it_and_saves_nothing(host):
    leaves = Leaves()
    with torch.enable_grad():
        want = fused(leaves).detach()
    host.log.clear()
    with torch.no_grad():
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
        got = PROJ.mlp_proj_fp6(act, None, None, attn(head), leaves.w_o, None, None, A6W4)
    assert isinstance(act, PendingActivation) and not act.requires_grad and not head.requires_grad
    assert _bits_equal(got, want)
    assert (
        host.counts()["act_dual"] == 0 and host.counts()["quant_act"] == 1
    )  # no column packs for a backward nobody runs


def test_head_and_the_pending_activation_are_the_column_blocks_of_one_output(host):
    leaves = Leaves()
    with torch.no_grad():
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
    assert head.shape == (M, NQ) and head.stride() == (N, 1) and tuple(act.shape) == (M, F)
    assert act.pre_view().stride() == (N, 1) and act.pre_view().data_ptr() == head.data_ptr() + NQ * 2
    assert act.kind is ActKind.GELU_TANH and act.bias is None and act.tag == "A6W4"


def test_an_activation_nobody_consumes_still_runs_the_producers_backward(host):
    leaves = Leaves()
    head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
    head.float().sum().backward()
    grad = leaves.w.grad
    assert grad[:NQ].any() and not grad[NQ:].any()  # the activation's columns got a zero gradient
    assert host.counts()["legs_dgelu"] == 1


def test_an_activation_with_two_consumers_adds_their_gradients(host):
    def two(leaves):
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
        o = attn(head)
        return PROJ.mlp_proj_fp6(act, None, None, o, leaves.w_o, None, None, A6W4) + PROJ.mlp_proj_fp6(
            act, None, None, o, leaves.w_o, None, None, A6W4
        )

    def two_reference(leaves):
        y = kernels._RefLinear.apply(leaves.x, leaves.w) + leaves.joined_bias
        head, pre = y[:, : N - F], y[:, N - F :]
        cat = torch.cat([attn(head), torch.nn.functional.gelu(pre, approximate="tanh")], 1)
        return kernels._RefLinear.apply(cat, leaves.w_o) + kernels._RefLinear.apply(cat, leaves.w_o)

    # the carriers of the two consumers meet in an add before they reach the producer: the same sum the reference's cat makes
    assert_same(run(two, Leaves()), run(two_reference, Leaves()), "two consumers")
    assert host.counts()["legs_dgelu"] == 1  # one two-source pack for the sum of the two gradients


def test_materialize_gives_the_activation_to_any_consumer_and_the_producer_still_applies_the_derivative(host):
    def with_materialize(leaves):
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
        cat = torch.cat([attn(head), act.materialize()], 1)
        return kernels._RefLinear.apply(cat, leaves.w_o)

    got = run(with_materialize, Leaves())
    want = run(reference, Leaves())
    assert_same(got, want, "materialize into a plain consumer")


@pytest.mark.parametrize(
    "name,op",
    [
        ("add", lambda a: a + 1),
        ("float", lambda a: a.float()),
        ("sum", lambda a: a.sum()),
        ("clone", lambda a: a.clone()),
        ("slice", lambda a: a[:, :8]),
        ("cat", lambda a: torch.cat([a, a], 1)),
    ],
)
def test_the_activation_raises_on_an_op_it_does_not_define(host, name, op):
    leaves = Leaves()
    with torch.no_grad():
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
    with pytest.raises(NotImplementedError, match="not defined on a PendingActivation"):
        op(act)


def test_the_consumer_refuses_an_activation_of_another_recipe_kind_or_with_a_bias(host):
    leaves = Leaves()
    with torch.no_grad():
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
        pre = act.pre_view()
        o = attn(head)
        for bad, match in (
            (PendingActivation(pre, ActKind.GELU_TANH, None, "other"), "produced under recipe 'other'"),
            (PendingActivation(pre, ActKind.NONE, None, "A6W4"), "not GELU_TANH"),
            (
                PendingActivation(pre, ActKind.GELU_TANH, torch.zeros(F, dtype=BF16), "A6W4"),
                "carries no bias",
            ),
        ):
            with pytest.raises(ValueError, match=match):
                PROJ.mlp_proj_fp6(bad, None, None, o, leaves.w_o, None, None, A6W4)
        # a detached activation feeds the consumer as it is
        out = PROJ.mlp_proj_fp6(act.detach(), None, None, o, leaves.w_o, None, None, A6W4)
        assert out.shape == (M, H)


# ── activation checkpointing ─────────────────────────────────────────────────────────────────────────────────


def test_activation_checkpointing_recomputes_the_producer_and_the_consumer_and_changes_no_bit(host):
    want = run(fused, Leaves())
    host.log.clear()
    leaves = Leaves()
    out = checkpoint(lambda x: fused(leaves, x=x), leaves.x, use_reentrant=False)
    out.backward(leaves.g)
    got = (out.detach(), [t.grad for t in leaves.tensors()])
    assert_same(got, want, "non-reentrant checkpoint")
    assert host.counts()["act_dual"] == 2 and host.counts()["legs_merged"] == 2  # forward + recompute


def test_selective_checkpointing_can_keep_the_producers_output(host):
    want = run(fused, Leaves())
    host.log.clear()
    producer = torch.ops.primus_turbo.linear_act_fp6_a6w4_fwd_impl.default

    def policy(ctx, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if op == producer else CheckpointPolicy.PREFER_RECOMPUTE

    leaves = Leaves()
    out = checkpoint(
        lambda x: fused(leaves, x=x),
        leaves.x,
        use_reentrant=False,
        context_fn=functools.partial(create_selective_checkpoint_contexts, policy),
    )
    out.backward(leaves.g)
    assert_same((out.detach(), [t.grad for t in leaves.tensors()]), want, "selective checkpoint")
    assert (
        host.counts()["act_dual"] == 1 and host.counts()["legs_merged"] == 2
    )  # the producer's GEMM kept, the consumer re-run


# ── torch.compile ────────────────────────────────────────────────────────────────────────────────────────────


def _compiled(block, backend="aot_eager", fullgraph=True):
    import torch._dynamo as dynamo

    dynamo.reset()
    return torch.compile(block, backend=backend, fullgraph=fullgraph, dynamic=False)


@pytest.mark.parametrize("bias", BIAS_FORMS)
def test_compiled_fullgraph_equals_eager_bitwise_and_does_not_recompile(host, bias):
    from torch._dynamo.utils import counters

    want = run(reference, Leaves(bias=bias))
    cf = _compiled(fused)
    counters.clear()
    for _ in range(2):  # the second call: the guards on the subclass hold, no recompile
        got = run(cf, Leaves(bias=bias))
        assert_same(got, want, f"compiled bias={bias}")
    assert counters["stats"]["unique_graphs"] == 1 and sum(counters["graph_break"].values()) == 0


@pytest.mark.skipif(
    not any(shutil.which(cc) for cc in ("g++", "clang++", "c++")),
    reason="inductor on CPU needs a C++ compiler",
)
def test_compiled_inductor_equals_eager_bitwise_and_the_activation_is_not_rederived(host):
    """Inductor must see the consumer's pack as one opaque op: were the GELU written as aten ops it could fuse and re-derive
    it, and the bits would move. Same block, same bits as the reference."""
    want = run(reference, Leaves())
    got = run(_compiled(fused, backend="inductor"), Leaves())
    assert_same(got, want, "compiled on inductor")


def test_compiled_graph_break_between_producer_and_consumer_equals_eager_bitwise(host):
    """The gradient carrier and the contiguous outer strides make the subclass cross a graph boundary."""
    from torch._dynamo.utils import counters

    def broken(leaves):
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
        torch._dynamo.graph_break()
        return PROJ.mlp_proj_fp6(act, None, None, attn(head), leaves.w_o, None, None, A6W4)

    want = run(reference, Leaves())
    cf = _compiled(broken, fullgraph=False)
    counters.clear()
    got = run(cf, Leaves())
    assert_same(got, want, "compiled with a graph break")
    assert sum(counters["graph_break"].values()) >= 1


def test_compiled_without_autograd_equals_eager(host):
    leaves = Leaves()
    with torch.no_grad():
        want = fused(leaves)
        got = _compiled(fused)(leaves)
    assert _bits_equal(got, want)


# ── a strided head gradient under torch.compile ──────────────────────────────────────────────────────────────

_B, _S = 2, M // 2


@pytest.fixture
def fake_addresses_unreadable(monkeypatch):
    """``data_ptr()`` of a fake tensor raises, as it does under ``torch.compile`` on a GPU build (a CPU fake only warns): a plain body
    that runs on fake tensors must not read an address."""
    from torch._subclasses.fake_tensor import is_fake

    real = torch.Tensor.data_ptr

    def data_ptr(self):
        if is_fake(self):
            raise RuntimeError("Cannot access data pointer of Tensor (e.g. FakeTensor, FunctionalTensor)")
        return real(self)

    monkeypatch.setattr(torch.Tensor, "data_ptr", data_ptr)


def _strided_head_block(leaves: Leaves):
    """The producer, an attention stand-in over ``head.view(B, S, NQ)`` whose backward returns the head's gradient with the head's
    strides (row stride N, a column view: ``dit_qk_norm_rope_backward_op``'s), then the consumer."""
    from tests.pytorch.ops.test_linear_act_fp6_a6w6 import _AttentionStandin

    head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
    o = _AttentionStandin.apply(head.view(_B, _S, NQ)).reshape(M, NQ)
    return PROJ.mlp_proj_fp6(act, None, None, o, leaves.w_o, None, None, A6W4)


def _run_strided_head_block(monkeypatch, wrap):
    """One forward and backward of the block on fresh leaves: ``(out, grad_x, [(shape, strides) of each gradient the producer's body
    handed to its packer], the generated code of the compile (empty in eager))``."""
    from torch._inductor.utils import run_and_get_code

    seen = []
    real = impl._packer_operand

    def spy(t):
        seen.append((tuple(t.shape), tuple(t.stride())))
        return real(t)

    monkeypatch.setattr(impl, "_packer_operand", spy)
    torch._dynamo.reset()
    leaves = Leaves(bias="act_only")
    fn = wrap(_strided_head_block)

    def go():
        out = fn(leaves)
        out.backward(leaves.g)
        return out.detach()

    if fn is _strided_head_block:
        out, codes = go(), []
    else:
        out, codes = run_and_get_code(go)
    return out, leaves.x.grad, seen, "\n".join(codes)


@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("gcc") is None, reason="Inductor needs a C++ compiler"
)
def test_a_strided_head_gradient_reaches_the_op_with_no_copy_under_inductor(
    host, fake_addresses_unreadable, monkeypatch
):
    """The head gradient of an attention in front of the producer is a column view of a wider buffer (row stride N). The producer's
    backward must hand it to the op as it is: reading a gradient's strides in ``Function.backward`` makes ``torch.compile`` trace the
    backward again with ``.contiguous()`` on every gradient, which copied it before the op. The pack reads it in place at row
    stride N, compiled as in eager, with the same bits."""
    eager = _run_strided_head_block(monkeypatch, lambda f: f)
    compiled = _run_strided_head_block(
        monkeypatch, lambda f: torch.compile(f, backend="inductor", fullgraph=True)
    )
    assert _bits_equal(eager[0], compiled[0]) and _bits_equal(eager[1], compiled[1])
    for name, seen in (("eager", eager[2]), ("compiled", compiled[2])):
        # the op's body saw the stand-in's gradient (a column view of a buffer of the row width N), not a copy of it
        assert ((M, NQ), (N, 1)) in seen, f"{name}: the head gradient reached the packer as {seen}"
    code = compiled[3]
    assert "linear_act_fp6_a6w4_bwd_impl" in code
    assert not re.search(r"aten\.clone|fused_clone|contiguous_format", code), (
        "the compiled backward copies a gradient"
    )


@pytest.mark.parametrize("backend", ["eager", "inductor"])
@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("gcc") is None, reason="Inductor needs a C++ compiler"
)
def test_a_head_gradient_with_a_column_stride_other_than_one_is_copied_inside_the_op(
    host, fake_addresses_unreadable, monkeypatch, backend
):
    """The op's real body copies a gradient its pack cannot read in place (the autograd backward looks at no strides): the packer gets a
    contiguous tensor with the same values, the result is the contiguous gradient's."""

    class Transposed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h):
            return h * 1

        @staticmethod
        def backward(ctx, d):
            return (d * 1).t().contiguous().t()  # [M, NQ] with strides (1, M)

    def blk(leaves):
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
        return PROJ.mlp_proj_fp6(act, None, None, Transposed.apply(head) * 2, leaves.w_o, None, None, A6W4)

    returned = []
    real = impl._packer_operand

    def spy(t):
        got = real(t)
        returned.append((tuple(t.stride()), got.is_contiguous()))
        return got

    monkeypatch.setattr(impl, "_packer_operand", spy)

    def run_it(fn):
        torch._dynamo.reset()
        leaves = Leaves(bias="act_only")
        returned.clear()
        fn(leaves).backward(leaves.g)
        return leaves.x.grad.detach().clone(), list(returned)

    eager, _ = run_it(blk)
    got, handed = run_it(
        blk if backend == "eager" else torch.compile(blk, backend="inductor", fullgraph=True)
    )
    assert _bits_equal(eager, got)
    if backend == "eager":  # the op's body saw the column-major gradient and copied it
        assert ((1, M), True) in handed, f"the column-major head gradient reached the packer as {handed}"
    assert all(contiguous for strides, contiguous in handed if strides[-1] != 1), handed


# ── the routes ───────────────────────────────────────────────────────────────────────────────────────────────


def test_the_routes_plan_the_two_gemms_of_a_block(host):
    with torch.no_grad():
        fused(Leaves())
    assert _plan_rows() == {
        ("A6W4", "default"): 2
    }  # the producer's GEMM over N and the projection's over Ko + F


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (
            dict(fuse_bgrad_accum_pattern="megatron"),
            "fuse_bgrad_accum_pattern='megatron' is not supported by the A6W4",
        ),
        (dict(wgrad_overwrite=(True, False, False)), "wgrad_overwrite is not supported by the A6W4"),
        (dict(bgrad_into_main_grad=False), "bgrad_into_main_grad=False"),
        (dict(fuse_bgrad_accum_pattern="other"), "must be None or 'megatron'"),
        (dict(activation="silu"), "activation must be one of"),
    ],
)
def test_the_producer_refuses_the_main_grad_options_and_other_activations_before_any_work(
    host, kwargs, match
):
    leaves = Leaves()
    with pytest.raises(ValueError, match=match):
        LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F, **kwargs)
    assert host.log == [] and backend_module.dispatch_report() == []


def test_the_producer_refuses_operands_that_do_not_fit_before_any_plan(host):
    leaves = Leaves()
    x, w = leaves.x, leaves.w
    bad = [
        (dict(weight=w[:NQ], act_features=F), "act_features"),  # a [NQ, K] weight, F >= N
        (
            dict(weight=[w[:NQ], w[NQ:]]),
            r"weight must be ONE \[N, K\] tensor",
        ),  # a list of segments is not a weight
        (dict(bias=[w[0]]), "bias must be a tensor"),
        (dict(bias=torch.zeros(F, dtype=torch.float32)), "must be bf16"),
        (
            dict(bias=torch.zeros(N + 1, dtype=BF16)),
            r"bias must be a contiguous tensor of shape \(1024,\)",
        ),
        (dict(act_features=1.5), "must be an int"),
    ]
    for override, match in bad:
        kwargs = dict(weight=w, bias=None, act_features=F)
        kwargs.update(override)
        with pytest.raises((ValueError, TypeError), match=match):
            LIN.linear_act_fp6(x, kwargs["weight"], kwargs["bias"], A6W4, act_features=kwargs["act_features"])
    assert backend_module.dispatch_report() == []


def test_the_producer_needs_a_gfx950_device(host, monkeypatch):
    monkeypatch.setattr(LIN, "is_gfx950_device", lambda device: False)
    leaves = Leaves()
    with pytest.raises(RuntimeError, match="requires a gfx950 device"):
        LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)


def test_the_consumer_refuses_the_first_linears_operands_and_a_missing_w1(host):
    leaves = Leaves()
    with torch.no_grad():
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
    o = attn(head)
    for name, kw in (("w1", dict(w1=_t(F, K))), ("b1", dict(b1=_t(F))), ("w_2", dict(w_2=_t(H, F)))):
        args = dict(w1=None, b1=None, w_2=None)
        args.update(kw)
        with pytest.raises(ValueError, match=rf"{name} must be None"), torch.no_grad():
            PROJ.mlp_proj_fp6(act, args["w1"], args["b1"], o, leaves.w_o, args["w_2"], None, A6W4)
    with pytest.raises(ValueError, match="w1 is None, which only a PendingActivation"):
        PROJ.mlp_proj_fp6(_t(M, K), None, None, o, leaves.w_o, None, None, A6W4)
    for kwargs, match in (
        (dict(fuse_bgrad_accum_pattern="megatron"), "not supported by the A6W4"),
        (dict(wgrad_overwrite=(True, False)), "not supported by the A6W4"),
    ):
        with pytest.raises(ValueError, match=match):
            PROJ.mlp_proj_fp6(act, None, None, o, leaves.w_o, None, None, A6W4, **kwargs)
    with pytest.raises(ValueError, match=r"Ko \+ F mismatch"):
        PROJ.mlp_proj_fp6(act, None, None, o, _t(H, KP + 1024), None, None, A6W4)


def test_the_consumer_adds_b_out_outside_the_op(host):
    leaves = Leaves()
    with torch.no_grad():
        head, act = LIN.linear_act_fp6(leaves.x, leaves.w, leaves.bias_arg, A6W4, act_features=F)
        o = attn(head)
        plain = PROJ.mlp_proj_fp6(act, None, None, o, leaves.w_o, None, None, A6W4)
        b_out = torch.randn(H, dtype=BF16)
        got = PROJ.mlp_proj_fp6(act, None, None, o, leaves.w_o, None, b_out, A6W4)
    assert _bits_equal(got, plain + b_out)


def test_the_signature_of_mlp_proj_fp6_gains_no_argument():
    """``x`` may be a pending activation and ``w1`` None: the arguments and their defaults are those of the A6W4 branch's."""
    sig = inspect.signature(PROJ.mlp_proj_fp6)
    assert list(sig.parameters)[:7] == ["x", "w1", "b1", "o", "w_o", "w_2", "b_out"]
    assert (
        sig.parameters["w_2"].default is inspect.Parameter.empty
    )  # still required: None says "the unsplit form"
    assert sig.parameters["b_out"].default is None
    assert set(sig.parameters) == {
        "x", "w1", "b1", "o", "w_o", "w_2", "b_out", "config", "merged_act_pack", "triton_colsum",
        "fuse_bgrad_accum_pattern", "wgrad_overwrite", "bgrad_into_main_grad",
    }  # fmt: skip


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


def test_importing_the_ops_loads_no_a6w4_kernel_and_registers_the_four_ops():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _PRELUDE
            + textwrap.dedent(
                """
                import primus_turbo.pytorch as pt
                import primus_turbo.pytorch.ops.linear_act_fp6
                mods = ("primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned", "primus_turbo.flydsl.quantization.a6w4_quant",
                        "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel")
                names = ("linear_act_fp6_a6w4_fwd_impl", "linear_act_fp6_a6w4_bwd_impl",
                         "mlp_proj_fp6_a6w4_act_fwd_impl", "mlp_proj_fp6_a6w4_act_bwd_impl")
                print(json.dumps({"loaded": [m for m in mods if m in sys.modules],
                                  "ops": [hasattr(torch.ops.primus_turbo, n) for n in names],
                                  "public": hasattr(pt.ops, "linear_act_fp6")}))
                """
            ),
        ],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == {
        "loaded": [],
        "ops": [True] * 4,
        "public": True,
    }


@pytest.mark.parametrize(
    "module", [impl, LIN, importlib.import_module("primus_turbo.pytorch.core.pending_activation")]
)
def test_the_new_modules_read_no_environment_variable_and_name_no_model(module):
    source = inspect.getsource(module)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            pytest.fail(f"line {node.lineno}: environment access")
        if isinstance(node, ast.Name) and node.id in ("environ", "getenv", "envs", "os"):
            pytest.fail(f"line {node.lineno}: {node.id}")
    assert "flux" not in source.lower()


def test_the_consumer_ops_of_the_projection_module_read_no_environment_variable():
    tree = ast.parse(inspect.getsource(proj_impl))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            pytest.fail(f"line {node.lineno}: environment access")
        if isinstance(node, ast.Name) and node.id in ("environ", "getenv", "envs", "os"):
            pytest.fail(f"line {node.lineno}: {node.id}")


def test_the_public_names():
    import primus_turbo.pytorch.ops as ops

    assert LIN.__all__ == ["linear_act_fp6"] and ops.linear_act_fp6 is LIN.linear_act_fp6
    assert "PendingActivation" not in set(dir(ops)) | set(
        getattr(ops, "__all__", ())
    )  # returned only, not an op


# ── GPU (gfx950) ─────────────────────────────────────────────────────────────────────────────────────────────


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


@needs_gpu
@pytest.mark.parametrize("bias", [True, False])
def test_gpu_a_block_matches_the_fp32_chain(bias):
    """The real kernels on a block-sized shape (R = 16384 rows: the shape the two-source pack is validated at) against the fp32
    chain, in the cosine of E2M3 activations by E2M1 weights through three GEMMs and a GELU."""
    m, k, nq, f, ko, h = 16384, 3072, 9216, 12288, 9216, 3072
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(m, k, device=dev, dtype=BF16)
    w = torch.randn(nq + f, k, device=dev, dtype=BF16) * 0.02
    b = torch.randn(f, device=dev, dtype=BF16) * 0.5 if bias else None  # the activation's [f]
    w_o = torch.randn(h, ko + f, device=dev, dtype=BF16) * 0.02
    g = torch.randn(m, h, device=dev, dtype=BF16)

    def leaf(t, dtype):
        # a copy of its own: ``t.to(bf16)`` of a bf16 tensor is ``t`` itself, so a second call would make the f32 leaves
        # non-leaves of the first call's leaves (their .grad None, the first chain's .grad polluted)
        return t.detach().to(dtype, copy=True).requires_grad_()

    def leaves(dtype):
        return leaf(x, dtype), leaf(w, dtype), leaf(b, dtype) if bias else None, leaf(w_o, dtype)

    xr, wr, br, w_or = leaves(torch.bfloat16)
    head, act = LIN.linear_act_fp6(xr, wr, br, A6W4, act_features=f)
    out = PROJ.mlp_proj_fp6(
        act, None, None, head.contiguous(), w_or, None, None, A6W4
    )  # o must be contiguous
    out.backward(g)
    xf, wf, bf, w_of = leaves(torch.float32)
    y = xf @ wf.T
    pre = y[:, nq:] + (bf if bias else 0.0)  # the bias is the activation's: the head's columns take none
    ref = torch.cat([y[:, :nq], torch.nn.functional.gelu(pre, approximate="tanh")], 1) @ w_of.T
    ref.backward(g.float())
    assert out.shape == (m, h) and out.dtype == BF16
    # the gradient of x arrives through the fused path (the leaf's own .grad), and is not zero
    assert xr.is_leaf and xr.grad is not None and xr.grad.shape == x.shape and bool((xr.grad != 0).any())
    cos = {"out": _cos(out, ref), "x": _cos(xr.grad, xf.grad), "w_o": _cos(w_or.grad, w_of.grad)}
    cos["w"] = _cos(wr.grad, wf.grad)
    if bias:
        cos["b"] = _cos(br.grad, bf.grad)
    assert cos["out"] > 0.95 and all(v > 0.9 for k, v in cos.items() if k != "out"), (
        cos
    )  # the values say which
