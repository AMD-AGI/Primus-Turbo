###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``linear_act_fp6`` (A6W6) and the consumer of its ``PendingActivation``, ``mlp_proj_fp6(act, None, None, o, w_o, None)``, on the
host: the packers and the GEMMs are recorders that return zero blobs of exactly the sizes each layout has (``test_mlp_proj_fp6_joined``),
the ops run their real bodies on CPU tensors. Pinned: the kernel sequence of a block (forward one weight pack, one activation
pack, one GEMM over all N, one joined pack of ``[o | activation]``, one GEMM over Ko + F; backward the projection's pack, dgrad
and wgrad, then ONE joined dGELU pack of both sources, ONE dgrad over all N and ONE wgrad), that every source is read in place
at its own row stride, the fakes against the bodies, the ONE weight (bf16 or pre-quantized), the ``main_grad`` path (one wgrad GEMM
over the weight's main_grad, claims, ownership record, placeholders), the refusals before any work, and ``torch.compile`` of the
whole block. The numbers (the bytes of the joined packs, the output and gradients against today's separate linears) are checked
on the GPU in
``test_fp6_fused_ops_gfx950.py``.
"""

import importlib
import re

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake

import primus_turbo.common.envs as envs
import primus_turbo.pytorch.kernels.gemm.gemm_fp6_prequant_impl as prequant
from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig
from primus_turbo.pytorch.core.pending_activation import ActKind, PendingActivation
from primus_turbo.pytorch.kernels.gemm import fp6_a6w6_kernel_set as a6w6set
from primus_turbo.pytorch.kernels.gemm import linear_act_fp6_a6w6_impl as lin_impl
from primus_turbo.pytorch.kernels.gemm import mlp_proj_fp6_joined_impl as proj_impl
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import join_mlp_fp6_layouts
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
)
from tests.pytorch.ops import test_mlp_proj_fp6_joined as joined_tests
from tests.pytorch.ops.main_grad_helpers import (
    flat_views,
    fresh_ownership,
    outside_views_untouched,
    records,
    slice_of,
)
from tests.pytorch.ops.test_mlp_fp6 import _register_cpu_kernels

LIN = importlib.import_module("primus_turbo.pytorch.ops.linear_act_fp6")
PROJ = importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6")

BF16 = torch.bfloat16
SWITCH = "PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT"
MEGATRON = dict(fuse_bgrad_accum_pattern="megatron")
CONFIG = Float6QuantConfig()
# the smallest shapes the ops take, all distinct: the weight [N, K] (N = NQ + F, the activation the last F), the head
# is as wide as the projection's attention leg (Ko = NQ), w_o [H, Ko + F]
M, K, NQ, F, H = 512, 256, 256, 512, 768
KO = NQ
N, KP = NQ + F, KO + F
PAIR_PLAN, TS_PLAN = joined_tests.PAIR_PLAN, joined_tests.TS_PLAN

_register_cpu_kernels()  # the CPU kernels of the main_grad ops (mxfp6_wgrad_into_, mlp_fp6_bgrad_into_)


def _register_cpu_kernels_a6w6():
    """CPU kernels for the A6W6 producer's and consumer's ops: their plain bodies (the real schemas and dispatcher)."""

    def lin_fwd(x, w, layouts, want_grad, default_backend=None):
        return lin_impl._linear_act_fp6_a6w6_fwd(x, w, layouts, want_grad, default_backend)

    def lin_bwd(
        grad_head,
        grad_act,
        out,
        x_col,
        x_col_s,
        w_col,
        w_col_s,
        b1,
        layouts,
        k,
        act_features,
        want_b1_grad,
        default_backend=None,
        triton_colsum=False,
        wgrad_to_main_grad=False,
    ):
        return lin_impl._linear_act_fp6_a6w6_bwd(
            grad_head,
            grad_act,
            out,
            x_col,
            x_col_s,
            w_col,
            w_col_s,
            b1,
            layouts,
            k,
            act_features,
            want_b1_grad,
            default_backend,
            triton_colsum,
            wgrad_to_main_grad,
        )

    def proj_fwd(o, act, bias, w_o, proj_layouts, want_grad, default_backend=None):
        return proj_impl._mlp_proj_fp6_joined_act_fwd(
            o, act, bias, w_o, proj_layouts, want_grad, default_backend
        )

    def proj_bwd(
        grad_out,
        cat_col,
        cat_col_s,
        wo_col,
        wo_col_s,
        proj_layouts,
        ko,
        f,
        default_backend=None,
        to_main=False,
    ):
        return proj_impl._mlp_proj_fp6_joined_act_bwd(
            grad_out, cat_col, cat_col_s, wo_col, wo_col_s, proj_layouts, ko, f, default_backend, to_main
        )

    lin_impl.linear_act_fp6_a6w6_fwd_impl.register_kernel("cpu")(lin_fwd)
    lin_impl.linear_act_fp6_a6w6_bwd_impl.register_kernel("cpu")(lin_bwd)
    proj_impl.mlp_proj_fp6_joined_act_fwd_impl.register_kernel("cpu")(proj_fwd)
    proj_impl.mlp_proj_fp6_joined_act_bwd_impl.register_kernel("cpu")(proj_bwd)


_register_cpu_kernels_a6w6()


class _K(joined_tests._Kernels):
    """The recorders of the joined tests, plus: the full tensors of the joined packer's calls (to look at strides and
    addresses) and the store GEMM of the ``main_grad`` path (it stores 3.0, so what a store
    replaced shows)."""

    def __init__(self):
        super().__init__()
        self.joined_calls = []

    def joined_dual(self, x0, x1, aux1, bias1, prologue1, want_col_sum1, row_layout, col_layout):
        self.joined_calls.append((x0, x1, aux1, bias1, prologue1, want_col_sum1))
        *packs, partials = super().joined_dual(
            x0, x1, aux1, bias1, prologue1, want_col_sum1, row_layout, col_layout
        )
        if want_col_sum1:  # the packer's fp32 column-sum partials of the second leg: [row blocks, its width]
            partials = torch.zeros((2, x1.shape[1]))
        return (*packs, partials)

    def out_gemm(
        self,
        a,
        a_s,
        b,
        b_s,
        out,
        m,
        n,
        k,
        granularity,
        bias=None,
        record_ownership=False,
        layout="aiter",
        default_backend=None,
    ):
        self.log.append(("out_gemm", (m, n, k), layout, record_ownership))
        out.fill_(3.0)
        if record_ownership:
            grad_ownership.record_overwrite(out)


def _install(monkeypatch, plan=PAIR_PLAN, pair_ok=True) -> _K:
    kernels = joined_tests._install(monkeypatch, pair_ok=pair_ok)
    kernels.__class__ = _K
    kernels.joined_calls = []
    for name, stub in (
        ("quantize_mxfp6_joined_dual", kernels.joined_dual),
        ("gemm_fp6_out_impl", kernels.out_gemm),
    ):
        monkeypatch.setattr(a6w6set, name, stub)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    joined_tests._use_plan(monkeypatch, plan)
    monkeypatch.setattr(LIN, "mxfp6_linear_plan", lambda m, n, k, **kw: plan)
    monkeypatch.setattr(LIN, "check_mxfp6_support", lambda device: (True, ""))
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    fresh_ownership()
    return kernels


@pytest.fixture
def host(monkeypatch):
    yield _install(monkeypatch)
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    fresh_ownership()


def attn(head):  # the attention stand-in between the producer and the consumer: exact and differentiable
    return head * 2


class Leaves:
    """Fresh leaves of one block: x, the ONE weight ``w`` ``[N, K]`` (what ``linear_act_fp6`` takes, with
    ``fuse_bgrad_accum_pattern`` too: one weight, one ``main_grad``), the activation's bias ``b1`` and ``w_o``."""

    def __init__(self, seed=0, b1=True, requires_grad=True):
        torch.manual_seed(seed)

        def make(*shape, scale=1.0):
            return (torch.randn(shape) * scale).to(BF16)

        self.x = make(M, K).requires_grad_(requires_grad)
        self.w = torch.nn.Parameter(make(N, K, scale=0.1), requires_grad=requires_grad)
        self.b1 = torch.nn.Parameter(make(F, scale=0.5), requires_grad=requires_grad) if b1 else None
        self.w_o = torch.nn.Parameter(make(H, KP, scale=0.1), requires_grad=requires_grad)

    @property
    def leaves(self):
        return [self.x, self.w, *([self.b1] if self.b1 is not None else []), self.w_o]


def block(l, **kw):
    """The block: the producer takes the one weight ``w``, the consumer ``w_o``."""
    head, act = LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F, **kw.pop("lin", {}))
    return PROJ.mlp_proj_fp6(act, None, None, attn(head), l.w_o, None, None, CONFIG, **kw)


# ── the forward ──────────────────────────────────────────────────────────────────────────────────────────────


def test_the_producer_runs_one_weight_pack_one_x_pack_and_one_gemm_over_all_n(host):
    l = Leaves()
    head, act = LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    assert host.log == [
        ("dual", (N, K), "ts_b", "fp4_b"),  # the one weight: both directions
        ("dual", (M, K), "ts_a", "fp4_b"),  # x: the row pack and the wgrad's column pack
        ("gemm", (M, N, K), "tilescale", False),  # ONE GEMM over all N, no bias in it
    ]
    assert head.shape == (M, NQ) and head.stride() == (
        N,
        1,
    )  # the head: the first columns of the output, in place
    assert isinstance(act, PendingActivation) and act.shape == (M, F) and act.kind is ActKind.GELU_TANH
    assert act.tag == "A6W6" and act.bias is l.b1  # b1 rides in the activation: the consumer's pack adds it
    pre = act.pre_view()
    assert pre.stride() == (N, 1) and pre.data_ptr() - head.data_ptr() == NQ * head.element_size()


def test_the_producer_without_grad_packs_no_column_operand(host):
    l = Leaves(requires_grad=False)
    LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    assert host.log == [
        ("row", (N, K), "ts_b"),
        ("row", (M, K), "ts_a"),
        ("gemm", (M, N, K), "tilescale", False),
    ]


def test_the_consumer_packs_o_and_the_activation_in_one_launch_and_runs_one_gemm_over_ko_plus_f(host):
    l = Leaves()
    head, act = LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    host.log.clear()
    out = PROJ.mlp_proj_fp6(act, None, None, attn(head), l.w_o, None, None, CONFIG)
    assert out.shape == (M, H) and out.dtype == BF16
    assert host.log == [
        ("dual", (H, KP), "ts_b", "fp4_b"),  # w_o, the whole weight, both directions
        (
            "pair_joined",
            (M, KO),
            (M, F),
            True,
            "ts_a",
            "fp4_b",
        ),  # [o | gelu(act + b1)]: b1 from the PendingActivation
        ("gemm", (M, H, KP), "tilescale", False),
    ]


def test_the_joined_packer_reads_the_pre_activation_in_place_at_its_row_stride(monkeypatch):
    kernels = _install(monkeypatch, plan=TS_PLAN)  # tilescale layouts: the joined packer, two launches
    l = Leaves(requires_grad=False)
    head, act = LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    PROJ.mlp_proj_fp6(
        act, None, None, head, l.w_o, None, None, CONFIG
    )  # o = the head itself: a row-strided view too
    ((o, x1, aux, bias, prologue, want_col_sum),) = kernels.joined_calls
    assert prologue == int(MXFP6Prologue.BIAS_GELU) and aux is None and bias is l.b1 and not want_col_sum
    assert x1.data_ptr() == act.pre_view().data_ptr() and x1.stride() == (N, 1)  # no copy of h
    assert o.data_ptr() == head.data_ptr() and o.stride() == (N, 1)  # nor of o


def test_a_pending_activation_of_another_recipe_or_with_a_bias_in_the_call_is_refused(host):
    l = Leaves(requires_grad=False)
    head, act = LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    host.log.clear()
    other = PendingActivation(act.pre_view(), ActKind.GELU_TANH, act.bias, "A6W4")
    with pytest.raises(ValueError, match="produced under recipe 'A6W4', this op runs 'A6W6'"):
        PROJ.mlp_proj_fp6(other, None, None, attn(head), l.w_o, None, None, CONFIG)
    with pytest.raises(ValueError, match="bias slot must be None|call's bias slot"):
        proj_impl.mlp_proj_fp6_joined_act_fwd_impl(
            attn(head), act, l.b1, l.w_o, join_mlp_fp6_layouts(PAIR_PLAN), False
        )
    # and the other way: the A6W4 consumer refuses an A6W6 activation (its tag), before any kernel runs
    from primus_turbo.pytorch.kernels.gemm import mlp_proj_fp6_a6w4_impl as a6w4_proj

    with pytest.raises(ValueError, match="produced under recipe 'A6W6', this op runs 'A6W4'"):
        a6w4_proj.mlp_proj_fp6_a6w4_act_fwd_impl(attn(head), act, l.w_o, False, False)
    assert host.log == []


# ── the backward ─────────────────────────────────────────────────────────────────────────────────────────────


def test_the_backward_runs_one_joined_dgelu_pack_one_dgrad_over_all_n_and_one_wgrad(host):
    l = Leaves()
    out = block(l)
    host.log.clear()
    out.backward(torch.randn(M, H).to(BF16))
    assert host.names() == ["dual", "gemm", "gemm", "joined_dual", "gemm", "gemm"]
    assert host.log[0] == (
        "dual",
        (M, H),
        "fp4_a",
        "fp4_a",
    )  # grad_out, once, for the projection's dgrad and wgrad
    assert host.gemms() == [
        ((M, KP, H), "fp4", False),  # [grad_o | grad_act]: ONE dgrad over Ko + F
        ((H, KP, M), "fp4", False),  # grad_w_o
        (
            (M, K, N),
            "fp4",
            False,
        ),  # grad_x: ONE dgrad over all N (the head's and the activation's contraction)
        ((N, K, M), "fp4", False),  # the joined weight gradient: ONE wgrad
    ]
    # the one two-source pack: [head grad | dGELU(act grad)], BIAS_GELU_BACKWARD on the second, b1's column sums wanted
    ((_, x1, aux, bias, prologue, want_col_sum),) = host.joined_calls
    assert prologue == int(MXFP6Prologue.BIAS_GELU_BACKWARD) and bias is l.b1 and want_col_sum
    assert x1.shape == (M, F) and x1.stride() == (
        N,
        1,
    )  # the saved pre-activation: the producer's output, in place
    assert aux.shape == (M, F) and aux.stride() == (
        KP,
        1,
    )  # the activation's gradient: the consumer's input gradient, in place
    assert l.x.grad.shape == l.x.shape and l.b1.grad.shape == l.b1.shape and l.w_o.grad.shape == l.w_o.shape
    assert l.w.grad.shape == (N, K)  # the one weight's gradient


def test_the_backward_makes_no_bias_gradient_when_b1_needs_none(host):
    l = Leaves()
    l.b1.requires_grad_(False)
    out = block(l)
    host.log.clear()
    out.backward(torch.randn(M, H).to(BF16))
    assert [c[5] for c in host.joined_calls] == [False] and l.b1.grad is None


def test_the_activation_without_a_bias_packs_without_one(host):
    l = Leaves(b1=False)
    out = block(l)
    assert [e for e in host.log if e[0] == "pair_joined"] == [
        ("pair_joined", (M, KO), (M, F), False, "ts_a", "fp4_b")
    ]
    host.log.clear()
    out.backward(torch.randn(M, H).to(BF16))
    ((_, _, _, bias, _, want_col_sum),) = host.joined_calls
    assert bias is None and not want_col_sum


def test_an_activation_nobody_consumed_gets_a_zero_gradient(host):
    l = Leaves()
    head, act = LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    attn(head).sum().backward()
    assert l.w.grad is not None and l.x.grad is not None


# ── the fakes ────────────────────────────────────────────────────────────────────────────────────────────────


def _fake(op, *args):
    """``op`` on fake tensors of ``args`` (a list of tensors converts elementwise)."""
    with FakeTensorMode() as mode:

        def conv(a):
            if isinstance(a, list):
                return [conv(t) for t in a]
            return mode.from_tensor(a) if isinstance(a, torch.Tensor) else a

        return op(*[conv(a) for a in args])


def _sig(outs):
    return [(tuple(t.shape), t.dtype, t.stride()) for t in outs]


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("plan", [PAIR_PLAN, TS_PLAN], ids=["pair_layouts", "tilescale_layouts"])
def test_the_forward_fakes_match_the_bodies(monkeypatch, plan, want_grad):
    _install(monkeypatch, plan)
    layouts = join_mlp_fp6_layouts(plan)
    l = Leaves(requires_grad=False)
    w = l.w.data
    real = torch.ops.primus_turbo.linear_act_fp6_a6w6_fwd_impl(l.x.data, w, layouts, want_grad)
    assert _sig(
        _fake(torch.ops.primus_turbo.linear_act_fp6_a6w6_fwd_impl, l.x.data, w, layouts, want_grad)
    ) == _sig(real)
    out = real[0]
    o = attn(out[:, :NQ])
    pre = out[:, NQ:]
    args = (o, pre, l.b1.data, l.w_o.data)
    real = torch.ops.primus_turbo.mlp_proj_fp6_joined_act_fwd_impl(*args, layouts, want_grad)
    got = _fake(torch.ops.primus_turbo.mlp_proj_fp6_joined_act_fwd_impl, *args, layouts, want_grad)
    assert _sig(got) == _sig(real)


def _head_gradient(layout: str) -> torch.Tensor:
    """A ``[M, NQ]`` head gradient: contiguous, a column view of a wider buffer (row stride N: what an attention's q/k/v gradient is),
    or with a column stride other than 1 (a transposed one)."""
    g = torch.randn(M, N).to(BF16)
    if layout == "row_strided":
        return g[:, :NQ]
    if layout == "transposed":
        return torch.randn(NQ, M).to(BF16).t()
    return g[:, :NQ].contiguous()


@pytest.mark.parametrize("head_layout", ["contiguous", "row_strided", "transposed"])
@pytest.mark.parametrize("to_main", [False, True])
@pytest.mark.parametrize("want_b1_grad", [True, False])
@pytest.mark.parametrize("plan", [PAIR_PLAN, TS_PLAN], ids=["pair_layouts", "tilescale_layouts"])
def test_the_backward_fakes_match_the_bodies(monkeypatch, plan, want_b1_grad, to_main, head_layout):
    _install(monkeypatch, plan)
    layouts = join_mlp_fp6_layouts(plan)
    l = Leaves(requires_grad=False)
    out, x_col, x_col_s, w_col, w_col_s = torch.ops.primus_turbo.linear_act_fp6_a6w6_fwd_impl(
        l.x.data, l.w.data, layouts, True
    )
    args = (
        _head_gradient(head_layout),
        torch.randn(M, F).to(BF16),
        out,
        x_col,
        x_col_s,
        w_col,
        w_col_s,
        l.b1.data,
    )
    tail = (layouts, K, F, want_b1_grad, None, False, to_main)
    real = torch.ops.primus_turbo.linear_act_fp6_a6w6_bwd_impl(*args, *tail)
    assert _sig(_fake(torch.ops.primus_turbo.linear_act_fp6_a6w6_bwd_impl, *args, *tail)) == _sig(real)
    # the consumer's
    o = attn(out[:, :NQ])
    _, cat_col, cat_col_s, wo_col, wo_col_s = torch.ops.primus_turbo.mlp_proj_fp6_joined_act_fwd_impl(
        o, out[:, NQ:], l.b1.data, l.w_o.data, layouts, True
    )
    args = (torch.randn(M, H).to(BF16), cat_col, cat_col_s, wo_col, wo_col_s)
    tail = (layouts, KO, F, None, to_main)
    real = torch.ops.primus_turbo.mlp_proj_fp6_joined_act_bwd_impl(*args, *tail)
    assert _sig(_fake(torch.ops.primus_turbo.mlp_proj_fp6_joined_act_bwd_impl, *args, *tail)) == _sig(real)


def test_the_ops_refuse_blobs_of_the_wrong_size_in_the_real_body_and_the_fake(monkeypatch):
    _install(monkeypatch)
    layouts = join_mlp_fp6_layouts(PAIR_PLAN)
    l = Leaves(requires_grad=False)
    out, x_col, x_col_s, w_col, w_col_s = torch.ops.primus_turbo.linear_act_fp6_a6w6_fwd_impl(
        l.x.data, l.w.data, layouts, True
    )
    args = (
        torch.zeros(M, NQ, dtype=BF16),
        torch.zeros(M, F, dtype=BF16),
        out,
        x_col[:-16],
        x_col_s,
        w_col,
        w_col_s,
        l.b1.data,
    )
    tail = (layouts, K, F, True)
    with pytest.raises(ValueError, match="x_col has"):
        torch.ops.primus_turbo.linear_act_fp6_a6w6_bwd_impl(*args, *tail)
    with pytest.raises(ValueError, match="x_col has"):
        _fake(torch.ops.primus_turbo.linear_act_fp6_a6w6_bwd_impl, *args, *tail)


# ── what the ops refuse ──────────────────────────────────────────────────────────────────────────────────────


def test_the_producer_refuses_operands_that_do_not_fit_before_any_work(host):
    l = Leaves(requires_grad=False)
    x, w = l.x, l.w.data
    bad = [
        (dict(weight=w[:NQ], act_features=F), "act_features"),  # a [NQ, K] weight, F >= N
        (dict(weight=[w[:NQ], w[NQ:]]), r"weight must be ONE \[N, K\] tensor"),  # the segment form is gone
        (dict(act_features=1.5), "must be an int"),
        (dict(act_features=F - 16), "multiple of 256"),
        (dict(bias=torch.zeros(F + 128, dtype=BF16)), r"bias must be a contiguous tensor of shape \(512,\)"),
        (dict(bias=torch.zeros(F, dtype=torch.float32)), "must be bf16"),
        (dict(bias=torch.zeros(N, dtype=BF16)), r"activation's, \[act_features\]"),  # the head takes no bias
        (dict(bias=[None]), "bias must be a tensor"),
        (
            dict(x=torch.zeros(M, K - 16, dtype=BF16), weight=torch.zeros(N, K - 16, dtype=BF16)),
            "multiple of 256",
        ),
        (dict(x=x.float()), "must be bf16"),
    ]
    for override, match in bad:
        kwargs = dict(x=x, weight=w, bias=None, act_features=F)
        kwargs.update(override)
        with pytest.raises((ValueError, TypeError), match=match):
            LIN.linear_act_fp6(kwargs.pop("x"), kwargs.pop("weight"), kwargs.pop("bias"), CONFIG, **kwargs)
    assert host.log == []


def test_the_activations_bias_is_taken_and_the_whole_width_one_is_not(host):
    l = Leaves(requires_grad=False)
    w, b1 = l.w.data, l.b1.data
    _, act = LIN.linear_act_fp6(l.x, w, b1, CONFIG, act_features=F)
    assert act.bias is b1
    _, act = LIN.linear_act_fp6(l.x, w, None, CONFIG, act_features=F)
    assert act.bias is None
    with pytest.raises(ValueError, match=r"activation's, \[act_features\]"):
        LIN.linear_act_fp6(l.x, w, torch.zeros(N, dtype=BF16), CONFIG, act_features=F)


def test_the_aiter_layout_has_no_joined_gradient_pack_and_says_so_before_any_pack(monkeypatch):
    kernels = _install(monkeypatch, plan=joined_tests._plan("aiter", "aiter", "aiter"))
    l = Leaves(requires_grad=False)
    # the error names the setting that plans the tilescale layouts, as mlp_proj_fp6 w_2=None does
    with pytest.raises(
        ValueError,
        match=r"not available for this config and shape.*tilescale layouts.*"
        r"default_backend=BackendType\.FLYDSL_HYBRID and pin no other backend.*with autotune off \(set_auto_tune, PRIMUS_TURBO_AUTO_TUNE, an MXFP6 autotune request\)",
    ):
        LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    assert kernels.log == []


def _prequant(n, k):
    """A pre-quantized weight of zero planes (the byte sizes of a ``[n, k]`` weight)."""

    def planes(nbytes):
        return torch.zeros(nbytes, dtype=torch.uint8)

    return prequant.MXFP6PrequantizedWeight.from_planes(
        planes(n * k // 2),
        planes(n * k // 4),
        planes(n * k // 32),
        planes(n * k // 2),
        planes(n * k // 32),
        n,
        k,
    )


def test_a_prequantized_weight_is_the_one_weight_of_the_producer_and_the_consumers_w_o(host):
    l = Leaves(requires_grad=False)
    pre = _prequant(N, K)
    assert lin_impl.linear_act_fp6_a6w6_shape_error(l.x, pre) is None
    head, act = LIN.linear_act_fp6(l.x, pre, l.b1, CONFIG, act_features=F)
    assert head.shape == (M, NQ) and act.shape == (M, F)
    # What the host can see: x's row pack, ONE GEMM, no both-direction pack. The host stub replaces the packer function itself, which
    # bypasses the pre-quantized weight's dispatch, so it also logs a row pack of the weight's bytes (a pack of the harness; on a GPU
    # the dispatch serves it from the held planes).
    assert ("row", (M, K), "ts_a") in host.log
    assert [e for e in host.log if e[0] == "gemm"] == [("gemm", (M, N, K), "tilescale", False)]
    assert not [e for e in host.log if e[0] == "dual"]
    out = PROJ.mlp_proj_fp6(act, None, None, attn(head), _prequant(H, KP), None, None, CONFIG)
    assert out.shape == (M, H)
    with pytest.raises(TypeError, match=r"weight must be ONE \[N, K\] tensor"):
        LIN.linear_act_fp6(l.x, [pre, pre], l.b1, CONFIG, act_features=F)


# ── main_grad ────────────────────────────────────────────────────────────────────────────────────────────────


def _with_main_grads(l, *, fill=float("nan"), prior=None, claimed=False):
    """``main_grad`` views of one flat buffer behind a pad: the ``[N, K]`` weight's, ``b1``'s and ``w_o``'s; returns
    ``(flat, views)`` with ``views = [w, b1, w_o]``."""
    shapes = [(N, K), (F,), (H, KP)]
    flat, views = flat_views(shapes, pad=4096, device="cpu", fill=fill)
    if prior is not None:
        for v in views:
            v.fill_(prior)
    for p, v in zip([l.w, l.b1, l.w_o], views):
        p.main_grad, p.grad_added_to_main_grad = v, claimed
    return flat, views


@pytest.mark.parametrize("overwrite", [True, False], ids=["store", "add"])
def test_the_weight_gradient_goes_to_the_weights_main_grad_in_one_gemm(host, overwrite):
    l = Leaves()
    flat, views = _with_main_grads(l, prior=None if overwrite else 0.5)
    fresh_ownership()
    out = block(
        l,
        lin=dict(wgrad_overwrite=(overwrite,) * 2, **MEGATRON),
        wgrad_overwrite=(False, False, overwrite, False),
        **MEGATRON,
    )
    host.log.clear()
    out.backward(torch.randn(M, H).to(BF16))
    # the wgrads go to main_grad: ONE GEMM for the weight (N rows) and one for w_o, each a store (beta = 0) or an add
    wgrads = [e for e in host.log if e[0] in ("gemm", "out_gemm") and e[1] in ((N, K, M), (H, KP, M))]
    assert [(e[0], e[1]) for e in wgrads] == [
        ("out_gemm" if overwrite else "gemm", s) for s in ((H, KP, M), (N, K, M))
    ]
    joined, b1, w_o = views
    expected = 3.0 if overwrite else 0.5
    for name, view in (("joined", joined), ("w_o", w_o)):
        assert bool((view == expected).all()), name
    assert bool((b1 == (0.0 if overwrite else 0.5)).all())  # the stub's column sums are zeros
    assert outside_views_untouched(flat, views)
    for p in (l.w, l.b1, l.w_o):
        assert (
            p.grad_added_to_main_grad and p.grad.shape == p.shape
        )  # claimed, and the placeholder: never read
    if overwrite:  # a store is recorded at the weight's own address, the one a framework expects
        assert {slice_of(joined), slice_of(b1), slice_of(w_o)} <= records()
    else:
        assert records() == set()


def test_a_store_resolved_by_the_switch_when_wgrad_overwrite_is_none(host, monkeypatch):
    for on in (True, False):
        monkeypatch.setenv(SWITCH, "1" if on else "0")
        envs.reset_cache(SWITCH)
        l = Leaves()
        flat, views = _with_main_grads(l, prior=None if on else 0.5)
        fresh_ownership()
        block(l, lin=dict(**MEGATRON), **MEGATRON).backward(torch.randn(M, H).to(BF16))
        assert bool((views[0] == (3.0 if on else 0.5)).all())
        assert (slice_of(views[0]) in records()) == on


def test_without_the_pattern_the_gradients_are_returned_and_main_grad_is_left_alone(host):
    l = Leaves()
    flat, views = _with_main_grads(l)
    block(l).backward(torch.randn(M, H).to(BF16))  # the weight's gradient is returned
    assert all(bool(v.isnan().all()) for v in views) and not getattr(l.w, "grad_added_to_main_grad", False)
    assert all(p.grad is not None and p.grad.shape == p.shape for p in (l.w, l.b1, l.w_o))


def test_bgrad_into_main_grad_false_returns_the_biass_gradient_as_usual(host):
    l = Leaves()
    flat, views = _with_main_grads(l, prior=0.5)
    del l.b1.main_grad, l.b1.grad_added_to_main_grad  # b1 takes no part
    out = block(l, lin=dict(bgrad_into_main_grad=False, **MEGATRON), **MEGATRON)
    out.backward(torch.randn(M, H).to(BF16))
    assert l.b1.grad is not None and not hasattr(l.b1, "grad_added_to_main_grad")


@pytest.mark.parametrize(
    "producer, consumer", [(False, True), (True, False)], ids=["colsum_consumer", "colsum_producer"]
)
def test_the_consumer_of_a_pending_activation_takes_triton_colsum_from_the_producer(
    host, monkeypatch, producer, consumer
):
    """``mlp_proj_fp6`` accepts ``triton_colsum`` on a pending activation and does not forward it: the activation's bias gradient is the
    producer's, so the producer's setting finishes it (the docstring of ``mlp_proj_fp6`` says so)."""
    seen = []
    finish = a6w6set.fc1_bias_grad

    def spy(partials, out_dtype, triton_colsum):
        seen.append(triton_colsum)
        return finish(partials, out_dtype, False)  # the Triton kernel needs a GPU

    monkeypatch.setattr(a6w6set, "fc1_bias_grad", spy)
    l = Leaves()
    block(l, lin=dict(triton_colsum=producer), triton_colsum=consumer).backward(torch.randn(M, H).to(BF16))
    assert seen == [producer]


def test_the_consumer_of_a_pending_activation_takes_bgrad_into_main_grad_from_the_producer(host):
    """The consumer's ``bgrad_into_main_grad`` is checked and not forwarded: ``b1`` is the producer's, and the producer's setting
    (here the default, ``True``) sends its gradient to ``b1.main_grad``."""
    l = Leaves()
    flat, views = _with_main_grads(l)  # NaN-filled: a store replaces it, a skipped store leaves it
    fresh_ownership()
    out = block(
        l,
        lin=dict(wgrad_overwrite=(True, True), **MEGATRON),
        wgrad_overwrite=(False, False, True, False),
        bgrad_into_main_grad=False,
        **MEGATRON,
    )
    out.backward(torch.randn(M, H).to(BF16))
    assert bool((views[1] == 0.0).all()) and l.b1.grad_added_to_main_grad  # the stub's column sums are zeros


def test_the_segment_form_is_refused_with_and_without_the_pattern_before_any_work_and_nothing_stays_claimed(
    host,
):
    """One ``main_grad`` is one declared mutation: a weight is ONE ``[N, K]`` parameter (a list of segments was the first form of this
    API, which wrote the second segment's buffer without declaring it, and a compiled graph could read it stale)."""
    l = Leaves()
    _with_main_grads(l)
    for kwargs in (MEGATRON, dict(wgrad_overwrite=(True, True), **MEGATRON), {}):
        with pytest.raises(TypeError, match=r"weight must be ONE \[N, K\] tensor"):
            LIN.linear_act_fp6(l.x, [l.w[:NQ], l.w[NQ:]], l.b1, CONFIG, act_features=F, **kwargs)
    assert not any(getattr(p, "grad_added_to_main_grad", False) for p in (l.w, l.b1)) and host.log == []
    # the weight itself is fine, with the pattern and without
    LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F, **MEGATRON)


def test_main_grad_arguments_are_checked_before_any_work(host):
    l = Leaves()
    _with_main_grads(l)

    def call(**kw):
        return LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F, **kw)

    with pytest.raises(ValueError, match="needs fuse_bgrad_accum_pattern='megatron'"):
        call(wgrad_overwrite=(True, True))
    with pytest.raises(
        ValueError, match=r"tuple of 2 bools \(one for the weight, then one for the bias when there is one\)"
    ):
        call(wgrad_overwrite=(True,), **MEGATRON)
    with pytest.raises(ValueError, match="has a True for the bias but bgrad_into_main_grad=False"):
        call(wgrad_overwrite=(False, True), bgrad_into_main_grad=False, **MEGATRON)
    with pytest.raises(ValueError, match="bgrad_into_main_grad=False chooses"):
        call(bgrad_into_main_grad=False)
    with pytest.raises(ValueError, match="must be a bool"):
        call(bgrad_into_main_grad=1, **MEGATRON)
    l.w.main_grad = torch.zeros(
        N, K, dtype=torch.float32
    )  # Megatron's usual main_grad dtype: refused, the op writes bf16
    with pytest.raises(ValueError, match="weight.main_grad must be a bf16 contiguous buffer"):
        call(**MEGATRON)
    assert host.log == []


def test_the_consumers_main_grad_is_checked_like_the_split_forms(host):
    l = Leaves()
    _with_main_grads(l)
    head, act = LIN.linear_act_fp6(l.x, l.w, l.b1, CONFIG, act_features=F)
    for flags, match in (
        ((True, False, False, False), r"wgrad_overwrite\[0\] is True but w1 has no gradient"),
        ((False, True, False, False), r"wgrad_overwrite\[1\] is True but b1 has no gradient"),
        ((False, False, False, True), r"wgrad_overwrite\[3\] is True but w_2 has no gradient"),
    ):
        with pytest.raises(ValueError, match=match):
            PROJ.mlp_proj_fp6(
                act, None, None, attn(head), l.w_o, None, None, CONFIG, wgrad_overwrite=flags, **MEGATRON
            )
    assert not l.w_o.grad_added_to_main_grad  # a refused call leaves nothing claimed


# ── the joined non-pending form with main_grad ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("overwrite", [True, False], ids=["store", "add"])
def test_the_unsplit_form_sends_w1_b1_and_w_o_to_main_grad(host, overwrite):
    torch.manual_seed(3)

    def make(*shape):
        return (torch.randn(shape) * 0.1).to(BF16)

    x = make(M, K).requires_grad_(True)
    w1, b1, w_o = (torch.nn.Parameter(make(*s)) for s in ((F, K), (F,), (H, KP)))
    o = make(M, KO).requires_grad_(True)
    flat, views = flat_views(
        [(F, K), (F,), (H, KP)], pad=4096, device="cpu", fill=float("nan") if overwrite else 0.5
    )
    for p, v in zip((w1, b1, w_o), views):
        p.main_grad, p.grad_added_to_main_grad = v, False
    fresh_ownership()
    out = PROJ.mlp_proj_fp6(
        x,
        w1,
        b1,
        o,
        w_o,
        None,
        None,
        CONFIG,
        wgrad_overwrite=(overwrite, overwrite, overwrite, False),
        **MEGATRON,
    )
    host.log.clear()
    out.backward(torch.randn(M, H).to(BF16))
    # grad_out's pack, the projection's dgrad, the dGELU pack, fc1's dgrad, then the two wgrads into the buffers (w_o, then w1)
    assert host.names() == ["dual", "gemm", "fused", "gemm"] + ["out_gemm" if overwrite else "gemm"] * 2
    for v, name in zip(views[:1] + views[2:], ("w1", "w_o")):
        assert bool((v == (3.0 if overwrite else 0.5)).all()), name
    assert outside_views_untouched(flat, views)
    assert all(p.grad_added_to_main_grad for p in (w1, b1, w_o))
    if overwrite:
        assert {slice_of(v) for v in views} <= records()


# ── torch.compile of the whole block ─────────────────────────────────────────────────────────────────────────


def _block_of_tensors(x, w, b1, w_o):
    head, act = LIN.linear_act_fp6(x, w, b1, CONFIG, act_features=F)
    return PROJ.mlp_proj_fp6(act, None, None, attn(head), w_o, None, None, CONFIG)


def test_the_block_compiles_with_no_graph_break_and_runs_the_same_kernels(host):
    torch._dynamo.reset()
    grad_out = torch.randn(M, H).to(BF16)

    def run(fn):
        l = Leaves()
        host.log.clear()
        host.joined_calls.clear()
        out = fn(l.x, l.w, l.b1, l.w_o)
        out.backward(grad_out)
        return out, l, list(host.log)

    eager_out, eager_l, eager_log = run(_block_of_tensors)
    compiled = torch.compile(_block_of_tensors, backend="aot_eager", fullgraph=True)
    comp_out, comp_l, comp_log = run(compiled)
    assert [e[0] for e in comp_log] == [e[0] for e in eager_log]
    assert torch.equal(comp_out, eager_out)
    for a, b in zip(eager_l.leaves, comp_l.leaves):
        assert torch.equal(a.grad, b.grad)


# ── torch.compile of the block with main_grad on the zero1_flat layout ───────────────────────────────────────


def _main_grad_block(overwrite: bool, bias_main_grad: bool):
    """The block of ``Primus``'s ``fused_linear1`` on ``zero1_flat`` (``flat_fused_wgrad``): the producer's one weight and the
    consumer's ``w_o`` send their gradients to ``main_grad`` (``wgrad_overwrite``), the activation's bias goes to its own
    ``main_grad`` (``bias_main_grad``) or is returned (``bgrad_into_main_grad=False``, what Primus passes)."""

    def blk(x, w_j, b1, w_o):
        head, act = LIN.linear_act_fp6(
            x,
            w_j,
            b1,
            CONFIG,
            act_features=F,
            wgrad_overwrite=(overwrite, overwrite and bias_main_grad),
            bgrad_into_main_grad=bias_main_grad,
            **MEGATRON,
        )
        return PROJ.mlp_proj_fp6(
            act,
            None,
            None,
            attn(head),
            w_o,
            None,
            None,
            CONFIG,
            wgrad_overwrite=(False, False, overwrite, False),
            bgrad_into_main_grad=bias_main_grad,
            **MEGATRON,
        )

    return blk


def _run_main_grad_block(blk, wrap, overwrite):
    """One forward and backward of ``blk`` (wrapped by ``wrap``) on a fresh weight whose ``main_grad`` is a view of one flat
    gradient buffer, with ``w_o``'s behind it (claimed by the caller, as a compiled caller does): ``(out, grad_x, flat, views,
    records)``."""
    torch._dynamo.reset()
    l = Leaves()
    flat, views = _with_main_grads(l, fill=0.0, prior=None if overwrite else 0.5, claimed=True)
    fresh_ownership()
    out = wrap(blk)(l.x, l.w, l.b1, l.w_o)
    out.backward(torch.randn(M, H).to(BF16))
    return out.detach(), l.x.grad, flat, views, records()


@pytest.mark.parametrize("overwrite", [True, False], ids=["store", "add"])
@pytest.mark.parametrize("bias_main_grad", [True, False], ids=["bias_to_main_grad", "bias_returned"])
def test_the_block_with_the_weights_main_grad_compiles_and_equals_eager(
    host, fake_addresses_unreadable, monkeypatch, bias_main_grad, overwrite
):
    """The zero1_flat case under ``torch.compile(backend="inductor", fullgraph=True)``: the weight is one parameter and its
    ``main_grad`` a view of the flat gradient buffer. The producer's ONE wgrad writes it (a store here is the recorders' 3.0 over
    the whole view, so a row the write misses shows) in place on the real buffer
    (no clone), and the compiled backward must leave the flat buffer, the output, the input gradient and the ownership records
    exactly as the eager one does."""
    from primus_turbo.pytorch.kernels.gemm import mlp_fp6_impl

    blk = _main_grad_block(overwrite, bias_main_grad)
    torch.manual_seed(0)
    eager = _run_main_grad_block(blk, lambda f: f, overwrite)
    seen = []
    body = mlp_fp6_impl._wgrad_into

    def spy(*args):  # (g_col, g_col_s, a_col, a_col_s, n, k, m, layout, backend, main_grad, overwrite)
        seen.append((tuple(args[9].shape), args[9].untyped_storage().data_ptr()))
        return body(*args)

    monkeypatch.setattr(mlp_fp6_impl, "_wgrad_into", spy)
    torch.manual_seed(0)
    compiled = _run_main_grad_block(
        blk, lambda f: torch.compile(f, backend="inductor", fullgraph=True), overwrite
    )
    for name, a, b in zip(("out", "grad_x"), eager[:2], compiled[:2]):
        assert torch.equal(a, b), name
    assert torch.equal(eager[2], compiled[2]), "the flat gradient buffer"
    if overwrite:  # the recorders' store writes 3.0 over the whole view: the weight and w_o hold it
        for view in (compiled[3][0], compiled[3][2]):
            assert bool((view == 3.0).all())
    assert outside_views_untouched(compiled[2], compiled[3])

    def offsets(run):  # the ownership records as (offset into the run's own flat buffer, numel, dtype)
        return {(ptr - run[2].data_ptr(), size, dtype) for ptr, size, dtype in run[4]}

    assert offsets(compiled) == offsets(eager)
    flat_storage = compiled[2].untyped_storage().data_ptr()
    assert seen == [((H, KP), flat_storage), ((N, K), flat_storage)], (
        "the op ran on a clone of the buffer, not in place"
    )


def test_the_weights_gradient_is_right_under_a_backend_that_does_not_reinplace_the_op(
    host, fake_addresses_unreadable
):
    """AOTAutograd without Inductor functionalizes the op, which runs on a clone of ``main_grad`` and is copied back: the gradient
    values are the eager ones (one declared buffer, so nothing is written that the graph does not know of), but the store is
    recorded at the clone's address, not the flat buffer's, so a framework that validates the stores by address (Primus's
    ``flat_fused_wgrad``, which therefore accepts Inductor and eager only) finds the weight's slice unrecorded."""
    blk = _main_grad_block(True, False)
    torch.manual_seed(0)
    eager = _run_main_grad_block(blk, lambda f: f, True)
    torch.manual_seed(0)
    aot = _run_main_grad_block(blk, lambda f: torch.compile(f, backend="aot_eager", fullgraph=True), True)
    assert torch.equal(eager[2], aot[2]), "the flat gradient buffer"
    weight_grad = aot[3][0]
    assert (weight_grad.data_ptr(), weight_grad.numel(), weight_grad.dtype) not in aot[4]


# ── a strided head gradient under torch.compile ──────────────────────────────────────────────────────────────


@torch.library.custom_op("primus_turbo_test::a6w6_attention_fwd", mutates_args=())
def _attention_fwd(qkv: torch.Tensor) -> torch.Tensor:
    return qkv.clone(memory_format=torch.contiguous_format) * 2


@_attention_fwd.register_fake
def _(qkv):
    return torch.empty(qkv.shape, dtype=qkv.dtype, device=qkv.device)


@torch.library.custom_op("primus_turbo_test::a6w6_attention_bwd", mutates_args=())
def _attention_bwd(d_o: torch.Tensor, qkv: torch.Tensor) -> torch.Tensor:
    """Allocates the input's gradient with the strides of the input, as ``dit_qk_norm_rope_backward_op`` does: the input is the head,
    a column view of the producer's output, so the gradient is a column view of a buffer of the producer's row width."""
    d_qkv = torch.empty_strided(qkv.shape, qkv.stride(), dtype=qkv.dtype, device=qkv.device)
    d_qkv.copy_(d_o * 2)
    return d_qkv


@_attention_bwd.register_fake
def _(d_o, qkv):
    return torch.empty_strided(qkv.shape, qkv.stride(), dtype=qkv.dtype, device=qkv.device)


class _AttentionStandin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv):
        ctx.save_for_backward(qkv)
        return _attention_fwd(qkv)

    @staticmethod
    def backward(ctx, d_o):
        (qkv,) = ctx.saved_tensors
        return _attention_bwd(d_o, qkv)


_B, _S = 2, M // 2


def _block_with_a_strided_head_gradient(x, w, b1, w_o):
    """The producer, an attention stand-in over ``head.view(B, S, NQ)`` whose backward returns the head's gradient with the
    head's strides (row stride N, a column view), then the consumer."""
    head, act = LIN.linear_act_fp6(x, w, b1, CONFIG, act_features=F)
    o = _AttentionStandin.apply(head.view(_B, _S, NQ)).reshape(M, NQ)
    return PROJ.mlp_proj_fp6(act, None, None, o, w_o, None, None, CONFIG)


def _run_strided_head_gradient_block(host, wrap):
    """One forward and backward of the block on fresh leaves: ``(out, grad_x, the head gradient the producer's backward pack
    read, the generated code of the compile (empty in eager))``."""
    from torch._inductor.utils import run_and_get_code

    torch._dynamo.reset()
    l = Leaves()
    host.joined_calls.clear()
    torch.manual_seed(1)
    g = torch.randn(M, H).to(BF16)
    fn = wrap(_block_with_a_strided_head_gradient)

    def go():
        out = fn(l.x, l.w, l.b1, l.w_o)
        out.backward(g)
        return out.detach()

    codes = []
    if fn is _block_with_a_strided_head_gradient:
        out = go()
    else:
        out, codes = run_and_get_code(go)
    (head_grad,) = [c[0] for c in host.joined_calls if c[4] == int(MXFP6Prologue.BIAS_GELU_BACKWARD)]
    return out, l.x.grad, head_grad, "\n".join(codes)


def test_a_strided_head_gradient_is_read_in_place_by_the_backward_pack_in_eager(host):
    out, grad_x, head_grad, _ = _run_strided_head_gradient_block(host, lambda f: f)
    assert head_grad.shape == (M, NQ) and head_grad.stride() == (
        N,
        1,
    )  # the stand-in's gradient: a column view, no copy


def test_a_strided_head_gradient_reaches_the_op_with_no_copy_under_inductor(host, fake_addresses_unreadable):
    """The head gradient of an attention in front of the producer is a column view of a wider buffer (row stride N). The producer's
    backward must hand it to the op as it is: reading a gradient's strides in ``Function.backward`` makes ``torch.compile`` trace
    the backward again with ``.contiguous()`` on every gradient, which copied it before the op (a ``triton_poi_fused_clone_...``
    kernel). The pack reads it in place at row stride N, compiled as in eager, with the same bits."""
    eager = _run_strided_head_gradient_block(host, lambda f: f)
    compiled = _run_strided_head_gradient_block(
        host, lambda f: torch.compile(f, backend="inductor", fullgraph=True)
    )
    assert torch.equal(eager[0], compiled[0]) and torch.equal(eager[1], compiled[1])
    assert compiled[2].shape == (M, NQ) and compiled[2].stride() == (N, 1), (
        "the op got a copy, not the stand-in's gradient"
    )
    code = compiled[3]
    assert "linear_act_fp6_a6w6_bwd_impl" in code
    assert not re.search(r"aten\.clone|fused_clone|contiguous_format", code), (
        "the compiled backward copies a gradient"
    )


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_a_head_gradient_with_a_column_stride_other_than_one_is_copied_inside_the_op(
    host, fake_addresses_unreadable, backend
):
    """The op's real body copies a gradient its pack cannot read in place (the autograd backward does not look at strides): the pack
    gets a contiguous tensor with the same values, the result is the contiguous gradient's."""

    class Transposed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h):
            return h * 1

        @staticmethod
        def backward(ctx, d):
            return (d * 1).t().contiguous().t()  # [M, NQ] with strides (1, M)

    def blk(x, w, b1, w_o):
        head, act = LIN.linear_act_fp6(x, w, b1, CONFIG, act_features=F)
        return PROJ.mlp_proj_fp6(act, None, None, Transposed.apply(head) * 2, w_o, None, None, CONFIG)

    def run(fn):
        torch._dynamo.reset()
        l = Leaves()
        host.joined_calls.clear()
        out = fn(l.x, l.w, l.b1, l.w_o)
        torch.manual_seed(2)
        out.backward(torch.randn(M, H).to(BF16))
        (head_grad,) = [c[0] for c in host.joined_calls if c[4] == int(MXFP6Prologue.BIAS_GELU_BACKWARD)]
        return out.detach(), l.x.grad, head_grad

    eager = run(blk)
    got = eager if backend == "eager" else run(torch.compile(blk, backend="inductor", fullgraph=True))
    assert torch.equal(eager[0], got[0]) and torch.equal(eager[1], got[1])
    assert got[2].shape == (M, NQ) and got[2].is_contiguous()


def test_a_float32_head_and_activation_gradient_gives_the_bf16_gradients_result(host):
    """The producer agrees with the consumer on a gradient that is not bf16: the consumer converts the gradient it takes
    (``grad_out.to(bf16)``), and the producer's op converts its two gradients in its body, where it used to refuse them. Values that are
    exactly bf16 give the same results as the bf16 tensors; a gradient that is not floating point is still refused."""
    l = Leaves()
    layouts = join_mlp_fp6_layouts(PAIR_PLAN)
    out, x_col, x_col_s, w_col, w_col_s = lin_impl.linear_act_fp6_a6w6_fwd_impl(
        l.x.detach(), l.w.detach(), layouts, True, None
    )
    torch.manual_seed(5)
    grad_head, grad_act = torch.randn(M, NQ).to(BF16), torch.randn(M, F).to(BF16)

    def backward(gh, ga):
        return lin_impl.linear_act_fp6_a6w6_bwd_impl(
            gh,
            ga,
            out,
            x_col,
            x_col_s,
            w_col,
            w_col_s,
            l.b1.detach(),
            layouts,
            K,
            F,
            True,
            None,
            False,
            False,
        )

    want = backward(grad_head, grad_act)
    for dtype in (torch.float32, torch.float16):  # exactly representable: the bf16 values round-trip
        got = backward(grad_head.to(dtype), grad_act.to(dtype))
        assert all(torch.equal(a, b) for a, b in zip(want, got)), dtype
    with pytest.raises(ValueError, match="gradients must be floating-point"):
        backward(grad_head.to(torch.int32), grad_act)
    wide = (grad_head.float(), grad_act.float())
    with FakeTensorMode() as mode:  # the fake takes them too
        fakes = [mode.from_tensor(t) for t in (*wide, out, x_col, x_col_s, w_col, w_col_s)]
        lin_impl.linear_act_fp6_a6w6_bwd_impl(*fakes, None, layouts, K, F, False, None, False, False)


# ── the consumer's forward on the argument forms a compiled block gives it ───────────────────────────────────


@pytest.fixture
def fake_addresses_unreadable(monkeypatch):
    """``data_ptr()`` of a fake tensor raises, as it does under ``torch.compile`` on a GPU build (a CPU fake only warns): a plain body
    that runs on fake tensors must not read an address."""
    real = torch.Tensor.data_ptr

    def data_ptr(self):
        if is_fake(self):
            raise RuntimeError("Cannot access data pointer of Tensor (e.g. FakeTensor, FunctionalTensor)")
        return real(self)

    monkeypatch.setattr(torch.Tensor, "data_ptr", data_ptr)


def _consumer_args(pending: bool, preq: bool, mode=None):
    """``(o, act, bias, w_o)`` of the consumer op as a compiled block passes them: ``act`` a ``PendingActivation`` (its own bias in it,
    the bias slot None) or the plain pre-activation view with the bias in its slot, ``w_o`` a plain weight or a pre-quantized one,
    all fake tensors of ``mode`` when given. The pre-activation is a column slice of the producer's ``[M, N]`` output (row stride
    N, base at column NQ), as the producer returns it."""
    full = torch.randn(M, N).to(BF16)
    o = attn(full[:, :NQ]).contiguous()
    pre, b1 = full[:, NQ:], torch.randn(F).to(BF16)
    w_o = _prequant(H, KP) if preq else torch.randn(H, KP).to(BF16)
    if (
        mode is not None
    ):  # the fake of each, as dynamo makes them (a view stays a view of the fake of its base)
        full = mode.from_tensor(full)
        o, pre, b1, w_o = mode.from_tensor(o), full[:, NQ:], mode.from_tensor(b1), mode.from_tensor(w_o)
    if pending:
        return o, PendingActivation(pre, ActKind.GELU_TANH, b1, "A6W6"), None, w_o
    return o, pre, b1, w_o


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("preq", [False, True], ids=["plain_w_o", "prequantized_w_o"])
@pytest.mark.parametrize("pending", [False, True], ids=["plain_act", "pending_act"])
def test_the_consumers_forward_runs_under_fake_tensors_on_every_argument_form_of_a_compiled_block(
    monkeypatch, fake_addresses_unreadable, pending, preq, want_grad
):
    """A pending activation and a pre-quantized weight each hand the op to a tensor subclass, which runs the plain body on the
    inner tensors: under ``FakeTensorMode`` that is the body, not the registered fake, on tensors whose address is unreadable.
    Every form must run there and give the shapes, dtypes and strides the real op gives."""
    _install(monkeypatch)
    layouts = join_mlp_fp6_layouts(PAIR_PLAN)
    op = torch.ops.primus_turbo.mlp_proj_fp6_joined_act_fwd_impl
    torch.manual_seed(0)
    real = op(*_consumer_args(pending, preq), layouts, want_grad, 10)
    torch.manual_seed(0)
    mode = FakeTensorMode()
    args = _consumer_args(pending, preq, mode)
    with mode:
        got = op(*args, layouts, want_grad, 10)
    assert _sig(got) == _sig(real)


@pytest.mark.parametrize("main_grad", [False, True], ids=["returned", "main_grad"])
def test_the_block_with_a_prequantized_w_o_compiles_with_no_graph_break_and_equals_eager(
    host, fake_addresses_unreadable, main_grad
):
    """The consumer on a pre-quantized ``w_o`` under ``torch.compile``: no graph break, the same bytes. (The kernel log is not
    compared: the pre-quantized weight runs the plain body at trace time, so the recorders log the trace.)"""
    torch._dynamo.reset()
    grad_out = torch.randn(M, H).to(BF16)
    pattern = (
        dict(wgrad_overwrite=(False, False, True, False), **MEGATRON) if main_grad else {}
    )  # a store, so a miss shows

    def run(wrap):
        l = Leaves(b1=True)
        w_o = torch.nn.Parameter(_prequant(H, KP), requires_grad=main_grad)
        if main_grad:
            w_o.main_grad = torch.full((H, KP), float("nan"), dtype=BF16)
            w_o.grad_added_to_main_grad = True
            fresh_ownership()

        def blk(x, w, b1, w_o):
            head, act = LIN.linear_act_fp6(x, w, b1, CONFIG, act_features=F)
            return PROJ.mlp_proj_fp6(act, None, None, attn(head), w_o, None, None, CONFIG, **pattern)

        out = wrap(blk)(l.x, l.w, l.b1, w_o)
        out.backward(grad_out)
        return out, l, w_o

    eager_out, eager_l, eager_w_o = run(lambda f: f)
    comp_out, comp_l, comp_w_o = run(lambda f: torch.compile(f, backend="aot_eager", fullgraph=True))
    assert torch.equal(comp_out, eager_out)
    for a, b in zip(
        eager_l.leaves[:2], comp_l.leaves[:2]
    ):  # x and the weight: the gradients that reach the producer
        assert torch.equal(a.grad, b.grad)
    if (
        main_grad
    ):  # the store gemm of the recorders writes 3.0: the compiled backward reached it as the eager one did
        assert bool((eager_w_o.main_grad == 3.0).all()) and bool((comp_w_o.main_grad == 3.0).all())
