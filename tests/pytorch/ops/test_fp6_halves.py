###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host tests (no GPU, no kernel) of the producer and consumer halves of the fused FP6 MLP ops and of the dense MLP composed
from them, over a stub kernel set that records every primitive it is called with.

What they pin: which primitive each half calls, in which order and with which arguments (the order of the launches of the
composed op is the order here); what the halves hand to each other (the producer's leg, the packs a producer's epilogue
already built, the saved tensors); that a capability a set does not have is refused by name before any primitive runs; and
that the halves and the interface name no recipe, so a difference between recipes can only live in a set. The A6W4 kernel
set's own primitives are in ``test_mlp_fp6_a6w4.py``.
"""

import ast
import dataclasses
import inspect

import pytest
import torch

import primus_turbo.pytorch.kernels.gemm.fp6_halves as halves
import primus_turbo.pytorch.kernels.gemm.fp6_kernel_set as interface
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import (
    ActKind,
    ActLeg,
    ActOperand,
    Caps,
    Fprop,
    GradOperand,
    Packed,
    WeightOperand,
)

BF16 = torch.bfloat16
GELU, NONE = ActKind.GELU_TANH, ActKind.NONE
M, K, F, H = 256, 1024, 1024, 256


def _t(*shape):
    return torch.zeros(shape, dtype=BF16)


def _p(rows=4):
    return Packed(torch.zeros((rows, 4), dtype=torch.uint8), torch.zeros((rows, 1), dtype=torch.uint8))


def _w(rows=4):
    """A packed weight (forward operand only: a set that packs the backward operand in the backward)."""
    return WeightOperand(_p(rows), None)


def _x(col=True):
    """A packed input."""
    return ActOperand(_p(), _p() if col else None)


class _Stub:
    """A kernel set that runs nothing. ``ready``: ``fprop(alone=True)`` hands back the activation's packs (a GEMM epilogue
    that took the store). Its bias handling is the other recipe's way: the GEMM leaves the bias out and the leg carries it."""

    name = "STUB"

    def __init__(self, ready=False, **caps):
        flags = dict(
            act_in_pack=frozenset({GELU}),
            act_grad_in_pack=frozenset({GELU}),
            joined_legs=True,
            segmented_legs=False,
            two_source_grad_pack=False,
            epilogue_act=True,
            wgrad_into=False,
        )
        flags.update(caps)
        self.caps = Caps(**flags)
        self.ready = ready
        self.calls = []
        self.out = {}  # call index -> what the call returned, to say who handed what to whom

    def _rec(self, name, ret, **kw):
        self.out[len(self.calls)] = ret
        self.calls.append((name, kw))
        return ret

    @property
    def names(self):
        return [c[0] for c in self.calls]

    def args(self, name, nth=0):
        return [c[1] for c in self.calls if c[0] == name][nth]

    def pack_act(self, legs, *, joined, want_col):
        ret = tuple(ActOperand(_p(), _p() if want_col else None) for _ in (range(1) if joined else legs))
        return self._rec("pack_act", ret, legs=tuple(legs), joined=joined, want_col=want_col)

    def pack_weight(self, w, *, want_bwd):
        return self._rec(
            "pack_weight", WeightOperand(_p(), _p() if want_bwd else None), w=w, want_bwd=want_bwd
        )

    def fprop(self, a, w, *, n, k, bias, act=NONE, alone=False):
        out = _t(a.q.shape[0], n)
        if act is NONE:
            ret = Fprop(out, None, None)
        else:
            ready = ActOperand(_p(), _p()) if (alone and self.ready) else None
            ret = Fprop(out, ActLeg(out, act, None if ready else bias, ready), None if ready else bias)
        return self._rec("fprop", ret, a=a, w=w, n=n, k=k, bias=bias, act=act, alone=alone)

    def pack_grad(self, legs, *, want_bias_grad):
        finished = (
            tuple(_t(leg.grad.shape[1]) for leg in legs if leg.kind is not NONE) if want_bias_grad else ()
        )
        return self._rec(
            "pack_grad", GradOperand(_p(), _p(), finished), legs=tuple(legs), want_bias_grad=want_bias_grad
        )

    def dgrad(self, g_row, w_bwd):
        return self._rec("dgrad", _t(M, 3 * K), g_row=g_row, w_bwd=w_bwd)

    def wgrad(self, g_col, a_col, *, into=None, overwrite=None):
        extra = {} if into is None else dict(into=into, overwrite=overwrite)
        return self._rec("wgrad", None if into is not None else _t(F, K), g_col=g_col, a_col=a_col, **extra)

    def finish_bias_grad(self, g):
        return self._rec("finish_bias_grad", g.bias_grads[0] if g.bias_grads else None, g=g)

    def saved(self, op):
        return (op.q, op.s)

    def restore(self, tensors):
        return Packed(*tensors)

    def save_weight(self, w, op):
        return self._rec("save_weight", (w,), w=w, op=op)

    def weight_bwd(self, saved):
        return self._rec("weight_bwd", _p(), saved=saved)


# ── the producer ─────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("want_grad", [True, False])
def test_produce_fwd_runs_the_gemm_on_the_packed_operands_and_hands_back_the_kernel_sets_leg(want_grad):
    ks = _Stub()
    x, w, b1 = _x(col=want_grad), _w(F), _t(F)
    leg, saved = halves.produce_fwd(ks, x, w, b1, act=GELU, alone=True, n=F, k=K, want_grad=want_grad)
    assert ks.names == ["fprop"]  # nothing is packed here: the caller packed x and w, in its own order
    fprop = ks.args("fprop")
    assert fprop["a"] is x.row and fprop["w"] is w.fwd and fprop["bias"] is b1
    assert (fprop["n"], fprop["k"], fprop["act"], fprop["alone"]) == (F, K, GELU, True)
    f = ks.out[0]
    assert leg is f.leg  # the kernel set's leg, as it is: its bias placement is its policy
    if want_grad:
        assert saved.pre is f.out and saved.pre_bias is f.grad_bias and saved.x_col is x.col
    else:
        assert saved is None


def test_produce_fwd_takes_an_input_whose_column_operand_the_caller_keeps_and_the_backward_needs_it():
    """An op whose input is packed outside of it (the caller owns the column operand) hands ``produce_bwd`` the operand itself:
    the forward does not need it, the backward refuses to run without one before any primitive does."""
    ks = _Stub()
    _, saved = halves.produce_fwd(
        ks, _x(col=False), _w(F), None, act=GELU, alone=True, n=F, k=K, want_grad=True
    )
    assert saved.x_col is None
    ks = _Stub()
    with pytest.raises(ValueError, match="column operand"):
        halves.produce_bwd(ks, _t(M, F), saved, (_t(F, K),), act=GELU)
    assert ks.calls == []


def test_produce_fwd_offers_the_epilogue_only_to_a_set_that_has_one():
    ks = _Stub(epilogue_act=False, ready=True)
    leg, _ = halves.produce_fwd(ks, _x(), _w(F), None, act=GELU, alone=True, n=F, k=K, want_grad=True)
    assert ks.args("fprop")["alone"] is False and leg.ready is None


def test_produce_fwd_without_an_activation_hands_back_the_output_as_a_plain_leg():
    ks = _Stub()
    leg, saved = halves.produce_fwd(ks, _x(), _w(F), None, act=NONE, alone=False, n=F, k=K, want_grad=True)
    f = ks.out[0]
    assert leg.t is f.out and leg.kind is NONE and leg.bias is None and leg.ready is None
    assert saved.pre is f.out


# ── the consumer ─────────────────────────────────────────────────────────────────────────────────────────────


def test_consume_fwd_uses_the_packs_the_producers_epilogue_built():
    ks = _Stub(ready=True)
    ready = ActOperand(_p(), _p())
    leg = ActLeg(_t(M, F), GELU, None, ready)
    w = _w(H)
    out, saved = halves.consume_fwd(ks, (leg,), w, n=H, want_grad=True)
    assert ks.names == ["fprop"]  # no pack: the epilogue did it
    fprop = ks.args("fprop")
    assert (
        fprop["a"] is ready.row
        and fprop["w"] is w.fwd
        and (fprop["n"], fprop["k"], fprop["act"]) == (H, F, NONE)
    )
    assert fprop["bias"] is None
    assert out is ks.out[0].out and saved.a_col is ready.col


@pytest.mark.parametrize("want_grad", [True, False])
def test_consume_fwd_packs_a_leg_that_has_no_packs_yet(want_grad):
    ks = _Stub()
    leg = ActLeg(_t(M, F), GELU, _t(F))
    out, saved = halves.consume_fwd(ks, (leg,), _w(H), n=H, want_grad=want_grad)
    assert ks.names == ["pack_act", "fprop"]
    pack = ks.args("pack_act")
    assert pack["legs"] == (leg,) and pack["joined"] is False and pack["want_col"] is want_grad
    (packed,) = ks.out[0]
    assert ks.args("fprop")["a"] is packed.row
    assert (saved.a_col is packed.col) if want_grad else saved is None


def test_consume_fwd_over_several_legs_is_one_joined_operand_and_one_gemm():
    ks = _Stub()
    o, act = ActLeg(_t(M, 2 * K), NONE, None), ActLeg(_t(M, F), GELU, None)
    bias = _t(H)
    out, saved = halves.consume_fwd(ks, (o, act), _w(H), n=H, bias=bias, want_grad=True)
    assert ks.names == ["pack_act", "fprop"]  # one pack over both legs, one GEMM over their joined width
    assert ks.args("pack_act")["legs"] == (o, act) and ks.args("pack_act")["joined"] is True
    fprop = ks.args("fprop")
    assert fprop["k"] == 2 * K + F and fprop["bias"] is bias
    assert saved.a_col is ks.out[0][0].col


def test_consume_fwd_refuses_joined_legs_a_set_does_not_have_before_any_primitive_runs():
    ks = _Stub(joined_legs=False, segmented_legs=True)
    legs = (ActLeg(_t(M, K), NONE, None), ActLeg(_t(M, F), GELU, None))
    with pytest.raises(NotImplementedError, match="STUB kernel set has no joined_legs"):
        halves.consume_fwd(ks, legs, _w(H), n=H, want_grad=True)
    assert ks.calls == []
    # one leg needs no such capability
    halves.consume_fwd(ks, legs[:1], _w(H), n=H, want_grad=True)
    assert ks.names == ["pack_act", "fprop"]


def test_consume_bwd_packs_the_gradient_then_fetches_the_weight_and_splits_the_input_gradient_per_leg():
    ks = _Stub()
    g, w = _t(M, H), (_t(H, 3 * K),)
    saved = halves.ConsumerSaved(_p())
    (g_o, g_act), dw = halves.consume_bwd(ks, g, saved, w, widths=(2 * K, K))
    assert ks.names == [
        "pack_grad",
        "weight_bwd",
        "dgrad",
        "wgrad",
    ]  # the weight's backward operand follows the gradient's pack
    leg = ks.args("pack_grad")["legs"][0]
    assert leg.grad is g and leg.kind is NONE and leg.pre is None and leg.bias is None
    assert ks.args("pack_grad")["want_bias_grad"] is False
    assert ks.args("weight_bwd") == dict(saved=w)  # what the set's save_weight returned, as it is
    assert ks.args("dgrad") == dict(g_row=ks.out[0].row, w_bwd=ks.out[1])
    assert ks.args("wgrad") == dict(g_col=ks.out[0].col, a_col=saved.a_col)
    dgrad = ks.out[2]
    assert dw is ks.out[3]
    # column views of the one input gradient: no copy, the row stride of the whole
    assert g_o.shape == (M, 2 * K) and g_act.shape == (M, K) and g_o.stride() == g_act.stride() == (3 * K, 1)
    assert (
        g_o.data_ptr() == dgrad.data_ptr()
        and g_act.data_ptr() == dgrad.data_ptr() + 2 * K * dgrad.element_size()
    )


def test_consume_bwd_of_one_leg_returns_the_input_gradient_itself():
    ks = _Stub()
    (g_leg,), _ = halves.consume_bwd(ks, _t(M, H), halves.ConsumerSaved(_p()), (_t(H, F),), widths=(F,))
    assert g_leg is ks.out[2]


def test_consume_bwd_of_one_leg_can_defer_the_weight_gradient():
    ks = _Stub()
    (g_leg,), dw = halves.consume_bwd(
        ks, _t(M, H), halves.ConsumerSaved(_p()), (_t(H, F),), widths=(F,), defer_wgrad=True
    )
    assert ks.names == ["pack_grad", "weight_bwd", "dgrad"] and dw is ks.out[0].col and g_leg is ks.out[2]


# ── a consumer with a weight per leg (segmented) ─────────────────────────────────────────────────────────────


def test_consume_fwd_with_a_weight_per_leg_is_one_operand_and_one_gemm_per_leg_and_one_output_each():
    plain, gelu = _Stub(joined_legs=False, segmented_legs=True), _Stub(joined_legs=False, segmented_legs=True)
    o, act = ActLeg(_t(M, K), NONE, None), ActLeg(_t(M, F), GELU, _t(F))
    w_o, w_m = _w(H), _w(H)
    outs, saved = halves.consume_fwd((gelu, plain), (act, o), (w_m, w_o), n=H, want_grad=True)
    # each leg is packed by its own set, in leg order, then one GEMM per leg in leg order, each on its own weight
    assert gelu.names == ["pack_act", "fprop"] and plain.names == ["pack_act", "fprop"]
    assert gelu.args("pack_act")["legs"] == (act,) and plain.args("pack_act")["legs"] == (o,)
    assert gelu.args("pack_act")["joined"] is False and gelu.args("pack_act")["want_col"] is True
    assert (gelu.args("fprop")["k"], plain.args("fprop")["k"]) == (F, K)
    assert gelu.args("fprop")["w"] is w_m.fwd and plain.args("fprop")["w"] is w_o.fwd
    assert gelu.args("fprop")["bias"] is None and plain.args("fprop")["bias"] is None
    assert outs == (gelu.out[1].out, plain.out[1].out)
    assert saved.a_col == (gelu.out[0][0].col, plain.out[0][0].col)


def test_consume_fwd_with_a_weight_per_leg_packs_the_legs_that_are_not_ready_before_the_first_gemm():
    first, second = (
        _Stub(joined_legs=False, segmented_legs=True),
        _Stub(joined_legs=False, segmented_legs=True),
    )
    ready = ActOperand(_p(), _p())
    legs = (ActLeg(_t(M, F), GELU, None), ActLeg(_t(M, K), NONE, None, ready))
    outs, saved = halves.consume_fwd((first, second), legs, (_w(H), _w(H)), n=H, want_grad=False)
    assert first.names == ["pack_act", "fprop"] and second.names == [
        "fprop"
    ]  # the ready leg is used as it is
    assert second.args("fprop")["a"] is ready.row and saved is None and len(outs) == 2


def test_consume_fwd_with_a_weight_per_leg_checks_before_any_primitive_runs():
    ks = _Stub(joined_legs=False, segmented_legs=False)
    legs = (ActLeg(_t(M, F), GELU, None), ActLeg(_t(M, K), NONE, None))
    with pytest.raises(NotImplementedError, match="STUB kernel set has no segmented_legs"):
        halves.consume_fwd(ks, legs, (_w(H), _w(H)), n=H, want_grad=True)
    ks = _Stub(segmented_legs=True)
    with pytest.raises(ValueError, match="needs 2 weights"):
        halves.consume_fwd(ks, legs, (_w(H),), n=H, want_grad=True)
    with pytest.raises(ValueError, match="bias to their sum"):
        halves.consume_fwd(ks, legs, (_w(H), _w(H)), n=H, bias=_t(H), want_grad=True)
    with pytest.raises(ValueError, match="one kernel set or 2"):
        halves.consume_fwd((ks,), legs, (_w(H), _w(H)), n=H, want_grad=True)
    assert ks.calls == []


@pytest.mark.parametrize("share", [False, True])
def test_consume_bwd_of_segmented_legs_is_one_pack_dgrad_and_wgrad_per_leg(share):
    first, second = _Stub(segmented_legs=True), _Stub(segmented_legs=True)
    g = _t(M, H)
    saved = halves.ConsumerSaved((_p(), _p()))
    ws = ((_t(H, F),), (_t(H, K),))
    (g_act, g_o), (dw_act, dw_o) = halves.consume_bwd(
        (first, second), g, saved, ws, widths=(F, K), share_grad_pack=share
    )
    assert first.names == ["pack_grad", "weight_bwd", "dgrad", "wgrad"]
    # shared: the second leg uses the first leg's pack of the gradient (it reads it in the same layouts)
    assert second.names == (
        ["weight_bwd", "dgrad", "wgrad"] if share else ["pack_grad", "weight_bwd", "dgrad", "wgrad"]
    )
    pack = first.out[0]
    g2 = pack if share else second.out[0]
    assert first.args("wgrad") == dict(g_col=pack.col, a_col=saved.a_col[0])
    assert second.args("wgrad")["g_col"] is g2.col and second.args("wgrad")["a_col"] is saved.a_col[1]
    assert first.args("weight_bwd") == dict(saved=ws[0]) and second.args("weight_bwd") == dict(saved=ws[1])
    assert second.args("dgrad")["g_row"] is g2.row
    assert (
        g_act is first.out[2] and g_o is second.out[1 if share else 2]
    )  # one gradient per leg, not views of one
    assert dw_act is first.out[3] and dw_o is second.out[2 if share else 3]


def test_consume_bwd_of_segmented_legs_defers_the_weight_gradients_it_is_told_to():
    first, second = _Stub(segmented_legs=True), _Stub(segmented_legs=True)
    _, (dw_act, dw_o) = halves.consume_bwd(
        (first, second),
        _t(M, H),
        halves.ConsumerSaved((_p(), _p())),
        ((_t(H, F),), (_t(H, K),)),
        widths=(F, K),
        defer_wgrad=(True, False),
    )
    assert first.names == ["pack_grad", "weight_bwd", "dgrad"] and dw_act is first.out[0].col
    assert second.names[-1] == "wgrad" and dw_o is second.out[3]
    with pytest.raises(ValueError, match="one flag per leg"):
        halves.consume_bwd(
            (first, second),
            _t(M, H),
            halves.ConsumerSaved((_p(), _p())),
            ((_t(H, F),), (_t(H, K),)),
            widths=(F, K),
            defer_wgrad=(True,),
        )


# ── the producer's backward ──────────────────────────────────────────────────────────────────────────────────


def test_produce_bwd_applies_the_derivative_in_the_pack_of_what_the_forward_saved():
    ks = _Stub()
    pre, pre_bias, x_col = _t(M, F), _t(F), _p()
    grad_act, w = _t(M, F), (_t(F, K),)
    dx, dw, db = halves.produce_bwd(ks, grad_act, halves.ProducerSaved(pre, pre_bias, x_col), w, act=GELU)
    # the bias gradient is finished after the GEMMs: the sum the packer's partials need runs where the op always ran it
    assert ks.names == ["pack_grad", "weight_bwd", "dgrad", "wgrad", "finish_bias_grad"]
    leg = ks.args("pack_grad")["legs"][0]
    assert leg.grad is grad_act and leg.kind is GELU and leg.pre is pre and leg.bias is pre_bias
    assert ks.args("pack_grad")["want_bias_grad"] is True
    assert ks.args("weight_bwd") == dict(saved=w)
    assert ks.args("wgrad")["a_col"] is x_col
    assert ks.args("finish_bias_grad") == dict(g=ks.out[0])
    assert dx is ks.out[2] and dw is ks.out[3] and db is ks.out[0].bias_grads[0]


def test_produce_bwd_can_leave_the_bias_gradient_out_and_defer_the_weight_gradient():
    ks = _Stub()
    x_col = _p()
    dx, dw, db = halves.produce_bwd(
        ks,
        _t(M, F),
        halves.ProducerSaved(_t(M, F), _t(F), x_col),
        (_t(F, K),),
        act=GELU,
        want_bias_grad=False,
        defer_wgrad=True,
    )
    assert ks.names == [
        "pack_grad",
        "weight_bwd",
        "dgrad",
        "finish_bias_grad",
    ]  # no wgrad: the caller runs it
    assert ks.args("pack_grad")["want_bias_grad"] is False
    assert dw is ks.out[0].col and db is None


def test_produce_bwd_of_a_plain_leg_differentiates_nothing():
    ks = _Stub()
    dx, dw, db = halves.produce_bwd(
        ks, _t(M, F), halves.ProducerSaved(_t(M, F), None, _p()), (_t(F, K),), act=NONE
    )
    leg = ks.args("pack_grad")["legs"][0]
    assert leg.kind is NONE and leg.pre is None and db is None


def test_produce_bwd_two_source_packs_the_head_and_the_activations_gradients_in_one_launch():
    ks = _Stub(two_source_grad_pack=True)
    out, x_col = _t(M, 3 * K + F), _p()
    grad_head, grad_act, w = _t(M, 3 * K), _t(M, F), (_t(3 * K + F, K),)
    dx, dw, db = halves.produce_bwd_two_source(
        ks, grad_head, grad_act, halves.ProducerSaved(out, None, x_col), w, act=GELU, act_features=F
    )
    assert ks.names == [
        "pack_grad",
        "weight_bwd",
        "dgrad",
        "wgrad",
        "finish_bias_grad",
    ]  # one pack for both sources, one dgrad, one wgrad, then the bias gradient the pack made, finished
    head_leg, act_leg = ks.args("pack_grad")["legs"]
    assert head_leg.grad is grad_head and head_leg.kind is NONE and head_leg.pre is None
    assert act_leg.grad is grad_act and act_leg.kind is GELU and act_leg.bias is None
    assert (
        act_leg.pre.shape == (M, F) and act_leg.pre.data_ptr() == out.data_ptr() + 3 * K * out.element_size()
    )
    assert ks.args("pack_grad")["want_bias_grad"] is True and ks.args("weight_bwd") == dict(saved=w)
    assert ks.args("wgrad")["a_col"] is x_col
    assert dx is ks.out[2] and dw is ks.out[3] and db is ks.out[0].bias_grads[0]


def test_produce_bwd_two_source_refuses_a_set_without_the_flag_before_any_primitive_runs():
    ks = _Stub()
    with pytest.raises(NotImplementedError, match="STUB kernel set has no two_source_grad_pack"):
        halves.produce_bwd_two_source(
            ks, _t(M, 3 * K), _t(M, F), halves.ProducerSaved(_t(M, 3 * K + F), None, _p()), (_t(3 * K + F, K),),
            act=GELU, act_features=F,
        )  # fmt: skip
    assert ks.calls == []


# ── the dense MLP composed from them ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ready", [False, True])
def test_the_mlp_forward_runs_producer_and_consumer_on_the_packed_operands(ready):
    ks = _Stub(ready=ready)
    x, w1, w2, b1 = _x(), _w(F), _w(H), _t(F)
    out, saved = halves.compose_mlp_fwd(ks, x, w1, w2, b1, k=K, f=F, h=H, want_grad=True)
    # no pack of x or of a weight here (the op body did them); the activation's pack only when the epilogue did not
    assert ks.names == ["fprop"] + ([] if ready else ["pack_act"]) + ["fprop"]
    fc1, fc2 = [c[1] for c in ks.calls if c[0] == "fprop"]
    assert (fc1["n"], fc1["k"], fc1["act"], fc1["alone"], fc1["bias"]) == (F, K, GELU, True, b1)
    assert (fc2["n"], fc2["k"], fc2["act"], fc2["bias"]) == (H, F, NONE, None)
    assert fc1["a"] is x.row and fc1["w"] is w1.fwd and fc2["w"] is w2.fwd
    assert out is ks.out[len(ks.calls) - 1].out
    assert saved.producer.pre is ks.out[0].out and saved.producer.x_col is x.col
    if ready:
        assert saved.consumer.a_col is ks.out[0].leg.ready.col
    else:
        assert saved.consumer.a_col is ks.out[1][0].col
        assert ks.args("pack_act")["legs"] == (ks.out[0].leg,)  # the producer's leg, packed by the consumer


def test_the_mlp_forward_without_a_gradient_saves_nothing_and_packs_no_column_operand():
    ks = _Stub()
    out, saved = halves.compose_mlp_fwd(ks, _x(col=False), _w(F), _w(H), None, k=K, f=F, h=H, want_grad=False)
    assert saved is None and [c[1]["want_col"] for c in ks.calls if c[0] == "pack_act"] == [False]


@pytest.mark.parametrize("order", ["weights then x", "x then weights"])
def test_the_launch_order_of_the_operand_packs_is_the_op_bodys(order):
    """The halves take packed operands, so the op body of each recipe packs in its own order (one packs both weights and
    then x, another x first) and the halves launch the same GEMMs after either."""
    ks = _Stub()
    x_leg, w1, w2 = ActLeg(_t(M, K), NONE, None), _t(F, K), _t(H, F)
    if order == "weights then x":
        w1_op, w2_op = ks.pack_weight(w1, want_bwd=False), ks.pack_weight(w2, want_bwd=False)
        (x_op,) = ks.pack_act((x_leg,), joined=False, want_col=True)
        packs = ["pack_weight", "pack_weight", "pack_act"]
    else:
        (x_op,) = ks.pack_act((x_leg,), joined=False, want_col=True)
        w1_op, w2_op = ks.pack_weight(w1, want_bwd=False), ks.pack_weight(w2, want_bwd=False)
        packs = ["pack_act", "pack_weight", "pack_weight"]
    halves.compose_mlp_fwd(ks, x_op, w1_op, w2_op, None, k=K, f=F, h=H, want_grad=True)
    assert ks.names == packs + ["fprop", "pack_act", "fprop"]


def test_the_mlp_backward_runs_fc2_then_the_activation_and_fc1():
    ks = _Stub()
    w1, w2 = (_t(F, K),), (_t(H, F),)
    saved = halves.MlpSaved(halves.ProducerSaved(_t(M, F), None, _p()), halves.ConsumerSaved(_p()))
    g = _t(M, H)
    dx, dw1, db1, dw2 = halves.compose_mlp_bwd(ks, g, saved, w1, w2)
    assert ks.names == ["pack_grad", "weight_bwd", "dgrad", "wgrad"] * 2 + ["finish_bias_grad"]
    first, second = (c[1] for c in ks.calls if c[0] == "pack_grad")
    assert first["legs"][0].grad is g and first["legs"][0].kind is NONE
    assert second["legs"][0].kind is GELU and second["legs"][0].grad is ks.out[2]  # fc2's input gradient
    assert [c[1]["saved"] for c in ks.calls if c[0] == "weight_bwd"] == [w2, w1]
    assert dw2 is ks.out[3] and dx is ks.out[6] and dw1 is ks.out[7] and db1 is ks.out[4].bias_grads[0]


def test_the_mlp_composition_runs_fc2_on_the_consumers_kernel_set():
    """A recipe whose sets are per linear hands the producer's set to fc1 and the consumer's to fc2, forward and backward."""
    fc1, fc2 = _Stub(), _Stub()
    out, saved = halves.compose_mlp_fwd(
        fc1, _x(), _w(F), _w(H), _t(F), k=K, f=F, h=H, want_grad=True, consumer_ks=fc2
    )
    assert fc1.names == ["fprop"] and fc2.names == ["pack_act", "fprop"]
    assert fc2.args("pack_act")["legs"] == (fc1.out[0].leg,)
    g = _t(M, H)
    halves.compose_mlp_bwd(
        fc1,
        g,
        saved,
        (_t(F, K),),
        (_t(H, F),),
        consumer_ks=fc2,
        want_bias_grad=False,
        defer_wgrad=(False, True),
    )
    assert fc2.names[2:] == ["pack_grad", "weight_bwd", "dgrad"]  # fc2's wgrad is the caller's
    assert fc1.names[1:] == ["pack_grad", "weight_bwd", "dgrad", "wgrad", "finish_bias_grad"]
    assert fc1.args("pack_grad")["want_bias_grad"] is False


# ── the interface ────────────────────────────────────────────────────────────────────────────────────────────


def test_the_halves_and_the_interface_name_no_recipe():
    """A difference between recipes can only live in a kernel set (or in the leg a set hands over): the compositions never
    see a config or a recipe name."""
    for module in (halves, interface):
        tree = ast.parse(inspect.getsource(module))
        words = ("a6w4", "a6w6", "recipe", "config", "mxfp", "e2m1", "e2m3")
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Name):
                names = [node.id]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            elif isinstance(node, ast.arg):
                names = [node.arg]
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            for name in names:
                assert not any(word in name.lower() for word in words), (module.__name__, node.lineno, name)


def test_the_interface_has_the_role_primitives_and_the_boundary_pairs():
    primitives = {
        "pack_act",
        "pack_weight",
        "fprop",
        "pack_grad",
        "dgrad",
        "wgrad",
        "saved",
        "restore",
        "save_weight",
        "weight_bwd",
        "finish_bias_grad",
    }
    assert primitives <= {n for n, _ in inspect.getmembers(interface.KernelSet) if not n.startswith("_")}
    assert {f.name for f in dataclasses.fields(Caps)} == {
        "act_in_pack",
        "act_grad_in_pack",
        "joined_legs",
        "segmented_legs",
        "two_source_grad_pack",
        "epilogue_act",
        "wgrad_into",
    }


def test_refuse_names_the_set_and_the_flag():
    with pytest.raises(NotImplementedError, match="X kernel set has no some_flag: why"):
        interface.refuse("X", "some_flag", "why")
