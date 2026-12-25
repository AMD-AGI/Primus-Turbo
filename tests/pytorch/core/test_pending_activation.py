###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host tests of ``PendingActivation`` (``core/pending_activation.py``): the wrapper subclass a producer op returns and a consumer
op reads. No GPU and no kernel: a toy custom op stands in for the consumer, a toy ``autograd.Function`` for the producer.

What they pin: the declared shape and strides (contiguous outer strides over a strided inner view), the flatten / unflatten
round trip, what the subclass handles (``detach``, ``alias``, a ``view`` to its own shape, the registered consumer op, the
``add`` of two gradient carriers) and that every other op raises ``NotImplementedError`` naming ``materialize()``, the gradient carrier
contract between a consumer and a producer (including ``materialize()`` and an activation nobody consumed), and that a
consumer's handler is registered once.
"""

import pytest
import torch

import primus_turbo.pytorch.core.pending_activation as pending_module
from primus_turbo.pytorch.core.pending_activation import (
    ActKind,
    PendingActivation,
    act_reference,
    register_pending_consumer,
)

BF16 = torch.bfloat16
GELU, NONE = ActKind.GELU_TANH, ActKind.NONE


def _pre(r=8, f=16, n=48, seed=0):
    """A pre-activation that is a column block of a wider output (row stride n)."""
    torch.manual_seed(seed)
    return torch.randn(r, n, dtype=BF16)[:, n - f :]


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    a, b = a.detach().contiguous(), b.detach().contiguous()
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


# ── the type ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_shape_dtype_device_follow_pre_and_the_outer_strides_are_contiguous_over_a_strided_view():
    pre = _pre()
    assert pre.stride() == (48, 1)
    act = PendingActivation(pre, GELU, None, "tag")
    assert tuple(act.shape) == (8, 16) and act.dtype == BF16 and act.device == pre.device
    assert act.stride() == (16, 1)  # the wrapper declares contiguous outer strides
    assert act.pre_view() is pre and act.pre_view().stride() == (48, 1)  # the inner view keeps its real ones
    assert act.kind is GELU and act.tag == "tag" and act.bias is None and not act.requires_grad


def test_constructor_refuses_what_it_cannot_wrap():
    with pytest.raises(TypeError, match="ActKind"):
        PendingActivation(_pre(), "gelu")
    with pytest.raises(ValueError, match="2D"):
        PendingActivation(torch.zeros(4, 4, 4, dtype=BF16), GELU)


@pytest.mark.parametrize("bias", [False, True])
def test_flatten_unflatten_round_trip(bias):
    pre = _pre()
    b = torch.randn(16, dtype=BF16) if bias else None
    act = PendingActivation(pre, GELU, b, "tag")
    names, meta = act.__tensor_flatten__()
    assert names == (["_pre", "_bias"] if bias else ["_pre"])
    back = PendingActivation.__tensor_unflatten__(
        {n: getattr(act, n) for n in names}, meta, act.shape, act.stride()
    )
    assert isinstance(back, PendingActivation) and back.kind is GELU and back.tag == "tag"
    assert back.pre_view() is pre and back.bias is b


def test_repr_and_metadata_do_not_dispatch():
    act = PendingActivation(_pre(), GELU, None, "tag")
    assert "PendingActivation" in repr(act) and "GELU_TANH" in repr(act) and "tag" in repr(act)
    assert act.dim() == 2 and act.numel() == 8 * 16 and act.is_contiguous()


# ── what it handles and what it refuses ─────────────────────────────────────────────────────────────


def test_detach_alias_and_a_view_to_its_own_shape_keep_the_subclass_and_share_pre():
    act = PendingActivation(_pre(), GELU, None, "tag")
    for other in (act.detach(), torch.ops.aten.alias(act), act.view(8, 16), act.view_as(act)):
        assert isinstance(other, PendingActivation)
        assert other.pre_view() is act.pre_view() and other.kind is GELU and other.tag == "tag"
    with pytest.raises(NotImplementedError, match="not defined on a PendingActivation"):
        act.view(-1)


@pytest.mark.parametrize(
    "name,op",
    [
        ("add", lambda a: a + 1),
        ("sum", lambda a: a.sum()),
        ("float", lambda a: a.float()),
        ("clone", lambda a: a.clone()),
        ("contiguous", lambda a: a.contiguous()),  # a no-op by its declared strides: does not dispatch
        ("slice", lambda a: a[:, :8]),
        ("t", lambda a: a.t()),
        ("cat", lambda a: torch.cat([a, a], 1)),
        ("gelu", lambda a: torch.nn.functional.gelu(a)),
        ("to", lambda a: a.to(torch.float32)),
    ],
)
def test_an_op_it_does_not_define_raises_instead_of_materialising(name, op):
    act = PendingActivation(_pre(), GELU, None, "tag")
    if name == "contiguous":
        assert op(act) is act
        return
    with pytest.raises(NotImplementedError) as err:
        op(act)
    assert "not defined on a PendingActivation" in str(err.value) and "materialize" in str(err.value)


def test_materialize_is_the_activation_of_pre_plus_bias_as_a_plain_tensor():
    pre, bias = _pre(), torch.randn(16, dtype=BF16)
    for b in (None, bias):
        act = PendingActivation(pre, GELU, b, "tag")
        got = act.materialize()
        assert type(got) is torch.Tensor and _bits_equal(got, act_reference(pre, GELU, b))
    assert _bits_equal(PendingActivation(pre, NONE, None, "tag").materialize(), pre)


# ── the consumer ─────────────────────────────────────────────────────────────────────────────────────────────


@torch.library.custom_op("pending_activation_test::scale_by", mutates_args=())
def _scale_by(o: torch.Tensor, act: torch.Tensor, factor: float) -> torch.Tensor:
    """A consumer stand-in: ``o + factor * act`` (``act`` the pre-activation, no activation applied)."""
    return o + factor * act


@_scale_by.register_fake
def _(o, act, factor):
    return o.new_empty(o.shape)


_SEEN = []


def _scale_by_pending(o, act, factor):
    _SEEN.append((act.kind, act.tag))
    return _scale_by(o, act.pre_view(), factor)


register_pending_consumer(torch.ops.pending_activation_test.scale_by.default, _scale_by_pending)


def test_a_registered_consumer_op_is_called_again_with_the_pre_activation_in_the_slot():
    pre = _pre()
    o = torch.randn(8, 16, dtype=BF16)
    act = PendingActivation(pre, GELU, None, "tag")
    _SEEN.clear()
    got = _scale_by(o, act, 2.0)
    assert _SEEN == [(GELU, "tag")] and _bits_equal(got, _scale_by(o, pre, 2.0))
    assert type(got) is torch.Tensor


def test_a_consumer_is_registered_once():
    with pytest.raises(ValueError, match="already registered"):
        register_pending_consumer(torch.ops.pending_activation_test.scale_by.default, _scale_by_pending)


# ── the gradient carrier ─────────────────────────────────────────────────────────────────────────────────────


class _Produce(torch.autograd.Function):
    """A producer stand-in: ``pre`` pending, its backward applies the GELU derivative to the activation's gradient (a plain
    tensor or a carrier)."""

    @staticmethod
    def forward(ctx, pre_in):
        ctx.save_for_backward(pre_in)
        return PendingActivation(pre_in.detach().clone(), GELU, None, "tag")

    @staticmethod
    def backward(ctx, g):
        (pre_in,) = ctx.saved_tensors
        if isinstance(g, PendingActivation):
            assert g.kind is NONE
            g = g.pre_view()
        return torch.ops.aten.gelu_backward(g, pre_in, approximate="tanh")


class _Consume(torch.autograd.Function):
    """A consumer stand-in: ``o + act`` for a pending activation; backward returns the activation's gradient as a carrier."""

    @staticmethod
    def forward(ctx, o, act):
        return _scale_by(o, act, 1.0)

    @staticmethod
    def backward(ctx, g):
        return g, PendingActivation.carrier(g, "tag")


def test_the_consumers_gradient_reaches_the_producer_and_the_producer_applies_the_derivative():
    torch.manual_seed(1)
    pre_in = torch.randn(8, 16, dtype=BF16, requires_grad=True)
    o = torch.randn(8, 16, dtype=BF16, requires_grad=True)
    g = torch.randn(8, 16, dtype=BF16)
    out = _Consume.apply(o, _Produce.apply(pre_in))
    out.backward(g)
    assert _bits_equal(o.grad, g)
    assert _bits_equal(pre_in.grad, torch.ops.aten.gelu_backward(g, pre_in.detach(), approximate="tanh"))


def test_materialize_sends_its_gradient_to_the_producer_like_a_consumer_does():
    torch.manual_seed(2)
    pre_in = torch.randn(8, 16, dtype=BF16, requires_grad=True)
    act = _Produce.apply(pre_in)
    act.materialize().float().sum().backward()
    ones = torch.ones(8, 16, dtype=BF16)
    assert _bits_equal(pre_in.grad, torch.ops.aten.gelu_backward(ones, pre_in.detach(), approximate="tanh"))


def test_an_activation_with_two_consumers_sums_the_carriers():
    torch.manual_seed(3)
    pre_in = torch.randn(8, 16, dtype=BF16, requires_grad=True)
    o = torch.randn(8, 16, dtype=BF16)
    g = torch.randn(8, 16, dtype=BF16)
    act = _Produce.apply(pre_in)
    (_Consume.apply(o, act) + _Consume.apply(o, act)).backward(g)
    assert _bits_equal(pre_in.grad, torch.ops.aten.gelu_backward(g + g, pre_in.detach(), approximate="tanh"))


def test_add_is_defined_on_two_gradient_carriers_only():
    a, b = _pre(seed=1), _pre(seed=2)
    one, two = PendingActivation.carrier(a, "tag"), PendingActivation.carrier(b, "tag")
    total = one + two
    assert (
        isinstance(total, PendingActivation) and total.kind is NONE and _bits_equal(total.pre_view(), a + b)
    )
    with pytest.raises(NotImplementedError, match="not defined on a PendingActivation"):
        one + PendingActivation(b, GELU, None, "tag")
    with pytest.raises(NotImplementedError, match="not defined on a PendingActivation"):
        one + b


def test_the_tangent_a_compiler_guesses_for_an_activation_is_the_carrier_form():
    act = PendingActivation(_pre(), GELU, None, "tag")
    tangent = act.__coerce_tangent_metadata__()
    assert isinstance(tangent, PendingActivation) and tangent.kind is NONE and tangent.tag == "tag"
    assert tangent.pre_view() is act.pre_view()


def test_the_module_names_no_recipe_and_no_model():
    import inspect

    source = inspect.getsource(pending_module).lower()
    for word in ("a6w4", "a6w6", "mxfp", "flux", "environ", "getenv"):
        assert word not in source, word
