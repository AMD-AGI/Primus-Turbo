###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``PendingActivation``: the activation a producer op has not applied yet.

``linear_act_fp6`` returns ``(head, act)`` where ``act`` is a ``PendingActivation``: the linear's pre-activation columns
and the kind of activation to apply (``act(pre + bias)``), not the activation itself. A consumer op that reads it applies
the activation inside its input pack (``mlp_proj_fp6`` over ``[o | act]``), so the activation is never written as a bf16
tensor; in backward the gradient the consumer returns for it goes to the producer, whose gradient pack applies the
activation's derivative to it from the saved pre-activation. The subclass is returned by the producer and handed to a
consumer, nothing more: it is not a general tensor.

Like Turbo's other wrapper subclasses (``QuantizedTensor`` and the pre-quantized weights) it is a wrapper subclass
(``__tensor_flatten__`` / ``__tensor_unflatten__``), the consumer op is intercepted in ``__torch_dispatch__``
(``register_pending_consumer``), and an op it does not define raises ``NotImplementedError`` instead of silently
materialising. What it defines:

* ``detach`` and ``alias`` (autograd, activation checkpointing), and a ``view`` to its own shape (FSDP2 hooks the outputs
  of a unit with ``view_as``);
* the consumers registered with ``register_pending_consumer``: the call is made again with the pre-activation in the slot
  (a custom op, so a compiler sees one op and does not re-derive the activation from its pieces);
* ``aten.add`` of two gradient carriers (an activation with two consumers: autograd sums their gradients);
* ``materialize()``, the explicit escape: ``act(pre + bias)`` as a plain, differentiable tensor, whose gradient goes back to
  the producer like a consumer's. Its activation is torch's, so it may differ from a consumer's packer in the last bf16
  place.

**The gradient carrier.** ``torch.compile`` traces an ``autograd.Function`` backward with a tangent of the same type as the
output, a ``PendingActivation``, while the consumer delivers a plain ``d(act)``. So the consumer's backward returns
``PendingActivation.carrier(d_act, tag)`` (kind ``NONE``: the gradient itself, ``pre_view()`` of it), the producer's backward
unwraps it (and accepts a plain tensor: an activation nobody consumed gets a zero gradient), and
``__coerce_tangent_metadata__`` gives the compiler that same form. ``d_act`` may be a strided column view of the consumer's
input gradient; it is not copied.

**Strides.** The wrapper declares contiguous outer strides: AOTAutograd coerces a tangent with ``.contiguous()``, which would
dispatch ``aten.clone`` on a wrapper whose declared strides are those of the view. The inner ``pre`` keeps its real
strides (a column slice of the producer's output, row stride ``N``), and that is what the consumer reads.

**Memory.** ``pre`` is a view of the producer's whole ``[M, N]`` output, so the activation keeps the head's columns alive
as long as it is alive. ``bias`` (for a recipe whose consumer's pack adds it) is the producer's own bias tensor, not a
copy: the consumer reads it in the forward that follows the producer's, inside one unit, where a parameter FSDP2 unshards
is still gathered; a caller that keeps the activation past its unit's forward copies the bias first.
"""

import enum
from typing import Callable, Dict, Optional

import torch

__all__ = ["ActKind", "PendingActivation", "act_reference", "register_pending_consumer"]

_aten = torch.ops.aten


class ActKind(enum.Enum):
    """The activation a leg carries. The kind fixes the shapes (a GELU leg is as wide as its pre-activation)."""

    NONE = 0
    GELU_TANH = 1


def act_reference(pre: torch.Tensor, kind: ActKind, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``act(pre + bias)`` in torch, in the dtype of ``pre``: what ``PendingActivation.materialize`` returns."""
    x = pre if bias is None else pre + bias
    if kind is ActKind.GELU_TANH:
        return torch.nn.functional.gelu(x, approximate="tanh")
    return x


# consumer ops the subclass intercepts: OpOverload -> handler(*args, **kwargs), called with the PendingActivation in its slot
_CONSUMERS: Dict[object, Callable] = {}


def register_pending_consumer(op_overload, handler: Callable) -> None:
    """Make ``op_overload`` (a custom op's ``.default``) take a ``PendingActivation`` in the slot of one of its tensor
    arguments: ``handler`` receives the call's arguments as they came (the subclass still in its slot), checks the
    activation (kind, recipe tag, bias) and returns the op's result, normally by calling the op again with the
    pre-activation in that slot. A second registration of one op raises."""
    if op_overload in _CONSUMERS:
        raise ValueError(f"{op_overload} is already registered as a consumer of PendingActivation")
    _CONSUMERS[op_overload] = handler


class _Materialize(torch.autograd.Function):
    """``act(pre + bias)`` as a plain tensor; the gradient it receives is ``d(act)``, which goes to the producer as a carrier."""

    @staticmethod
    def forward(ctx, pending):
        ctx.tag = pending._tag
        return act_reference(pending.pre_view(), pending._kind, pending._bias)

    @staticmethod
    def backward(ctx, grad):
        return PendingActivation.carrier(grad, ctx.tag)


class PendingActivation(torch.Tensor):
    """The activation ``act(pre + bias)`` that a producer op has not applied. Its logical shape is that of ``pre``, the
    pre-activation ``[M, F]`` (a column slice of the producer's output, any row stride, unit column stride). ``kind``
    is the activation, ``tag`` a fingerprint of the recipe that produced it (a consumer of another recipe refuses it) and
    ``bias`` the bias the consumer's pack adds before the activation (None when ``pre`` already includes it)."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(
        cls,
        pre: torch.Tensor,
        kind: ActKind,
        bias: Optional[torch.Tensor] = None,
        tag: str = "",
        requires_grad: bool = False,
    ):
        if not isinstance(kind, ActKind):
            raise TypeError(f"PendingActivation kind must be an ActKind, got {kind!r}")
        if pre.ndim != 2:
            raise ValueError(f"PendingActivation wraps a 2D pre-activation [M, F], got {pre.ndim}D")
        shape = tuple(pre.shape)
        self = torch.Tensor._make_wrapper_subclass(
            cls,
            shape,
            strides=(shape[1], 1),  # contiguous outer strides: module docstring
            dtype=pre.dtype,
            layout=pre.layout,
            device=pre.device,
            requires_grad=requires_grad,
        )
        self._pre = pre
        self._kind = kind
        self._bias = bias
        self._tag = tag
        return self

    @property
    def kind(self) -> ActKind:
        return self._kind

    @property
    def tag(self) -> str:
        return self._tag

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self._bias

    def pre_view(self) -> torch.Tensor:
        """The pre-activation ``[M, F]``: a view into the producer's output, with its real strides."""
        return self._pre

    @classmethod
    def carrier(cls, d_act: torch.Tensor, tag: str) -> "PendingActivation":
        """The gradient of an activation, in the type of the activation (module docstring): ``d_act`` itself, kind ``NONE``."""
        return cls(d_act, ActKind.NONE, None, tag)

    def __tensor_flatten__(self):
        names = ["_pre"] if self._bias is None else ["_pre", "_bias"]
        return names, (self._kind, self._tag)

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
        kind, tag = meta
        return PendingActivation(inner_tensors["_pre"], kind, inner_tensors.get("_bias"), tag)

    def __coerce_tangent_metadata__(self):
        # AOTAutograd guesses the tangent of a subclass output to be that subclass: make the guess the carrier form
        return PendingActivation.carrier(self._pre, self._tag)

    def _rewrap(self) -> "PendingActivation":
        return PendingActivation(self._pre, self._kind, self._bias, self._tag)

    def materialize(self) -> torch.Tensor:
        """``act(pre + bias)`` as a plain tensor (the explicit escape from the refusal of other ops). Differentiable: its gradient reaches the
        producer, which applies the activation's derivative in its gradient pack as it does for a consumer's."""
        return _Materialize.apply(self)

    def __repr__(self):  # the default repr would dispatch aten ops on the wrapper
        return (
            f"PendingActivation(shape={tuple(self.shape)}, kind={self._kind.name}, "
            f"bias={'yes' if self._bias is not None else 'no'}, tag={self._tag!r})"
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (_aten.detach.default, _aten.alias.default):
            return args[0]._rewrap()
        if func is _aten.view.default and tuple(args[1]) == tuple(args[0].shape):
            return args[0]._rewrap()
        if func is _aten.add.Tensor and all(
            isinstance(a, PendingActivation) and a._kind is ActKind.NONE and a._bias is None for a in args[:2]
        ):
            # autograd sums the gradients of an activation that has two consumers
            return PendingActivation.carrier(
                _aten.add.Tensor(args[0]._pre, args[1]._pre, **kwargs), args[0]._tag
            )
        handler = _CONSUMERS.get(func)
        if handler is not None:
            return handler(*args, **kwargs)
        raise NotImplementedError(
            f"{func} is not defined on a PendingActivation (a pending subclass handles detach, alias and its consumer ops "
            "only, it never silently materialises). Pass it to the consumer op that fuses it "
            "(mlp_proj_fp6), or call .materialize() to get act(pre + bias) as a plain tensor."
        )
