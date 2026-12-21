###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The two halves every fused FP6 MLP op is built from, and the dense MLP composed from them.

A fused op is a **producer** followed by a **consumer**, written once over a ``KernelSet`` (``fp6_kernel_set``):

* the producer is a linear ``x @ w.T (+ bias)`` whose output may be a *pending activation*: it hands the consumer an
  ``ActLeg`` (the pre-activation, the activation kind, the bias still to add, and, when its GEMM epilogue built them, the
  packs); its backward applies the activation's derivative in the gradient pack of the gradient the consumer returned;
* the consumer is a linear over one or more K-legs, a leg being an activation applied in the input pack (or a plain
  tensor); its backward returns one gradient per leg.

``compose_mlp_fwd`` / ``compose_mlp_bwd`` are ``fc2(gelu_tanh(fc1(x) + b1))``: ``produce(x, w1, b1, GELU_TANH)`` into
``consume([leg], w2)``. The functions take the kernel set and tensors, never a config or a recipe name: what differs between
recipes is in the set (``Caps`` says what it implements; the halves refuse what a set cannot do, naming the flag) and in the
leg the producer hands over. The forward halves take operands that are already packed (the input's ``ActOperand``, a weight's
``WeightOperand``): the op body packs them, in its own recipe's order, and the halves launch only the GEMMs and the packs of
what the producer hands the consumer. The backward halves take what ``save_weight`` returned for each weight and call
``weight_bwd`` after the gradient's pack, so the weight's backward operand is packed (or fetched) where the op always did.

The bodies run inside custom ops (their own names, schemas and fakes stay with each recipe's op module), so everything here
is plain Python over tensors.
"""

from typing import NamedTuple, Optional, Sequence, Tuple

import torch

from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import (
    ActKind,
    ActLeg,
    ActOperand,
    GradLeg,
    KernelSet,
    Packed,
    WeightOperand,
    refuse,
)

__all__ = [
    "ConsumerSaved",
    "MlpSaved",
    "ProducerSaved",
    "compose_mlp_bwd",
    "compose_mlp_fwd",
    "consume_bwd",
    "consume_fwd",
    "produce_bwd",
    "produce_fwd",
]


class ProducerSaved(NamedTuple):
    """What the producer's backward reads."""

    pre: torch.Tensor  # the pre-activation as the gradient pack differentiates it (``Fprop.out``)
    pre_bias: Optional[torch.Tensor]  # the bias that pack still adds to ``pre`` (``Fprop.grad_bias``)
    x_col: Packed  # the input's column operand (the weight gradient's B)


class ConsumerSaved(NamedTuple):
    """What the consumer's backward reads."""

    a_col: Packed  # the joined input's column operand (the weight gradient's B)


class MlpSaved(NamedTuple):
    producer: ProducerSaved
    consumer: ConsumerSaved


def produce_fwd(
    ks: KernelSet,
    x: ActOperand,
    w: WeightOperand,
    bias: Optional[torch.Tensor],
    *,
    act: ActKind,
    alone: bool,
    n: int,
    k: int,
    want_grad: bool,
) -> Tuple[ActLeg, Optional[ProducerSaved]]:
    """The packed input ``x`` (``[M, K]``, with its column operand when ``want_grad``) and the packed weight ``w`` (``[N, K]``):
    the leg for the consumer (its pre-activation and kind; with ``alone`` the consumer's input is this leg by itself and a set
    that has an epilogue for it (``Caps.epilogue_act``) may have built its packs there), and what the backward needs (None
    without ``want_grad``)."""
    if want_grad and x.col is None:
        raise ValueError("produce_fwd(want_grad=True) needs the input packed with its column operand")
    f = ks.fprop(x.row, w.fwd, n=n, k=k, bias=bias, act=act, alone=alone and ks.caps.epilogue_act)
    leg = f.leg if f.leg is not None else ActLeg(f.out, ActKind.NONE, None)
    if not want_grad:
        return leg, None
    return leg, ProducerSaved(f.out, f.grad_bias, x.col)


def consume_fwd(
    ks: KernelSet,
    legs: Sequence[ActLeg],
    w: WeightOperand,
    *,
    n: int,
    bias: Optional[torch.Tensor] = None,
    want_grad: bool,
) -> Tuple[torch.Tensor, Optional[ConsumerSaved]]:
    """``cat(legs, 1) @ w.T (+ bias)`` for the packed weight ``w [N, sum of the legs' widths]`` without writing the
    concatenation or the activation. Several legs are one joined operand and one accumulation, which needs
    ``Caps.joined_legs``. A single leg whose pack the producer's epilogue already built is used as it is."""
    if len(legs) > 1 and not ks.caps.joined_legs:
        refuse(ks.name, "joined_legs", "the legs of one consumer cannot be one operand and one accumulation")
    k = sum(leg.t.shape[1] for leg in legs)
    ready = legs[0].ready if len(legs) == 1 else None
    if ready is None:
        (ready,) = ks.pack_act(legs, joined=len(legs) > 1, want_col=want_grad)
    out = ks.fprop(ready.row, w.fwd, n=n, k=k, bias=bias).out
    return out, (ConsumerSaved(ready.col) if want_grad else None)


def consume_bwd(
    ks: KernelSet,
    grad: torch.Tensor,
    saved: ConsumerSaved,
    w: Sequence[torch.Tensor],
    *,
    widths: Sequence[int],
) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
    """``grad [M, N]`` and what ``save_weight`` returned for the weight ``[N, sum(widths)]``: the gradient of each leg (column
    views of one input gradient when there are several, with the row stride of the whole; the input gradient itself for one)
    and the weight gradient."""
    g = ks.pack_grad((GradLeg(grad, ActKind.NONE, None, None),), want_bias_grad=False)
    w_bwd = ks.weight_bwd(w)
    dgrad = ks.dgrad(g.row, w_bwd)
    dw = ks.wgrad(g.col, saved.a_col)
    if len(widths) == 1:
        return (dgrad,), dw
    bounds = [0]
    for width in widths:
        bounds.append(bounds[-1] + width)
    return tuple(dgrad[:, lo:hi] for lo, hi in zip(bounds[:-1], bounds[1:])), dw


def produce_bwd(
    ks: KernelSet,
    grad: torch.Tensor,
    saved: ProducerSaved,
    w: Sequence[torch.Tensor],
    *,
    act: ActKind,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``grad [M, N]``, the gradient of the pre-activation's activation (the consumer's leg gradient), and what
    ``save_weight`` returned for the weight ``[N, K]``: ``(grad_x, grad_w, grad_bias)``. The activation's derivative is
    applied in the gradient pack; the bias gradient is what that pack finished (None if it finished none)."""
    leg = GradLeg(grad, act, None if act is ActKind.NONE else saved.pre, saved.pre_bias)
    g = ks.pack_grad((leg,), want_bias_grad=True)
    w_bwd = ks.weight_bwd(w)
    dx = ks.dgrad(g.row, w_bwd)
    dw = ks.wgrad(g.col, saved.x_col)
    return dx, dw, (g.bias_grads[0] if g.bias_grads else None)


def compose_mlp_fwd(
    ks: KernelSet,
    x: ActOperand,
    w1: WeightOperand,
    w2: WeightOperand,
    b1: Optional[torch.Tensor],
    *,
    k: int,
    f: int,
    h: int,
    want_grad: bool,
) -> Tuple[torch.Tensor, Optional[MlpSaved]]:
    """``out [M, H] = gelu_tanh(x @ w1.T + b1) @ w2.T`` for the packed ``x [M, K]``, ``w1 [F, K]`` and ``w2 [H, F]``, and what
    the backward reads (None without ``want_grad``). Nothing is packed here but what the producer hands the consumer."""
    leg, produced = produce_fwd(
        ks, x, w1, b1, act=ActKind.GELU_TANH, alone=True, n=f, k=k, want_grad=want_grad
    )
    out, consumed = consume_fwd(ks, (leg,), w2, n=h, want_grad=want_grad)
    if not want_grad:
        return out, None
    return out, MlpSaved(produced, consumed)


def compose_mlp_bwd(
    ks: KernelSet,
    grad_out: torch.Tensor,
    saved: MlpSaved,
    w1: Sequence[torch.Tensor],
    w2: Sequence[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """``(grad_x, grad_w1, grad_b1, grad_w2)`` from ``grad_out [M, H]``, what the forward saved and what ``save_weight``
    returned for ``w1 [F, K]`` and ``w2 [H, F]``."""
    (grad_act,), grad_w2 = consume_bwd(
        ks, grad_out, saved.consumer, w2, widths=(saved.producer.pre.shape[1],)
    )
    grad_x, grad_w1, grad_b1 = produce_bwd(ks, grad_act, saved.producer, w1, act=ActKind.GELU_TANH)
    return grad_x, grad_w1, grad_b1, grad_w2
