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
  tensor); its backward returns one gradient per leg. The legs are one joined operand with one weight and one accumulation
  (``Caps.joined_legs``), or one operand, one weight and one GEMM each (``Caps.segmented_legs``: the caller passes a weight
  per leg, and gets one output per leg to sum itself).

``compose_mlp_fwd`` / ``compose_mlp_bwd`` are ``fc2(gelu_tanh(fc1(x) + b1))``: ``produce(x, w1, b1, GELU_TANH)`` into
``consume([leg], w2)``. The functions take the kernel set and tensors, never a config or a recipe name: what differs between
recipes is in the set (``Caps`` says what it implements; the halves refuse what a set cannot do, naming the flag) and in the
leg the producer hands over. A leg whose operand is already packed (``ActLeg.ready``: the producer's epilogue built it, or
the op body packed it ahead of the producer, or in one launch with another leg) is used as it is.

The forward halves take operands that are already packed (the input's ``ActOperand``, a weight's ``WeightOperand``): the op
body packs them, in its own recipe's order, and the halves launch only the GEMMs and the packs of what the producer hands
the consumer. The backward halves take what ``save_weight`` returned for each weight and call ``weight_bwd`` after the
gradient's pack, so the weight's backward operand is packed (or fetched) where the op always did. The bias gradient the
gradient pack made is finished (``finish_bias_grad``) after the GEMMs, where an op that sums partials always summed them.

A kernel set is one linear's, or one recipe's for every linear (``A6W4KernelSet``); a recipe that plans each linear on its own
(``A6W6KernelSet``: its own layouts and dimensions) is passed one set per linear: ``compose_mlp_*`` take the consumer's as
``consumer_ks``, and a consumer with a weight per leg takes a sequence of sets, one per leg.

``produce_bwd_two_source`` is the backward of a producer that is its own head (a linear whose last columns are the pending
activation and whose first columns go elsewhere, e.g. to attention): the head's gradient and the activation's gradient are
two sources of one gradient pack.

The bodies run inside custom ops (their own names, schemas and fakes stay with each recipe's op module), so everything here
is plain Python over tensors.
"""

from typing import NamedTuple, Optional, Sequence, Tuple, Union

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
    "produce_bwd_two_source",
    "produce_fwd",
]


class ProducerSaved(NamedTuple):
    """What the producer's backward reads."""

    pre: torch.Tensor  # the pre-activation as the gradient pack differentiates it (``Fprop.out``)
    pre_bias: Optional[torch.Tensor]  # the bias that pack still adds to ``pre`` (``Fprop.grad_bias``)
    x_col: Optional[
        Packed
    ]  # the input's column operand (the weight gradient's B); None when the caller keeps it


class ConsumerSaved(NamedTuple):
    """What the consumer's backward reads."""

    a_col: Union[
        Packed, Tuple[Packed, ...]
    ]  # the joined input's column operand (the weight gradient's B); one per leg if segmented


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
    without ``want_grad``). The input's column operand goes into what the backward needs as it is: a caller that keeps it
    (``x.col`` None) hands it to ``produce_bwd`` itself, which refuses a gradient without one."""
    f = ks.fprop(x.row, w.fwd, n=n, k=k, bias=bias, act=act, alone=alone and ks.caps.epilogue_act)
    leg = f.leg if f.leg is not None else ActLeg(f.out, ActKind.NONE, None)
    if not want_grad:
        return leg, None
    return leg, ProducerSaved(f.out, f.grad_bias, x.col)


def _sets(ks, n: int) -> Tuple[KernelSet, ...]:
    """One kernel set per leg: ``ks`` itself for every leg, or the sequence the caller passed (one set per leg, for a consumer
    whose legs are different linears)."""
    if hasattr(ks, "caps"):
        return (ks,) * n
    sets = tuple(ks)
    if len(sets) != n:
        raise ValueError(f"{n} legs need one kernel set or {n} of them, got {len(sets)}")
    return sets


def consume_fwd(
    ks: Union[KernelSet, Sequence[KernelSet]],
    legs: Sequence[ActLeg],
    w: Union[WeightOperand, Sequence[WeightOperand]],
    *,
    n: int,
    bias: Optional[torch.Tensor] = None,
    want_grad: bool,
) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, ...]], Optional[ConsumerSaved]]:
    """``cat(legs, 1) @ w.T (+ bias)`` for the packed weight ``w [N, sum of the legs' widths]`` without writing the
    concatenation or the activation. Several legs are one joined operand and one accumulation, which needs
    ``Caps.joined_legs``. A single leg whose pack is already built (``ActLeg.ready``) is used as it is.

    With a weight per leg (``w`` a sequence of ``WeightOperand``, ``[N, K_i]`` for leg ``i``) the legs are segmented: one
    operand, one weight and one GEMM each (``Caps.segmented_legs``; ``ks`` may be one set per leg), and the result is the
    tuple of the legs' outputs, in leg order, for the caller to sum (and to add a bias to: none is taken here). The GEMMs run
    in leg order, after the packs of the legs that are not ready, in leg order."""
    if not isinstance(w, WeightOperand):
        return _consume_fwd_segmented(ks, legs, tuple(w), n=n, bias=bias, want_grad=want_grad)
    if len(legs) > 1 and not ks.caps.joined_legs:
        refuse(ks.name, "joined_legs", "the legs of one consumer cannot be one operand and one accumulation")
    k = sum(leg.t.shape[1] for leg in legs)
    ready = legs[0].ready if len(legs) == 1 else None
    if ready is None:
        (ready,) = ks.pack_act(legs, joined=len(legs) > 1, want_col=want_grad)
    out = ks.fprop(ready.row, w.fwd, n=n, k=k, bias=bias).out
    return out, (ConsumerSaved(ready.col) if want_grad else None)


def _consume_fwd_segmented(
    ks, legs: Sequence[ActLeg], ws: Tuple[WeightOperand, ...], *, n: int, bias, want_grad: bool
) -> Tuple[Tuple[torch.Tensor, ...], Optional[ConsumerSaved]]:
    if len(ws) != len(legs):
        raise ValueError(f"a consumer with a weight per leg needs {len(legs)} weights, got {len(ws)}")
    sets = _sets(ks, len(legs))
    if len(legs) > 1:
        for one in sets:
            if not one.caps.segmented_legs:
                refuse(
                    one.name,
                    "segmented_legs",
                    "the legs of one consumer cannot each have a weight and a GEMM",
                )
    if bias is not None:
        raise ValueError(
            "a consumer with a weight per leg returns one output per leg: add the bias to their sum"
        )
    ops = []
    for one, leg in zip(sets, legs):
        if leg.ready is not None:
            ops.append(leg.ready)
        else:
            (op,) = one.pack_act((leg,), joined=False, want_col=want_grad)
            ops.append(op)
    if want_grad and any(op.col is None for op in ops):
        raise ValueError("consume_fwd(want_grad=True) needs every leg packed with its column operand")
    outs = tuple(
        one.fprop(op.row, wi.fwd, n=n, k=leg.t.shape[1], bias=None).out
        for one, op, wi, leg in zip(sets, ops, ws, legs)
    )
    return outs, (ConsumerSaved(tuple(op.col for op in ops)) if want_grad else None)


def consume_bwd(
    ks: Union[KernelSet, Sequence[KernelSet]],
    grad: torch.Tensor,
    saved: ConsumerSaved,
    w: Sequence,
    *,
    widths: Sequence[int],
    defer_wgrad: Union[bool, Sequence[bool]] = False,
    share_grad_pack: bool = False,
) -> Tuple[Tuple[torch.Tensor, ...], Union[torch.Tensor, Packed, Tuple[Union[torch.Tensor, Packed], ...]]]:
    """``grad [M, N]`` and what ``save_weight`` returned for the weight ``[N, sum(widths)]``: the gradient of each leg (column
    views of one input gradient when there are several, with the row stride of the whole; the input gradient itself for one)
    and the weight gradient. With ``defer_wgrad`` the weight gradient is not computed and the gradient's column operand (what
    its GEMM reads as A) comes back in its place, for a caller that writes the gradient into a buffer itself.

    A consumer forward made with a weight per leg (``saved.a_col`` a tuple, one column operand per leg) is segmented here
    too: ``w`` is then one ``save_weight`` result per leg and everything comes back per leg (the gradients, the weight
    gradients), each leg with its own pack of ``grad``, dgrad and wgrad, in leg order (``ks`` may be one set per leg;
    ``defer_wgrad`` one flag per leg). With ``share_grad_pack`` the legs' output gradient is packed once, by the first
    leg's set, for the caller knows the legs' sets read it in the same layouts."""
    if not isinstance(saved.a_col, Packed):
        return _consume_bwd_segmented(ks, grad, saved, w, defer_wgrad, share_grad_pack)
    g = ks.pack_grad((GradLeg(grad, ActKind.NONE, None, None),), want_bias_grad=False)
    w_bwd = ks.weight_bwd(w)
    dgrad = ks.dgrad(g.row, w_bwd)
    dw = g.col if defer_wgrad else ks.wgrad(g.col, saved.a_col)
    if len(widths) == 1:
        return (dgrad,), dw
    bounds = [0]
    for width in widths:
        bounds.append(bounds[-1] + width)
    return tuple(dgrad[:, lo:hi] for lo, hi in zip(bounds[:-1], bounds[1:])), dw


def _consume_bwd_segmented(ks, grad, saved: ConsumerSaved, ws, defer_wgrad, share_grad_pack: bool):
    legs = len(saved.a_col)
    if len(ws) != legs:
        raise ValueError(f"a consumer with a weight per leg needs {legs} saved weights, got {len(ws)}")
    sets = _sets(ks, legs)
    defer = tuple(defer_wgrad) if not isinstance(defer_wgrad, bool) else (defer_wgrad,) * legs
    if len(defer) != legs:
        raise ValueError(f"defer_wgrad needs one flag per leg ({legs}), got {len(defer)}")
    packs = []
    for i, one in enumerate(sets):
        if i and share_grad_pack:
            packs.append(packs[0])
        else:
            packs.append(one.pack_grad((GradLeg(grad, ActKind.NONE, None, None),), want_bias_grad=False))
    grads, dws = [], []
    for one, g, a_col, wi, later in zip(sets, packs, saved.a_col, ws, defer):
        grads.append(one.dgrad(g.row, one.weight_bwd(wi)))
        dws.append(g.col if later else one.wgrad(g.col, a_col))
    return tuple(grads), tuple(dws)


def produce_bwd(
    ks: KernelSet,
    grad: torch.Tensor,
    saved: ProducerSaved,
    w: Sequence[torch.Tensor],
    *,
    act: ActKind,
    want_bias_grad: bool = True,
    defer_wgrad: bool = False,
) -> Tuple[torch.Tensor, Union[torch.Tensor, Packed], Optional[torch.Tensor]]:
    """``grad [M, N]``, the gradient of the pre-activation's activation (the consumer's leg gradient), and what
    ``save_weight`` returned for the weight ``[N, K]``: ``(grad_x, grad_w, grad_bias)``. The activation's derivative is
    applied in the gradient pack; the bias gradient is what that pack made, finished by the set after the GEMMs (None if
    the pack made none, as when ``want_bias_grad`` is False for a set that can leave it out). With ``defer_wgrad`` the
    weight gradient is not computed and the gradient's column operand comes back in its place (see ``consume_bwd``)."""
    if saved.x_col is None:
        raise ValueError("produce_bwd needs the input's column operand: ProducerSaved.x_col is None")
    leg = GradLeg(grad, act, None if act is ActKind.NONE else saved.pre, saved.pre_bias)
    g = ks.pack_grad((leg,), want_bias_grad=want_bias_grad)
    w_bwd = ks.weight_bwd(w)
    dx = ks.dgrad(g.row, w_bwd)
    dw = g.col if defer_wgrad else ks.wgrad(g.col, saved.x_col)
    return dx, dw, ks.finish_bias_grad(g)


def produce_bwd_two_source(
    ks: KernelSet,
    grad_head: torch.Tensor,
    grad_act: torch.Tensor,
    saved: ProducerSaved,
    w: Sequence[torch.Tensor],
    *,
    act: ActKind,
    act_features: int,
    want_bias_grad: bool = True,
    defer_wgrad: bool = False,
) -> Tuple[torch.Tensor, Union[torch.Tensor, Packed], Optional[torch.Tensor]]:
    """The backward of a producer whose last ``act_features`` output columns are a pending activation of kind ``act`` and the
    others (the head) a plain output: ``grad_head [M, N - act_features]``, ``grad_act [M, act_features]`` (the consumer's
    leg gradient, any row stride) and what ``save_weight`` returned for the whole weight ``[N, K]``: ``(grad_x, grad_w,
    grad_bias)``, the weight gradient over all ``N`` rows and the bias gradient the pack made, finished by the set after the
    GEMMs (None when the pack made none: the bias gradient of a set whose pack covers the activation's columns only is that
    activation's, over ``act_features``). ``saved.pre`` is the producer's whole output ``[M, N]`` (the activation's
    pre-activation is its last columns, read in place). The gradient is ONE operand: a pack of both sources that applies the
    activation's derivative to the second, one dgrad over all ``N`` and one wgrad. With ``defer_wgrad`` the weight gradient
    is not computed and the gradient's column operand comes back in its place (see ``consume_bwd``). A set without
    ``Caps.two_source_grad_pack`` refuses, naming the flag."""
    if not ks.caps.two_source_grad_pack:
        refuse(
            ks.name,
            "two_source_grad_pack",
            "the head and the activation's gradients are packed in one launch",
        )
    n = saved.pre.shape[1]
    legs = (
        GradLeg(grad_head, ActKind.NONE, None, None),
        GradLeg(grad_act, act, saved.pre[:, n - act_features :], saved.pre_bias),
    )
    if saved.x_col is None:
        raise ValueError(
            "produce_bwd_two_source needs the input's column operand: ProducerSaved.x_col is None"
        )
    g = ks.pack_grad(legs, want_bias_grad=want_bias_grad)
    w_bwd = ks.weight_bwd(w)
    dx = ks.dgrad(g.row, w_bwd)
    dw = g.col if defer_wgrad else ks.wgrad(g.col, saved.x_col)
    return dx, dw, ks.finish_bias_grad(g)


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
    consumer_ks: Optional[KernelSet] = None,
) -> Tuple[torch.Tensor, Optional[MlpSaved]]:
    """``out [M, H] = gelu_tanh(x @ w1.T + b1) @ w2.T`` for the packed ``x [M, K]``, ``w1 [F, K]`` and ``w2 [H, F]``, and what
    the backward reads (None without ``want_grad``). Nothing is packed here but what the producer hands the consumer.
    ``ks`` runs fc1; ``consumer_ks`` (default: ``ks``) runs fc2, for a recipe whose sets are per linear."""
    leg, produced = produce_fwd(
        ks, x, w1, b1, act=ActKind.GELU_TANH, alone=True, n=f, k=k, want_grad=want_grad
    )
    out, consumed = consume_fwd(consumer_ks or ks, (leg,), w2, n=h, want_grad=want_grad)
    if not want_grad:
        return out, None
    return out, MlpSaved(produced, consumed)


def compose_mlp_bwd(
    ks: KernelSet,
    grad_out: torch.Tensor,
    saved: MlpSaved,
    w1: Sequence[torch.Tensor],
    w2: Sequence[torch.Tensor],
    *,
    consumer_ks: Optional[KernelSet] = None,
    want_bias_grad: bool = True,
    defer_wgrad: Tuple[bool, bool] = (False, False),
) -> Tuple[torch.Tensor, Union[torch.Tensor, Packed], Optional[torch.Tensor], Union[torch.Tensor, Packed]]:
    """``(grad_x, grad_w1, grad_b1, grad_w2)`` from ``grad_out [M, H]``, what the forward saved and what ``save_weight``
    returned for ``w1 [F, K]`` and ``w2 [H, F]``. ``ks`` runs fc1, ``consumer_ks`` (default: ``ks``) fc2. ``defer_wgrad`` is
    per weight, ``(w1, w2)``: a deferred weight's gradient comes back as the gradient's column operand (``consume_bwd``)."""
    (grad_act,), grad_w2 = consume_bwd(
        consumer_ks or ks,
        grad_out,
        saved.consumer,
        w2,
        widths=(saved.producer.pre.shape[1],),
        defer_wgrad=defer_wgrad[1],
    )
    grad_x, grad_w1, grad_b1 = produce_bwd(
        ks,
        grad_act,
        saved.producer,
        w1,
        act=ActKind.GELU_TANH,
        want_bias_grad=want_bias_grad,
        defer_wgrad=defer_wgrad[0],
    )
    return grad_x, grad_w1, grad_b1, grad_w2
