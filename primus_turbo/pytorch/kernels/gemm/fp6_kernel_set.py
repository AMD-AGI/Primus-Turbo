###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The per-recipe kernel set of the fused FP6 MLP ops: six role primitives and what a recipe can and cannot do.

A fused MLP op is one composition over a ``KernelSet`` (``fp6_halves``): a producer (a linear whose output can be a
pending activation) and a consumer (a linear over one or more K-legs, a leg being an activation applied in the input pack).
Everything that differs between two recipes lives in the set the composition is handed and in the operands the producer
hands over (``ActLeg``): which kernel packs which operand, where a bias is added, whether the GEMM epilogue may write the
activation's packs, whether the K-legs are one accumulation or several. The compositions contain no recipe test.

The six role primitives (all take and return plain tensors or the NamedTuples below; ``Packed`` is one packed operand, the
codes and their E8M0 scales, in whatever layout the set's own GEMM reads)::

    pack_act    legs -> the row operand (forward GEMM A) and, when asked, the column operand (wgrad B): one ``ActOperand`` for
                the joined legs, or one per leg
    pack_weight a weight -> a ``WeightOperand``: its forward operand (contract K) and, when asked, its backward operand
                (contract N: dgrad B)
    fprop       row operand x weight's forward operand -> the linear's output (+ the activation's leg, when an activation is asked)
    pack_grad   one or more ``GradLeg`` -> the gradient's row operand (dgrad A) and column operand (wgrad A), + bias gradients
    dgrad       gradient row operand x weight's backward operand -> the input gradient
    wgrad       gradient column operand x the forward's column operand -> the weight gradient (or, with ``into``, written there)

and the three small pairs a custom op needs at its boundary. ``saved`` / ``restore``: the tensors an activation's column
operand is returned as, and the operand made from them. ``save_weight`` / ``weight_bwd``: the tensors the backward is handed
for a weight (the backward operand the forward already packed, or the weight itself when the set packs it in the backward) and
the backward operand made from them. ``finish_bias_grad``: the bias gradient of a ``pack_grad`` (a set that finishes it in the
pack hands it back as it is; a set that returns partials sums them here, after the GEMMs that follow the pack). The ops that
use a set keep their own names, schemas and fakes, and their own launch order: the forward halves take operands that are
already packed (``fp6_halves``), so the op body packs them in its recipe's order.

A set is bound to what its GEMMs need to know. A set whose GEMM layouts differ per linear (``fp6_a6w6_kernel_set``: one plan
per linear) is made once per linear, and a consumer with one weight per leg (``Caps.segmented_legs``) is handed one set per
leg.

``ActKind`` is defined with ``PendingActivation`` (``core/pending_activation.py``, the type a producer hands a consumer across
ops) and re-exported here.

``Caps`` says what a set implements, not what its kernels could do: a flag that is False makes the composition refuse (the
refusal names the flag), and the one place a flag is set True is the set's own class, next to the code behind it.
"""

import dataclasses
from typing import FrozenSet, NamedTuple, NoReturn, Optional, Protocol, Sequence, Tuple

import torch

from primus_turbo.pytorch.core.pending_activation import ActKind

__all__ = [
    "ActKind",
    "ActLeg",
    "ActOperand",
    "Caps",
    "Fprop",
    "GradLeg",
    "GradOperand",
    "KernelSet",
    "Packed",
    "WeightOperand",
    "refuse",
]


class Packed(NamedTuple):
    """One packed operand as its set's GEMM reads it."""

    q: torch.Tensor  # the codes
    s: torch.Tensor  # the E8M0 scales


class ActOperand(NamedTuple):
    """The packs of one activation operand: the forward GEMM's A and, when asked for, the weight gradient's B."""

    row: Packed
    col: Optional[Packed]


class WeightOperand(NamedTuple):
    """The packs of one weight: the forward GEMM's B and, when asked for and the set packs it in the forward, the dgrad's B."""

    fwd: Packed
    bwd: Optional[Packed]


class ActLeg(NamedTuple):
    """One K-leg of a consumer's input."""

    t: torch.Tensor  # [R, C], any row stride; the pre-activation when kind is not NONE
    kind: ActKind
    bias: Optional[torch.Tensor]  # added in the pack before the activation; None when it is already in ``t``
    ready: Optional[ActOperand] = (
        None  # the operand already built from ``t`` (a producer's GEMM epilogue, or an op body)
    )


class GradLeg(NamedTuple):
    """One source of a gradient pack: a gradient and the activation whose derivative the pack applies to it."""

    grad: torch.Tensor  # [R, C], any row stride
    kind: ActKind  # NONE, or the activation whose derivative the pack applies
    pre: Optional[torch.Tensor]  # the pre-activation the forward saved (None for NONE)
    bias: Optional[torch.Tensor]  # the bias the pack adds to ``pre`` first; None when ``pre`` includes it


class GradOperand(NamedTuple):
    """The packs of an output gradient."""

    row: Packed  # dgrad's A (contract the output features)
    col: Packed  # wgrad's A (contract the rows)
    # what the pack made of the bias gradients, in leg order (empty: none): one tensor over the joined output features of all the
    # legs, or the partials of the activation's leg; the set's ``finish_bias_grad`` turns it into the gradient (it is the
    # gradient itself for a set whose pack finishes it)
    bias_grads: Tuple[torch.Tensor, ...]


class Fprop(NamedTuple):
    """What a forward GEMM hands back.

    ``out`` is the linear's output; with an activation asked it is the pre-activation as the gradient pack differentiates it.
    ``leg`` is the activation's leg for the consumer (None when no activation was asked). ``grad_bias`` is the bias the
    gradient pack must still add to ``out`` (None: ``out`` includes it)."""

    out: torch.Tensor
    leg: Optional[ActLeg]
    grad_bias: Optional[torch.Tensor]


@dataclasses.dataclass(frozen=True)
class Caps:
    """What a kernel set implements (not what its kernels could do: a capability is True when the set's code is there)."""

    act_in_pack: FrozenSet[ActKind]  # activations ``pack_act`` applies to a leg
    act_grad_in_pack: FrozenSet[ActKind]  # activations whose derivative ``pack_grad`` applies
    joined_legs: bool  # several legs as ONE operand and one accumulation (a consumer with one joined weight)
    segmented_legs: bool  # several legs as one operand each, one GEMM each, summed (a weight per leg)
    two_source_grad_pack: bool  # ``pack_grad`` takes more than one ``GradLeg`` in one launch
    epilogue_act: bool  # ``fprop(..., alone=True)`` may build the activation's packs in the GEMM's epilogue
    wgrad_into: bool  # ``wgrad(..., into=buffer)`` writes the weight gradient into a caller's buffer


def refuse(set_name: str, flag: str, what: str) -> NoReturn:
    """The refusal a composition (or a set) raises for a capability its set does not have: it names the set and the flag."""
    raise NotImplementedError(f"{set_name} kernel set has no {flag}: {what}")


class KernelSet(Protocol):
    """The six role primitives of one recipe and the flags that say what they implement."""

    name: str
    caps: Caps

    def pack_act(self, legs: Sequence[ActLeg], *, joined: bool, want_col: bool) -> Tuple[ActOperand, ...]:
        """The forward operand of ``legs`` and, if ``want_col``, the weight gradient's column operand: one operand for all
        the legs with ``joined`` (one operand, one accumulation), else one per leg, in order. A set whose packer has no
        row-only mode may return the column operand anyway."""
        ...

    def pack_weight(self, w: torch.Tensor, *, want_bwd: bool) -> WeightOperand:
        """``w [N, K]`` as the forward operand (contract K) and, with ``want_bwd``, the dgrad operand (contract N) in the
        same launch when the set can. A set that packs the dgrad operand in the backward returns ``bwd=None``."""
        ...

    def fprop(
        self,
        a: Packed,
        w: Packed,
        *,
        n: int,
        k: int,
        bias: Optional[torch.Tensor],
        act: ActKind = ActKind.NONE,
        alone: bool = False,
    ) -> Fprop:
        """``a [M, K] x w [N, K]^T``, with ``bias`` added as the set does it. ``act != NONE`` asks for the activation's
        leg as well; ``alone`` says the consumer's input is that activation by itself, so the GEMM's epilogue may write its
        packs (``Caps.epilogue_act``; it may decline, then the leg is a plain one)."""
        ...

    def pack_grad(self, legs: Sequence[GradLeg], *, want_bias_grad: bool) -> GradOperand:
        """The row and column packs of the gradient ``legs`` (the activation's derivative applied by the pack): the legs
        are the column blocks of one gradient ``[M, sum of the legs' widths]``, packed in one launch
        (``Caps.two_source_grad_pack`` for more than one), and a bias gradient the pack finishes is over all of them."""
        ...

    def dgrad(self, g_row: Packed, w_bwd: Packed) -> torch.Tensor:
        """The input gradient: the gradient's row operand x the weight's backward operand."""
        ...

    def wgrad(
        self,
        g_col: Packed,
        a_col: Packed,
        *,
        into: Optional[torch.Tensor] = None,
        overwrite: Optional[bool] = None,
    ) -> Optional[torch.Tensor]:
        """The weight gradient: the gradient's column operand x the forward input's column operand. With ``into`` (needs
        ``Caps.wgrad_into``) it is written there instead and None is returned: stored (beta = 0) when ``overwrite``, added
        into the buffer when not, the set's own say when ``overwrite`` is None. The caller owns the buffer's claims."""
        ...

    def finish_bias_grad(self, g: GradOperand) -> Optional[torch.Tensor]:
        """The (first) bias gradient of the gradient pack ``g``, finished (None: the pack made none)."""
        ...

    def saved(self, op: Packed) -> Tuple[torch.Tensor, ...]:
        """The tensors an activation's column operand is returned as from a forward custom op."""
        ...

    def restore(self, tensors: Sequence[torch.Tensor]) -> Packed:
        """The column operand made from the tensors ``saved`` returned."""
        ...

    def save_weight(self, w: torch.Tensor, op: WeightOperand) -> Tuple[torch.Tensor, ...]:
        """What the backward is handed for ``w`` (``op`` is its forward ``pack_weight``): the packed backward operand's
        tensors if ``op`` has one, else ``w`` itself, to be packed in the backward."""
        ...

    def weight_bwd(self, saved: Sequence[torch.Tensor]) -> Packed:
        """The dgrad operand of a weight from what ``save_weight`` returned (packing it now if that was the weight)."""
        ...
