###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Delayed-scaling states for a GEMM whose backward casts no output gradient in FP8.

``DelayedScalingState`` holds a scale, an amax and a ready flag for three operands: the input, the weight and the output
gradient. Only the backward of an all-FP8 GEMM (``FP8GemmTensorFunction``) casts the output gradient and records its amax.
A forward that runs another backward, such as the tensorwise FP8 forward with an MXFP4 backward (``gemm_fp8`` with a
``Float8QuantConfig`` of ``TENSORWISE`` granularity, ``DELAYED`` strategy and an ``E2M1_X2`` backward), never does, so the
third slot would stay "not ready" for ever. Its state would then stay on the recipe's waiting list: every ``step()`` would
start a device-to-host copy of the "usable" flags and read it back at the next one, a synchronisation per optimizer step
that no operand needs.

``ForwardDelayedScalingState`` is a ``DelayedScalingState`` in which the slots of the operands the GEMM does not cast are
born ready, and stay ready through everything that clears the flags (``reset()``, a move off the meta device, a copy that is
registered again). ``make_forward_state`` makes one and registers it with a recipe, through the recipe's public
``register``. Nothing else of the state or of the recipe changes: the recipe's ``step()`` finds scales for the slots that
record, the unused slots keep their initial scale 1 and amax 0, and ``forward_cast_args`` hands a forward the six values of
its two operands and no others.

The one thing this module relies on that ``DelayedScalingState`` does not promise is its ``_ready`` tuple and the arity of
``_cast_args()`` (nine values: three scales, three amaxes, three ready flags); ``test_delayed_scaling_forward.py`` fails the
day either changes.
"""

from typing import Iterable, Optional, Tuple

import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling, DelayedScalingState
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingStrategy

__all__ = [
    "FORWARD_OPERANDS",
    "ForwardDelayedScalingState",
    "forward_cast_args",
    "make_forward_state",
]

#: The operands a forward casts, in the order of the state's slots. The output gradient (slot 2) is never one of them.
FORWARD_OPERANDS = ("input", "weight")


def _check_operands(operands: Iterable[str]) -> Tuple[str, ...]:
    if isinstance(operands, str):
        raise TypeError(
            f"operands must be a collection of names from {FORWARD_OPERANDS}, got the string {operands!r}"
        )
    operands = tuple(operands)
    unknown = [name for name in operands if name not in FORWARD_OPERANDS]
    if unknown or not operands or len(set(operands)) != len(operands):
        raise ValueError(
            f"operands must be a non-empty subset of {FORWARD_OPERANDS} without repeats, got {operands!r}"
        )
    return operands


class ForwardDelayedScalingState(DelayedScalingState):
    """The delayed-scaling state of a GEMM that casts the input and the weight in FP8, or only one of them, and never
    the output gradient.

    ``operands`` names the operands that cast with this state's scales (default: the input and the weight). The slot of every
    other operand, and always the output-gradient slot, is ready from the start and stays so: nothing records into it and
    ``step()`` gives it no scale, so it must not hold the state in the recipe's waiting list. A weight that arrives
    pre-quantized with its own scale (a gathered FP8 weight) is the case for ``operands=("input",)``.

    Make one with ``make_forward_state``; a ``DelayedScalingState`` made by ``DelayedScaling.make_state`` is not one.
    """

    def __init__(
        self,
        config: Float8QuantConfig,
        device: Optional[torch.device] = None,
        recipe: Optional[DelayedScaling] = None,
        operands: Iterable[str] = FORWARD_OPERANDS,
    ):
        operands = _check_operands(operands)
        # (input, weight, output gradient): the slots no operand of this state casts with
        self._unused = tuple(name not in operands for name in FORWARD_OPERANDS) + (True,)
        super().__init__(config, device, recipe)
        self._mark_unused()

    def _mark_unused(self) -> None:
        self._ready = tuple(r or unused for r, unused in zip(self._ready, self._unused))

    @property
    def operands(self) -> Tuple[str, ...]:
        """The operands that cast with this state's scales."""
        return tuple(name for name, unused in zip(FORWARD_OPERANDS, self._unused) if not unused)

    def reset(self) -> None:
        super().reset()
        self._mark_unused()

    def to(self, device: torch.device) -> "ForwardDelayedScalingState":
        super().to(device)
        self._mark_unused()
        return self

    def __repr__(self) -> str:
        return (
            f"ForwardDelayedScalingState(device={self.device}, format={self.format}, operands={self.operands}, "
            f"ready={self._ready})"
        )


def make_forward_state(
    recipe: DelayedScaling,
    config: Float8QuantConfig,
    device: Optional[torch.device] = None,
    operands: Iterable[str] = FORWARD_OPERANDS,
) -> ForwardDelayedScalingState:
    """A new ``ForwardDelayedScalingState`` for one GEMM with ``config``, updated by ``recipe.step()`` like one from
    ``recipe.make_state``. ``config`` must be a ``ScalingStrategy.DELAYED`` config, as for ``make_state``."""
    if not isinstance(recipe, DelayedScaling):
        raise TypeError(f"make_forward_state takes a DelayedScaling recipe, got {type(recipe).__name__}")
    if config.strategy != ScalingStrategy.DELAYED:
        raise ValueError(f"make_forward_state needs a ScalingStrategy.DELAYED config, got {config.strategy}")
    state = ForwardDelayedScalingState(config, device, operands=operands)
    recipe.register(state)
    return state


def forward_cast_args(state: DelayedScalingState) -> Tuple:
    """``(scale_input, scale_weight, amax_input, amax_weight, ready_input, ready_weight)`` of ``state``: what a forward casts
    with, from ``state._cast_args()`` and nothing of the output-gradient slot (indices 2, 5 and 8 of its nine values). As
    there, an operand that does not record this step has ``None`` for its amax, and a state that belongs to no recipe has
    ``None`` scales and amaxes and ``False`` flags, so its casts are dynamic and record nothing."""
    args = state._cast_args()
    return args[0], args[1], args[3], args[4], args[6], args[7]
