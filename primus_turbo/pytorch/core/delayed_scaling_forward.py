###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Delayed-scaling states for a GEMM whose backward casts no output gradient in FP8, and a snapshot of a recipe to evaluate around.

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

``preserve_delayed_scaling`` is a context manager that returns a recipe to what it held on entry: an evaluation inside it
casts with the scales of the last training step, may record amaxes and may call ``recipe.step()`` after each batch (so that
the next batch casts with the amax of the previous one), and leaves nothing behind. See ``DelayedScalingSnapshot`` for what
is saved and why the copies need no host synchronisation.

The one thing this module relies on that ``DelayedScalingState`` and ``DelayedScaling`` do not promise is their private
attributes: the ``_ready`` tuple and the arity of ``_cast_args()`` (nine values: three scales, three amaxes, three ready
flags) of a state, and the recipe's ``_buffers``, ``_repack``, ``_waiting``, ``_ready_poll``, ``_num_steps`` and
``_schedule``; ``test_delayed_scaling_forward.py`` and ``test_delayed_scaling_preserve.py`` fail the day any changes.
"""

import contextlib
from typing import Iterable, Iterator, Optional, Tuple

import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling, DelayedScalingState
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingStrategy

__all__ = [
    "DelayedScalingSnapshot",
    "FORWARD_OPERANDS",
    "ForwardDelayedScalingState",
    "forward_cast_args",
    "make_forward_state",
    "preserve_delayed_scaling",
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


class DelayedScalingSnapshot:
    """What a ``DelayedScaling`` recipe holds, copied when the object is made and put back by ``restore()``.

    Saved: the recipe's flat ``scale`` and ``amax`` buffers (every state's tensors are views of them, so the states'
    scales and amaxes come back with them, in place: a compiled graph or a backward that holds a view still sees it), each
    state's ``_ready`` flags and, for a ``ForwardDelayedScalingState``, its mask of unused slots, the recipe's waiting
    list, its pending readiness poll, its step count and whether the current step records.

    Both directions are device copies on the current stream of each buffer's device and read nothing back, so the
    snapshot and the restore wait for nothing on the host. The stream is what orders them with the casts: a cast kernel
    raises the amax inside the launch, so a restore enqueued after the casts, on the stream that launched them, lands after
    their last atomic, and a snapshot enqueued before them holds the values from before. Both directions: make the snapshot
    and restore on the stream that runs the training ``step()`` and the casts. From another stream, the snapshot can run
    before that step's update and ``amax.zero_()`` and hold stale values, and the next forward can read the scales before
    the restore lands; order them with ``wait_stream`` (``side.wait_stream(train)`` before the snapshot,
    ``train.wait_stream(side)`` after the restore). Work on another stream inside the block has to be ordered before
    ``restore()`` by whoever launched it.

    The readiness poll: ``step()`` starts a copy of the "usable" flags to the host and the next ``step()`` reads it to
    ready the operands that got their first scale (``DelayedScaling._read_ready``). A poll that an evaluation's own
    ``step()`` started describes an update the restore undoes: left in place, the next training ``step()`` would ready an
    operand whose scale is back at its initial 1. The restore therefore puts back the poll that was pending at
    construction (or none), never the evaluation's. The poll at construction is the training step's own: it still
    describes the buffers the restore brings back, and the next ``step()`` reads it as if nothing had run in between.

    The recipe's layout must be the same at the restore as at construction: no state made, registered, dropped, reset or
    moved in between (any of them sets the recipe's ``_repack``), and the recipe packed before the snapshot, so that the
    flat buffers exist. Otherwise ``RuntimeError``; call ``recipe.step()`` once first. States that belong to no recipe (a deep
    copy of a model) are not part of it.
    """

    @torch.no_grad()
    def __init__(self, recipe: DelayedScaling):
        if not isinstance(recipe, DelayedScaling):
            raise TypeError(f"expected a DelayedScaling recipe, got {type(recipe).__name__}")
        if recipe._repack:
            raise RuntimeError(
                "DelayedScaling has states that are not packed into its flat buffers yet (a state was made, registered, "
                "dropped, reset or moved since the last step(), or step() has not run): call recipe.step() before "
                "preserving it"
            )
        self._recipe = recipe
        self._buffers = [
            (scale, amax, scale.clone(), amax.clone()) for scale, amax, _fp8_max in recipe._buffers
        ]
        self._states = [(s, s._ready, getattr(s, "_unused", None)) for s in recipe.states()]
        self._waiting = list(recipe._waiting)
        self._poll = recipe._ready_poll
        self._num_steps = recipe._num_steps
        self._record = recipe._schedule.record

    @torch.no_grad()
    def restore(self) -> None:
        """Put the recipe back as it was when this snapshot was made. May be called again later to return to the same point."""
        recipe = self._recipe
        same_buffers = len(recipe._buffers) == len(self._buffers) and all(
            b[0] is saved[0] and b[1] is saved[1] for b, saved in zip(recipe._buffers, self._buffers)
        )
        if recipe._repack or not same_buffers:
            raise RuntimeError(
                "the recipe's states or flat buffers changed since the snapshot (a state was made, registered, dropped, "
                "reset or moved, or the recipe was packed again): it cannot be restored"
            )
        for scale, amax, saved_scale, saved_amax in self._buffers:
            scale.copy_(saved_scale)
            amax.copy_(saved_amax)
            if scale.is_cuda:
                # the copies are enqueued on this stream; the allocator must not hand the saved tensors out before they ran
                stream = torch.cuda.current_stream(scale.device)
                saved_scale.record_stream(stream)
                saved_amax.record_stream(stream)
        for state, ready, unused in self._states:
            state._ready = ready
            if unused is not None:
                state._unused = unused
        recipe._waiting = list(self._waiting)
        recipe._ready_poll = self._poll
        recipe._num_steps = self._num_steps
        recipe._schedule.record = self._record


@contextlib.contextmanager
def preserve_delayed_scaling(recipe: DelayedScaling) -> Iterator[DelayedScalingSnapshot]:
    """Run a block, typically an evaluation, and leave ``recipe`` exactly as it was before it, also when the block raises.

    Inside the block the states cast with the scales of the last ``recipe.step()``, the casts record their amaxes as
    in training and ``recipe.step()`` may be called after each batch, so that a batch casts with the amax of the one before.
    On exit every scale, amax and ready flag, the unused-slot mask of a forward state, the waiting list, the readiness poll,
    the step count and the refresh schedule are what they were on entry, bit for bit; the next training ``step()`` finds what
    it would have found had the block not run. No host synchronisation: see ``DelayedScalingSnapshot``. The yielded
    snapshot can ``restore()`` again inside the block.

    Under ``torch.compile`` an evaluation that readies an operand (a ``step()`` inside the block) recompiles the casts once
    for the new flags, and the restore brings the old flags back: the training step runs the graph it ran before.

    With ``amax_reduction_group``, a ``recipe.step()`` inside the block is a collective, as in training: every rank of the
    group must call it the same number of times. The snapshot and the restore communicate nothing.

    Raises ``RuntimeError`` on entry if the recipe has states that were not packed yet (call ``recipe.step()`` once first),
    and on exit if the block changed the recipe's states.
    """
    snapshot = DelayedScalingSnapshot(recipe)
    try:
        yield snapshot
    finally:
        snapshot.restore()
