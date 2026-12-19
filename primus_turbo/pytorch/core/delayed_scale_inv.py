###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The state of a delayed-scale FP8 forward with an MXFP4 backward: ``ScalingStrategy.DELAYED`` on a TENSORWISE
``Float8QuantConfig`` whose ``dgrad_format`` / ``wgrad_format`` are ``E2M1_X2`` (``gemm_fp8(..., scaling_state=state)``).

The scale of a tensorwise FP8 operand is ``scale_inv = amax / 448``. A delayed scale is an earlier call's: each call casts
its activation and its weight with the ``scale_inv`` its state holds and records the next one (the abs-max of the tensor it
just cast, ``amax.float().clamp(min=1e-12) / 448``), which the fused quantizer reduces while it casts, so no amax is
measured before the cast and no scale travels to the host. That is "update on use": there is no per-step ``step()`` of a
recipe, the call is the update. An operand that has no scale yet (``ready`` is False: the first call, or the first after
``reset()``) measures its amax first and casts with that; afterwards it is delayed. The arithmetic is that of the fused
quantizer ``flydsl_quant_fp8_mxfp4_dual_delayed``, whose docstring states it.

Where a ``DelayedScalingState`` exists (the state of a ``DelayedScaling`` recipe, which updates its scales once per
optimizer step with ``recipe.step()``), ``DelayedScalingStateOnUse`` is its sibling and mirrors its interface: made from a
``Float8QuantConfig`` and a device, passed as ``gemm_fp8(..., scaling_state=state)``, ``scale_inv`` a triple of 0-d float32
tensors ``(input, weight, output gradient)`` as its ``scale``, ``ready`` true once every operand has a scale, ``to(device)``
(from the meta device it starts over as a new state), ``copy.deepcopy`` (clones the tensors), plain attributes and not
buffers. The differences, on purpose:

  - it stores ``scale_inv = amax / 448`` (the arithmetic above) and not ``scale = 448 / max(amax, 1e-12)``;
  - it has no ``amax`` buffers, no recipe and no ``step()``: the quantizer writes the next scale itself, so a cast with a
    scale found in the previous call is the whole protocol;
  - the output-gradient slot is never used (an MXFP4 backward has no FP8 gradient cast): its ``ready`` is True from the
    start, so ``ready`` means "the input and the weight have scales";
  - ``ready`` turns True when ``gemm_fp8`` has used the state, not in a ``step()``;
  - its private cast arguments (``_on_use_cast_args``) are four items, not the nine of ``DelayedScalingState._cast_args``;
  - it adds ``reset()``, ``snapshot()`` / ``restore()`` and ``preserve_scaling_states`` (below).

One state belongs to one GEMM site and is held by the module that owns the site, as the module holds its weight: the
tensors are plain attributes, not buffers, so they are not part of ``state_dict()`` (nothing is checkpointed: a resumed
run bootstraps from its first call, as a new state does, so it is not bit-identical to an uninterrupted run), and no
module-level table names a state by its address. The op that casts
(``primus_turbo::quantize_fp8_mxfp4_h16_dual_impl``) is functional, it returns the next scale, and ``gemm_fp8`` writes it
into the state, in place.

Under ``torch.compile`` the ``ready`` flags are guards: a call traced while an operand is not ready is another graph than
one traced afterwards, so the flip is one recompile. Warm a compiled model up on both sides of the flip, then ``reset()``
its states.

Evaluation runs with the scales updating, like training, and its updates are then taken back: ``snapshot()`` /
``restore(snapshot)`` copy the scales into and out of a held copy in place (the state's tensors stay the same tensors, so
nothing recompiles), and ``preserve_scaling_states(states)`` wraps a block of calls in them.

What a test of one call cannot show, and the caller must know:

  - Activation recompute. A forward that is run again (``torch.utils.checkpoint`` and the like) casts with the scale the
    first forward just wrote, not the one it used, and writes the next one again. Its output is therefore not bit-equal to
    the first forward's, and with several DELAYED GEMMs in one recomputed region the inputs of the later ones differ too.
    ``torch.utils.checkpoint`` compares only metadata, so nothing flags it. Whether that is wanted is for the owner of the
    recompute to decide (``preserve_scaling_states`` takes the second update back).
  - Loading weights into a live module (a checkpoint load after a warm-up, an EMA swap for evaluation). The state still
    holds the old weight's scale, so the first call after the load casts the new weight with it: saturation or underflow
    for that one call. Call ``reset()`` after loading weights; a state made after the load needs nothing.
  - A zero or non-finite amax. The next scale is ``amax.float().clamp(min=1e-12) / 448`` and the previous scale is not kept,
    so a tensor that was all zeros leaves a scale at which the next call saturates every value of that operand (it
    dequantizes to about 1e-12 for that call), and a non-finite amax makes the next scale non-finite and poisons exactly
    one call. This is the arithmetic of the fused quantizer, kept bit for bit, and it differs from a recipe that keeps the
    previous scale in these cases.
"""

import contextlib
import copy
from typing import Iterable, Iterator, NamedTuple, Optional, Tuple, Union

import torch

from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingStrategy,
    mxfp4_backward_recipe,
)

__all__ = [
    "DelayedScalingStateOnUse",
    "ScaleInvSnapshot",
    "preserve_scaling_states",
]

# (input, weight, output gradient). The gradient slot is not used by an MXFP4 backward, which casts no FP8 gradient.
_READY_AT_START = (False, False, True)


class ScaleInvSnapshot(NamedTuple):
    """The values of a ``DelayedScalingStateOnUse`` at one moment (``DelayedScalingStateOnUse.snapshot``)."""

    scale_inv: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ready: Tuple[bool, bool, bool]


class DelayedScalingStateOnUse:
    """Delayed-scaling state of one tensorwise FP8 GEMM with an MXFP4 backward, updated by each use (module docstring).

    ``scale_inv`` is an ``(input, weight, output gradient)`` triple of 0-d float32 tensors (the last is unused),
    ``format`` is the config's FP8 format, which ``gemm_fp8`` checks. Each operand casts with a scale measured on the spot
    until it has one from an earlier call; ``ready`` is true once the input and the weight have one.
    """

    def __init__(self, config: Float8QuantConfig, device: Optional[torch.device] = None):
        if not isinstance(config, Float8QuantConfig):
            raise TypeError(f"DelayedScalingStateOnUse needs a Float8QuantConfig, got {config!r}")
        if config.strategy != ScalingStrategy.DELAYED:
            raise ValueError(
                f"DelayedScalingStateOnUse needs a ScalingStrategy.DELAYED config, got {config.strategy}"
            )
        if mxfp4_backward_recipe(config) is None:
            raise ValueError(
                "DelayedScalingStateOnUse is the state of a DELAYED config with an MXFP4 backward "
                "(dgrad_format = wgrad_format = E2M1_X2); a DELAYED config with an FP8 backward needs a recipe that "
                "steps its scales"
            )
        self.format = config.format
        self._ready = _READY_AT_START
        self._reset(torch.device(device) if device is not None else torch.device("cuda"))

    @property
    def ready(self) -> bool:
        """Whether every operand casts with a stored scale."""
        return all(self._ready)

    def _on_use_cast_args(self) -> tuple:
        """``(input scale_inv, weight scale_inv, input ready, weight ready)`` for ``gemm_fp8``: flat, so Dynamo traces
        them."""
        return (self.scale_inv[0], self.scale_inv[1], self._ready[0], self._ready[1])

    def _reset(self, device: torch.device) -> None:
        # Ones, not zeros or empty: a slot is never read before it is ready, and a deterministic value keeps a reset
        # state comparable with a new one.
        self.scale_inv = tuple(torch.ones((), dtype=torch.float32, device=device) for _ in range(3))

    @property
    def device(self) -> torch.device:
        return self.scale_inv[0].device

    def to(self, device: torch.device) -> "DelayedScalingStateOnUse":
        """Move to ``device`` in place; from the meta device, start over as a new state."""
        device = torch.device(device)
        if device != self.device:
            if self.device.type == "meta":
                self._reset(device)
                self._ready = _READY_AT_START
            else:
                self.scale_inv = tuple(t.to(device) for t in self.scale_inv)
        return self

    def reset(self) -> None:
        """Back to the state of a new one: no operand ready, so the next call bootstraps. The tensors stay the same
        tensors (written in place), so a compiled graph that holds them keeps running."""
        for t in self.scale_inv:
            t.fill_(1.0)
        self._ready = _READY_AT_START

    def snapshot(self) -> ScaleInvSnapshot:
        """A held copy of the scales and flags."""
        return ScaleInvSnapshot(tuple(t.clone() for t in self.scale_inv), self._ready)

    def restore(self, snapshot: ScaleInvSnapshot) -> None:
        """Write ``snapshot`` (of this state) back, in place: the tensors keep their addresses, so a compiled graph
        that holds them as inputs keeps running."""
        if not isinstance(snapshot, ScaleInvSnapshot):
            raise TypeError(
                f"restore takes the ScaleInvSnapshot of snapshot(), got {type(snapshot).__name__}"
            )
        for t, saved in zip(self.scale_inv, snapshot.scale_inv):
            t.copy_(saved)
        self._ready = snapshot.ready

    def __deepcopy__(self, memo) -> "DelayedScalingStateOnUse":
        new = copy.copy(self)
        new.scale_inv = tuple(t.clone() for t in self.scale_inv)
        memo[id(self)] = new
        return new

    def __repr__(self) -> str:
        return f"DelayedScalingStateOnUse(device={self.device}, format={self.format}, ready={self._ready})"


@contextlib.contextmanager
def preserve_scaling_states(
    states: Union[DelayedScalingStateOnUse, Iterable[DelayedScalingStateOnUse]],
) -> Iterator[None]:
    """Run the block with ``states`` updating as usual, then put every scale and flag back to what it was on entry
    (also when the block raises). For evaluation that must not leave scales derived from its activations in a
    training step: eval runs FP8 with the state updating, then restores."""
    held = [states] if isinstance(states, DelayedScalingStateOnUse) else list(states)
    for state in held:
        if not isinstance(state, DelayedScalingStateOnUse):
            raise TypeError(f"preserve_scaling_states takes DelayedScalingStateOnUse objects, got {state!r}")
    snapshots = [state.snapshot() for state in held]
    try:
        yield
    finally:
        for state, snapshot in zip(held, snapshots):
            state.restore(snapshot)
