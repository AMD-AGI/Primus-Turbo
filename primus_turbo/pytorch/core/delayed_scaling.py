###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Delayed tensorwise FP8 scaling: per-GEMM scale and amax state, and the recipe that updates it.

A dynamic tensorwise cast reads its input twice, once for the amax and once to cast. A delayed
cast reads it once: it multiplies by a scale kept from earlier steps and, in the same pass, raises
an amax buffer to the input's abs-max (``quantize_fp8(..., scale=, amax_out=)``). Once per
optimizer step, ``DelayedScaling.step()`` turns the recorded amaxes into the next scales.

Usage::

    recipe = DelayedScaling()
    config = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)
    linear = Float8Linear(1024, 1024, config=config, delayed_scaling=recipe)
    for batch in loader:
        loss = model(batch).sum()
        loss.backward()
        optimizer.step()
        recipe.step()

A framework with its own linear class makes the state itself::

    state = recipe.make_state(config, device)
    out = gemm_fp8(x, w, trans_b=True, config=config, scaling_state=state)

Semantics:
  - Each state holds a scale and an amax for the input, the weight and the output gradient.
  - The amax is a running max over every cast since the last ``step()``: gradient accumulation
    and activation-checkpoint recomputation fold into it, and the step uses their maximum.
    Scales only change in ``step()``, so a recomputed forward casts exactly as the first one did.
  - ``step()`` sets ``scale = fp8_max / max(amax, 1e-12)``, the dynamic cast's formula, so a
    delayed cast with a fresh amax is bit-identical to a dynamic one. An amax that is zero (the
    GEMM did not run) or not finite keeps the previous scale. It then resets the amaxes to +0.
  - Each operand casts dynamically, and records its amax, until a ``step()`` has turned a
    recorded amax into its scale, so every scale comes from real data: a GEMM that has not run,
    or ran on no rows, keeps casting dynamically. A ``step()`` that packs states (the first, and
    the first after states were made, registered or moved) waits for the device once and readies the
    operands it gave scales; other steps read that back without waiting, so their operands turn
    ready one ``step()`` later. Under ``torch.compile`` each change in readiness is a recompile:
    one, after the first step, when every GEMM runs from the start.
  - With ``refresh_interval=n`` the amaxes are recorded only in optimizer steps 0, n, 2n, ...
    (step 0 is the warm-up before the first ``step()``), and only the ``step()`` that ends such a
    step changes the scales. The other steps cast with the stored scales and skip the amax
    update in the cast. Under ``torch.compile`` the two kinds of step are two graphs; with
    the default ``n=1`` every step records and there is no second graph.
  - Each rank keeps its own amaxes, as dynamic scaling does, unless ``amax_reduction_group`` is
    given: then ``step()`` all-reduces them (max) over that group first, so the group shares scales.
    Every rank must then hold the same states, made, registered and moved alike: the first
    ``step()`` checks their number once, with one small all-reduce and a host synchronisation,
    and raises if it differs. A difference that appears later, such as a state registered or
    dropped on some ranks only, is not detected: the reduction then hangs or gives wrong scales.
    A state made, registered or moved between refreshes gets its first scales at the next step
    that records.
  - From the first ``step()`` the recipe keeps every state's scales and amaxes in one flat buffer
    each (per device), and the states' tensors are views into them, so a step is a handful of
    kernels however many GEMMs there are. A state made, registered or moved later is packed in
    at the next step.
  - A deep copy of a state, or of a model holding one (for EMA, a reference model or evaluation),
    belongs to no recipe: it casts dynamically, records nothing and adds no work to ``step()``.
    ``recipe.register(copy)`` makes a copy that trains delayed, and ``recipe.drop(module)``
    takes a model's states out of the recipe.
  - State tensors are plain attributes, not module buffers: ``state_dict`` does not save them (a
    resumed run warms up again: it casts dynamically until its first ``step()``, recompiles once,
    and is not bit-identical to an uninterrupted run) and DDP's buffer broadcast does not
    overwrite them. A pickled state (``torch.save`` of a whole model) comes back unregistered and
    casts dynamically.
  - ``reset()``, on a state or on the recipe, makes the operands cast dynamically again until the
    next step that records gives them scales. Call it after loading weights into a live model,
    whose weights would otherwise cast with the old weights' scales until then.
"""

import weakref
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingStrategy,
    float8_e4m3,
    float8_e5m2,
)

__all__ = ["DelayedScaling", "DelayedScalingState"]

# Matches AMAX_SCALE_EPS of the dynamic tensorwise cast, so the two give the same scale.
_AMAX_EPS = 1e-12
# float32 values per 16 bytes: one row of the recipe's flat buffers.
_SLOT = 4


def _stage_fp8_max(fmt: Format) -> Tuple[float, float, float]:
    """FP8 max of the input, weight and output-gradient casts for ``fmt``."""
    fwd = float8_e5m2 if fmt == Format.E5M2 else float8_e4m3
    bwd = float8_e4m3 if fmt == Format.E4M3 else float8_e5m2
    return (torch.finfo(fwd).max, torch.finfo(fwd).max, torch.finfo(bwd).max)


def _start_host_copy(t: torch.Tensor):
    """Start copying ``t`` to the host without waiting; ``_finish_host_copy`` gets the values."""
    if t.device.type == "meta":
        return None
    if t.device.type != "cuda":
        return t.clone(), None
    host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    with torch.cuda.device(t.device):
        host.copy_(t, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
    return host, event


def _finish_host_copy(pending) -> Optional[list]:
    if pending is None:
        return None
    host, event = pending
    if event is not None:
        event.synchronize()
    return host.tolist()


class _Schedule:
    """Whether the current optimizer step records amaxes; one per recipe, shared by its states.

    A plain bool attribute, so a compiled region specialises on it instead of branching on device.
    """

    def __init__(self):
        self.record = True


class DelayedScalingState:
    """Delayed-scaling state of one tensorwise FP8 GEMM, created by ``DelayedScaling.make_state``.

    ``scale`` and ``amax`` are ``(input, weight, output gradient)`` triples of 0-d float32
    tensors, and ``format`` is the config's FP8 format, which ``gemm_fp8`` checks. Each operand
    casts dynamically, and only records its amax, until a recipe ``step()`` has given it a scale
    from a recorded amax; ``ready`` is true once all three have one. From the first step the
    tensors are views into the recipe's flat buffers. A ``copy.deepcopy`` of a state (or of a
    model holding one) and an unpickled state belong to no recipe: they cast dynamically and record
    nothing until ``DelayedScaling.register`` makes them delayed.
    """

    def __init__(
        self,
        config: Float8QuantConfig,
        device: Optional[torch.device] = None,
        recipe: Optional["DelayedScaling"] = None,
    ):
        self.format = config.format
        self.fp8_max = _stage_fp8_max(config.format)
        self._ready = (False, False, False)
        self._registered = False
        self._recipe = weakref.ref(recipe) if recipe is not None else None
        self._schedule = recipe._schedule if recipe is not None else _Schedule()
        self._reset(torch.device(device) if device is not None else torch.device("cuda"))

    @property
    def ready(self) -> bool:
        """Whether all three operands cast with their stored scales."""
        return all(self._ready)

    @property
    def recording(self) -> bool:
        """Whether this step's casts record amaxes: an operand that is not ready always does, the
        others as the recipe's ``refresh_interval`` says. A state that belongs to no recipe never
        does."""
        return self._registered and (self._schedule.record or not all(self._ready))

    def _cast_args(self) -> tuple:
        """``(*scale, *amax, *ready)`` for ``gemm_fp8``; an operand that does not record this step
        gets None for its amax, and a state that belongs to no recipe gets dynamic casts."""
        if not self._registered:
            return (None,) * 6 + (False,) * 3
        record = self._schedule.record
        amax = tuple(a if record or not r else None for a, r in zip(self.amax, self._ready))
        return (*self.scale, *amax, *self._ready)

    def _reset(self, device: torch.device) -> None:
        self.scale = tuple(torch.ones((), dtype=torch.float32, device=device) for _ in range(3))
        self.amax = tuple(torch.zeros((), dtype=torch.float32, device=device) for _ in range(3))

    @property
    def device(self) -> torch.device:
        return self.scale[0].device

    def to(self, device: torch.device) -> "DelayedScalingState":
        """Move to ``device`` in place; from the meta device, start over as a new state."""
        device = torch.device(device)
        if device != self.device:
            if self.device.type == "meta":
                self._reset(device)
                self._ready = (False, False, False)
            else:
                self.scale = tuple(t.to(device) for t in self.scale)
                self.amax = tuple(t.to(device) for t in self.amax)
            recipe = self._recipe() if self._recipe is not None else None
            if recipe is not None:
                recipe._repack = True
        return self

    def reset(self) -> None:
        """Cast every operand dynamically again, recording its amax, until a ``step()`` gives it a
        new scale. Call it after loading weights into a live module: otherwise the weight casts
        with the old weight's scale until the next step that records."""
        for t in self.amax:
            t.zero_()
        self._ready = (False, False, False)
        recipe = self._recipe() if self._recipe is not None else None
        if recipe is not None:
            recipe._repack = True

    def _unregistered(self) -> dict:
        """This state's attributes for one that belongs to no recipe, with tensors of its own."""
        state = self.__dict__.copy()
        state["scale"] = tuple(t.clone() for t in self.scale)
        state["amax"] = tuple(torch.zeros_like(t) for t in self.amax)
        state.update(_recipe=None, _schedule=_Schedule(), _registered=False, _ready=(False, False, False))
        return state

    def __deepcopy__(self, memo) -> "DelayedScalingState":
        # Copies (EMA, reference or evaluation models) belong to no recipe: one that runs no
        # backward never turns ready, and with an amax reduction one kept on some ranks only
        # would hang the all-reduce.
        new = object.__new__(type(self))
        new.__dict__.update(self._unregistered())
        memo[id(self)] = new
        return new

    def __getstate__(self) -> dict:
        # The recipe is a weakref, which cannot be pickled.
        return self._unregistered()

    def __repr__(self) -> str:
        return f"DelayedScalingState(device={self.device}, format={self.format}, ready={self._ready})"


def _states_in(target) -> List[DelayedScalingState]:
    if isinstance(target, DelayedScalingState):
        return [target]
    if isinstance(target, torch.nn.Module):
        states = (getattr(m, "scaling_state", None) for m in target.modules())
        return [s for s in states if isinstance(s, DelayedScalingState)]
    raise TypeError(f"expected a DelayedScalingState or a torch.nn.Module, got {type(target).__name__}")


class DelayedScaling:
    """Delayed tensorwise FP8 scaling recipe: makes per-GEMM states and updates them together.

    Args:
        amax_reduction_group: if given, ``step()`` all-reduces (max) the amaxes over this process
            group before computing scales, so its ranks cast with the same scales. Every rank of
            the group must hold the same states, made, registered and moved alike in the same order;
            the first ``step()`` raises if their number differs. Default None: each rank keeps its
            own, as dynamic scaling does.
        refresh_interval: record amaxes only in optimizer steps 0, n, 2n, ... and keep the
            scales in between. Default 1: every step records and updates the scales.
    """

    def __init__(self, amax_reduction_group: Optional[dist.ProcessGroup] = None, refresh_interval: int = 1):
        if (
            isinstance(refresh_interval, bool)
            or not isinstance(refresh_interval, int)
            or refresh_interval < 1
        ):
            raise ValueError(f"refresh_interval must be an int >= 1, got {refresh_interval!r}")
        self.amax_reduction_group = amax_reduction_group
        self.refresh_interval = refresh_interval
        self._schedule = _Schedule()
        self._num_steps = 0
        self._states: List[weakref.ref] = []
        # (scale, amax, fp8_max) flat buffers per device; the states' tensors are views into them.
        self._buffers: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._repack = False
        # States with an operand that is not ready: (state, buffer index, first row).
        self._waiting: List[Tuple[weakref.ref, int, int]] = []
        # Host copies, per buffer, of which amaxes the last update turned into scales.
        self._ready_poll: Optional[list] = None
        # Whether a step has checked that the ranks of amax_reduction_group hold as many states.
        self._group_checked = False

    def make_state(
        self, config: Float8QuantConfig, device: Optional[torch.device] = None
    ) -> DelayedScalingState:
        """A new state for one GEMM with ``config``, updated by this recipe's ``step()``."""
        if config.strategy != ScalingStrategy.DELAYED:
            raise ValueError(f"make_state needs a ScalingStrategy.DELAYED config, got {config.strategy}")
        state = DelayedScalingState(config, device, recipe=self)
        self._register(state)
        return state

    def _register(self, state: DelayedScalingState) -> None:
        state._recipe = weakref.ref(self)
        state._schedule = self._schedule
        state._registered = True
        self._states.append(weakref.ref(state))
        self._repack = True

    def register(self, target) -> None:
        """Make a state, or every state a module holds (``Float8Linear.scaling_state``), delayed
        with this recipe: for a deep copy of a model that trains, or an unpickled one. They cast
        dynamically until the next step gives them scales. A state of another recipe raises."""
        for state in _states_in(target):
            if state._registered and state._recipe is not None and state._recipe() is self:
                continue
            if state._registered:
                raise ValueError("the state belongs to another DelayedScaling; drop() it there first")
            state.reset()
            self._register(state)

    def drop(self, target) -> None:
        """Remove a state, or every state a module holds, from this recipe: they cast dynamically
        from then on and record nothing, as a deep copy does."""
        dropped = [
            s for s in _states_in(target) if s._registered and s._recipe is not None and s._recipe() is self
        ]
        ids = {id(s) for s in dropped}
        self._states = [r for r in self._states if r() is not None and id(r()) not in ids]
        self._waiting = [w for w in self._waiting if w[0]() is not None and id(w[0]()) not in ids]
        for s in dropped:
            s.__dict__.update(s._unregistered())
        self._repack = True

    def reset(self) -> None:
        """``reset()`` every state, e.g. after loading a checkpoint into a live model."""
        for s in self.states():
            s.reset()

    def states(self) -> List[DelayedScalingState]:
        """The live states, in the order they were made."""
        live = [s for s in (r() for r in self._states) if s is not None]
        if len(live) != len(self._states):
            self._states = [weakref.ref(s) for s in live]
        return live

    def _pack(self) -> None:
        """Copy every state into flat per-device buffers and make its tensors views of them.

        One update over a flat buffer costs a handful of launches, where one per state's tensor
        would cost thousands for a large model. Runs at the first step and after a state is made,
        registered, dropped or moved; the views keep the states' values.

        Each value takes a 16-byte row, so every view starts 16-byte aligned. Inductor assumes
        the outputs of an op that takes an unaligned input are unaligned too, which would carry
        from the casts through the GEMM outputs and slow down every kernel that reads them.
        """
        by_device = {}
        for s in self.states():
            by_device.setdefault(s.device, []).append(s)
        self._buffers = []
        self._waiting = []
        for device in sorted(by_device, key=str):
            group = by_device[device]
            rows = 3 * len(group)
            scale = torch.zeros(rows, _SLOT, dtype=torch.float32, device=device)
            amax = torch.zeros(rows, _SLOT, dtype=torch.float32, device=device)
            scale[:, 0] = torch.stack([t for s in group for t in s.scale])
            amax[:, 0] = torch.stack([t for s in group for t in s.amax])
            fp8_max = torch.tensor(
                [m for s in group for m in s.fp8_max], dtype=torch.float32, device=device
            ).unsqueeze(1)
            for i, s in enumerate(group):
                old_scale = s.scale
                s.scale = tuple(scale[3 * i + j, 0] for j in range(3))
                s.amax = tuple(amax[3 * i + j, 0] for j in range(3))
                # A backward that saved an old scale must still see an in-place change: it would
                # otherwise record its amax into a buffer the state no longer reads.
                for t in old_scale:
                    t.add_(0)
                if not all(s._ready):
                    self._waiting.append((weakref.ref(s), len(self._buffers), 3 * i))
            self._buffers.append((scale, amax, fp8_max))
        self._repack = False

    def _check_group_layout(self, group: dist.ProcessGroup) -> None:
        """Raise unless every rank of ``group`` has as many states on as many devices, so that
        their all-reduces match. Done once, in the first step that finds states on any rank; the
        decision comes from the reduced counts, so every rank stops checking at the same step."""
        rows = sum(amax.shape[0] for _, amax, _ in self._buffers)
        if self._buffers:
            device = self._buffers[0][1].device
        elif torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device("cpu")
        counts = torch.tensor([rows, -rows, len(self._buffers), -len(self._buffers)], device=device)
        dist.all_reduce(counts, op=dist.ReduceOp.MAX, group=group)
        most_rows, fewest_rows, most_devices, fewest_devices = counts.tolist()
        if (most_rows, most_devices) != (-fewest_rows, -fewest_devices):
            raise RuntimeError(
                "DelayedScaling: the ranks of amax_reduction_group hold different states "
                f"({-fewest_rows // 3} to {most_rows // 3} states on {-fewest_devices} to "
                f"{most_devices} devices); make, register and move states alike on every rank"
            )
        self._group_checked = most_rows > 0

    def _update(self) -> None:
        group = self.amax_reduction_group
        if group is not None and not self._group_checked:
            self._check_group_layout(group)
        pending = []
        for scale, amax, fp8_max in self._buffers:
            if group is not None:
                dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=group)
            usable = torch.isfinite(amax) & (amax > 0)
            new_scale = fp8_max / torch.clamp_min(amax, _AMAX_EPS)
            scale.copy_(torch.where(usable, new_scale, scale))
            amax.zero_()
            if self._waiting:
                pending.append(_start_host_copy(usable[:, 0]))
        if pending:
            self._ready_poll = pending

    def _read_ready(self) -> None:
        """Ready each waiting operand whose amax the last update turned into a scale."""
        if self._ready_poll is None:
            return
        masks = [_finish_host_copy(p) for p in self._ready_poll]
        self._ready_poll = None
        waiting = []
        for ref, buffer, row in self._waiting:
            s = ref()
            if s is None:
                continue
            mask = masks[buffer]
            if mask is not None:
                s._ready = tuple(r or mask[row + j] for j, r in enumerate(s._ready))
            if not all(s._ready):
                waiting.append((ref, buffer, row))
        self._waiting = waiting

    @torch.no_grad()
    def step(self) -> None:
        """Turn the amaxes recorded since the last call into scales, then reset them to +0.

        Call once per optimizer step, after the last backward that should count toward it and
        before the next forward. Launches a few small kernels; after a step that did not record
        (``refresh_interval``), none unless a state was added. It waits for the device only in a
        step that packs states and, with ``amax_reduction_group``, in the first step.
        """
        self._read_ready()
        packed = self._repack
        # New states recorded their amaxes (they were not ready), so a step that packs updates even
        # if it does not record. With a reduction it waits for a step that records instead: every
        # rank must all-reduce at the same steps, and a pack can happen on one rank only (a copy
        # registered and dropped there).
        update = self._schedule.record or (packed and self.amax_reduction_group is None)
        if packed:
            self._pack()
        if update:
            self._update()
        if packed:
            self._read_ready()
        self._num_steps += 1
        self._schedule.record = self._num_steps % self.refresh_interval == 0
