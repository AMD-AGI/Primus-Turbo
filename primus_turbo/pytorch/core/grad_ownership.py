###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Track gradient-buffer slices fully overwritten by a fused wgrad.

The beta=0 grouped-MXFP4 wgrad producer calls :func:`record_overwrite` only
after it has launched a full replacement of ``main_grad``.  Primus consumes
that exact ``(data_ptr, numel, dtype)`` identity on the following step to skip
the otherwise redundant clear of the same slice.

The consumer calls :func:`begin_step` once per iteration. Any slice it skips is
checked by :func:`validate_overwritten` before gradient communication, so a
missing producer fails instead of silently reducing stale gradients. A reset
that is abandoned without communication (for example, synthetic-warmup
cleanup) is safely discarded by the next :func:`begin_step`.

A producer that writes one ``main_grad`` several times per step (one wgrad per
micro-batch) asks :func:`first_write_stores` before each write. Only the first write
after :func:`begin_step` replaces the slice; the later ones accumulate into it, also
after a first write that added (its kernel could not store). Such a
producer records its replacement with ``first_write=True``, which tells the consumer
that the slice may stay uncleared in a step of any number of micro-batches
(:func:`first_write_slices`). Without a consumer that calls :func:`begin_step`, no
write is ever due as a first write and the producer keeps accumulating.

Such a producer can also run several micro-batches' wgrads as one: the contraction
then runs over all their rows, and ``main_grad`` is read and written once instead of
once per micro-batch. It hands every write to :func:`merge_writes`, which holds the
operands until the step's last write of that slice (the consumer says how many a step
has: ``begin_step(writes_per_step)``) or until enough are held, and the consumer calls
:func:`flush_held` with the slices of a gradient buffer before it reads that buffer.
"""

from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.dispatch._select import AutoKernelDispatcher

__all__ = [
    "record_overwrite",
    "first_write_due",
    "first_write_stores",
    "first_write_slices",
    "merge_writes",
    "flush_held",
    "note_skipped",
    "validate_overwritten",
    "begin_step",
    "was_enabled",
]

Slice = Tuple[int, int, torch.dtype]

_written: Set[Slice] = set()
_skipped: Set[Slice] = set()
_previous: FrozenSet[Slice] = frozenset()
# The slices of ``_written`` / ``_previous`` whose producer replaces them on the first
# write of a step only.
_first_write: Set[Slice] = set()
_previous_first_write: FrozenSet[Slice] = frozenset()
# The slices whose first write of the current step was allowed to store, whether it did or added.
_claimed: Set[Slice] = set()
_ever_recorded = False
_step_begun = False
# Writes each slice gets in the current step (the consumer's micro-batch count), and the
# writes held back for a merged one.
_writes_per_step = 1
_held: Dict[Slice, "_HeldWrites"] = {}


class _HeldWrites:
    """The writes of one slice in the current step: how many arrived, and those not yet run."""

    __slots__ = ("main_grad", "operands", "seen", "flush")

    def __init__(self):
        self.main_grad, self.operands, self.seen, self.flush = None, [], 0, None


def _key(main_grad: torch.Tensor) -> Slice:
    return (main_grad.data_ptr(), main_grad.numel(), main_grad.dtype)


def record_overwrite(main_grad: torch.Tensor, first_write: bool = False) -> None:
    """Log a slice fully replaced by a beta=0 wgrad epilogue.

    ``first_write``: the producer asked :func:`first_write_due` and accumulates into the
    slice for the rest of the step.
    """
    global _ever_recorded
    _ever_recorded = True
    key = _key(main_grad)
    _written.add(key)
    if first_write:
        _first_write.add(key)


def first_write_due(main_grad: torch.Tensor) -> bool:
    """Whether the next write of ``main_grad`` is the first one of the current step.

    True between the consumer's :func:`begin_step`, which says that every gradient buffer
    was cleared or left for its producer to replace, and the first write of this slice:
    a replacement recorded, or a write :func:`first_write_stores` allowed to store. A
    producer for which it is True may store its wgrad (beta=0) and then calls
    ``record_overwrite(main_grad, first_write=True)``; otherwise it accumulates.
    """
    key = _key(main_grad)
    return _step_begun and key not in _written and key not in _claimed


def first_write_stores(main_grad: torch.Tensor, allow_overwrite: bool) -> bool:
    """Whether a fused wgrad stores into ``main_grad`` (beta=0) instead of adding to it.

    Needs the caller's ``allow_overwrite``, an fp32 ``main_grad``,
    ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT=1``, no CUDA graph capture (the ownership
    record is a Python side effect a replay would not repeat) and :func:`first_write_due`:
    only the first write after the consumer's ``begin_step`` replaces ``main_grad``, so a
    step of several micro-batches still sums them.

    True claims that first write: ask right before the write, once. Whether the kernel
    then stores or adds, the later writes of the step add, so a store never replaces what
    an earlier micro-batch added.
    """
    stores = bool(
        allow_overwrite
        and main_grad.dtype == torch.float32
        and envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT
        and not AutoKernelDispatcher._is_graph_capturing()
        and first_write_due(main_grad)
    )
    if stores:
        _claimed.add(_key(main_grad))
    return stores


def note_skipped(slices: Iterable[Slice]) -> None:
    """Log slices the consumer left uncleared in the current iteration."""
    _skipped.update(slices)


def _raise_if_unwritten(unwritten: Set[Slice]) -> None:
    if not unwritten:
        return
    preview = sorted(unwritten, key=lambda entry: (entry[0], entry[1], str(entry[2])))[:4]
    raise RuntimeError(
        f"{len(unwritten)} gradient-buffer slice(s) were left unzeroed on the "
        "prediction that a beta=0 wgrad would overwrite them, but no overwrite "
        f"arrived: {preview}. The reduced gradient for those slices is stale. "
        "This means a wgrad producer stopped running or fell back to beta=1 mid-run."
    )


def validate_overwritten(slices: Iterable[Slice]) -> None:
    """Fail before communication if a relevant skipped slice remains stale."""
    relevant = _skipped.intersection(slices)
    _raise_if_unwritten(relevant - _written)


def begin_step(writes_per_step: int = 1) -> FrozenSet[Slice]:
    """Rotate the producer log and return slices overwritten in the prior step.

    ``writes_per_step``: how many writes each slice gets before the consumer reads it (the
    step's micro-batch count), for :func:`merge_writes`. Writes still held belong to a step
    that never read its buffers and are dropped with it.
    """
    global _written, _skipped, _previous, _first_write, _previous_first_write, _step_begun
    global _writes_per_step, _claimed
    _previous = frozenset(_written)
    _previous_first_write = frozenset(_first_write)
    _written = set()
    _skipped = set()
    _first_write = set()
    _claimed = set()
    _step_begun = True
    _held.clear()
    _writes_per_step = max(int(writes_per_step), 1)
    return _previous


def _storages(operands) -> Set[int]:
    return {t.data_ptr() for t in operands if isinstance(t, torch.Tensor) and t.numel()}


def merge_writes(
    main_grad: torch.Tensor,
    operands: Tuple[Any, ...],
    flush: Callable[[torch.Tensor, List[Tuple[Any, ...]]], Any],
    group: int,
) -> Optional[List[Tuple[Any, ...]]]:
    """Hand over one write of ``main_grad``; get back the writes to run now, or None.

    ``operands`` is what the producer's merged write needs of this micro-batch (tensors it
    may keep: detached, and not a buffer that is reused), ``flush(main_grad, [operands,
    ...])`` runs the write of a list of them, and ``group`` is the most it merges. The writes
    of one slice must take the same ``flush``: the last one's runs all that are held.

    Returns the held operands with these as the last when the write is due: this is the
    step's last write of the slice, or ``group`` are held. Otherwise the operands are kept
    and None is returned: the producer returns without writing, and whatever is still held
    when the consumer needs the buffer runs in :func:`flush_held`. Nothing is held without a
    consumer that announced more than one write per step.
    """
    if group <= 1 or _writes_per_step <= 1:
        return [operands]
    held = _held.setdefault(_key(main_grad), _HeldWrites())
    if _storages(operands) & {ptr for kept in held.operands for ptr in _storages(kept)}:
        raise RuntimeError(
            "a wgrad operand arrived in the storage of one still held for a merged write: its "
            "producer reuses that buffer, so the held values are gone. Turn the merged wgrad "
            "off (PRIMUS_TURBO_WGRAD_ACCUM_MERGE=0)."
        )
    held.main_grad, held.flush = main_grad, flush
    held.seen += 1
    held.operands.append(operands)
    if held.seen < _writes_per_step and len(held.operands) < group:
        return None
    due, held.operands = held.operands, []
    return due


def flush_held(slices: Optional[Iterable[Slice]] = None) -> None:
    """Run the writes still held, of ``slices`` or of every slice: the consumer is about to
    read those gradient buffers."""
    keys = list(_held) if slices is None else [key for key in slices if key in _held]
    for key in keys:
        held = _held[key]
        if held.operands:
            due, held.operands = held.operands, []
            held.flush(held.main_grad, due)


def first_write_slices() -> FrozenSet[Slice]:
    """The slices of the prior step whose producer replaced them on its first write only.

    Their producer accumulates every later write, so the consumer may leave them uncleared
    in a step of several micro-batches too. The other slices :func:`begin_step` returned
    are replaced by every write, which is only right with one write per step.
    """
    return _previous_first_write


def was_enabled() -> bool:
    """Return whether a beta=0 producer has recorded an overwrite."""
    return _ever_recorded
