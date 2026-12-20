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
micro-batch) asks :func:`first_write_due` before each write. Only the first write
after :func:`begin_step` replaces the slice; the later ones accumulate into it. Such a
producer records its replacement with ``first_write=True``, which tells the consumer
that the slice may stay uncleared in a step of any number of micro-batches
(:func:`first_write_slices`). Without a consumer that calls :func:`begin_step`, no
write is ever due as a first write and the producer keeps accumulating.
"""

from typing import FrozenSet, Iterable, Set, Tuple

import torch

__all__ = [
    "record_overwrite",
    "first_write_due",
    "first_write_slices",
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
_ever_recorded = False
_step_begun = False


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
    was cleared or left for its producer to replace, and the first replacement recorded
    for this slice. A producer for which it is True may store its wgrad (beta=0) and then
    calls ``record_overwrite(main_grad, first_write=True)``; otherwise it accumulates.
    """
    return _step_begun and _key(main_grad) not in _written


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


def begin_step() -> FrozenSet[Slice]:
    """Rotate the producer log and return slices overwritten in the prior step."""
    global _written, _skipped, _previous, _first_write, _previous_first_write, _step_begun
    _previous = frozenset(_written)
    _previous_first_write = frozenset(_first_write)
    _written = set()
    _skipped = set()
    _first_write = set()
    _step_begun = True
    return _previous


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
