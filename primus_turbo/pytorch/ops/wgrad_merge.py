###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The operands of several micro-batches' expert wgrads as the operands of one.

A fused expert wgrad contracts each expert's rows of one micro-batch and adds the result into
``main_grad``. Over k micro-batches that reads and writes ``main_grad`` k times. The same sum
comes out of one GEMM whose expert g contracts its rows of all k micro-batches, once they sit
next to each other: this module builds those operands (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``,
``core.grad_ownership.merge_writes``).

Every operand is a run of units along one axis, each micro-batch's units grouped by expert in
expert order without gaps: rows of a BF16 ``[M, K]`` activation or gradient, or 16-column blocks
of gfx1250's MXFP8 column copies (128-column groups of their packed scales). The merged operand
keeps expert order, and within an expert the micro-batch order. Everything is computed on the
device: no length is read back, so merging never waits for the GPU. Where the units go is worked
out once for the operands that share their group lengths (an expert MLP's two wgrads), and one
kernel launch per operand and micro-batch moves them.
"""

from typing import Callable, List, Sequence, Tuple

import torch

import primus_turbo.common.envs as envs

__all__ = ["merge_group", "merge_grouped_rows", "merge_mx_columns", "merge_padded_rows"]

# gfx1250's MX GEMMs may read one K step past an operand whose K ends in a half step (see
# ``_tail_safe`` in flydsl/gemm/gfx1250/gemm_mxfp8_kernel.py); its quantizers allocate the same.
_MX_STORAGE_SLACK = 4096

# The last plan and what it was made for: an expert MLP's wgrads are merged one after the other over
# the same group lengths. The tensors are kept so that their addresses stay theirs.
_last_plan = None


def merge_group() -> int:
    """The most micro-batches merged into one wgrad (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``; 1: no merging)."""
    return max(envs.PRIMUS_TURBO_WGRAD_ACCUM_MERGE, 1)


class _Plan:
    """Where the units of k micro-batches go in the merged operand.

    ``lens`` / ``starts`` ``[k, G]``: every micro-batch's units per expert and where they start (the
    experts follow each other without gaps); ``sizes``: the units each micro-batch's operand holds.
    Unit u of expert g in micro-batch i goes to ``u + shifts[i, g]``, behind g's units of the earlier
    micro-batches, and a unit behind the micro-batch's last expert (``shifts[i, G]``) goes behind the
    merged experts. ``ends [k, G]`` tells a unit's expert: the number of ends at or before it.
    """

    def __init__(self, lens: torch.Tensor, starts: torch.Tensor, sizes: Sequence[int]):
        k, groups = lens.shape
        self.sizes = tuple(sizes)
        self.lens = lens.sum(0)
        self.offs = lens.new_zeros(groups + 1)
        self.offs[1:] = self.lens.cumsum(0)
        self.ends = starts + lens
        self.shifts = lens.new_empty(k, groups + 1)
        self.shifts[:, :groups] = self.offs[:groups] + (lens.cumsum(0) - lens) - starts
        spare = self.offs[groups]
        for i in range(k):
            self.shifts[i, groups] = spare - self.ends[i, -1]
            spare = spare + (sizes[i] - self.ends[i, -1])

    @classmethod
    def of_rows(cls, lens: torch.Tensor, sizes: Sequence[int]) -> "_Plan":
        """``_Plan(lens, lens.cumsum(1) - lens, sizes)``: on the GPU from one launch."""
        from primus_turbo.triton.grouped_gemm.grouped_gemm_wgrad_merge_kernel import (
            ROWS_PLAN_MAX_K,
            build_rows_plan,
        )

        if not (lens.is_cuda and lens.dtype == torch.int64 and lens.shape[0] <= ROWS_PLAN_MAX_K):
            return cls(lens, lens.cumsum(1) - lens, sizes)
        plan = object.__new__(cls)
        plan.sizes = tuple(sizes)
        plan.lens, plan.offs, plan.ends, plan.shifts = build_rows_plan(lens.contiguous(), plan.sizes)
        return plan

    def finer(self, by: int) -> "_Plan":
        """The plan of the same units cut into ``by`` equal pieces each."""
        plan = object.__new__(_Plan)
        plan.sizes = tuple(size * by for size in self.sizes)
        plan.lens, plan.offs, plan.ends, plan.shifts = (
            self.lens * by,
            self.offs * by,
            self.ends * by,
            self.shifts * by,
        )
        return plan

    def destinations(self) -> List[torch.Tensor]:
        """The place of every unit of every micro-batch (int64 ``[sizes[i]]``)."""
        dests = []
        for i, size in enumerate(self.sizes):
            unit = torch.arange(size, device=self.ends.device)
            dests.append(unit + self.shifts[i][torch.searchsorted(self.ends[i], unit, right=True)])
        return dests


def _shared_plan(tensors: Sequence[torch.Tensor], sizes: Tuple[int, ...], build: Callable):
    """``build()``, or the last plan when it was made for these length tensors and operand sizes."""
    global _last_plan
    key = (tuple((t.data_ptr(), t.numel(), t._version) for t in tensors), sizes)
    if _last_plan is None or _last_plan[0] != key:
        _last_plan = (key, tuple(tensors), build())
    return _last_plan[2]


def _words(t: torch.Tensor, shape: Tuple[int, ...]):
    """``t`` as int64 words ``[*shape, words]``, or None where it cannot be viewed so."""
    if not t.is_cuda or not t.is_contiguous():
        return None
    try:
        return t.view(torch.uint8).view(*shape, -1).view(torch.int64)
    except RuntimeError:  # the unit is no whole number of words, or the view starts inside one
        return None


def _merge_units(
    parts: Sequence[torch.Tensor], plan: _Plan, rows: int, unit: int, slack: int = 0
) -> torch.Tensor:
    """``parts[i]`` as ``[rows, sizes[i], unit bytes]`` -> uint8 ``[rows, sum(sizes), unit]`` with every unit at
    its place of ``plan``, in a buffer with ``slack`` bytes behind it."""
    total = sum(plan.sizes)
    out = torch.empty(rows * total * unit + slack, dtype=torch.uint8, device=parts[0].device)
    merged = out[: rows * total * unit].view(rows, total, unit)
    words = [_words(part, (rows, size)) for part, size in zip(parts, plan.sizes)]
    if unit % 8 == 0 and all(w is not None for w in words):
        from primus_turbo.triton.grouped_gemm.grouped_gemm_wgrad_merge_kernel import (
            merge_units,
        )

        target = merged.view(torch.int64)
        for i, source in enumerate(words):
            merge_units(target, source, plan.ends[i], plan.shifts[i])
        return merged
    for dest, part in zip(plan.destinations(), parts):
        merged.index_copy_(1, dest, part.contiguous().view(torch.uint8).view(rows, -1, unit))
    return merged


def merge_grouped_rows(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M_i, K], grad_out [M_i, N], group_lens [G]), ...]`` (each expert's rows behind the one
    before) -> ``(a, grad_out, group_lens, group_offs)`` of all the micro-batches' rows, each expert's
    next to each other."""
    sizes = tuple(s[0].shape[0] for s in sets)

    def build():
        return _Plan.of_rows(torch.stack([s[2] for s in sets]), sizes)

    plan = _shared_plan([s[2] for s in sets], sizes, build)
    merged = []
    for which in (0, 1):
        first = sets[0][which]
        out = _merge_units([s[which] for s in sets], plan, 1, first.shape[1] * first.element_size())
        merged.append(out.view(first.dtype).view(sum(sizes), first.shape[1]))
    return merged[0], merged[1], plan.lens, plan.offs


def merge_padded_rows(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], pad: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M_i, K], grad_out [M_i, N], group_offs [G + 1], group_lens [G]), ...]`` in a padded pool layout
    (expert g's rows from ``group_offs[g]``, then fewer than ``pad`` rows outside its contraction up to
    ``group_offs[g + 1]``, and ``M_i = group_offs[G]``) -> ``(a, grad_out, group_lens, group_offs)`` of all the
    micro-batches' contracted rows, each expert's next to each other, without the padding."""
    sizes = tuple(s[0].shape[0] for s in sets)
    total = sum(sizes)

    def build():
        starts = torch.stack([s[2][:-1] for s in sets])
        counts = torch.stack([s[3] for s in sets])
        k, groups = counts.shape
        lens = counts.sum(0)
        offs = lens.new_zeros(groups + 1)
        offs[1:] = lens.cumsum(0)
        ends = starts + counts
        # the units alternate between an expert's rows and the padding behind them (2G - 1 bounds); the padding
        # runs (the odd ones) are not moved, and would go to a scratch run of `pad` rows behind the merged ones
        bounds = torch.cat(
            [torch.stack([ends[:, :-1], starts[:, 1:]], dim=2).reshape(k, -1), ends[:, -1:]], dim=1
        )
        shifts = lens.new_empty(k, 2 * groups)
        shifts[:, 0::2] = offs[:-1] + (counts.cumsum(0) - counts) - starts
        shifts[:, 1::2] = total - ends
        return lens, offs, bounds.contiguous(), shifts.contiguous()

    lens, offs, bounds, shifts = _shared_plan([s[2] for s in sets] + [s[3] for s in sets], sizes, build)
    merged = []
    for which in (0, 1):
        first = sets[0][which]
        unit = first.shape[1] * first.element_size()
        out = torch.empty((total + pad) * unit, dtype=torch.uint8, device=first.device)
        target = out.view(1, total + pad, unit)
        words = [_words(s[which], (1, size)) for s, size in zip(sets, sizes)]
        if unit % 8 == 0 and all(w is not None for w in words):
            from primus_turbo.triton.grouped_gemm.grouped_gemm_wgrad_merge_kernel import (
                merge_units,
            )

            for i, source in enumerate(words):
                merge_units(target.view(torch.int64), source, bounds[i], shifts[i], skip_odd=True)
        else:
            for i, (s, size) in enumerate(zip(sets, sizes)):
                row = torch.arange(size, device=first.device)
                dest = row + shifts[i][torch.searchsorted(bounds[i], row, right=True)]
                target.index_copy_(1, dest, s[which].contiguous().view(torch.uint8).view(1, size, unit))
        merged.append(out.view(first.dtype).view(total + pad, first.shape[1])[:total])
    return merged[0], merged[1], lens, offs


def merge_mx_columns(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M, T_i], a_scale, b [N, T_i], b_scale, group_offs [G + 1]), ...]`` in gfx1250's MX GEMM layout
    (16x16 blocks of codes, scales packed ``[rows / 32, T_i / 128, 32, 4]``, each expert's columns padded to
    128, ``group_offs`` from 0) -> ``(a, a_scale, b, b_scale, group_lens, group_offs)`` over all the
    micro-batches' columns, each expert's 128-padded runs next to each other."""
    sizes = tuple(s[0].shape[1] // 128 for s in sets)

    def build():
        offs = torch.stack([s[4] for s in sets]) // 128
        # the experts' runs follow each other from column 0: the rows plan (one launch) of their lengths
        groups = _Plan.of_rows(offs[:, 1:] - offs[:, :-1], sizes)
        return groups, groups.finer(8), groups.lens * 128, groups.offs * 128

    # the scales' plan, in 128-column groups, and the codes', in blocks of 16 columns
    groups, blocks, group_lens, group_offs = _shared_plan([s[4] for s in sets], sizes, build)
    merged = []
    for which in range(4):
        first = sets[0][which]
        parts = [s[which] for s in sets]
        if which in (1, 3):  # packed scales: 128 bytes per (32 rows, 128 columns)
            out = _merge_units(parts, groups, first.shape[0], 128)
            merged.append(out.view(first.shape[0], -1, 32, 4).view(first.dtype))
        else:  # codes: 256 bytes per 16 x 16 block
            assert first.shape[0] % 16 == 0, "MX codes come in whole 16-row blocks"
            out = _merge_units(parts, blocks, first.shape[0] // 16, 256, _MX_STORAGE_SLACK)
            merged.append(out.view(first.shape[0], -1).view(first.dtype))
    return merged[0], merged[1], merged[2], merged[3], group_lens, group_offs
