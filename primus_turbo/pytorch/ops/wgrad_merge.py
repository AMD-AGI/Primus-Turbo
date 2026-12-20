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
out once for the operands that share their group lengths (an expert MLP's two wgrads).
"""

from typing import Callable, List, Sequence, Tuple

import torch

import primus_turbo.common.envs as envs

__all__ = ["merge_group", "merge_destinations", "merge_grouped_rows", "merge_mx_columns"]

# gfx1250's MX GEMMs may read one K step past an operand whose K ends in a half step (see
# ``_tail_safe`` in flydsl/gemm/gfx1250/gemm_mxfp8_kernel.py); its quantizers allocate the same.
_MX_STORAGE_SLACK = 4096

# The last plan (where every unit goes) and what it was made for: an expert MLP's wgrads are merged
# one after the other over the same group lengths. The tensors are kept so that their addresses stay
# theirs.
_last_plan = None


def _shared_plan(tensors: Sequence[torch.Tensor], sizes: Tuple[int, ...], build: Callable):
    """``build()``, or the last plan when it was made for these length tensors and operand sizes."""
    global _last_plan
    key = (tuple((t.data_ptr(), t.numel(), t._version) for t in tensors), sizes)
    if _last_plan is None or _last_plan[0] != key:
        _last_plan = (key, tuple(tensors), build())
    return _last_plan[2]


def merge_group() -> int:
    """The most micro-batches merged into one wgrad (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``; 1: no merging)."""
    return max(int(envs.PRIMUS_TURBO_WGRAD_ACCUM_MERGE), 1)


def merge_destinations(
    lens: torch.Tensor, starts: torch.Tensor, sizes: Sequence[int]
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Where each micro-batch's units go in the merged operand.

    ``lens`` / ``starts`` ``[k, G]``: every micro-batch's units per expert and where they start (the
    experts follow each other without gaps); ``sizes``: the units each micro-batch's operand holds.
    Returns the destination of every unit of every micro-batch (int64 ``[sizes[i]]``) and the merged
    offsets ``[G + 1]``. Units behind a micro-batch's last expert go behind the merged experts.
    """
    k, groups = lens.shape
    merged_offs = lens.new_zeros(groups + 1)
    merged_offs[1:] = lens.sum(0).cumsum(0)
    ends = starts + lens
    # unit u of expert g in micro-batch i goes to u + shifts[i, g]: behind g's units of the earlier
    # micro-batches; shifts[i, G] is for the units behind the last expert
    shifts = lens.new_empty(k, groups + 1)
    shifts[:, :groups] = merged_offs[:groups] + (lens.cumsum(0) - lens) - starts
    spare = merged_offs[groups]
    dests = []
    for i in range(k):
        shifts[i, groups] = spare - ends[i, -1]
        spare = spare + (sizes[i] - ends[i, -1])
        unit = torch.arange(sizes[i], device=lens.device)
        dests.append(unit + shifts[i][torch.searchsorted(ends[i], unit, right=True)])
    return dests, merged_offs


def merge_grouped_rows(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M_i, K], grad_out [M_i, N], group_lens [G]), ...]`` (each expert's rows behind the one
    before) -> ``(a, grad_out, group_lens, group_offs)`` of all the micro-batches' rows, each expert's
    next to each other."""
    sizes = tuple(s[0].shape[0] for s in sets)

    def plan():
        lens = torch.stack([s[2] for s in sets])
        return (*merge_destinations(lens, lens.cumsum(1) - lens, sizes), lens.sum(0))

    dests, offs, lens = _shared_plan([s[2] for s in sets], sizes, plan)
    merged = []
    for which in (0, 1):
        out = sets[0][which].new_empty(sum(sizes), sets[0][which].shape[1])
        for dest, operands in zip(dests, sets):
            out.index_copy_(0, dest, operands[which])
        merged.append(out)
    return merged[0], merged[1], lens, offs


def _sources(dests: Sequence[torch.Tensor]) -> torch.Tensor:
    """The unit of the concatenated micro-batches that sits at each place of the merged operand."""
    source = torch.empty(sum(d.numel() for d in dests), dtype=torch.int64, device=dests[0].device)
    base = 0
    for dest in dests:
        source[dest] = torch.arange(base, base + dest.numel(), device=source.device)
        base += dest.numel()
    return source


def _merge_units(parts: Sequence[torch.Tensor], source: torch.Tensor, unit: int, slack: int) -> torch.Tensor:
    """``parts[i] [R, U_i, unit bytes]`` (uint8 views) with the concatenated unit ``source[u]`` at ``u``."""
    rows, total = parts[0].shape[0], source.numel()
    out = torch.empty(rows * total * unit + slack, dtype=torch.uint8, device=source.device)
    merged = out[: rows * total * unit].view(rows, total, unit)
    torch.index_select(torch.cat(tuple(parts), dim=1), 1, source, out=merged)
    return merged


def merge_mx_columns(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M, T_i], a_scale, b [N, T_i], b_scale, group_offs [G + 1]), ...]`` in gfx1250's MX GEMM layout
    (16x16 blocks of codes, scales packed ``[rows / 32, T_i / 128, 32, 4]``, each expert's columns padded to
    128) -> ``(a, a_scale, b, b_scale, group_lens, group_offs)`` over all the micro-batches' columns, each
    expert's 128-padded runs next to each other."""
    sizes = tuple(s[0].shape[1] // 128 for s in sets)

    def plan():
        offs = torch.stack([s[4] for s in sets]) // 128
        groups, merged_offs = merge_destinations(offs[:, 1:] - offs[:, :-1], offs[:, :-1], sizes)
        # a 128-column group is 8 blocks of 16 columns
        block = torch.arange(8, device=offs.device)
        blocks = [(dest[:, None] * 8 + block).reshape(-1) for dest in groups]
        merged_offs = merged_offs * 128
        return _sources(blocks), _sources(groups), merged_offs[1:] - merged_offs[:-1], merged_offs

    blocks, groups, group_lens, group_offs = _shared_plan([s[4] for s in sets], sizes, plan)
    merged = []
    for which in range(4):
        first = sets[0][which]
        if which in (1, 3):  # packed scales: 128 bytes per (32 rows, 128 columns)
            parts = [s[which].view(torch.uint8).view(first.shape[0], -1, 128) for s in sets]
            merged.append(
                _merge_units(parts, groups, 128, 0).view(first.shape[0], -1, 32, 4).view(first.dtype)
            )
        else:  # codes: 256 bytes per 16 x 16 block
            assert first.shape[0] % 16 == 0, "MX codes come in whole 16-row blocks"
            parts = [s[which].view(torch.uint8).view(first.shape[0] // 16, -1, 256) for s in sets]
            out = _merge_units(parts, blocks, 256, _MX_STORAGE_SLACK)
            merged.append(out.view(first.shape[0], -1).view(first.dtype))
    return merged[0], merged[1], merged[2], merged[3], group_lens, group_offs
