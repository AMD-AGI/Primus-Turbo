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
expert order: rows of a BF16 ``[M, K]`` activation or gradient, or 16-column blocks of gfx1250's
MXFP8 column copies (128-column groups of their packed scales). The merged operand keeps expert
order, and within an expert the micro-batch order. Everything is computed on the device: no
length is read back, so merging never waits for the GPU.
"""

from typing import List, Sequence, Tuple

import torch

import primus_turbo.common.envs as envs

__all__ = ["merge_group", "merge_destinations", "merge_grouped_rows", "merge_mx_columns"]

# gfx1250's MX GEMMs may read one K step past an operand whose K ends in a half step (see
# ``_tail_safe`` in flydsl/gemm/gfx1250/gemm_mxfp8_kernel.py); its quantizers allocate the same.
_MX_STORAGE_SLACK = 4096


def merge_group() -> int:
    """The most micro-batches merged into one wgrad (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``; 1: no merging)."""
    return max(int(envs.PRIMUS_TURBO_WGRAD_ACCUM_MERGE), 1)


def merge_destinations(
    lens: torch.Tensor, starts: torch.Tensor, sizes: Sequence[int]
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Where each micro-batch's units go in the merged operand.

    ``lens`` / ``starts`` ``[k, G]``: every micro-batch's units per expert and where they start (the
    experts follow each other; padding may sit between them and behind the last); ``sizes``: the
    units each micro-batch's operand holds. Returns the destination of every unit of every
    micro-batch (int64 ``[sizes[i]]``) and the merged offsets ``[G + 1]``. The units of no expert go
    behind the merged experts.
    """
    k, groups = lens.shape
    merged_offs = lens.new_zeros(groups + 1)
    merged_offs[1:] = lens.sum(0).cumsum(0)
    # unit u of expert g in micro-batch i goes to u + shifts[i, g]: behind g's units of the earlier ones
    shifts = merged_offs[:-1] + (lens.cumsum(0) - lens) - starts
    ends = starts + lens
    spare = merged_offs[groups:]  # [1]: where the next unit of no expert goes
    dests = []
    for i in range(k):
        unit = torch.arange(sizes[i], device=lens.device)
        expert = torch.searchsorted(ends[i], unit, right=True).clamp_(max=groups - 1)
        used = (unit >= starts[i][expert]) & (unit < ends[i][expert])
        unused = ~used
        dests.append(torch.where(used, unit + shifts[i][expert], spare + unused.cumsum(0) - 1))
        spare = spare + unused.sum()
    return dests, merged_offs


def merge_grouped_rows(
    sets: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[(a [M_i, K], grad_out [M_i, N], group_lens [G], group_offs [G + 1]), ...]`` -> ``(a, grad_out,
    group_lens, group_offs)`` of all the micro-batches' rows, each expert's next to each other."""
    lens = torch.stack([s[2] for s in sets])
    starts = torch.stack([s[3][: lens.shape[1]] for s in sets])
    dests, offs = merge_destinations(lens, starts, [s[0].shape[0] for s in sets])
    rows = sum(s[0].shape[0] for s in sets)
    merged = []
    for which in (0, 1):
        out = sets[0][which].new_empty(rows, sets[0][which].shape[1])
        for dest, operands in zip(dests, sets):
            out.index_copy_(0, dest, operands[which])
        merged.append(out)
    return merged[0], merged[1], lens.sum(0), offs


def _merge_units(parts: Sequence[torch.Tensor], dests: Sequence[torch.Tensor], unit: int, slack: int):
    """``parts[i] [R, U_i, unit bytes]`` (uint8 views) with unit u of part i at ``dests[i][u]`` of the result."""
    total = sum(p.shape[1] for p in parts)
    source = torch.empty(total, dtype=torch.int64, device=parts[0].device)
    base = 0
    for part, dest in zip(parts, dests):
        source[dest] = torch.arange(base, base + part.shape[1], device=source.device)
        base += part.shape[1]
    rows = parts[0].shape[0]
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
    offs = torch.stack([s[4] for s in sets])
    lens, offs = offs[:, 1:] - offs[:, :-1], offs[:, :-1]
    merged = []
    merged_offs = None
    for which, step, unit in ((0, 16, 256), (1, 128, 128), (2, 16, 256), (3, 128, 128)):
        first = sets[0][which]
        scale = which in (1, 3)
        assert scale or first.shape[0] % 16 == 0, "MX codes come in whole 16-row blocks"
        rows = first.shape[0] if scale else first.shape[0] // 16
        parts = [s[which].view(torch.uint8).view(rows, -1, unit) for s in sets]
        dests, o = merge_destinations(lens // step, offs // step, [p.shape[1] for p in parts])
        out = _merge_units(parts, dests, unit, 0 if scale else _MX_STORAGE_SLACK)
        if scale:
            merged.append(out.view(rows, -1, 32, 4).view(first.dtype))
        else:
            merged.append(out.view(first.shape[0], -1).view(first.dtype))
            merged_offs = o * step
    group_lens = merged_offs[1:] - merged_offs[:-1]
    return merged[0], merged[1], merged[2], merged[3], group_lens, merged_offs
