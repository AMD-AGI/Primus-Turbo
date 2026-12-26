###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""The entries of grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl: checks, the table of tiles, compilation and launch. See ``contract`` in
the manifest."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .kernel import BLOCK_K, BLOCK_M, build_launch
from .supports import fits

_NAMES = ("a", "b", "group_offs", "out")
_ELEMENT = {torch.bfloat16: fx.BFloat16, torch.float16: fx.Float16}

_COMPILED: dict = {}  # (static shape, dtype, cap_cu, GPU) -> compiled launcher


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def _check(a, b, group_offs, out):
    if a.dim() != 2 or b.dim() != 3 or a.shape[1] != b.shape[1]:
        raise ValueError(f"a is [m, k] and b [g, k, n], got {tuple(a.shape)} and {tuple(b.shape)}")
    (m, k), (g, _, n) = a.shape, b.shape
    if a.dtype not in _ELEMENT or b.dtype != a.dtype or out.dtype != a.dtype:
        raise ValueError(f"all bfloat16 or all float16, got {a.dtype}, {b.dtype} and {out.dtype}")
    if min(g, n) < 1 or k < 2 * BLOCK_K or not fits(n, k):
        raise ValueError(
            f"g and n are at least 1, n is even, k is a multiple of 64 from 128 up, and one group's b is below 2 GiB, got "
            f"g={g}, n={n}, k={k}"
        )
    if group_offs.dtype != torch.int64 or tuple(group_offs.shape) != (g + 1,):
        raise ValueError(f"group_offs is int64 [{g + 1}], got {group_offs.dtype} {tuple(group_offs.shape)}")
    if tuple(out.shape) != (m, n):
        raise ValueError(f"out is [{m}, {n}], got {tuple(out.shape)}")
    tensors = (a, b, group_offs, out)
    cur = torch.cuda.current_device()
    for name, t in zip(_NAMES, tensors):
        if t.get_device() != cur or not t.is_contiguous():
            raise ValueError(f"every tensor is contiguous and on the current device cuda:{cur}, not {name}")
    if (a.data_ptr() | b.data_ptr()) % 4:
        raise ValueError("a and b are aligned to 4 bytes")
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl runs on gfx950 only")


def tile_table(group_offs, block_m, tiles):
    """int32 [tiles, 3], (group, first row, rows) of every row block, made on the GPU. A block has rows of one
    group only; ``tiles`` is an upper bound from the shape, and the blocks past the last have no rows."""
    lens = group_offs[1:] - group_offs[:-1]
    blocks = (lens + (block_m - 1)) // block_m
    first = torch.cumsum(blocks, 0) - blocks
    total = first[-1] + blocks[-1]
    index = torch.arange(tiles, device=lens.device, dtype=torch.int64)
    group = (torch.searchsorted(first, index, right=True) - 1).clamp_(min=0, max=lens.numel() - 1)
    local = index - first[group]
    live = index < total
    zero = torch.zeros_like(index)
    rows = torch.where(live, (lens[group] - local * block_m).clamp_(min=0, max=block_m), zero)
    start = torch.where(live, group_offs[group] + local * block_m, zero)
    return torch.stack([group, start, rows], dim=1).to(torch.int32).contiguous()


def group_m_of(n, k):
    """Row blocks of a band, see tile_block_mn: more where one group's b is large and worth more reuse."""
    return 8 if k * n * 2 > 24 << 20 else 4


def grouped_gemm_nn_into(
    a: torch.Tensor, b: torch.Tensor, group_offs: torch.Tensor, out: torch.Tensor, cap_cu: int = 0
) -> None:
    """The harness's call; ``cap_cu`` > 0 occupies at most that many CUs."""
    _check(a, b, group_offs, out)
    if out.numel() == 0:
        return
    (m, k), (g, _, n) = a.shape, b.shape
    # A group adds at most one short tile, whatever the lengths, which only the GPU knows.
    tiles = (m + BLOCK_M - 1) // BLOCK_M + g
    args = (
        a.view(torch.int32),
        flyc.from_torch_tensor(b.reshape(-1)),
        flyc.from_torch_tensor(out),
        tile_table(group_offs, BLOCK_M, tiles).reshape(-1),
        n,
        torch.cuda.current_stream(),
    )
    key = (tiles, n, k, g, a.dtype, cap_cu, torch.cuda.current_device())
    compiled = _COMPILED.get(key)
    if compiled is None:
        launch = build_launch(tiles, n, k, g, group_m_of(n, k), _ELEMENT[a.dtype], cap_cu)
        # compiles and runs this call (None: compile only)
        compiled = flyc.compile(launch, *args)
        if compiled is not None:
            _COMPILED[key] = compiled
        return
    compiled(*args)


def grouped_gemm_nn(a: torch.Tensor, b: torch.Tensor, group_offs: torch.Tensor, out: torch.Tensor) -> None:
    """The harness's call: ``out[rows of i] = a[rows of i] @ b[i]``."""
    grouped_gemm_nn_into(a, b, group_offs, out)
