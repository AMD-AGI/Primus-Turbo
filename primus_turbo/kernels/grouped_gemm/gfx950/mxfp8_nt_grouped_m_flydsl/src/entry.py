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

"""The entry of grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl: checks, workspace, configuration and launch. See
``contract`` in the manifest."""

import functools

import torch

from primus_turbo.common.flydsl.autotune import Refine, staged
from primus_turbo.common.flydsl.autotune.engine import Entry
from primus_turbo.common.flydsl.autotune.policies import Point, RealArgs, Synthetic

from .config import CONFIGS, MIN_BLOCK_M, RACE, RACE_ROWS, SMALL_ROWS, TUNER
from .helpers import REPACK_KT, SCALE_PACK
from .kernel import BLOCK_K, BLOCK_N, build_launch
from .supports import LIMIT, scales_fit

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_E8M0 = (torch.float8_e8m0fnu, torch.uint8)
_NAMES = ("a", "a_scale", "b", "b_scale", "group_offs", "group_offs_out", "out")

_LAUNCHES: dict = {}  # (config, static shape and formats, GPU) -> launcher
WORKSPACES: dict = {}  # (slabs of a held, n, k, g, GPU, stream) -> the buffers of the repacked scales


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def _check(a, a_scale, b, b_scale, group_offs, group_offs_out, out, b_k_blocked):
    if a.dim() != 2 or b.dim() != 3 or a.shape[1] != b.shape[2]:
        raise ValueError(f"a is [m, k] and b [g, n, k], got {tuple(a.shape)} and {tuple(b.shape)}")
    (rows, k), (g, n, _) = a.shape, b.shape
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are float8_e4m3fn or float8_e5m2, got {a.dtype} and {b.dtype}")
    if a_scale.dtype not in _E8M0 or b_scale.dtype not in _E8M0:
        raise ValueError(f"the scales are E8M0 bytes, got {a_scale.dtype} and {b_scale.dtype}")
    if min(g, n) < 1 or k < 2 * BLOCK_K or k % BLOCK_K:
        raise ValueError(f"g and n are at least 1 and k is a multiple of 128 from 256 up, got {(g, n, k)}")
    if a_scale.numel() * 32 != rows * k or b_scale.numel() * 32 != g * n * k:
        raise ValueError(
            f"one scale per row and 32 elements, got {tuple(a_scale.shape)} for a {tuple(a.shape)} and "
            f"{tuple(b_scale.shape)} for b {tuple(b.shape)}"
        )
    for name, offs in (("group_offs", group_offs), ("group_offs_out", group_offs_out)):
        if offs.dtype != torch.int64 or tuple(offs.shape) != (g + 1,):
            raise ValueError(f"{name} is int64 [{g + 1}], got {offs.dtype} {tuple(offs.shape)}")
    if out.dtype not in (torch.bfloat16, torch.float16) or out.dim() != 2 or out.shape[1] != n:
        raise ValueError(f"out is bfloat16 or float16 [m, {n}], got {out.dtype} {tuple(out.shape)}")
    tensors = (a, a_scale, b, b_scale, group_offs, group_offs_out, out)
    cur = torch.cuda.current_device()
    for name, t in zip(_NAMES, tensors):
        if t.get_device() != cur or not t.is_contiguous():
            raise ValueError(f"every tensor is contiguous and on the current device cuda:{cur}, not {name}")
    if (a.data_ptr() | b.data_ptr()) % 16 or (a_scale.data_ptr() | b_scale.data_ptr()) % 4:
        raise ValueError("a and b are aligned to 16 bytes and the scales to 4")
    # 32-bit offsets: the scales in the repack, a tile's rows of a, of b and of out, a group's blocked b
    tile = 256 * max(k, 2 * n)
    if not scales_fit(rows + 64 * g, g, n, k) or tile >= LIMIT or (b_k_blocked and n * k >= LIMIT):
        raise ValueError(f"m, n or k are too large: a {tuple(a.shape)}, b {tuple(b.shape)}")
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl runs on gfx950 only")


def _workspace(rows, n, k, g, device, stream):
    """The buffers of the repacked scales, and how many slabs of ``a`` they hold: the number a split needs is known on
    the GPU only, and every group adds at most one partial slab. The buffer of ``a`` holds a power of two of slabs, so
    that the row counts of a training run share a few and the kept buffers stay bounded."""
    steps = -(-k // BLOCK_K)
    slabs_a = -(-rows // 64) + g
    held = 1 << (slabs_a - 1).bit_length()
    key = (held, n, k, g, device, stream)
    found = WORKSPACES.get(key)
    if found is None:
        slabs_b = g * -(-n // BLOCK_N) * 4
        dwords = -(-steps // SCALE_PACK) * 256
        found = WORKSPACES[key] = (
            torch.empty(held * dwords, dtype=torch.int32, device=device),
            torch.empty(slabs_b * dwords, dtype=torch.int32, device=device),
        )
    return (*found, slabs_a * -(-steps // REPACK_KT), slabs_a)


def _grid(rows, n, g, block_m):
    """Workgroups for ``rows`` in ``g`` groups, an upper bound: those past the last tile end at once."""
    return (-(-rows // block_m) + g) * -(-n // BLOCK_N)


def _arguments(a, a_raw, b, b_raw, offs, offs_out, out, n, k, g, grid, stream):
    a_sp, b_sp, a_blocks, slabs = _workspace(a.shape[0], n, k, g, a.device, stream)
    return (
        *(a, b, out, a_raw, b_raw, a_sp, b_sp, offs, offs_out),
        *(a.shape[0], slabs * 64, n, a_blocks, slabs, grid, stream),
    )


def _race_point(rows_pg, b, b_raw, dtype, n, k, g, cap_cu, stream):
    """Operands of ``g`` groups of ``rows_pg`` rows each. Only their shape matters for the time; ``b`` is the caller's."""
    rows, dev = g * rows_pg, b.device
    a = torch.randint(0, 127, (rows, k), device=dev, dtype=torch.int8)
    out = torch.empty((rows, n), device=dev, dtype=dtype)
    a_scale = torch.randint(120, 128, (rows, k // 32), device=dev, dtype=torch.uint8)
    offs = (torch.arange(0, g + 1, dtype=torch.int64, device=dev) * rows_pg).view(torch.int32)
    grid = _capped(_grid(rows, n, g, MIN_BLOCK_M), cap_cu)
    a_raw = a_scale.view(torch.int32).reshape(-1)
    return Point(_arguments(a, a_raw, b, b_raw, offs, offs, out, n, k, g, grid, stream), out)


def _capped(grid, cap_cu):
    """The workgroups of a launch under a limit of CUs: persistent ones, which the launcher also limits to the GPU's."""
    return min(grid, cap_cu) if cap_cu else grid


def run(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    group_offs_out: torch.Tensor,
    out: torch.Tensor,
    *,
    operand_format: str = "row_major",
    cap_cu: int = 0,
) -> None:
    """The harness's call: ``out[rows of i] = (a * a_scale)[rows of i] @ (b[i] * b_scale[i]).T``. ``b_k_blocked`` takes
    a ``b`` whose groups are stored [k / 128, n, 128]; ``cap_cu`` > 0 runs at most that many persistent workgroups."""
    if operand_format not in ("row_major", "b_k_blocked"):
        raise ValueError(f"operand_format is row_major or b_k_blocked, not {operand_format!r}")
    if not isinstance(cap_cu, int) or cap_cu < 0:
        raise ValueError(f"cap_cu is an int from 0 up, not {cap_cu!r}")
    b_k_blocked = operand_format == "b_k_blocked"
    _check(a, a_scale, b, b_scale, group_offs, group_offs_out, out, b_k_blocked)
    if out.numel() == 0:
        return
    rows, (g, n, k) = a.shape[0], b.shape
    dev, stream = torch.cuda.current_device(), torch.cuda.current_stream()
    a8, b8 = a.view(torch.int8), b.view(torch.int8)
    a_raw, b_raw = (s.view(torch.int32).reshape(-1) for s in (a_scale, b_scale))
    offs, offs_out = group_offs.view(torch.int32), group_offs_out.view(torch.int32)
    static = (
        *(k, g, n),
        int(a.dtype == torch.float8_e5m2),
        int(b.dtype == torch.float8_e5m2),
        out.dtype == torch.float16,
        cap_cu > 0,
        b_k_blocked,
    )

    def arguments(grid):
        return _arguments(a8, a_raw, b8, b_raw, offs, offs_out, out, n, k, g, _capped(grid, cap_cu), stream)

    def entry_of(config):
        launch = _LAUNCHES.get((config, static, dev))
        if launch is None:
            launch = _LAUNCHES[(config, static, dev)] = build_launch(*static[:3], *config, *static[3:])
        return Entry(config, launch, tuned=True)

    small = rows < SMALL_ROWS * g
    key = (*static, cap_cu, small, dev)

    def make():
        if small:
            probe = RealArgs(Point(arguments(_grid(rows, n, g, MIN_BLOCK_M)), out))
        else:
            probe = Synthetic(
                lambda: [_race_point(r, b8, b_raw, out.dtype, n, k, g, cap_cu, stream) for r in RACE_ROWS]
            )
        build = TUNER.build(entry_of)
        space = staged(Refine(lambda _prev: CONFIGS, RACE), base=CONFIGS[0])
        return build.winner(TUNER.pick(key, space, probe=probe, build=build))

    entry = TUNER.entry(key, make)
    TUNER.launch(entry, arguments(_grid(rows, n, g, entry.config.block_m)))
