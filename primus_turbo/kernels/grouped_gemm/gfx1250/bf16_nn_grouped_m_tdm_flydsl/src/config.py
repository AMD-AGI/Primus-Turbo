###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""The configuration of grouped_gemm/gfx1250/bf16_nn_grouped_m_tdm_flydsl per shape. Plain data and arithmetic.

``pick_config`` starts from a tile chosen by rule and applies the measured set of the nearest tuned row, if one is in
reach. A set moves a schedule, the dealing of the tiles or the granularity of a store, never an address or the order
of an accumulation: the result has the same bits with any of them."""

from __future__ import annotations

from typing import NamedTuple

LDS_BYTES = 320 * 1024
SUBSTEP = 32  # elements of k per WMMA sub-step
_KTILE = 128
# A tuned row serves the row counts within this factor of its own: routed row counts change on every call.
_REACH = 4


class Config(NamedTuple):
    """The knobs of the launcher in ``kernel.py``, which explains them; the defaults are the plain pipeline."""

    tile_m: int
    tile_n: int
    tile_k: int
    num_buffers: int
    split_bar: int
    group_m: int = 16
    num_xcd: int = 1
    wmma_b2b: int = 0
    tdm_nn: int = 0
    tdm_assign: int = 0
    issue_first: int = 0
    lds_cosched: int = 0
    persist: int = 0
    mc_m: int = 1
    mc_n: int = 1
    mc_tile_sync: int = 0
    head_pipe: int = 0
    tt_dec: int = 0
    nt_seam: bool = False
    nt_c1: int = 0
    nt_half: int = 0


# Persistent workgroups in multicast clusters of 2 x 4, with the persistent tile seam. Only the K loop is co-scheduled
# in _COSCHED.
_PERSIST = dict(
    group_m=8, num_xcd=8, tdm_nn=1, tdm_assign=1, issue_first=1, lds_cosched=3, persist=256, mc_m=2, mc_n=4,
    mc_tile_sync=1, head_pipe=32, tt_dec=1, nt_seam=True, nt_c1=3,
)  # fmt: skip
_COSCHED = dict(issue_first=1, lds_cosched=3)
_WIDE = dict(_PERSIST, mc_m=4)
# The gradient through the second layer: matrix ops back to back.
_FC2 = dict(_PERSIST, wmma_b2b=1, tdm_assign=0, nt_c1=2)
_DSV3_FC1 = dict(_WIDE, nt_half=1)
_DSV3_FC2 = dict(_DSV3_FC1, wmma_b2b=1)

# (n, k) -> {rows per expert: the set measured there}.
TUNED = {
    # DeepSeek-V3, fc1 and fc2. One group of m-tiles is one expert, but not below 8 tiles.
    (7168, 4096): {1024: _DSV3_FC1, 2048: _DSV3_FC1, 4096: dict(_DSV3_FC1, group_m=16)},
    (2048, 7168): {1024: _DSV3_FC2, 2048: _DSV3_FC2, 4096: dict(_DSV3_FC2, group_m=16)},
    # Muse Spark. The persistent set is 10-13% faster than the co-scheduled one at 512 rows.
    (4096, 8192): {512: _PERSIST, 1024: _PERSIST, 2048: _PERSIST, 4096: _WIDE, 8192: _WIDE},
    (4096, 4096): {512: _PERSIST, 1024: _PERSIST, 2048: _PERSIST, 4096: _COSCHED, 8192: _COSCHED},
    # MiniMax-M3 and M3.1.
    (6144, 6144): {
        512: dict(_PERSIST, nt_half=1),
        1024: dict(_WIDE, nt_half=1),
        2048: dict(_WIDE, nt_half=1),
    },
    (3072, 6144): {
        512: dict(_FC2, nt_half=1),
        1024: dict(_FC2, mc_m=4, nt_half=1),
        2048: dict(_FC2, mc_m=4, nt_half=1),
    },
    # Kimi K3.1. The last tile of an expert holds 73 rows at 585 rows, 146 at 1170: half height at 585 only.
    (3584, 6144): {585: dict(_PERSIST, mc_n=2, nt_half=1), 1170: dict(_PERSIST, mc_n=2)},
    (3072, 3584): {585: dict(_FC2, nt_half=1), 1170: _FC2},
}

# What DeepSeek-V3 keeps of its sets on the small tiles of few experts.
_DSV3_ROWS = (1024, 2048, 4096)
_DSV3_FEW = {
    (7168, 4096): dict(group_m=8, num_xcd=8, tdm_nn=1, tdm_assign=1, issue_first=1, lds_cosched=1),
    (2048, 7168): dict(group_m=8, num_xcd=8, tdm_nn=1, wmma_b2b=1, issue_first=1, lds_cosched=1),
}

_DSV3_SHAPES = {*_DSV3_FEW, (4096, 7168), (7168, 2048)}  # their tile is that of the nearest row


def _nearest(avg_m: int, rows) -> list:
    """The rows within reach of ``avg_m``, nearest on a log scale first; of two as near, the smaller first."""
    by_ratio = sorted((max(m, avg_m) / min(m, avg_m), m) for m in rows)
    return [m for ratio, m in by_ratio if ratio <= _REACH]


def _up(x: int, step: int) -> int:
    return -(-x // step) * step


def b_pad(tile_n: int) -> int:
    """The pad of a row of the B stage in bytes: rows 32 bytes off a multiple of 64 spread a column over the banks."""
    pad = (32 - tile_n * 2) % 64
    return pad if pad >= 16 else pad + 64


def lds_bytes(tile_m: int, tile_n: int, tile_k: int, num_buffers: int) -> int:
    """The LDS of one workgroup: its ring of A and B stages, or the C staging of the epilogue in the same space."""
    pitch = _up(tile_m * (tile_k * 2 + 16) + _up(tile_k * (tile_n * 2 + b_pad(tile_n)), 16), 1024)
    return max(num_buffers * pitch, _up(tile_m * (tile_n + 8) * 2, 128))


def _tile(n: int, k: int, avg_m: int, g: int) -> tuple:
    """``(tile_m, tile_n, tile_k, num_buffers)`` for ``avg_m`` rows per expert (``g`` 0: of many experts). ``tile_n`` is a
    power of two: the pad interval of the B load."""
    few = 0 < g * -(-avg_m // 256) <= 8  # few tiles in all: small ones, to occupy more of the CUs
    if (n, k, avg_m) == (7168, 4096, 128):
        tile = (128, 512, 64, 3)
    elif (n, k, avg_m) == (2048, 7168, 128):
        tile = (128, 256, 64, 4)
    elif avg_m <= 64:
        tile = (64, 128, 64, 3)
    elif avg_m <= 128 or few:
        if k % 128:
            tile = (128, 256 if avg_m > 128 else 128, 64, 3)
        elif avg_m > 128:
            tile = (128, 128, 128, 2)
        else:
            tile = (128, 512, 64, 3) if n % 512 == 0 and n >= 4096 else (128, 256, 128, 3)
    else:
        tile = (256, 256, 64, 3) if k % 128 else (256, 256, 128, 2)
    if tile[2] < _KTILE and k % _KTILE and k % SUBSTEP == 0:  # (k-tiles of 128 for a K that ends inside one)
        for buffers in (tile[3], 2):
            wide = (*tile[:2], _KTILE, buffers)
            if lds_bytes(*wide) <= LDS_BYTES and k // _KTILE >= buffers - 1:
                tile = wide
                break
    return *tile[:3], min(tile[3], max(2, k // tile[2] + 1))


def refusal(n: int, k: int, avg_m: int, g: int) -> str | None:
    """Why the kernel cannot run this shape, or None."""
    _, tile_n, tile_k, buffers = _tile(n, k, avg_m, g)
    if k % SUBSTEP:
        return f"k ({k}) must be a multiple of {SUBSTEP}"
    if k // tile_k < buffers - 1:
        return f"k ({k}) is less than {buffers - 1} k-tiles of {tile_k}, the prologue of the pipeline"
    if n % 8:
        # ds_load_tr16_b128 at an address that is not a multiple of 16 loads without transposing, and says nothing.
        return f"n ({n}) must be a multiple of 8"
    if n < tile_n:
        return f"n ({n}) is less than the tile's {tile_n} columns"
    return None


def select(n: int, k: int, avg_m: int, g: int) -> tuple:
    """``(Config, where it is from)`` for ``g`` experts of ``avg_m`` rows on average."""
    own = tile = _tile(n, k, avg_m, g)
    near = _nearest(avg_m, _DSV3_ROWS) if (n, k) in _DSV3_SHAPES else ()
    if near:
        tile = _tile(n, k, near[0], g)
    cfg = Config(*tile, split_bar=int(LDS_BYTES // lds_bytes(*tile) == 1))
    rows = TUNED.get((n, k), {})
    if near and rows:
        if tile[0] < 256:
            return cfg._replace(**_DSV3_FEW[n, k]), f"_DSV3_FEW[{(n, k)}]"
        cfg = cfg._replace(**rows[near[0]])
        if own != tile:  # (few experts between two rows: no tile seam)
            cfg = cfg._replace(nt_seam=False, nt_c1=0, nt_half=0, tdm_assign=int(n == 7168))
        return cfg, f"TUNED[{(n, k)}][{near[0]}]" + (" without the tile seam" if own != tile else "")
    for row in _nearest(avg_m, rows):
        if tile == _tile(n, k, row, 0):  # (a set is measured on the tile of its row)
            return cfg._replace(**rows[row]), f"TUNED[{(n, k)}][{row}]"
    return cfg, "rule"


def pick_config(n: int, k: int, avg_m: int, g: int) -> Config:
    """The configuration for ``g`` experts of ``avg_m`` rows on average."""
    return select(n, k, avg_m, g)[0]


def explain(shape: dict, precision: str) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the configuration a call of ``shape`` runs, and where it is from."""
    avg_m = max(1, shape["m"] // shape["g"])
    config, source = select(shape["n"], shape["k"], avg_m, shape["g"])
    return {"rows per expert": avg_m, "source": source, "config": config._asdict()}


def m_tile_count(m: int, tile_m: int, g: int, mc_m: int) -> int:
    """The entries of the m-tile table: the most tiles ``m`` rows can need in any split over ``g`` experts, rounded up to
    a multiple of 1/8 to 1/16 of the leading power of two, and to whole clusters.

    The count is a compile-time constant and routed row counts change on every call, so the exact bound would compile
    a kernel almost every step. The tiles past the last expert's are dead."""
    count = -(-m // tile_m) + g
    count = _up(count, 1 << max(0, count.bit_length() - 4))
    return _up(count, mc_m)
