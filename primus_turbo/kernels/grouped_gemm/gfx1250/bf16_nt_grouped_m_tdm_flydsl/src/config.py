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

"""The configuration of grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl per shape. Plain data and arithmetic.

``pick_config`` starts from a tile chosen by rule and applies the measured set of the nearest tuned row, if one is in
reach. A set moves a schedule, the dealing of the tiles or the granularity of a store, never an address or the order
of an accumulation: the result has the same bits with any of them."""

from __future__ import annotations

from typing import NamedTuple

LDS_BYTES = 320 * 1024
SUBSTEP = 32  # elements of k per WMMA sub-step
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
    tdm_balance: int = 0
    tdm_assign: int = 0
    issue_first: int = 0
    epi_chunk: int = 1
    lds_cosched: int = 0
    persist: int = 0
    mc_m: int = 1
    mc_n: int = 1
    mc_tile_sync: int = 0
    head_pipe: int = 0
    hp_epi: int = 0
    vec_dec: int = 0
    tt_dec: int = 0
    nt_seam: bool = False
    nt_c1: int = 0
    nt_half: int = 0


# Persistent workgroups in multicast clusters of 2 x 4, with the persistent tile seam. Only the K loop is co-scheduled
# in _COSCHED.
_PERSIST = dict(
    group_m=4, num_xcd=8, tdm_balance=1, issue_first=1, lds_cosched=3, persist=256, mc_m=2, mc_n=4, head_pipe=32,
    nt_seam=True, nt_c1=4,
)  # fmt: skip
_COSCHED = dict(issue_first=1, lds_cosched=3)
_MUSE = dict(_PERSIST, tdm_assign=1, mc_tile_sync=1, tt_dec=1)
_KIMI_FC2 = dict(_PERSIST, mc_n=2, tt_dec=1)
_MINIMAX_FC1 = dict(_PERSIST, tdm_assign=1, mc_tile_sync=1, vec_dec=1, nt_half=1)
_MINIMAX_FC2 = dict(_PERSIST, vec_dec=1)

# (n, k) -> {rows per expert: the set measured there}.
TUNED = {
    # Muse Spark, fc1 and fc2. The persistent set is 11-12% faster than the co-scheduled one at 512 rows, 8-12% at 1024.
    (8192, 4096): {512: _MUSE, 1024: _MUSE, 2048: _COSCHED, 4096: _COSCHED, 8192: _MUSE},
    (4096, 4096): {512: _MUSE, 1024: _MUSE, 2048: _MUSE, 4096: _COSCHED, 8192: _COSCHED},
    # MiniMax-M3 and M3.1. The half-height wave grid is slower on fc2 at 2048 rows under skewed routing.
    (6144, 6144): {
        512: _MINIMAX_FC1,
        1024: dict(_MINIMAX_FC1, mc_m=4),
        2048: dict(_MINIMAX_FC1, mc_m=4, group_m=8),
    },
    (6144, 3072): {
        512: dict(_MINIMAX_FC2, nt_half=1),
        1024: dict(_MINIMAX_FC2, nt_half=1, mc_m=4),
        2048: dict(_MINIMAX_FC2, mc_m=4, group_m=8),
    },
    # Kimi K3.1. The last tile of an expert holds 73 rows at 585 rows, 146 at 1170: half height at 585 only.
    (6144, 3584): {585: dict(_MUSE, nt_half=1), 1170: _MUSE},
    (3584, 3072): {585: dict(_KIMI_FC2, nt_half=1), 1170: _KIMI_FC2},
}

# DeepSeek-V3, tuned at 2048 rows; its tile is as good at 1024 and 4096. One group of m-tiles is one expert, but not
# below 8 tiles.
_DSV3 = {(4096, 7168): dict(tdm_balance=1, tdm_assign=1), (7168, 2048): {}}
_DSV3_ROWS = (1024, 2048, 4096)
_DSV3_SHAPES = {*_DSV3, (7168, 4096), (2048, 7168)}  # their tile is that of the nearest row
_DSV3_SET = dict(num_xcd=8, issue_first=1)
_DSV3_PERSIST = dict(lds_cosched=3, persist=256, mc_m=4, head_pipe=32, vec_dec=1)


def _nearest(avg_m: int, rows) -> list:
    """The rows within reach of ``avg_m``, nearest on a log scale first; of two as near, the smaller first."""
    by_ratio = sorted((max(m, avg_m) / min(m, avg_m), m) for m in rows)
    return [m for ratio, m in by_ratio if ratio <= _REACH]


def _up(x: int, step: int) -> int:
    return -(-x // step) * step


def lds_bytes(tile_m: int, tile_n: int, tile_k: int, num_buffers: int) -> int:
    """The LDS of one workgroup: its ring of A and B stages, or the C staging of the epilogue in the same space."""
    pitch = _up((tile_m + tile_n) * (tile_k * 2 + 16), 1024)
    return max(num_buffers * pitch, _up(tile_m * (tile_n + 8) * 2, 128))


def _tile(n: int, k: int, avg_m: int, g: int) -> tuple:
    """``(tile_m, tile_n, tile_k, num_buffers)`` for ``avg_m`` rows per expert (``g`` 0: of many experts)."""
    few = 0 < g * -(-avg_m // 256) <= 8  # few tiles in all: small ones, to occupy more of the CUs
    if (n, k, avg_m) == (7168, 2048, 128):  # 448 divides this n
        tile = (128, 448, 64, 3)
    elif avg_m <= 64:
        tile = (64, 128, 64, 3)
    elif avg_m <= 128 or few:
        if k % 128:
            tile = (128, 128, 64, 4)
        elif avg_m > 128:
            tile = (128, 128, 128, 2)
        else:
            tile = (128, 512, 64, 3) if n % 512 == 0 and n >= 4096 else (128, 256, 128, 3)
    elif k % 128 == 0:
        tile = (256, 320 if (n, k) in _DSV3 and avg_m in _DSV3_ROWS else 256, 128, 2)
    elif avg_m >= 1536 and n % 192 == 0:
        tile = (128, 192, 64, 3)
    else:
        tile = (256, 256, 64, 3)
    return *tile[:3], min(tile[3], max(2, k // tile[2] + 1))


def refusal(n: int, k: int, avg_m: int, g: int) -> str | None:
    """Why the kernel cannot run ``k`` with the tile of this shape, or None."""
    _, _, tile_k, buffers = _tile(n, k, avg_m, g)
    if k % SUBSTEP:
        return f"k ({k}) must be a multiple of {SUBSTEP}"
    if k // tile_k < buffers - 1:
        return f"k ({k}) is less than {buffers - 1} k-tiles of {tile_k}, the prologue of the pipeline"
    return None


def select(n: int, k: int, avg_m: int, g: int) -> tuple:
    """``(Config, where it is from)`` for ``g`` experts of ``avg_m`` rows on average."""
    near = _nearest(avg_m, _DSV3_ROWS) if (n, k) in _DSV3_SHAPES else ()
    if near:
        avg_m = near[0]
    tile = _tile(n, k, avg_m, g)
    cfg = Config(*tile, split_bar=int(LDS_BYTES // lds_bytes(*tile) == 1))
    if near and (n, k) in _DSV3:
        cfg = cfg._replace(**_DSV3_SET, **_DSV3[n, k], group_m=max(avg_m, 2048) // 256)
        if cfg.tile_n == 320:
            # One expert of (7168, 2048) needs it to be right: without it the compiled epilogue stages the first 16 rows
            # of every 128 wrong, whatever the other knobs (2 to 64 experts are right).
            hp_epi = int((n, k) == (4096, 7168) or g == 1)
            cfg = cfg._replace(**{**_DSV3_PERSIST, "vec_dec": int(g <= 32)}, hp_epi=hp_epi)
        else:
            cfg = cfg._replace(lds_cosched=1, epi_chunk=4 if (n, k) == (7168, 2048) else 1)
        return cfg, f"_DSV3[{(n, k)}] at {avg_m} rows"
    rows = TUNED.get((n, k), {})
    for row in _nearest(avg_m, rows):
        # (vec_dec decodes up to 32 experts; and a set is measured on the tile of its row)
        if not (rows[row].get("vec_dec") and g > 32) and tile == _tile(n, k, row, 0):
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
