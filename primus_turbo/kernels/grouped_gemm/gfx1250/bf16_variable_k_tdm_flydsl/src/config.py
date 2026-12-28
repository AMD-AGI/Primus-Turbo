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

"""The configuration of grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl per shape. Plain data and arithmetic.

``pick_config`` starts from a tile chosen by rule and applies the measured set of the nearest tuned row, if one is in
reach. A set moves a schedule, the dealing of the tiles or the granularity of a store, never an address or the order
of an accumulation: the result has the same bits with any of them."""

from __future__ import annotations

from typing import NamedTuple

LDS_BYTES = 320 * 1024
# A tuned row serves the row counts within this factor of its own: routed row counts change on every call.
_REACH = 4
_PERSIST = 256


class Config(NamedTuple):
    """The knobs of the launcher in ``kernel.py``, which explains them; the defaults are the plain pipeline."""

    tile_m: int
    tile_n: int
    tile_k: int
    num_buffers: int
    split_bar: int
    num_xcd: int = 1
    xcd_band: int = 32
    wmma_b2b: int = 0
    persist: int = 0
    epi_chunk: int = 1
    lds_cosched: int = 0
    mc_m: int = 1
    mc_n: int = 1
    head_pipe: int = 0
    vk_seam: int = 0
    vk_stagger: int = 0
    accum: int = 0
    accum_c16: int = 0
    xcd_band_skew: int = 0
    skew_lpt: int = 0


# Four LDS buffers with the split barrier, the fragment reads co-scheduled with the matrix ops, and multicast clusters.
_RING = dict(
    tile_k=64, num_buffers=4, split_bar=1, num_xcd=8, wmma_b2b=1, lds_cosched=2, mc_m=4, mc_n=4, head_pipe=8
)
# Persistent workgroups on top.
_WALK = dict(_RING, persist=_PERSIST, epi_chunk=4)
_MINIMAX_FC1 = dict(_WALK, xcd_band=256, vk_seam=2, vk_stagger=127, xcd_band_skew=32)
_MINIMAX_FC2 = dict(_MINIMAX_FC1, xcd_band=128)
_KIMI_FC1 = dict(_WALK, xcd_band=256, mc_n=2, vk_seam=3, vk_stagger=127)
_KIMI_FC2 = dict(_WALK, xcd_band=128, mc_m=2, vk_seam=3, vk_stagger=127)
_KIMI_293 = dict(vk_seam=4, vk_stagger=0)
_DSV3_FC1 = dict(_WALK, xcd_band=32, head_pipe=16)
_DSV3_FC2 = dict(_WALK, xcd_band=64, xcd_band_skew=32)

# (m, n) of out -> {rows per expert: the set measured there}. All of them are persistent.
TUNED = {
    # MiniMax-M3 and M3.1.
    (6144, 6144): {512: _MINIMAX_FC1, 1024: _MINIMAX_FC1, 2048: _MINIMAX_FC1},
    (6144, 3072): {512: _MINIMAX_FC2, 1024: _MINIMAX_FC2, 2048: dict(_MINIMAX_FC2, skew_lpt=1)},
    # Kimi K3.1.
    (6144, 3584): {293: dict(_KIMI_FC1, **_KIMI_293), 585: _KIMI_FC1, 1170: _KIMI_FC1},
    (3584, 3072): {293: dict(_KIMI_FC2, **_KIMI_293), 585: _KIMI_FC2, 1170: _KIMI_FC2},
    # DeepSeek-V3.
    (4096, 7168): {1024: _DSV3_FC1, 2048: _DSV3_FC1, 4096: _DSV3_FC1},
    (7168, 2048): {1024: _DSV3_FC2, 2048: _DSV3_FC2, 4096: _DSV3_FC2},
}

_COSCHED = dict(lds_cosched=2)
_KIMI_ACC_FC1 = dict(_RING, persist=_PERSIST, xcd_band=256, mc_n=2)
_KIMI_ACC_FC2 = dict(_RING, persist=_PERSIST, xcd_band=128, mc_m=2)
_DSV3_ACC_FC1 = dict(_DSV3_FC1, epi_chunk=1)
_DSV3_ACC_FC2 = dict(_DSV3_FC2, epi_chunk=1)
# The sets of an accumulation. Persistence is for a 16-bit out.
TUNED_ACCUMULATE = {
    # Muse Spark: 4% to 15% faster than the plain pipeline.
    (8192, 4096): dict.fromkeys((512, 1024, 2048, 4096, 8192), _COSCHED),
    (4096, 4096): dict.fromkeys((512, 1024, 2048, 4096, 8192), _COSCHED),
    (6144, 3584): {293: _KIMI_ACC_FC1, 585: _KIMI_ACC_FC1, 1170: dict(_KIMI_ACC_FC1, vk_seam=1)},
    (3584, 3072): {293: _KIMI_ACC_FC2, 585: _KIMI_ACC_FC2, 1170: dict(_KIMI_ACC_FC2, vk_seam=1)},
    (4096, 7168): {1024: _DSV3_ACC_FC1, 2048: _DSV3_ACC_FC1, 4096: _DSV3_ACC_FC1},
    (7168, 2048): {1024: _DSV3_ACC_FC2, 2048: _DSV3_ACC_FC2, 4096: _DSV3_ACC_FC2},
}

# What DeepSeek-V3 runs where persistence does not fit.
_DSV3_PLAIN = {
    (4096, 7168): dict(tile_k=64, num_buffers=3, wmma_b2b=1, epi_chunk=4, lds_cosched=1),
    (7168, 2048): dict(tile_k=64, num_buffers=3, wmma_b2b=1, epi_chunk=4),
}

_DSV3_ROWS = (1024, 2048, 4096)
_DSV3_SHAPES = {*_DSV3_PLAIN, (7168, 4096), (2048, 7168)}  # their split barrier is that of the nearest row


def _nearest(avg_k: int, rows) -> int | None:
    """The row nearest to ``avg_k`` on a log scale if it is within reach; of two as near, the smaller."""
    if not rows:
        return None
    ratio, row = min((max(k, avg_k) / min(k, avg_k), k) for k in rows)
    return row if ratio <= _REACH else None


def _tile(m: int, n: int, avg_k: int) -> tuple:
    if m < 256 or n < 256:
        return 64, 64, 64, 2
    return 256, 256, 64 if avg_k <= 128 else 128, 2


def _split_bar(m: int, n: int, avg_k: int, tile_k: int, num_buffers: int) -> int:
    """Whether the steady K loop is long enough (11 k-tiles) to gain from the split barrier; not where the rows of a or
    b are not 256 bytes apart."""
    steady = -(-avg_k // tile_k) - (num_buffers - 1)
    return int(m % 128 == 0 and n % 128 == 0 and steady >= 11)


def lds_bytes(tile_m: int, tile_n: int, tile_k: int, num_buffers: int) -> int:
    """The LDS of one workgroup: its ring of A and B stages, whose rows have 32 bytes of pad."""
    return num_buffers * (-(-tile_k * ((tile_m + tile_n) * 2 + 64) // 1024) * 1024)


def refusal(m: int, n: int, accumulate: bool = False) -> str | None:
    """Why the kernel cannot write an ``[m, n]``, or None."""
    tile_m, tile_n = _tile(m, n, 1)[:2]
    if m < tile_m or n < tile_n:
        return f"m and n must be at least {tile_m}, got {m} and {n}"
    if accumulate and (m % tile_m or n % tile_n):
        return f"to accumulate, m and n must be multiples of the {tile_m} x {tile_n} tile, got {m} and {n}"
    return None


def select(m: int, n: int, avg_k: int, g: int, accumulate: int = 0, out_f32: bool = False) -> tuple:
    """``(Config, where it is from)`` for ``g`` experts of ``avg_k`` rows on average. ``accumulate``: 1 adds to out, 2 stores the fp32
    sums without reading out."""
    tile = _tile(m, n, avg_k)
    knobs, source = {}, "rule"
    rows = (TUNED_ACCUMULATE if accumulate else TUNED).get((m, n), {})
    row = _nearest(avg_k, rows)
    if row is not None:
        knobs = rows[row]
        source = f"{'TUNED_ACCUMULATE' if accumulate else 'TUNED'}[{(m, n)}][{row}]"
        if knobs.get("persist"):
            # The persistent workgroups share the tiles in whole rounds, two or more. (An fp32 out: see _RING.)
            tiles = g * -(-m // tile[0]) * -(-n // tile[1])
            if tiles % _PERSIST or tiles < 2 * _PERSIST or (accumulate and out_f32):
                source += ", not persistent"
                if (m, n) in _DSV3_PLAIN:
                    knobs = dict(_DSV3_PLAIN[m, n])
                    if accumulate:
                        knobs["epi_chunk"] = 1
                elif accumulate:
                    knobs = dict(knobs, persist=0, vk_seam=0, vk_stagger=0)
                else:
                    knobs = {}
    knobs = dict(zip(Config._fields, tile)) | knobs
    if "split_bar" not in knobs:
        if (m, n) in _DSV3_SHAPES:
            avg_k = _nearest(avg_k, _DSV3_ROWS) or avg_k
        knobs["split_bar"] = _split_bar(m, n, avg_k, knobs["tile_k"], knobs["num_buffers"])
    if accumulate:
        # The old out reaches the accumulators through LDS (1) where its staging fits one buffer of the ring, else
        # straight from memory (2). + 4: a store that does not read it.
        through_lds = not out_f32 or (knobs["tile_m"], knobs["tile_k"]) != (256, 64)
        knobs["accum"] = (1 if through_lds else 2) + (4 if accumulate == 2 else 0)
        knobs["accum_c16"] = int(not out_f32)
    return Config(**knobs), source


def pick_config(m: int, n: int, avg_k: int, g: int, accumulate: int = 0, out_f32: bool = False) -> Config:
    """The configuration for ``g`` experts of ``avg_k`` rows on average."""
    return select(m, n, avg_k, g, accumulate, out_f32)[0]


def explain(shape: dict, precision: str, accumulate: bool = False) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the configuration a call of ``shape`` runs, and where it is from.
    ``accumulate``: adding to an out of the operands' precision."""
    avg_k = max(1, shape["k"] // shape["g"])
    config, source = select(shape["m"], shape["n"], avg_k, shape["g"], int(accumulate))
    return {"rows per expert": avg_k, "source": source, "config": config._asdict()}
