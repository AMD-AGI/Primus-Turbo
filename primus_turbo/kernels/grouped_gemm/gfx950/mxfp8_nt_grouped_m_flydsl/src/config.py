###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The configurations of the tiles, and the race that picks one where auto-tune is on (else ``CONFIGS[0]``)."""

from typing import NamedTuple

from primus_turbo.common.flydsl.autotune import Op, Race


class Config(NamedTuple):
    block_m: int  # rows of a tile
    group_m: int  # row blocks of a band, see group_block_mn
    num_xcd: int  # XCDs the tiles are gathered on, see xcd_remap


CONFIGS = [
    Config(256, 4, 4),  # the base; the fastest on most shapes
    Config(256, 8, 4),
    Config(256, 4, 8),
    Config(256, 1, 4),
    Config(128, 4, 4),  # two workgroups per CU; from about 4096 rows per group up
]
MIN_BLOCK_M = min(c.block_m for c in CONFIGS)

# A launch works for any m, so the race runs once per static shape, on balanced groups of these many
# rows (geometric mean). Two points, because which band and XCD count is fastest depends on m.
RACE_ROWS = (2048, 8192)
# Below this many padded rows per group, tiles are mostly padding and the lengths of the groups decide;
# no balanced split stands for them. The race then runs on the call's own operands: out is overwritten.
SMALL_ROWS = 1024

# A configuration replaces the base only if its output is the same at every point and it is 1.5% faster.
RACE = Race.interleaved(1, 50, warmup=250, visit=(0, 5), margin=0.985, check="match")
TUNER = Op("grouped_gemm_mxfp8")
