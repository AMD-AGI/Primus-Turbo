###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The configurations of the tiles, and the race that picks one where auto-tune is on (else ``CONFIGS[0]``)."""

from typing import NamedTuple

from primus_turbo.common.flydsl.autotune import Op, Race
from primus_turbo.common.flydsl.autotune.policies import MatchBase


class Config(NamedTuple):
    block_m: int  # rows of a tile
    group_m: int  # row blocks of a band, see tile_block_mn
    num_xcd: int  # XCDs the tiles are gathered on, see xcd_remap


CONFIGS = [
    Config(256, 4, 8),  # the base
    Config(256, 4, 1),  # the fastest on the weights of a DeepSeek-V3 expert, by about 5%
    Config(256, 1, 1),
    Config(256, 8, 4),
    Config(256, 2, 1),
    Config(256, 8, 1),
    Config(256, 16, 1),
    Config(128, 4, 1),  # less LDS, so two workgroups per CU, for about 1.3x the MFMA time
    Config(128, 8, 1),
]

# Raced on the call's own operands, writing to its out: each run overwrites it. A configuration replaces the base
# only if it is 1.5% faster and its output is the same.
RACE = Race.interleaved(1, 50, warmup=250, visit=(0, 5), margin=0.985, check=MatchBase(n=None))
TUNER = Op("grouped_gemm_mxfp8_variable_k", release=True)
