###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes, in its default form (production's
default_a2a_gemm_chunks). Pure: no framework, no GPU."""

TILE_M, TILE_K = 256, 128  # the tile of the architecture (gfx950: K steps of 64, gfx1250: 128)


def supports(request) -> bool:
    return (
        request["contiguous"]
        and request["m"] % TILE_M == 0
        and request["n"] % 2 == 0
        and request["k"] % TILE_K == 0  # per rank: whole K steps of each source's columns
    )
