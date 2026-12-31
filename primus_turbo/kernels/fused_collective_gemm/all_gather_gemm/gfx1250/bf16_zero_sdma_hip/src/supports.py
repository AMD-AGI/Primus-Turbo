###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes, in its default form (production's 2 chunks).
Pure: no framework, no GPU."""

TILE_M, DEFAULT_CHUNKS = 256, 2


def supports(request) -> bool:
    return (
        request["contiguous"]
        and request["m"] % (DEFAULT_CHUNKS * TILE_M) == 0  # whole 256-row tiles in each of the 2 pieces
        and request["n"] % 2 == 0
        and request["k"] % 8 == 0
    )
