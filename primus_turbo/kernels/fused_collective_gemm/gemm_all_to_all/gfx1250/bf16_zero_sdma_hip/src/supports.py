###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes, in its default form (production's
default_gemm_a2a_chunks, which keeps whole 256-row tiles per chunk). Pure: no framework, no GPU."""

TILE_M = 256


def supports(request) -> bool:
    return (
        request["contiguous"]
        and request["m"] % TILE_M == 0
        and request["n"] % 2 == 0
        and request["k"] % 8 == 0
    )
