###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    return (
        request["contiguous"]
        and request["m"] % 256 == 0  # whole 256-row tiles
        and request["n"] % 2 == 0
        and request["k"] % 8 == 0
    )
