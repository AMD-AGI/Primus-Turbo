###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    # the scale preshuffle works on 16 rows at a time; the pipeline on K blocks of 128
    return (
        request["contiguous"]
        and request["m"] % 16 == 0
        and request["n"] % 16 == 0
        and request["k"] % 128 == 0
    )
