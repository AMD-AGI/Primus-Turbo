###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    return (
        request["dqk"] == 576
        and request["dv"] == 512
        and request["heads"] in (32, 64, 128)  # multiples of 32 dividing 128: main's gate on gfx1250
        and request["topk"] % 32 == 0
    )
