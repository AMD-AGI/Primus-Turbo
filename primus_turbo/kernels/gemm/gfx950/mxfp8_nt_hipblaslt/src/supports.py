###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    # what hipBLASLt takes for the E8M0 vector scale mode
    return (
        request["contiguous"]
        and request["m"] % 16 == 0
        and request["n"] % 16 == 0
        and request["k"] % 128 == 0
    )
