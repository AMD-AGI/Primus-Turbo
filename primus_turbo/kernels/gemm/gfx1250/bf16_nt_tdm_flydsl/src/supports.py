###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    return request["contiguous"] and request["k"] % 64 == 0 and request["n"] % 8 == 0
