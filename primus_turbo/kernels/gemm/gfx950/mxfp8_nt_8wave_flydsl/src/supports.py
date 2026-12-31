###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    # the pipeline runs on K blocks of 128; the entry refuses operands, and an output it adds to, that are not
    # contiguous
    return request["contiguous"] and request["k"] % 128 == 0
