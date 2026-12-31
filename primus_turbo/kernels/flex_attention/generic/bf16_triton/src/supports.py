###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

# (dqk, dv): the head dims the tests cover
HEAD_DIM_PAIRS = ((32, 32), (64, 64), (96, 96), (128, 128), (192, 128), (256, 256))


def supports(request) -> bool:
    return request["hq"] % request["hk"] == 0 and (request["dqk"], request["dv"]) in HEAD_DIM_PAIRS
