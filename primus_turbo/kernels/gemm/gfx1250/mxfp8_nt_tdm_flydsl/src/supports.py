###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

from primus_turbo.common.operand_format import mx


def supports(request) -> bool:
    # block16 operands hold whole 16x16 blocks and whole packed scale groups
    return request["contiguous"] and request["n"] % mx.BLOCK == 0 and request["k"] % mx.K_STEP == 0
