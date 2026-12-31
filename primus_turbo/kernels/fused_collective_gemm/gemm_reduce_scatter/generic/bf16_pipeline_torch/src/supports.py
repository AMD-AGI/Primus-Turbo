###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes, in its default form (num_splits=2). Pure: no
framework, no GPU."""


def supports(request) -> bool:
    R, m, n = request["ranks"], request["m"], request["n"]
    return R >= 2 and m % 2 == 0 and R * m * n < 1 << 31
