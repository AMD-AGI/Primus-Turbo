###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    R, m, n, k = request["ranks"], request["m"], request["n"], request["k"]
    return (
        bool(request["contiguous"])
        and R >= 2
        and m % 1024 == 0
        and n % 256 == 0
        and k % 256 == 0
        and R * m * n < 1 << 31
    )
