###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    # NT and NN read A row-major: K is then a multiple of 32. The limits on n and m are measured:
    # outside them the kernel writes wrong or no values for part of the output (see the manifest).
    if not request["contiguous"] or request["n"] % 8:
        return False
    return request["m"] % 4 == 0 if request["layout"] == "TN" else request["k"] % 32 == 0
