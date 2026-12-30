###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    if request.get("arch", "gfx950") != "gfx950":
        return False  # on gfx942 the kernels need more LDS than there is (entry.py)
    return (
        request["dqk"] == 576
        and request["dv"] == 512
        and request["heads"] % 32 == 0
        and request["topk"] % 32 == 0
    )
