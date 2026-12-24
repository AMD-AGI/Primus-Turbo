###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

from .config import refusal


def supports(request) -> bool:
    g, m, n, k = (request[field] for field in "gmnk")
    return request["contiguous"] and refusal(n, k, max(1, m // g), g) is None
