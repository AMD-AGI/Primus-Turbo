###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

LIMIT = 1 << 31  # bytes a 32-bit offset reaches


def fits(n: int, k: int) -> bool:
    """Whether k is whole K steps, and 32-bit offsets reach one group's b, and 256 rows of a and of out.
    An odd n leaves every other row of b 2 bytes off the 4-byte alignment that its copy into LDS needs."""
    return k % 64 == 0 and n % 2 == 0 and n * k * 2 < LIMIT and 512 * max(n, k) < LIMIT


def supports(request) -> bool:
    return request["contiguous"] and fits(request["n"], request["k"])
