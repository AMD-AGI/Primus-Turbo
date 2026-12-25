###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

LIMIT = 1 << 32  # bytes a 32-bit offset reaches
AHEAD = 512  # rows past the end of a group that the loop may ask for


def fits(m: int, n: int, k: int) -> bool:
    """Whether 32-bit offsets reach one group's operands, however the ``k`` rows are split. With an odd m or n
    every other row is 2 bytes off the 4-byte alignment that its copy into LDS needs."""
    return m % 2 == 0 and n % 2 == 0 and (k + AHEAD) * max(m, n) * 2 < LIMIT


def out_fits(g: int, m: int, n: int, trans_c: bool) -> bool:
    """The transposed store reaches all of ``out`` with one 32-bit offset; the other one only a tile's rows."""
    return not trans_c or g * m * n * 2 < LIMIT


def supports(request) -> bool:
    g, m, n, k = (request[field] for field in ("g", "m", "n", "k"))
    return request["contiguous"] and fits(m, n, k) and out_fits(g, m, n, request["trans_c"])
