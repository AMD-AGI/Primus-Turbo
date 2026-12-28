###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

LIMIT = 1 << 31  # what a 32-bit offset reaches


def fits(m: int, n: int, k: int, out_bytes: int = 4) -> bool:
    """Whether 32-bit offsets reach the repacked scales (8 bytes per row and 128 columns, 4 rows of which are one
    vector), the 256 rows of ``a`` and ``b`` a tile reads and the 256 rows of ``out`` it writes."""
    rows = max(-(-m // 64) * 64, -(-n // 256) * 256)
    return rows * (k // 128) * 16 < LIMIT and 256 * max(k, n * out_bytes) < LIMIT


def supports(request) -> bool:
    return request["contiguous"] and fits(request["m"], request["n"], request["k"])
