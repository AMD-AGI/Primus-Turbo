###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

LIMIT = 1 << 31  # bytes that a 32-bit offset of the scale repack reaches


def scales_fit(rows_a: int, g: int, n: int, k: int) -> bool:
    """Whether the scales of ``a``, and those of all of ``b`` in their slabs of 256 rows, are below ``LIMIT`` bytes."""
    slabs_b = -(-n // 256) * 256
    return max(rows_a, g * slabs_b) * (-(-k // 512) * 16) < LIMIT


def supports(request) -> bool:
    g, m, n, k = (request[f] for f in ("g", "m", "n", "k"))
    blocked_fits = request["operand_format"] != "b_k_blocked" or n * k < LIMIT  # a group's b in its K blocks
    return request["contiguous"] and scales_fit(m + 64 * g, g, n, k) and blocked_fits
