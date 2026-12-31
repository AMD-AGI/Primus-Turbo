###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

LIMIT = 1 << 31  # what the kernel's 32-bit products of an index and a stride reach


def fits(m: int, n: int, k: int) -> bool:
    """Whether the offsets that the kernel forms in 32 bits, a row of ``a`` or ``b`` times ``k`` and a row of one
    group's ``out`` times ``n``, are below ``LIMIT``: past it main's kernel faulted the GPU (m = n = 128,
    k = 16909440 on gfx950)."""
    return m * k < LIMIT and n * k < LIMIT and m * n < LIMIT


def supports(request) -> bool:
    return request["contiguous"] and fits(request["m"], request["n"], request["k"])
