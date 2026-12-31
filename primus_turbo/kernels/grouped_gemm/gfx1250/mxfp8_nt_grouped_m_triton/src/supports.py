###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

LIMIT = 1 << 31  # what the kernel's 32-bit products of an index and a stride reach


def fits(n: int, k: int) -> bool:
    """Whether the offsets of one group of ``b`` (``n`` rows of ``k`` codes), which the kernel forms in 32 bits, are
    below ``LIMIT``: past it main's kernel faulted the GPU (n = 16384, k = 131200 on gfx950)."""
    return n * k < LIMIT


def supports(request) -> bool:
    return request["contiguous"] and fits(request["n"], request["k"])
