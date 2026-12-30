###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

LIMIT = 1 << 31  # what a 32-bit offset reaches
ROW_ALIGN = (
    4  # bytes: the copies to LDS read each row of a and b from a 4-byte aligned offset, or read wrong bytes
)
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}


def wide(m: int, n: int, k: int) -> bool:
    """Whether the rows of a or b span 2^32 bytes or more: then only the masked kernel, with 64-bit addresses for
    every load, runs."""
    return m * k >= 1 << 32 or n * k >= 1 << 32


def fits(m: int, n: int, k: int, out_bytes: int) -> bool:
    """Whether the rows of a (m bytes) and of b (n bytes) start 4-byte aligned, the offsets of the groups (int32 low
    words) reach every row of a and b, and 32-bit offsets one group's out, which an empty group has zero-filled in one
    range."""
    return m % ROW_ALIGN == 0 and n % ROW_ALIGN == 0 and k < LIMIT and m * n * out_bytes < LIMIT


def supports(request) -> bool:
    m, n, k, out = request["m"], request["n"], request["k"], request["out"]
    if not request["contiguous"] or not fits(m, n, k, _BYTES[out]):
        return False
    # An fp32 out is stored by the 4-wave kernel only.
    return out != "fp32" or not wide(m, n, k)
