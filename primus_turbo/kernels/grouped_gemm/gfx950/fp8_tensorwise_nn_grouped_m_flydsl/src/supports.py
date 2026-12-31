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


def fits(m: int, n: int, k: int) -> bool:
    """Whether the rows of a (k bytes) and of b (n bytes) start 4-byte aligned, the offsets of the groups (int32 low
    words) reach every row, and 32-bit offsets the 256 rows of a, of one b and of out (2 bytes an element) that a tile
    reads or writes."""
    return k % ROW_ALIGN == 0 and n % ROW_ALIGN == 0 and m < LIMIT and 512 * max(n, k) < LIMIT


def persistent_fits(n: int) -> bool:
    """Whether the persistent kernel (cap_cu) can store out: it writes 16 bytes of a row at once, which needs rows of
    out (2n bytes) 16-byte aligned."""
    return n % 8 == 0


def supports(request) -> bool:
    n = request["n"]
    return (
        request["contiguous"]
        and fits(request["m"], n, request["k"])
        and (not request["cap_cu"] or persistent_fits(n))
    )
