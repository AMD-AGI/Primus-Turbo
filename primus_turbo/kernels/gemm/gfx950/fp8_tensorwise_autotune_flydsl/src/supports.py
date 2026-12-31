###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

# The fields that are the row lengths of a and b, by layout: the loads into LDS move 4-byte words, so each is a
# multiple of 4 (src/entry.py refuses the rest).
ROWS = {"NT": ("k",), "NN": ("k", "n"), "TN": ("m", "n")}


def supports(request) -> bool:
    # the entry refuses operands, and an output it adds to, that are not contiguous
    rows = ROWS.get(request["layout"])
    return rows is not None and request["contiguous"] and not any(request[f] % 4 for f in rows)
