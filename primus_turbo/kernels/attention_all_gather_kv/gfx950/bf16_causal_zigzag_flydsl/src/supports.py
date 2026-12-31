###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU.

``s`` is the global sequence, cut into ``2 * ranks`` chunks of a multiple of 128 tokens (256 with head dim 64,
as main's backward plan needs), at least 256."""

HEADS = ((32, 4, 128), (32, 8, 128), (64, 8, 64))  # (hq, hk, d) the tests cover
WORLD_SIZES = (2, 4)


def supports(request) -> bool:
    chunk, rest = divmod(request["s"], 2 * request["ranks"])
    return (
        request["ranks"] in WORLD_SIZES
        and (request["hq"], request["hk"], request["d"]) in HEADS
        and rest == 0
        and chunk % (256 if request["d"] == 64 else 128) == 0
        and chunk >= 256
    )
