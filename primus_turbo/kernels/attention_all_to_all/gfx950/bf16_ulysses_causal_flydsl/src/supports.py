###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU.

``s`` is the global sequence, ``ranks`` x the tokens of one rank (a multiple of 128 in [1024, 4096]);
``hq`` / ``hk`` are the heads of the whole model layer, split over the ranks."""

# (q heads per rank, kv heads per rank, dqk, dv) the tests cover
LOCAL_HEADS = ((16, 2, 128, 128), (8, 1, 128, 128), (8, 2, 128, 128), (8, 8, 192, 128), (16, 16, 192, 128))
WORLD_SIZES = (2, 4)


def supports(request) -> bool:
    n = request["ranks"]
    m, rest = divmod(request["s"], n)
    return (
        n in WORLD_SIZES
        and rest == 0
        and m % 128 == 0
        and 1024 <= m <= 4096
        and request["hq"] % n == 0
        and request["hk"] % n == 0
        and (request["hq"] // n, request["hk"] // n, request["dqk"], request["dv"]) in LOCAL_HEADS
    )
