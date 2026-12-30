###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes, forward and backward. Pure: no framework, no GPU."""

BLOCK = 64  # one scale per block of 64 rows of q, k and v
MAX_ELEMENTS = 2**31 - 1  # the kernels address every tensor with 32-bit offsets


def supports(request) -> bool:
    b, sq, sk, hq, hk = (request[f] for f in ("b", "sq", "sk", "hq", "hk"))
    dqk, dv = request["dqk"], request["dv"]
    return (
        sq % BLOCK == 0
        and sk % BLOCK == 0
        and hq % hk == 0
        and dqk % 2 == 0
        and dv % 2 == 0
        and (dv == dqk or hq == hk)  # the forward also takes dv != dqk with GQA; the backward does not
        and max(b * sq * hq * max(dqk, dv), b * sk * hk * max(dqk, dv)) <= MAX_ELEMENTS
    )
