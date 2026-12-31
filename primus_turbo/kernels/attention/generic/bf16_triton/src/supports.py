###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes, forward and backward. Pure: no framework, no GPU."""

MAX_ELEMENTS = 2**31 - 1  # the kernels address every tensor with 32-bit offsets


def supports(request) -> bool:
    b, sq, sk, hq, hk = (request[f] for f in ("b", "sq", "sk", "hq", "hk"))
    dqk, dv = request["dqk"], request["dv"]
    return (
        hq % hk == 0
        and dqk % 2 == 0
        and (dv == dqk or hq == hk)  # the forward also takes dv != dqk with GQA; the backward does not
        and max(b * sq * hq * dqk, b * sk * hk * dqk) <= MAX_ELEMENTS
    )
