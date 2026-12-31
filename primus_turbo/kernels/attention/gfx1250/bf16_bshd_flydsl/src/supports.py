###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU.

The rules of ``interface.unsupported_reason`` on the shape. causal is not a word of a request: sq > sk is
answered as for the default causal call (refused), although a non-causal call of it runs."""

GQA_RATIOS = (1, 2, 4, 8, 16)
MAX_TENSOR_BYTES = 1 << 30


def supports(request) -> bool:
    b, sq, sk, hq, hk = (request[f] for f in ("b", "sq", "sk", "hq", "hk"))
    d = request["dqk"]
    return (
        d == request["dv"]
        and d in (64, 128)
        and hq % hk == 0
        and hq // hk in GQA_RATIOS
        and sq % 64 == 0
        and sk % 32 == 0
        and sq <= sk
        and 2 * d * max(b * sq * hq, b * sk * hk) <= MAX_TENSOR_BYTES
    )
