###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell computes, by their shape fields alone. Pure: no framework, no
GPU. What a request does not carry (scale, window, sink, strides, the Triton's compiler options) the entry refuses."""


def supports(request) -> bool:
    return (
        request.get("precision", "bf16") in ("bf16", "fp16")
        and (request["dqk"], request["dv"]) == (192, 128)  # head dims (128, 128) are refused until validated
        and request["sq"] == request["sk"]
        and request["sq"] % 256 == 0
        and request["hq"] == request["hk"]
        and request["sq"] * request["hq"] * request["dqk"] * 2 <= 2**31
    )
