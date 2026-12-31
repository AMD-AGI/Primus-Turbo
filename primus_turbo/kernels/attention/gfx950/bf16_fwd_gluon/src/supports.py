###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell computes, by their shape fields alone. Pure: no framework, no
GPU. What a request does not carry (causal with sq > sk, storage order, window, sink) the entry refuses."""


def supports(request) -> bool:
    return (
        request.get("precision", "bf16") in ("bf16", "fp16")
        and request["hq"] % request["hk"] == 0
        and 0 < request["dv"] <= request["dqk"] <= 256
    )
