###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU.

The options of a call (window, sink, softmax_scale, deterministic) are not words of a request; the entry
refuses the ones it lacks (see ``contract`` in the manifest)."""


def supports(request) -> bool:
    hq, hk, dqk, dv = request["hq"], request["hk"], request["dqk"], request["dv"]
    if dqk != dv or hk <= 0 or hq % hk:
        return False
    group = hq // hk
    return (
        request["contiguous"]
        and request["sq"] <= request["sk"]
        and group & (group - 1) == 0
        and group <= 256
        and (hq * dqk) % 128 == 0
        and 2 * dqk * max(request["b"] * request["sq"] * hq, request["b"] * request["sk"] * hk) < 2**31
    )
