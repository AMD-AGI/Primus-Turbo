###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU.

The same rules as ``unsupported_reason`` of ``entry.py`` (the shapes of the manifest already hold the head dims,
batch and heads), restated here so that this file imports nothing."""

SEQ_MULTIPLE = 256
I32_MAX = 2**31 - 1


def supports(request) -> bool:
    b, sq, sk, hq, hk = (request[f] for f in ("b", "sq", "sk", "hq", "hk"))
    return (
        request["dqk"] == 192
        and request["dv"] == 128
        and sq == sk
        and hq == hk
        and sq % SEQ_MULTIPLE == 0
        and b * sq * hq * request["dqk"] <= I32_MAX
        # at b > 1 in sbhd bytes also b * ceil(s / 192) * 192 * h * 384 < 2**32 (entry.py): no byte order here
    )
