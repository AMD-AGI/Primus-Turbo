###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU.

The rules of ``unsupported_reason`` in ``entry.py`` (main's gate), restated so that this file imports nothing."""

SEQ_MULTIPLE = 64
ROWS_B = 192


def supports(request) -> bool:
    b, sq, sk, hq, hk = (request[f] for f in ("b", "sq", "sk", "hq", "hk"))
    k_bytes = b * hq * sk * 192 * 2
    padded_bytes = b * hq * (-(-sk // ROWS_B) * ROWS_B) * 192 * 2
    return (
        request["dqk"] == 192
        and request["dv"] == 128
        and hq == hk
        and b * hq < 1 << 16
        and sq % SEQ_MULTIPLE == 0
        and sk % SEQ_MULTIPLE == 0
        and sq <= sk
        and k_bytes < 1 << 31
        and padded_bytes < 1 << 32
    )
