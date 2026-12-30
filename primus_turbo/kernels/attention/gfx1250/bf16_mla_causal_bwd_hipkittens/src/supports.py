###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU.

The rules of ``unsupported_reason`` in ``bind.py`` (the FlyDSL MLA gate, then main's ``_mla_shape_reason``),
restated so that this file imports nothing."""


def supports(request) -> bool:
    b, sq, sk, hq, hk = (request[f] for f in ("b", "sq", "sk", "hq", "hk"))
    return (
        request["dqk"] == 192
        and request["dv"] == 128
        and hq == hk
        and b * hq < 1 << 16
        and sq % 64 == 0
        and sk % 64 == 0
        and sq <= sk
        and b * hq * sk * 384 < 1 << 31
        and b * hq * (-(-sk // 192) * 192) * 384 < 1 << 32
        and sq % 384 in (0, 256)
        and b * hq * sk <= 512 * 4096
    )
