###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    return (
        request["dqk"] == 576
        and request["dv"] == 512
        and request["heads"] in (64, 128, 256)  # 64 heads per dQ workgroup, 256 % H == 0 for dsink
        and request["topk"] % 32 == 0
        and request["kv_rows"] * request["dqk"] * 2 < 1 << 32  # kv in one buffer resource
    )
