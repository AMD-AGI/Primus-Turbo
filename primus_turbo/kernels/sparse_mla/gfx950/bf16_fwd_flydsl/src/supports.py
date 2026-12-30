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
        and request["heads"] % 64 == 0  # H // 64 workgroups of 64 heads: main accepts 32 | H and fails
        and request["topk"] % 32 == 0
        and request["kv_rows"] * request["dqk"] * 2 < 1 << 32  # kv in one buffer resource
    )
