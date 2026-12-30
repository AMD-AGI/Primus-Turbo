###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""

ROW_ALIGN = {"bf16": 8, "fp32": 4, "fp8_e4m3": 128}  # a row is 16 bytes; FP8 rows carry hidden / 128 scales


def supports(request) -> bool:
    ranks, experts = request["ranks"], request["experts"]
    return (
        request["contiguous"]
        and experts % ranks == 0
        and experts // ranks <= 128
        and request["topk"] <= experts
        and request["hidden"] % ROW_ALIGN[request["precision"]] == 0
    )
