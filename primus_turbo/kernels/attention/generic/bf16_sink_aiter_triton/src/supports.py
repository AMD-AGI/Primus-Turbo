###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which shapes inside the declared ones the Cell takes. Pure: no framework, no GPU. The entry refuses the same."""

HEAD_DIMS = (16, 32, 64, 128, 256)


def supports(request) -> bool:
    return (
        request["hq"] % request["hk"] == 0  # GQA / MQA: whole groups of query heads per kv head
        and request["dqk"] == request["dv"]
        and request["dqk"] in HEAD_DIMS  # AITER's Triton kernels pad a head dim to a power of two
    )
