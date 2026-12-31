###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    # every rank owns num_experts / num_ranks experts; the binding refuses the rest
    return request["contiguous"] and request["experts"] % request["ranks"] == 0
