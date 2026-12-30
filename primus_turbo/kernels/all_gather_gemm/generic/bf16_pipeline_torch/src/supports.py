###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes, in its default form (num_splits=2). Pure: no
framework, no GPU."""


def supports(request) -> bool:
    return bool(request["contiguous"]) and request["ranks"] >= 2 and request["m"] % 2 == 0
