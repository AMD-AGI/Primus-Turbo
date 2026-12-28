###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What hipBLASLt's tensorwise FP8 GEMM takes beyond the manifest: contiguous operands and output, and an fp32 out only
to add into."""


def supports(request):
    return bool(request["contiguous"]) and (request["out"] != "fp32" or request["write"] == "add")
