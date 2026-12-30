###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What hipBLASLt's tensorwise FP8 GEMM takes beyond the manifest: contiguous operands and output, and an fp32 out to
overwrite only on gfx950, where it is measured right with the harness; elsewhere only to add into. A call whose
architecture is not said is held to the others'."""


def supports(request):
    fp32_ok = request["out"] != "fp32" or request["write"] == "add" or request.get("arch") == "gfx950"
    return bool(request["contiguous"]) and fp32_ok
