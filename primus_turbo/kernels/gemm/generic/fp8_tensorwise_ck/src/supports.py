###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What CK's tensorwise FP8 GEMM takes beyond the manifest: contiguous operands and output, and the shapes it
computes right. Measured on gfx942 and gfx950: outside these limits the kernel writes wrong or no values for part of
the output, and other ones from run to run. Operands of two formats only on gfx950: on gfx942 CK computes them wrong
at k = 64. A call whose architecture is not said is held to gfx942's."""

ONE_FORMAT = ("fp8_e4m3", "fp8_e5m2")


def supports(request):
    m, n, k, layout = request["m"], request["n"], request["k"], request["layout"]
    trans_lhs = layout[0] == "T"
    ok = bool(request["contiguous"]) and n % 8 == 0
    ok = ok and (m % 4 == 0 if trans_lhs else k % 32 == 0)
    return ok and (request["precision"] in ONE_FORMAT or request.get("arch") == "gfx950")
