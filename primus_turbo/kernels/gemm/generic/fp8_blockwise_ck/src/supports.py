###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What CK's blockwise FP8 GEMM takes beyond the manifest: contiguous operands and output, and the shapes it
computes right. Measured on gfx942 and gfx950: outside these limits the kernel writes wrong or no values for part of
the output, and other ones from run to run. In TN, trans_c runs the exchanged product, whose m and n are the call's
n and m."""


def supports(request):
    m, n, k, layout = request["m"], request["n"], request["k"], request["layout"]
    if request["trans_c"] and layout == "TN":
        m, n = n, m
    trans_lhs = layout[0] == "T"
    ok = bool(request["contiguous"]) and n % 8 == 0
    ok = ok and (m % 4 == 0 if trans_lhs else k % 32 == 0)
    # whole blocks of 128 along n in every layout, and along k for NT and NN; at least two blocks along k (a single
    # one gets a second, out-of-range tile)
    ok = ok and n % 128 == 0 and k > 128 and (trans_lhs or k % 128 == 0)
    return ok
