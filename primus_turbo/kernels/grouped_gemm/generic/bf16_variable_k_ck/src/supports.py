###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What CK's variable-K GEMM takes beyond the manifest: the shapes it computes right. Measured on gfx950: outside
these limits the kernel writes wrong values for part of the output, without an error; k is free. Held on gfx942 too
until measured there."""

M_ALIGNMENT = 2
N_ALIGNMENT = 8


def supports(request):
    return request["m"] % M_ALIGNMENT == 0 and request["n"] % N_ALIGNMENT == 0
