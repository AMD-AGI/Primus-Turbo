###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What CK's grouped-M GEMM takes beyond the manifest: the shapes it computes right. Measured on gfx950: outside
these limits the kernel writes wrong values for part of the output, without an error. Held on gfx942 too until
measured there."""

N_ALIGNMENT = 8
K_ALIGNMENT = {"NT": 64, "NN": 2}


def supports(request):
    return request["n"] % N_ALIGNMENT == 0 and request["k"] % K_ALIGNMENT[request["layout"]] == 0
