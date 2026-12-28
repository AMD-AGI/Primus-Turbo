###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What CK's FP8 grouped-M GEMM takes beyond the manifest: the shapes it computes right. Measured with the harness: on
gfx950 the kernels write wrong values, and other ones from run to run, unless n and k are multiples of 128; on gfx942
they are right for every shape the harness requires. A call whose architecture is not said is held to gfx950's."""


def supports(request):
    if request.get("arch") == "gfx942":
        return True
    return request["n"] % 128 == 0 and request["k"] % 128 == 0
