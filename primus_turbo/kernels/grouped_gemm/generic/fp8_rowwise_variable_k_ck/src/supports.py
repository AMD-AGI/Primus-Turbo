###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What CK's FP8 variable-K GEMM takes beyond the manifest: the shapes it computes right. Measured with the harness: on
gfx950 the kernels write wrong values, and other ones from run to run, unless the columns of the second operand the
launcher gets, n (m for ``trans_c``, which exchanges the operands), are a multiple of 128; on gfx942 they are right
for every shape the harness requires. A call whose architecture is not said is held to gfx950's."""


def supports(request):
    if request.get("arch") == "gfx942":
        return True
    return (request["m"] if request["trans_c"] else request["n"]) % 128 == 0
