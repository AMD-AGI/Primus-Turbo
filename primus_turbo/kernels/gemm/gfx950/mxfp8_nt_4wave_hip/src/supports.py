###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


def supports(request) -> bool:
    # the scale preshuffle works on 16 rows at a time; the pipeline on K blocks of 128. Above the claimed shapes
    # (TURBO runs those): the 32-bit buffer descriptors and offsets of the kernel, as gemm.cu checks them
    m, n, k = request["m"], request["n"], request["k"]
    return (
        request["contiguous"]
        and m % 16 == 0
        and n % 16 == 0
        and k % 128 == 0
        and k < 2**23
        and m * k < 2**32
        and n * k < 2**32
    )
