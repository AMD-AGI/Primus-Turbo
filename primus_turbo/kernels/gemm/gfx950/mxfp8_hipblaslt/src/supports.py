###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What hipBLASLt's MXFP8 GEMM takes beyond the manifest: contiguous operands and output, m and n in multiples of 16
and k of 128, an output below 2**32 bytes (it finds no algorithm for a larger one), and an fp32 out only to add
into."""

_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}


def supports(request):
    m, n, k = request["m"], request["n"], request["k"]
    return (
        bool(request["contiguous"])
        and m % 16 == 0
        and n % 16 == 0
        and k % 128 == 0
        and m * n * _BYTES[request["out"]] < 1 << 32
        and (request["out"] != "fp32" or request["write"] == "add")
    )
