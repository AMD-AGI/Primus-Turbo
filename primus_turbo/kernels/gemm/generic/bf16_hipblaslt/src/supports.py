###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What hipBLASLt's GEMM takes beyond the manifest: contiguous operands and output (its launcher reads them with the
leading dimension of a packed matrix)."""


def supports(request):
    return bool(request["contiguous"])
