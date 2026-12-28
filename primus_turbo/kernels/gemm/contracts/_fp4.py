###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contracts of the MXFP4 GEMM: its operands come as packed E2M1 codes and E8M0 inverse scales, raw or already in
AITER's layout (``preshuffled``). Each is a contract of its own, with no harness and so no Kernel Cells."""

__all__ = ["contract_of"]


def contract_of(preshuffled: bool) -> str:
    """The contract of MXFP4 operands, its key in ``defaults`` and ``libraries``: raw E8M0 scales, or scales and ``b``
    already in AITER's layout."""
    return "gemm_mxfp4_preshuffled" if preshuffled else "gemm_mxfp4"
