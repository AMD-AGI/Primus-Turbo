###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The kernels of the dense GEMM outside the Kernel Cells: the libraries it launches, one module each
(``hipblaslt.py``, ``ck.py``, ``aiter.py``), and where each one computes which contract right (:data:`COMPUTES`).

A module holds a library's backends: for each contract it runs, the forms of a call it runs (``KernelBackend.TAKES``,
in the words of the harness), its admission (``can_handle``: the shapes, alignments and sizes its kernels take, read
from the request metadata where the contract has words) and its launch. Which library runs a call is not said here:
that is the dispatch's choice (``dispatch*.py``, ``defaults/``). Nothing here imports the dispatch.

The keys of :data:`COMPUTES` are contracts: the names of the harnesses in ``kernels/gemm/_harness``, and those that
have none: ``gemm_mxfp4`` (raw E8M0 scales), ``gemm_mxfp4_preshuffled`` (scales and ``b`` already in AITER's layout)
and ``gemm_mxfp6``.
"""

from typing import Dict, FrozenSet, Mapping

import torch

from primus_turbo.common.low_precision import float8_e4m3, float8_e5m2
from primus_turbo.kernels._request import dtype_name

__all__ = ["COMPUTES", "FP4_GEMM_MAX_OUT_BYTES", "FP8_DTYPES", "computes", "fp4_gemm_out_fits"]

_HIPBLASLT = frozenset({"hipblaslt"})
_CK = frozenset({"ck"})
_AITER = frozenset({"aiter"})

# contract -> the libraries that compute it right, on every architecture whose line below does not say otherwise
COMMON: Dict[str, FrozenSet[str]] = {
    "gemm": _HIPBLASLT,
    "gemm_fp8_tensorwise": _HIPBLASLT | _CK,
    "gemm_fp8_rowwise": _CK,
    "gemm_fp8_blockwise": _CK,
}

# architecture (``primus_turbo.common.device.arch_of``) -> contract -> the libraries that compute it right there
COMPUTES: Dict[str, Mapping[str, FrozenSet[str]]] = {
    "gfx942": COMMON,  # no MXFP8, MXFP6 or MXFP4 GEMM
    "gfx950": {
        **COMMON,
        "gemm_mxfp8": _HIPBLASLT,
        "gemm_mxfp6": _AITER,
        "gemm_mxfp4": _HIPBLASLT | _AITER,
        "gemm_mxfp4_preshuffled": _AITER,
    },
    # CK does not run there, and hipBLASLt's MXFP8 GEMM is not correct
    "gfx1250": {"gemm": _HIPBLASLT, "gemm_fp8_tensorwise": _HIPBLASLT, "gemm_mxfp4": _HIPBLASLT},
}

# an architecture without a line in COMPUTES
OTHER: Mapping[str, FrozenSet[str]] = {**COMMON, "gemm_mxfp8": _HIPBLASLT, "gemm_mxfp4": _HIPBLASLT}


def computes(arch: str, library: str, contract: str) -> bool:
    """Whether a library (``hipblaslt``, ``ck``, ``aiter``) computes a contract right on an architecture."""
    return library in COMPUTES.get(arch, OTHER).get(contract, ())


# The hipBLASLt and AITER FP4 GEMMs cannot write an output of 2**32 bytes or more: 2**31 elements of a 16-bit
# output, 2**30 of an fp32 one (hipBLASLt accumulating into an fp32 buffer). hipBLASLt finds no algorithm, and AITER
# writes wrong values into the rows of the tile that crosses the boundary. Both refuse such a GEMM.
FP4_GEMM_MAX_OUT_BYTES = 1 << 32


def fp4_gemm_out_fits(a, b, out_dtype) -> bool:
    """Whether the NT GEMM ``[M, N] = a [M, K] @ b [N, K]^T`` writes fewer than ``FP4_GEMM_MAX_OUT_BYTES`` bytes of
    ``out_dtype``. Plain arithmetic, safe inside compiled regions."""
    return a.size(0) * b.size(0) * out_dtype.itemsize < FP4_GEMM_MAX_OUT_BYTES


# (a, b, out) dtype names, as the request metadata has them, of the FP8 GEMMs of hipBLASLt and CK: one FP8 format for
# both operands, or E4M3 with E5M2, into fp16 or bf16
FP8_DTYPES: FrozenSet[tuple] = frozenset(
    (dtype_name(a), dtype_name(b), dtype_name(out))
    for a, b in (
        (float8_e4m3, float8_e4m3),
        (float8_e5m2, float8_e5m2),
        (float8_e4m3, float8_e5m2),
        (float8_e5m2, float8_e4m3),
    )
    for out in (torch.float16, torch.bfloat16)
)
