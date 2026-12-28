###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The kernels of the grouped GEMM outside the Kernel Cells: the libraries it launches, one module each
(``ck.py``, ``hipblaslt.py``), and where each one computes which contract right (:data:`COMPUTES`).

A module holds a library's backends: for each contract it runs, the forms of a call it runs (``KernelBackend.TAKES``),
its admission (``can_handle``) and its launch. Which library runs a call is the dispatch's choice
(``primus_turbo/dispatch/grouped_gemm``). Nothing here imports the dispatch.

The keys of :data:`COMPUTES` are the contracts of FP8 scaled per tensor or per row, which have no harness yet
(``grouped_gemm_fp8``, ``grouped_gemm_fp8_variable_k``); the bf16 / fp16 GEMMs of the libraries are Cells.
"""

from typing import Dict, FrozenSet, Mapping

import torch

from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import float8_e4m3, float8_e5m2

__all__ = ["COMPUTES", "FP8_DTYPES", "computes", "library_runs"]

_CK = frozenset({"ck"})
_HIPBLASLT = frozenset({"hipblaslt"})
_BOTH = _CK | _HIPBLASLT

# contract -> the libraries that compute it right, on every architecture without a line of its own below
COMMON: Dict[str, FrozenSet[str]] = {
    "grouped_gemm_fp8": _BOTH,
    "grouped_gemm_fp8_variable_k": _BOTH,
}

# architecture (``primus_turbo.common.device.arch_of``) -> contract -> the libraries that compute it right there
COMPUTES: Dict[str, Mapping[str, FrozenSet[str]]] = {
    # CK has no gfx1250 kernels
    "gfx1250": {contract: _HIPBLASLT for contract in COMMON},
}


def computes(arch: str, library: str, contract: str) -> bool:
    """Whether a library (``ck``, ``hipblaslt``) computes a contract right on an architecture."""
    return library in COMPUTES.get(arch, COMMON).get(contract, ())


def library_runs(a, library: str, contract: str) -> bool:
    """Whether a library computes the calls of a contract right on the GPU of ``a``."""
    return computes(arch_of(a.device.index), library, contract)


# (a, b, out) dtypes of the FP8 grouped GEMMs of CK and hipBLASLt: one FP8 format for both operands, or E4M3 with E5M2,
# into fp16 or bf16
FP8_DTYPES = frozenset(
    (
        (float8_e4m3, float8_e4m3, torch.float16),
        (float8_e4m3, float8_e4m3, torch.bfloat16),
        (float8_e5m2, float8_e5m2, torch.float16),
        (float8_e5m2, float8_e5m2, torch.bfloat16),
    )
    + (
        (float8_e4m3, float8_e5m2, torch.float16),
        (float8_e4m3, float8_e5m2, torch.bfloat16),
        (float8_e5m2, float8_e4m3, torch.float16),
        (float8_e5m2, float8_e4m3, torch.bfloat16),
    )
)
