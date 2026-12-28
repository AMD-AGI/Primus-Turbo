###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The kernels of the grouped GEMM outside the Kernel Cells: the libraries it launches, one module each
(``ck.py``, ``hipblaslt.py``), and where each one computes which contract right (:data:`COMPUTES`).

A module holds a library's backends: for each contract it runs, the forms of a call it runs (``KernelBackend.TAKES``),
its admission (``can_handle``) and its launch. Which library runs a call is the dispatch's choice
(``kernels/grouped_gemm/dispatch*.py``, ``defaults/``). Nothing here imports the dispatch.

The keys of :data:`COMPUTES` are contracts: the names of the harnesses in ``kernels/grouped_gemm/_harness``, those of
FP8 scaled per tensor or per row, which have none (``grouped_gemm_fp8``, ``grouped_gemm_fp8_variable_k``), and CK's
work-stealing kernels, contracts of their own (``grouped_gemm_work_steal``, ``grouped_gemm_variable_k_work_steal``).
"""

from typing import Dict, FrozenSet, Mapping

import torch

from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import float8_e4m3, float8_e5m2

__all__ = ["BF16_DTYPES", "COMPUTES", "FP8_DTYPES", "computes", "library_runs", "runs"]

_CK = frozenset({"ck"})
_HIPBLASLT = frozenset({"hipblaslt"})
_BOTH = _CK | _HIPBLASLT

# contract -> the libraries that compute it right, on every architecture without a line of its own below
COMMON: Dict[str, FrozenSet[str]] = {
    "grouped_gemm": _BOTH,
    "grouped_gemm_variable_k": _BOTH,
    "grouped_gemm_fp8": _BOTH,
    "grouped_gemm_fp8_variable_k": _BOTH,
}

# architecture (``primus_turbo.common.device.arch_of``) -> contract -> the libraries that compute it right there
COMPUTES: Dict[str, Mapping[str, FrozenSet[str]]] = {
    "gfx950": {
        **COMMON,
        # The work-stealing kernels need 4 more bytes of LDS, for the atomicAdd broadcast slot: they fit on gfx950, not
        # in gfx942's 64 KB, where CK stubs them out.
        "grouped_gemm_work_steal": _CK,
        "grouped_gemm_variable_k_work_steal": _CK,
    },
    # CK has no gfx1250 kernels
    "gfx1250": {contract: _HIPBLASLT for contract in COMMON},
}


def computes(arch: str, library: str, contract: str) -> bool:
    """Whether a library (``ck``, ``hipblaslt``) computes a contract right on an architecture."""
    return library in COMPUTES.get(arch, COMMON).get(contract, ())


def library_runs(a: torch.Tensor, library: str, contract: str, schedule: str = "static") -> bool:
    """Whether a library computes the calls of a contract right on the GPU of ``a``. CK's work-stealing kernels, for
    ``schedule="work_steal"``, are contracts of their own."""
    contract = f"{contract}_work_steal" if schedule == "work_steal" else contract
    return computes(arch_of(a.device.index), library, contract)


def runs(device: int, library: str, contract: str, schedule: str = "static") -> bool:
    """:func:`library_runs` of the GPU of a call's metadata (-1: the current GPU, as for a tensor on the host)."""
    contract = f"{contract}_work_steal" if schedule == "work_steal" else contract
    return computes(arch_of(None if device < 0 else device), library, contract)


BF16_DTYPES = ("float16", "bfloat16")  # of the bf16 / fp16 grouped GEMMs, as the request metadata names them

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
