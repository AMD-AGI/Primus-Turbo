###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What runs a grouped GEMM on each architecture when nobody asks for anything else: one small file per architecture,
data only. This is the one place of the grouped dispatch that names an architecture or a Kernel Cell.

A Cell becomes a candidate of auto-tune, and can be pinned, by its directory alone. It becomes what a backend runs by
default only by a line here, in a PR of its own. The fields are those of :class:`Defaults`; their contracts are the
names of the harnesses in ``kernels/grouped_gemm/_harness``: ``grouped_gemm`` (layouts NT and NN),
``grouped_gemm_variable_k`` (TN), ``grouped_gemm_mxfp8`` and ``grouped_gemm_mxfp8_variable_k`` (NT). The grouped GEMM
of FP8 operands scaled per tensor or per row has no harness: its contracts, ``grouped_gemm_fp8`` and
``grouped_gemm_fp8_variable_k``, are the libraries' alone. CK's work-stealing kernels are contracts of their own,
``grouped_gemm_work_steal`` and ``grouped_gemm_variable_k_work_steal``. Where a library computes a contract right is
not a choice, and is in ``kernels/grouped_gemm/libraries``.
"""

import functools
import importlib
from typing import Dict, FrozenSet, Mapping, NamedTuple, Optional, Tuple

from primus_turbo.common.backend import BackendType

__all__ = ["DefaultCell", "Defaults", "cell", "of"]


class DefaultCell(NamedTuple):
    """The Cell of the architecture that a backend runs for a contract and layout when Cells are not asked for.
    ``any_shape``: also for shapes above the ranges its manifest claims, which are what its tests cover: no dimension
    below the lower end of a range, and accepted by its ``supports`` function. Its entry then refuses what it cannot
    compute."""

    name: str
    any_shape: bool = False


class Defaults(NamedTuple):
    # contract -> the backend that runs it when nothing is pinned and auto-tune is off; without one, the library's:
    # CK where it is built, computes the contract here and takes the call, else hipBLASLt (neither runs MXFP8)
    backend: Mapping[str, BackendType] = {}
    # (technology, contract, layout) -> what the backend of that technology runs
    cells: Mapping[Tuple[str, str, str], DefaultCell] = {}


@functools.lru_cache(maxsize=None)
def of(arch: str) -> Defaults:
    """The defaults of an architecture (``primus_turbo.common.device.arch_of``); without a file of its own it has the
    library backends and no Cells."""
    try:
        return importlib.import_module(f"{__name__}.{arch}").DEFAULTS
    except ModuleNotFoundError as e:
        if e.name != f"{__name__}.{arch}":
            raise
        return Defaults()


@functools.lru_cache(maxsize=None)
def cell(arch: str, technology: str, contract: str, layout: str) -> Optional[Tuple[str, bool]]:
    """``(kernel ID, any_shape)`` of the Cell that the backend of a technology runs for a contract and layout, or
    None."""
    found = of(arch).cells.get((technology, contract, layout))
    if found is None:
        return None
    return (
        f"grouped_gemm/{found.name}" if "/" in found.name else f"grouped_gemm/{arch}/{found.name}",
        found.any_shape,
    )


def library_cells(ck: bool = False) -> Dict[Tuple[str, str, str], DefaultCell]:
    """What the backends of the libraries run: their bf16 / fp16 Cells, generic ones that list the architectures they
    compute right on; CK's where it runs (``ck``: gfx942, gfx950)."""
    cells = {
        ("hipblaslt", "grouped_gemm", "NT"): DefaultCell("generic/bf16_grouped_m_hipblaslt"),
        ("hipblaslt", "grouped_gemm", "NN"): DefaultCell("generic/bf16_grouped_m_hipblaslt"),
        ("hipblaslt", "grouped_gemm_variable_k", "TN"): DefaultCell("generic/bf16_variable_k_hipblaslt"),
    }
    if ck:
        cells.update(
            {
                ("ck", "grouped_gemm", "NT"): DefaultCell("generic/bf16_grouped_m_ck"),
                ("ck", "grouped_gemm", "NN"): DefaultCell("generic/bf16_grouped_m_ck"),
                ("ck", "grouped_gemm_variable_k", "TN"): DefaultCell("generic/bf16_variable_k_ck"),
            }
        )
    return cells
