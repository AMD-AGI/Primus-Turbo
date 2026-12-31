###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What runs a grouped GEMM on each architecture when nobody asks for anything else: one small file per architecture,
data only. This is the one place of the grouped dispatch that names an architecture or a Kernel Cell.

A Cell becomes a candidate of auto-tune, and can be pinned, by its directory alone. It becomes what a backend runs by
default only by a line here, in a PR of its own. The fields are those of :class:`Defaults`; their contracts are the
names of the modules in ``pytorch/ops/grouped_gemm/contracts``: ``grouped_gemm`` (layouts NT and NN),
``grouped_gemm_variable_k`` (TN), ``grouped_gemm_fp8_tensorwise`` and ``grouped_gemm_fp8_rowwise`` (NT and NN), their
``_variable_k`` counterparts (TN), ``grouped_gemm_mxfp8`` and ``grouped_gemm_mxfp8_variable_k`` (NT). The kernels of
the libraries, CK's and hipBLASLt's, are Cells like the others; where one computes a contract right is the
architectures of its manifest.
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
    # CK where its Cell of the contract loads, else hipBLASLt (neither runs MXFP8)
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
    """What the backends of the libraries run: their Cells, generic ones that list the architectures they compute
    right on; CK's where it runs (``ck``: gfx942, gfx950). hipBLASLt runs FP8 scaled per tensor only."""
    cells = {
        ("hipblaslt", "grouped_gemm", "NT"): DefaultCell("generic/bf16_grouped_m_hipblaslt"),
        ("hipblaslt", "grouped_gemm", "NN"): DefaultCell("generic/bf16_grouped_m_hipblaslt"),
        ("hipblaslt", "grouped_gemm_variable_k", "TN"): DefaultCell("generic/bf16_variable_k_hipblaslt"),
        ("hipblaslt", "grouped_gemm_fp8_tensorwise", "NT"): DefaultCell(
            "generic/fp8_tensorwise_grouped_m_hipblaslt"
        ),
        ("hipblaslt", "grouped_gemm_fp8_tensorwise", "NN"): DefaultCell(
            "generic/fp8_tensorwise_grouped_m_hipblaslt"
        ),
        ("hipblaslt", "grouped_gemm_fp8_tensorwise_variable_k", "TN"): DefaultCell(
            "generic/fp8_tensorwise_variable_k_hipblaslt"
        ),
    }
    if ck:
        for layout in ("NT", "NN"):
            cells[("ck", "grouped_gemm", layout)] = DefaultCell("generic/bf16_grouped_m_ck")
            for scaled in ("tensorwise", "rowwise"):
                cells[("ck", f"grouped_gemm_fp8_{scaled}", layout)] = DefaultCell(
                    f"generic/fp8_{scaled}_grouped_m_ck"
                )
        cells[("ck", "grouped_gemm_variable_k", "TN")] = DefaultCell("generic/bf16_variable_k_ck")
        for scaled in ("tensorwise", "rowwise"):
            cells[("ck", f"grouped_gemm_fp8_{scaled}_variable_k", "TN")] = DefaultCell(
                f"generic/fp8_{scaled}_variable_k_ck"
            )
    return cells
