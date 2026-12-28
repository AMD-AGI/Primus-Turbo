###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What runs a dense GEMM on each architecture when nobody asks for anything else: one small file per architecture,
data only. This is the one place of the dispatch that names an architecture or a Kernel Cell.

A Cell becomes a candidate of auto-tune, and can be pinned, by its directory alone. It becomes what a backend runs by
default only by a line here, in a PR of its own. The fields are those of :class:`Defaults`; their keys are contracts:
the names of the harnesses in ``kernels/gemm/_harness``, and those that have none: ``gemm_mxfp4`` (raw E8M0 scales),
``gemm_mxfp4_preshuffled`` (scales and ``b`` already in AITER's layout) and ``gemm_mxfp6``. Where a library computes a
contract right is not a choice, and is in ``kernels/gemm/libraries``.
"""

import functools
import importlib
from typing import Dict, FrozenSet, Mapping, NamedTuple, Optional, Tuple

from primus_turbo.common.backend import BackendType

__all__ = ["DefaultCell", "Defaults", "cell", "of"]


class DefaultCell(NamedTuple):
    """The Cell a backend runs for a contract when Cells are not asked for: ``name``, of a Cell of the architecture, or
    ``generic/<name>``. ``any_shape``: also for shapes above the ranges its manifest claims, which are what its tests
    cover: no dimension below the lower end of a range, and accepted by its ``supports`` function, if it has one. Its
    entry then refuses what it cannot compute."""

    name: str
    any_shape: bool = False


class Defaults(NamedTuple):
    # contract -> the backend that runs it when nothing is pinned and auto-tune is off
    backend: Mapping[str, BackendType]
    # (technology, contract) -> what the backend of that technology runs
    cells: Mapping[Tuple[str, str], DefaultCell] = {}
    # contracts with one kernel here: a config's ``default_backend`` does not replace the default, and a call with
    # nothing pinned goes to the Cell without the dispatcher's steps
    single: FrozenSet[str] = frozenset()
    # whether the gradients of an NT product are better computed as NT products of transposed operands
    gradients_as_nt: bool = True


# The same on every architecture unless its file says otherwise.
BACKEND: Dict[str, BackendType] = {
    "gemm": BackendType.HIPBLASLT,
    "gemm_fp8_tensorwise": BackendType.HIPBLASLT,
    "gemm_fp8_rowwise": BackendType.TRITON,
    "gemm_fp8_blockwise": BackendType.TRITON,
    # The Turbo HIP Cell of gfx950 is faster on most shapes but does not repeat bit for bit, so it runs only where it
    # is asked for.
    "gemm_mxfp8": BackendType.HIPBLASLT,
    "gemm_mxfp4": BackendType.HIPBLASLT,
    # AITER's layout, which hipBLASLt refuses
    "gemm_mxfp4_preshuffled": BackendType.AITER,
    # AITER has the only MXFP6 GEMM
    "gemm_mxfp6": BackendType.AITER,
}


def triton_cells(any_shape: FrozenSet[str] = frozenset()) -> Dict[Tuple[str, str], DefaultCell]:
    """What TRITON runs: the same four Cells on every architecture, each its own copy but the generic one."""
    names = {
        "gemm": "bf16_persistent_triton",
        "gemm_fp8_tensorwise": "fp8_tensorwise_persistent_triton",
        "gemm_fp8_rowwise": "fp8_rowwise_persistent_triton",
        "gemm_fp8_blockwise": "generic/fp8_blockwise_autotune_triton",
    }
    return {
        ("triton", contract): DefaultCell(name, contract in any_shape) for contract, name in names.items()
    }


def library_cells(ck: bool = False) -> Dict[Tuple[str, str], DefaultCell]:
    """What the backends of the libraries run: their Cells, generic ones that list the architectures they compute right
    on; CK's where it runs (``ck``: gfx942, gfx950)."""
    cells = {
        ("hipblaslt", "gemm"): DefaultCell("generic/bf16_hipblaslt"),
        ("hipblaslt", "gemm_fp8_tensorwise"): DefaultCell("generic/fp8_tensorwise_hipblaslt"),
    }
    if ck:
        cells.update(
            {
                ("ck", "gemm_fp8_tensorwise"): DefaultCell("generic/fp8_tensorwise_ck"),
                ("ck", "gemm_fp8_rowwise"): DefaultCell("generic/fp8_rowwise_ck"),
                ("ck", "gemm_fp8_blockwise"): DefaultCell("generic/fp8_blockwise_ck"),
            }
        )
    return cells


@functools.lru_cache(maxsize=None)
def of(arch: str) -> Defaults:
    """The defaults of an architecture (``primus_turbo.common.device.arch_of``); without a file of its own it has the
    common backends and no Cells."""
    try:
        return importlib.import_module(f"{__name__}.{arch}").DEFAULTS
    except ModuleNotFoundError as e:
        if e.name != f"{__name__}.{arch}":
            raise
        return Defaults(BACKEND)


@functools.lru_cache(maxsize=None)
def cell(arch: str, technology: str, contract: str) -> Optional[Tuple[str, bool]]:
    """``(kernel ID, any_shape)`` of the Cell that the backend of a technology runs for a contract, or None."""
    found = of(arch).cells.get((technology, contract))
    if found is None:
        return None
    return f"gemm/{found.name}" if "/" in found.name else f"gemm/{arch}/{found.name}", found.any_shape
