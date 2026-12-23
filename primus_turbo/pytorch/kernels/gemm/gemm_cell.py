###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells in the GEMM dispatch.

Cells are not a backend of their own. A Cell belongs to the backend its manifest names
(``backend: triton`` to ``BackendType.TRITON``, and so on), and is reached the way that backend
always was: pinned by the user, raced by auto-tune, as the default, or as a fallback. Each
registered backend is wrapped by :func:`with_cells`: for a call it first offers the Cells of its
technology and the device's architecture that declare the layout and precision and whose
``shapes`` cover it, the most specialized first; a Cell that refuses the call (``ValueError``:
outside its contract, nothing written) passes it on, and when none takes it the backend's
existing kernel runs. A technology with no kernel in this dispatcher before (HipKittens) is a
backend made of Cells only.

Off by default: ``PRIMUS_TURBO_KERNEL_CELLS`` (or :func:`set_kernel_cells`) turns Cells on,
``1`` for every Cell found, or a comma-separated list of kernel IDs for only those, in that
order. While off, a wrapped backend is its existing kernel and nothing else.

Not done through Cells: accumulation into ``out`` (the fused weight-gradient pattern); those
calls run on the existing kernels.
"""

import collections
import functools
import math
from typing import Dict, Iterable, Optional, Tuple, Type, Union

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import KernelBackend

__all__ = ["cell_calls", "kernel_cells", "reset_cell_calls", "set_kernel_cells", "with_cells"]

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
_LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN"}
_OFF, _ALL = ("", "0", "off", "false", "no"), ("1", "on", "true", "yes", "all")
_UNSET = object()
_setting = _UNSET
_calls: Dict[str, int] = collections.Counter()


def set_kernel_cells(cells: Union[None, bool, Iterable[str]]) -> None:
    """Turn Kernel Cells on or off for this process: ``True`` for every Cell found, ``False`` for
    none, kernel IDs for only those (tried in that order within a backend), ``None`` to return
    to ``PRIMUS_TURBO_KERNEL_CELLS``."""
    global _setting
    if cells is None:
        _setting = _UNSET
    elif isinstance(cells, bool):
        _setting = True if cells else None
    else:
        _setting = tuple(cells) or None
    _cell.cache_clear()
    _of_backend.cache_clear()
    _candidates.cache_clear()


def kernel_cells() -> Union[None, bool, Tuple[str, ...]]:
    """What is in force: ``None`` (off), ``True`` (every Cell) or the kernel IDs named."""
    if _setting is not _UNSET:
        return _setting
    value = envs.PRIMUS_TURBO_KERNEL_CELLS
    if value is None:  # the default, and the path every GEMM takes while Cells are off
        return None
    value = value.strip()
    if value.lower() in _OFF:
        return None
    if value.lower() in _ALL:
        return True
    return tuple(item.strip() for item in value.split(",") if item.strip()) or None


def cell_calls() -> Dict[str, int]:
    """Calls each Cell has served since the last reset, by kernel ID. The dispatch report names
    the backend; this names the Cell under it."""
    return dict(_calls)


def reset_cell_calls() -> None:
    _calls.clear()


@functools.lru_cache(maxsize=None)
def _arch(device_index: int) -> str:
    from primus_turbo.arch import device_arch

    return device_arch(device_index)


@functools.lru_cache(maxsize=None)
def _cell(kernel_id: str):
    from primus_turbo import kernels

    return kernels.by_id(kernel_id)


def _span(cell) -> float:
    """How much of the shape space a Cell declares: the narrower, the more specialized."""
    return sum(
        math.prod(float(want[1] - want[0] + 1) if isinstance(want, list) else 1.0 for want in item.values())
        for item in cell.shapes
    )


@functools.lru_cache(maxsize=None)
def _of_backend(selection, operator: str, backend: str, arch: str) -> Tuple[str, ...]:
    """Kernel IDs of the active PyTorch Cells of one operator, technology and architecture, in
    the order to offer them: as named, or the most specialized first."""
    from primus_turbo import kernels

    if selection is True:
        cells, _ = kernels.discover(operator=operator, arch=arch)
        cells = sorted(cells, key=lambda cell: (_span(cell), cell.kernel_id))
    else:
        cells = [_cell(kernel_id) for kernel_id in selection]
        cells = [c for c in cells if c.operator == operator and (c.arch == arch or arch in c.archs)]
    return tuple(
        cell.kernel_id
        for cell in cells
        if cell.backend == backend and cell.status == "active" and "pytorch" in cell.frameworks
    )


@functools.lru_cache(maxsize=4096)
def _candidates(selection, backend: str, arch: str, layout: str, precision: str, m: int, n: int, k: int):
    shape = {"m": m, "n": n, "k": k}
    return tuple(
        kernel_id
        for kernel_id in _of_backend(selection, "gemm", backend, arch)
        if layout in _cell(kernel_id).layouts
        and precision in _cell(kernel_id).precisions
        and _cell(kernel_id).covers(shape)
    )


@functools.lru_cache(maxsize=None)
def _entry(kernel_id: str, layout: str):
    from primus_turbo import kernels

    cell = _cell(kernel_id)
    return kernels.entry(cell, layout.lower() if len(cell.layouts) > 1 else None)


def _request(a, trans_a, b, trans_b, out_dtype, trans_c):
    """``(a, b, layout, m, n, k)`` of the GEMM as a Cell sees it, or None for one no Cell takes.
    ``trans_c`` is the same product with the operands exchanged: ``(A B)^T = B^T A^T``."""
    if a.ndim != 2 or b.ndim != 2 or a.dtype not in _PRECISION or b.dtype != a.dtype or out_dtype != a.dtype:
        return None
    if trans_c:
        a, b, trans_a, trans_b = b, a, not trans_b, not trans_a
    layout = _LAYOUT.get((trans_a, trans_b))
    if layout is None:
        return None
    m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    n = b.shape[0] if trans_b else b.shape[1]
    return a, b, layout, m, n, k


def _offer(backend, a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, **kwargs):
    """``(request, Cells)`` for one call: the Cells of ``backend`` to try, in order. Empty while
    Cells are off, for accumulation into ``out`` and for a call no layout names."""
    selection = kernel_cells()
    if selection is None or inplace_add_to_out or not a.is_cuda:
        return None, ()
    request = _request(a, trans_a, b, trans_b, out_dtype, trans_c)
    if request is None:
        return None, ()
    _, _, layout, m, n, k = request
    return request, _candidates(
        selection, backend, _arch(a.device.index), layout, _PRECISION[a.dtype], m, n, k
    )


def with_cells(existing: Optional[Type[KernelBackend]], backend: str) -> Type[KernelBackend]:
    """The GEMM backend of one technology with its Cells in front of its existing kernel
    (``existing``; None for a technology that has only Cells). While Cells are off it handles
    and runs exactly what ``existing`` does."""

    class _WithCells(existing or KernelBackend):
        @staticmethod
        def can_handle(**kwargs) -> bool:
            if existing is not None and existing.can_handle(**kwargs):
                return True
            return bool(_offer(backend, **kwargs)[1])

        @staticmethod
        def execute(**kwargs):
            request, cells = _offer(backend, **kwargs)
            refusals = []
            if cells:
                a, b, layout, m, n, _ = request
                out = torch.empty((m, n), dtype=a.dtype, device=a.device)
                for kernel_id in cells:
                    try:
                        _entry(kernel_id, layout)(a, b, out)
                    except ValueError as refusal:  # outside this Cell's contract: nothing was written
                        refusals.append(f"{kernel_id}: {refusal}")
                        continue
                    _calls[kernel_id] += 1
                    return out
            if existing is not None and (not cells or existing.can_handle(**kwargs)):
                return existing.execute(**kwargs)
            raise ValueError(f"no {backend} GEMM Cell takes this call: " + "; ".join(refusals))

    _WithCells.__name__ = _WithCells.__qualname__ = (
        f"{existing.__name__ if existing else 'GEMM' + backend.title()}WithCells"
    )
    return _WithCells
