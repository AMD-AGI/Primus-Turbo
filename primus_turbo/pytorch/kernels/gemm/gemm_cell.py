###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells in the GEMM dispatch.

The unit that competes is the implementation, not the technology. Every Cell is a candidate of
its own, next to the existing kernel of each backend, and the dispatcher's order is kept:

1. **Pinned.** ``PRIMUS_TURBO_GEMM_BACKEND="BF16:<kernel id>"`` (or
   ``set_gemm_backend(kernel=...)``) runs that one Cell. A backend name (``BF16:FLYDSL``) still
   pins the technology: its Cells, then its existing kernel.
2. **Auto-tune.** Each Cell that can run the call is timed by itself, with the existing kernels,
   and the fastest is cached for the shape.
3. **Default and fallback.** The backend runs the Cells of its technology in a fixed order (as
   named, or the narrowest declared shapes first), then its existing kernel. Nothing is measured
   here: auto-tune or a pin is how a particular Cell is chosen on evidence.

Which Cells can run a call is decided before any of them is called: architecture, layout,
precision and ``shapes`` from the manifest, then the Cell's own ``supports(request)``. A Cell
that still refuses (``ValueError``, nothing written) passes the call on.

Off by default: ``PRIMUS_TURBO_KERNEL_CELLS`` (or :func:`set_kernel_cells`) turns Cells on,
``1`` for every Cell found, or a comma-separated list of kernel IDs for only those. While off,
a wrapped backend is its existing kernel and nothing else. A pinned kernel ID needs no switch.

Not done through Cells: accumulation into ``out`` (the fused weight-gradient pattern); those
calls run on the existing kernels whatever is pinned.
"""

import collections
import functools
import math
from typing import Dict, Iterable, List, Optional, Tuple, Type, Union

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    KernelBackend,
    register_report_section,
)

__all__ = [
    "cell_backend",
    "cell_calls",
    "kernel_backend",
    "kernel_cells",
    "reset_cell_calls",
    "set_kernel_cells",
    "tune_candidates",
    "with_cells",
]

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
_LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN"}
_OFF, _ALL = ("", "0", "off", "false", "no"), ("1", "on", "true", "yes", "all")
_UNSET = object()
_setting = _UNSET
_calls: Dict[str, int] = collections.Counter()
_wrapped: List[Type[KernelBackend]] = []  # the dispatcher's backends, in their fallback order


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
    AutoKernelDispatcher.clear_all_caches()  # a tuned winner may be a Cell that is no longer on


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
    """Calls each Cell has served since the last reset, by kernel ID. ``dispatch_report()`` names
    the backend; this names the implementation under it. Also the ``cells`` section of the
    dumped dispatch report."""
    return dict(_calls)


def reset_cell_calls() -> None:
    _calls.clear()


register_report_section("cells", cell_calls)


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


def _usable(cell, arch: str) -> bool:
    return (
        cell.operator == "gemm"
        and cell.harness == "gemm"
        and (cell.arch == arch or arch in cell.archs)
        and cell.status == "active"
        and "pytorch" in cell.frameworks
    )


@functools.lru_cache(maxsize=None)
def _of_backend(selection, backend: str, arch: str) -> Tuple[str, ...]:
    """Kernel IDs of the usable GEMM Cells of one technology and architecture, in the order the
    backend offers them: as named, or the narrowest declared shapes first."""
    from primus_turbo import kernels

    if selection is True:
        cells, _ = kernels.discover(operator="gemm", arch=arch)
        cells = sorted(cells, key=lambda cell: (_span(cell), cell.kernel_id))
    else:
        cells = [_cell(kernel_id) for kernel_id in selection]
    return tuple(cell.kernel_id for cell in cells if cell.backend == backend and _usable(cell, arch))


@functools.lru_cache(maxsize=8192)
def _supported(kernel_id: str, layout: str, precision: str, m: int, n: int, k: int, contiguous: bool) -> bool:
    from primus_turbo.ops import gemm as harness

    request = harness.request({"m": m, "n": n, "k": k}, layout, precision, contiguous)
    return harness.supported(_cell(kernel_id), request)


@functools.lru_cache(maxsize=8192)
def _candidates(selection, backend: str, arch: str, *request) -> Tuple[str, ...]:
    return tuple(
        kernel_id for kernel_id in _of_backend(selection, backend, arch) if _supported(kernel_id, *request)
    )


@functools.lru_cache(maxsize=None)
def _entry(kernel_id: str, layout: str):
    from primus_turbo import kernels

    cell = _cell(kernel_id)
    return kernels.entry(cell, layout.lower() if len(cell.layouts) > 1 else None)


def _request(a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, **kwargs):
    """``(a, b, (layout, precision, m, n, k, contiguous))`` of the GEMM as a Cell sees it, or
    None for a call no Cell takes: accumulation into ``out``, operands off the GPU, a dtype or a
    transposition no layout names. ``trans_c`` is the same product with the operands exchanged:
    ``(A B)^T = B^T A^T``."""
    if inplace_add_to_out or a.ndim != 2 or b.ndim != 2 or not a.is_cuda:
        return None
    if a.dtype not in _PRECISION or b.dtype != a.dtype or out_dtype != a.dtype:
        return None
    if trans_c:
        a, b, trans_a, trans_b = b, a, not trans_b, not trans_a
    layout = _LAYOUT.get((trans_a, trans_b))
    if layout is None:
        return None
    m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    n = b.shape[0] if trans_b else b.shape[1]
    return a, b, (layout, _PRECISION[a.dtype], m, n, k, a.is_contiguous() and b.is_contiguous())


def _run(kernel_id: str, a, b, request) -> Optional[torch.Tensor]:
    """The product by one Cell, or None when the Cell refuses the call (nothing written)."""
    out = torch.empty((request[2], request[3]), dtype=a.dtype, device=a.device)
    try:
        _entry(kernel_id, request[0])(a, b, out)
    except ValueError:  # outside the Cell's contract after all
        return None
    _calls[kernel_id] += 1
    return out


def _elsewhere(skip, **kwargs):
    """A call the chosen implementation turned out not to take: the first backend of the
    dispatcher that handles it, as the dispatcher's own fallback would pick."""
    for backend in _wrapped:
        if backend is not skip and backend.can_handle(**kwargs):
            return backend.execute(**kwargs)
    raise ValueError("no GEMM backend takes this call")


def with_cells(existing: Optional[Type[KernelBackend]], backend: str) -> Type[KernelBackend]:
    """The GEMM backend of one technology: its Cells in a fixed order, then its existing kernel
    (``existing``; None for a technology that has only Cells). While Cells are off it handles
    and runs exactly what ``existing`` does."""

    def offer(kwargs):
        selection = kernel_cells()
        if selection is None:
            return None, ()
        request = _request(**kwargs)
        if request is None:
            return None, ()
        return request, _candidates(selection, backend, _arch(request[0].device.index), *request[2])

    class _WithCells(existing or KernelBackend):
        technology = backend
        existing_kernel = existing

        @staticmethod
        def can_handle(**kwargs) -> bool:
            if existing is not None and existing.can_handle(**kwargs):
                return True
            return bool(offer(kwargs)[1])

        @staticmethod
        def execute(**kwargs):
            request, cells = offer(kwargs)
            for kernel_id in cells:
                out = _run(kernel_id, request[0], request[1], request[2])
                if out is not None:
                    return out
            if existing is not None and (not cells or existing.can_handle(**kwargs)):
                return existing.execute(**kwargs)
            return _elsewhere(_WithCells, **kwargs)

    name = existing.__name__ if existing is not None else f"GEMM{backend.title()}Backend"
    _WithCells.__name__ = _WithCells.__qualname__ = f"{name}WithCells"
    _wrapped.append(_WithCells)
    return _WithCells


@functools.lru_cache(maxsize=None)
def cell_backend(kernel_id: str) -> Type[KernelBackend]:
    """One Cell as a backend of its own: what auto-tune times and what a pinned kernel ID runs."""

    class _Cell(KernelBackend):
        kernel = kernel_id
        technology = _cell(kernel_id).backend

        @staticmethod
        def can_handle(**kwargs) -> bool:
            request = _request(**kwargs)
            return (
                request is not None
                and _usable(_cell(kernel_id), _arch(request[0].device.index))
                and _supported(kernel_id, *request[2])
            )

        @staticmethod
        def execute(**kwargs):
            request = _request(**kwargs)
            if request is not None and _supported(kernel_id, *request[2]):
                out = _run(kernel_id, request[0], request[1], request[2])
                if out is not None:
                    return out
            # The tune cache is keyed by shape, not by strides: a later call of the shape this
            # Cell won may be one it does not take.
            return _elsewhere(None, **kwargs)

    _Cell.__name__ = _Cell.__qualname__ = f"GEMMCell[{kernel_id}]"
    return _Cell


def tune_candidates(backends, **kwargs) -> List[Type[KernelBackend]]:
    """What auto-tune times for a call. While Cells are off, the registered backends, as always.
    With Cells on, every implementation by itself: the existing kernel of each backend, and each
    Cell that can run the call."""
    entries = [entry for entry in backends.values() if entry.autotune]
    selection = kernel_cells()
    request = _request(**kwargs) if selection is not None else None
    if request is None:
        return [entry.impl for entry in entries if entry.impl.can_handle(**kwargs)]
    arch, candidates = _arch(request[0].device.index), []
    for entry in entries:
        existing = entry.impl.existing_kernel
        if existing is not None and existing.can_handle(**kwargs):
            candidates.append(existing)
        candidates += [
            cell_backend(kernel_id)
            for kernel_id in _candidates(selection, entry.impl.technology, arch, *request[2])
        ]
    return candidates


def kernel_backend(kernel_id: str, **kwargs) -> Optional[Type[KernelBackend]]:
    """The backend for a pinned kernel ID: None for a call Cells never take (accumulation into
    ``out``), which is then dispatched as if nothing were pinned; raises for a call this Cell
    does not take."""
    if kwargs.get("inplace_add_to_out"):
        return None
    cell = _cell(kernel_id)  # raises for an ID that names no Cell
    if cell.operator != "gemm" or cell.harness != "gemm":
        raise ValueError(
            f"{kernel_id} is a Cell of {cell.operator} ({cell.harness}), not of the bf16 / fp16 / fp32 GEMM"
        )
    backend = cell_backend(kernel_id)
    if not backend.can_handle(**kwargs):
        raise ValueError(
            f"The pinned Kernel Cell {kernel_id} cannot handle the given inputs "
            f"(layouts {cell.layouts}, precisions {cell.precisions}, shapes {cell.shapes}, "
            f"and its supports function). Pin another Cell or a backend."
        )
    return backend
