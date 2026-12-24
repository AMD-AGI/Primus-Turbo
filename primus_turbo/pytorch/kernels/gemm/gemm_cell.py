###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells in the GEMM dispatch.

The unit that competes is the implementation, not the technology. The dispatcher resolves a call to
one implementation, records it, and runs it. There are three ways to select, and each has one rule
about what may run:

- **Auto** (nothing pinned): any implementation that takes the call, a Cell or an existing kernel.
  With auto-tune on, every one of them is timed by itself and the fastest is cached; otherwise the
  default backend runs, and another backend only when the default one does not take the call.
- **Backend pin** (``PRIMUS_TURBO_GEMM_BACKEND="BF16:TRITON"``): an implementation of that backend,
  its Cells (as named, or the narrowest declared shapes first) before its existing kernel. A call
  none of them takes raises.
- **Kernel pin** (``"BF16:<kernel id>"`` or ``set_gemm_backend(kernel=...)``): that Cell. A call it
  does not take raises, accumulation into ``out`` included. Needs no switch.

What an implementation takes is known before it runs: architecture, layout, precision and
``shapes`` from the manifest, then the Cell's ``supports(request)``. A Cell that refuses a call
after that contradicts its own contract: this is an error (``RuntimeError``), never a silent run of
another kernel, so a timing or a report is always of the implementation it names.

``PRIMUS_TURBO_KERNEL_CELLS`` (or :func:`set_kernel_cells`) makes Cells candidates of the first two
modes: ``1`` for every Cell whose correctness is on record for its current source and that can be
loaded here, or a comma-separated list of kernel IDs, which are taken as named. While it is off
(the default) a backend is its existing kernel and nothing else.

A legacy kernel that has been migrated runs a Cell whatever the switch says: the Cell is then the
implementation of that backend for those calls (``kernel_id`` of the backend names it).
"""

import functools
import math
from typing import Iterable, List, Optional, Tuple, Type, Union

import torch

import primus_turbo.common.envs as envs
from primus_turbo.common.logger import logger
from primus_turbo.pytorch.core.backend import AutoKernelDispatcher, KernelBackend

__all__ = [
    "arch_of",
    "cell_backend",
    "kernel_backend",
    "kernel_cells",
    "set_kernel_cells",
    "tune_candidates",
    "tune_key",
    "with_cells",
]

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
_LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN"}
_OFF, _ALL = ("", "0", "off", "false", "no"), ("1", "on", "true", "yes", "all")
_REQUEST = ("layout", "precision", "m", "n", "k", "contiguous")
_UNSET = object()
_setting = _UNSET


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


@functools.lru_cache(maxsize=None)
def arch_of(device_index: int) -> str:
    """The architecture of a GPU, as the directories of the Cells name it."""
    from primus_turbo.common.device import device_arch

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
    """Whether a Cell implements this operator on this architecture, whatever the shape."""
    return (
        cell.operator == "gemm"
        and cell.harness == "gemm"
        and (cell.arch == arch or arch in cell.archs)
        and cell.status == "active"
        and "pytorch" in cell.frameworks
    )


def _automatic(cell) -> bool:
    """Whether a Cell may be a candidate without being named: its correctness is on record for the
    source it has now, and it can be loaded here."""
    from primus_turbo import kernels
    from primus_turbo.kernels import _records as records

    if not records.validated(cell):
        reason = "no passing correctness record for its current source"
    elif not kernels.available(cell):
        reason = "its native code is not built and cannot be built here"
    else:
        return True
    logger.warning(f"Kernel Cell {cell.kernel_id} is not a candidate: {reason}.", once=True)
    return False


@functools.lru_cache(maxsize=None)
def _of_backend(selection, backend: str, arch: str) -> Tuple[str, ...]:
    """Kernel IDs of the usable GEMM Cells of one technology and architecture, in the order the
    backend offers them: as named, or the narrowest declared shapes first."""
    from primus_turbo import kernels

    if selection is True:
        cells, _ = kernels.discover(operator="gemm", arch=arch)
        cells = [
            cell for cell in cells if cell.backend == backend and _usable(cell, arch) and _automatic(cell)
        ]
        cells = sorted(cells, key=lambda cell: (_span(cell), cell.kernel_id))
    else:
        cells = [_cell(kernel_id) for kernel_id in selection]
    return tuple(cell.kernel_id for cell in cells if cell.backend == backend and _usable(cell, arch))


@functools.lru_cache(maxsize=8192)
def _supported(kernel_id: str, layout: str, precision: str, m: int, n: int, k: int, contiguous: bool) -> bool:
    from primus_turbo.kernels.gemm._harness import gemm as harness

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
    return kernels.entry(cell, layout.lower() if layout.lower() in cell.entries else None)


def _request(a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, **kwargs):
    """``(a, b, (layout, precision, m, n, k, contiguous))`` of the GEMM as a Cell sees it, or
    None for a call no Cell takes: accumulation into ``out``, operands off the GPU, an empty or
    inconsistent shape, a dtype or a transposition no layout names. ``trans_c`` is the same product with the operands exchanged:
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
    n, b_k = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
    if b_k != k or min(m, n, k) < 1:
        return None
    return a, b, (layout, _PRECISION[a.dtype], m, n, k, a.is_contiguous() and b.is_contiguous())


def _aligned(t) -> bool:
    """Whether the data starts at a multiple of 16 elements, on which launch configurations depend."""
    return t.data_ptr() % (16 * t.element_size()) == 0


def tune_key(a, b, inplace_add_to_out=False, out=None, **kwargs) -> tuple:
    """What the dispatcher's own key (shape, dtypes, transpositions) leaves out and which
    implementation can run a call, or is the fastest, depends on: the architecture, the strides and
    alignment of the operands, and accumulation into ``out`` with its dtype and strides."""
    into = (out.dtype, tuple(out.stride())) if inplace_add_to_out and out is not None else None
    return (
        arch_of(a.device.index) if a.is_cuda else "",
        tuple(a.stride()),
        tuple(b.stride()),
        _aligned(a),
        _aligned(b),
        bool(inplace_add_to_out),
        into,
    )


@functools.lru_cache(maxsize=None)
def cell_backend(kernel_id: str) -> Type[KernelBackend]:
    """One Cell as an implementation the dispatcher can time, record and run."""

    class _Cell(KernelBackend):
        kernel = kernel_id
        technology = _cell(kernel_id).backend

        @staticmethod
        def can_handle(**kwargs) -> bool:
            request = _request(**kwargs)
            return (
                request is not None
                and _usable(_cell(kernel_id), arch_of(request[0].device.index))
                and _supported(kernel_id, *request[2])
            )

        @staticmethod
        def execute(**kwargs):
            request = _request(**kwargs)
            if request is None:
                raise ValueError(f"Kernel Cell {kernel_id} does not take this kind of GEMM call")
            a, b, (layout, _, m, n, _, _) = request
            out = torch.empty((m, n), dtype=a.dtype, device=a.device)
            try:
                _entry(kernel_id, layout)(a, b, out)
            except ValueError as e:
                raise RuntimeError(
                    f"Kernel Cell {kernel_id} refused a call that its manifest and its supports function "
                    f"accept ({dict(zip(_REQUEST, request[2]))}): {e}"
                ) from e
            return out

    _Cell.kernel_id = staticmethod(lambda **kwargs: kernel_id)
    _Cell.__name__ = _Cell.__qualname__ = f"GEMMCell[{kernel_id}]"
    return _Cell


def with_cells(existing: Optional[Type[KernelBackend]], backend: str) -> Type[KernelBackend]:
    """The GEMM backend of one technology: its Cells in a fixed order, then its existing kernel
    (``existing``; None for a technology that has only Cells). While Cells are off it handles and
    runs exactly what ``existing`` does."""

    def choose(kwargs) -> Optional[Type[KernelBackend]]:
        """The implementation of this backend for a call it takes; None when no Cell does and there
        is no existing kernel."""
        selection = kernel_cells()
        request = _request(**kwargs) if selection is not None else None
        if request is not None:
            cells = _candidates(selection, backend, arch_of(request[0].device.index), *request[2])
            if cells:
                return cell_backend(cells[0])
        return existing

    class _WithCells(existing or KernelBackend):
        technology = backend
        existing_kernel = existing

        @staticmethod
        def can_handle(**kwargs) -> bool:
            if existing is not None and existing.can_handle(**kwargs):
                return True
            return choose(kwargs) not in (None, existing)

        @classmethod
        def select(cls, **kwargs):
            return choose(kwargs)

        @staticmethod
        def execute(**kwargs):
            impl = choose(kwargs)
            if impl is None:
                raise ValueError(f"no Kernel Cell of {backend} takes this GEMM call")
            return impl.execute(**kwargs)

    name = existing.__name__ if existing is not None else f"GEMM{backend.title()}Backend"
    _WithCells.__name__ = _WithCells.__qualname__ = f"{name}WithCells"
    return _WithCells


def tune_candidates(backends, **kwargs) -> List[Type[KernelBackend]]:
    """What auto-tune times for a call: every implementation that takes it, once and by itself. The
    existing kernel of each backend and, with Cells on, each Cell. An existing kernel that runs a
    Cell already in the race (it was migrated to it) is not timed a second time."""
    selection = kernel_cells()
    request = _request(**kwargs) if selection is not None else None
    candidates = []
    for entry in backends.values():
        if not entry.autotune:
            continue
        cells = ()
        if request is not None:
            arch = arch_of(request[0].device.index)
            cells = _candidates(selection, entry.impl.technology, arch, *request[2])
        existing = entry.impl.existing_kernel
        if existing is not None and existing.can_handle(**kwargs):
            if existing.kernel_id(**kwargs) not in cells:
                candidates.append(existing)
        candidates += [cell_backend(kernel_id) for kernel_id in cells]
    return candidates


def kernel_backend(kernel_id: str, **kwargs) -> Type[KernelBackend]:
    """The implementation for a pinned kernel ID. Raises for a call this Cell does not take."""
    cell = _cell(kernel_id)  # raises for an ID that names no Cell
    if cell.operator != "gemm" or cell.harness != "gemm":
        raise ValueError(
            f"{kernel_id} is a Cell of {cell.operator} ({cell.harness}), not of the bf16 / fp16 / fp32 GEMM"
        )
    if kwargs.get("inplace_add_to_out"):
        raise ValueError(
            f"The pinned Kernel Cell {kernel_id} does not accumulate into an existing output (the fused "
            f"weight gradient, fuse_bgrad_accum_pattern). Turn the fusion off, or pin a backend."
        )
    backend = cell_backend(kernel_id)
    if not backend.can_handle(**kwargs):
        raise ValueError(
            f"The pinned Kernel Cell {kernel_id} cannot handle the given inputs "
            f"(layouts {cell.layouts}, precisions {cell.precisions}, shapes {cell.shapes}, "
            f"and its supports function). Pin another Cell or a backend."
        )
    return backend
