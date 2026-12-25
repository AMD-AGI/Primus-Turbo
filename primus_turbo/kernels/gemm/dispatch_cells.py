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
  its Cells (as named, or the narrowest declared shapes first) before its existing kernel. With
  auto-tune on they are all timed, and nothing of another backend is. A call none of them takes raises.
- **Kernel pin** (``"BF16:<kernel id>"`` or ``set_gemm_backend(kernel=...)``): that Cell. A call it
  does not take raises, accumulation into ``out`` included. Needs no switch.

What an implementation takes is known before it runs: architecture, layout, precision and
``shapes`` from the manifest, then the Cell's ``supports(request)``. A Cell that refuses a call
after that contradicts its own contract: this is an error (``RuntimeError``), never a silent run of
another kernel, so a timing or a report is always of the implementation it names.

``PRIMUS_TURBO_KERNEL_CELLS`` (or :func:`set_kernel_cells`) makes Cells candidates of the first two
modes: ``1`` for every Cell whose correctness is on record for its current source and that can be
loaded here, or a comma-separated list of kernel IDs, which are taken as named. While it is off
(the default) a backend is its existing kernel and nothing else, outside auto-tune: auto-tune takes
those Cells without the switch, and leaves them out only when the switch says ``0`` or the code
``set_kernel_cells(False)`` (:func:`tune_selection`).

A legacy kernel that has been migrated runs a Cell whatever the switch says: the Cell is then the
implementation of that backend for those calls (``kernel_id`` of the backend names it).
"""

import functools
import math
from typing import Iterable, List, Optional, Tuple, Type, Union

import torch

import primus_turbo.common.envs as envs
from primus_turbo.common.device import arch_of
from primus_turbo.common.logger import logger
from primus_turbo.kernels._dispatch import AutoKernelDispatcher, KernelBackend

__all__ = [
    "cell_backend",
    "kernel_backend",
    "kernel_cells",
    "refusal",
    "set_kernel_cells",
    "signature",
    "tune_candidates",
    "tune_key",
    "tune_selection",
    "why_no_cell",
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


def tune_selection() -> Union[None, bool, Tuple[str, ...]]:
    """The Cells auto-tune times: those of :func:`kernel_cells` when the switch is set, and every Cell
    with current correctness evidence that can be loaded here (``True``) when it is not. ``None`` only
    when the switch turns them off explicitly (``PRIMUS_TURBO_KERNEL_CELLS=0``, ``set_kernel_cells(False)``)."""
    if _setting is _UNSET and envs.PRIMUS_TURBO_KERNEL_CELLS is None:
        return True
    return kernel_cells()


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


def _only_by_name(cell) -> Optional[str]:
    """Why a Cell is a candidate only when it is named, or None for one that is without: its correctness
    is on record for the source it has now, and it can be loaded here."""
    from primus_turbo import kernels
    from primus_turbo.kernels import _records as records

    if not records.validated(cell):
        return "no passing correctness record for its current source"
    if not kernels.available(cell):
        return "its native code is not built and cannot be built here"
    return None


def _automatic(cell) -> bool:
    """Whether a Cell may be a candidate without being named."""
    reason = _only_by_name(cell)
    if reason is not None:
        logger.warning(f"Kernel Cell {cell.kernel_id} is not a candidate: {reason}.", once=True)
    return reason is None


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
    into = (out.dtype, tuple(out.stride()), _aligned(out)) if inplace_add_to_out and out is not None else None
    return (
        arch_of(a.device.index) if a.is_cuda else "",
        tuple(a.stride()),
        tuple(b.stride()),
        _aligned(a),
        _aligned(b),
        bool(inplace_add_to_out),
        into,
    )


def _dtype_name(dtype) -> str:
    return str(dtype).replace("torch.", "")


def signature(
    restrict,
    a,
    trans_a,
    b,
    trans_b,
    out_dtype,
    trans_c,
    inplace_add_to_out=False,
    out=None,
    **kwargs,
) -> dict:
    """The record key of a call in the tuning file: the dispatcher's key (shape, dtypes,
    transpositions) and :func:`tune_key` (architecture, strides, alignment, accumulation and the
    output it accumulates into), with the backend the user pinned (``restrict``), as JSON values."""
    m = a.shape[1] if trans_a else a.shape[0]
    k = a.shape[0] if trans_a else a.shape[1]
    n = b.shape[0] if trans_b else b.shape[1]
    into = None
    if inplace_add_to_out and out is not None:
        into = {"dtype": _dtype_name(out.dtype), "stride": list(out.stride()), "aligned": _aligned(out)}
    return {
        "m": m,
        "n": n,
        "k": k,
        "a_dtype": _dtype_name(a.dtype),
        "b_dtype": _dtype_name(b.dtype),
        "out_dtype": _dtype_name(out_dtype),
        "trans_a": bool(trans_a),
        "trans_b": bool(trans_b),
        "trans_c": bool(trans_c),
        "arch": arch_of(a.device.index) if a.is_cuda else "",
        "a_stride": list(a.stride()),
        "b_stride": list(b.stride()),
        "a_aligned": _aligned(a),
        "b_aligned": _aligned(b),
        "accumulate": bool(inplace_add_to_out),
        "into": into,
        "backend": None if restrict is None else restrict.name,
    }


@functools.lru_cache(maxsize=None)
def source_fingerprint(kernel_id: str) -> Optional[str]:
    """The hash of the source a Cell's correctness records are tied to (manifest, ``src/``, the
    components it uses), or None for an ID that names no Cell. Once per process."""
    from primus_turbo.kernels import _records as records

    try:
        cell = _cell(kernel_id)
    except Exception:  # noqa: BLE001 -- legacy/<backend> and the like
        return None
    return records.source_hash(cell.path, cell.root)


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


def tune_candidates(backends, pinned=False, **kwargs) -> List[Type[KernelBackend]]:
    """What auto-tune times for a call: every implementation that takes it, once and by itself. The
    existing kernel of each backend and each Cell of :func:`tune_selection`. An existing kernel that
    runs a Cell already in the race (it was migrated to it) is not timed a second time. ``pinned``:
    ``backends`` is the one backend the user pinned, which competes whatever its ``autotune`` flag."""
    selection = tune_selection()
    request = _request(**kwargs) if selection is not None else None
    candidates = []
    for entry in backends.values():
        if not entry.autotune and not pinned:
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


def refusal(kernel_id: str, **kwargs) -> Optional[str]:
    """Why the Cell ``kernel_id`` cannot run this GEMM call, or None when it can: the Cell exists,
    implements this operator for this GPU, and takes the precision, the layout, the shape and the
    output of the call (its manifest, then its ``supports`` function). Loading it is not tried."""
    try:
        cell = _cell(kernel_id)
    except Exception as e:  # noqa: BLE001 -- the message says what is wrong with the ID
        return f"no Kernel Cell has this ID ({e})"
    if cell.operator != "gemm" or cell.harness != "gemm":
        return f"it is a Cell of {cell.operator} ({cell.harness}), not of the bf16 / fp16 / fp32 GEMM"
    if kwargs.get("inplace_add_to_out"):
        return (
            "it does not accumulate into an existing output (the fused weight gradient, "
            "fuse_bgrad_accum_pattern); turn the fusion off, or pin a backend"
        )
    a, b, out_dtype = kwargs["a"], kwargs["b"], kwargs["out_dtype"]
    if a.ndim != 2 or b.ndim != 2:
        return f"the operands are not 2-D ({a.ndim}-D and {b.ndim}-D)"
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        return "the operands are not on one GPU"
    if a.dtype not in _PRECISION or b.dtype != a.dtype:
        return (
            f"it takes {cell.precisions}, the operands are {_dtype_name(a.dtype)} and {_dtype_name(b.dtype)}"
        )
    if out_dtype != a.dtype:
        return f"it writes the operands' precision ({_dtype_name(a.dtype)}), not {_dtype_name(out_dtype)}"
    request = _request(**kwargs)
    if request is None:
        return (
            "the transpositions name no GEMM layout (NT, NN, TN), or the shapes of the operands do not agree"
        )
    arch = arch_of(a.device.index)
    if not (cell.arch == arch or arch in cell.archs):
        return f"it is for {', '.join(cell.archs)}, this GPU is {arch or 'not identified'}"
    if cell.status != "active":
        return f"its status is {cell.status}"
    if "pytorch" not in cell.frameworks:
        return f"it is for {cell.frameworks}, not PyTorch"
    layout, precision, m, n, k, contiguous = request[2]
    if layout not in cell.layouts:
        return f"it has the layouts {cell.layouts}, the call is {layout}"
    if precision not in cell.precisions:
        return f"it takes {cell.precisions}, the call is {precision}"
    if not cell.covers({"m": m, "n": n, "k": k}):
        return f"m={m}, n={n}, k={k} is outside its shapes {cell.shapes}"
    if not _supported(kernel_id, *request[2]):
        return (
            f"its supports function refuses {dict(zip(_REQUEST, request[2]))} "
            f"(the conditions are in its manifest's contract)"
        )
    return None


def why_no_cell(backend: str, **kwargs) -> str:
    """Why no Cell of the technology ``backend`` competes for this call when auto-tune times that backend
    alone: one sentence for the switch, or one reason for each of its Cells."""
    from primus_turbo import kernels

    selection = tune_selection()
    if selection is None:
        return (
            "Its Kernel Cells are turned off (PRIMUS_TURBO_KERNEL_CELLS=0 or set_kernel_cells(False)), and no other "
            "kernel of it takes the call."
        )
    if selection is True:
        cells = [cell for cell in kernels.discover(operator="gemm")[0] if cell.harness == "gemm"]
    else:
        cells = [_cell(kernel_id) for kernel_id in selection]
    cells = [cell for cell in cells if cell.backend == backend]
    if not cells:
        named = "" if selection is True else f" among those named ({', '.join(selection)})"
        return f"It has no Kernel Cell for this operator{named}."
    reasons = []
    for cell in cells:
        reason = refusal(cell.kernel_id, **kwargs)
        if reason is None and selection is True:
            reason = _only_by_name(cell)
        reasons.append(f"{cell.kernel_id}: {reason}")
    return f"None of its Kernel Cells takes the call: {'; '.join(reasons)}."


def kernel_backend(kernel_id: str, **kwargs) -> Type[KernelBackend]:
    """The implementation for a pinned kernel ID. Raises ``ValueError`` naming the Cell and the
    reason for a call this Cell does not take, or a Cell that cannot be loaded here: a pin never
    runs another kernel."""
    reason = refusal(kernel_id, **kwargs)
    if reason is not None:
        raise ValueError(
            f"The pinned Kernel Cell {kernel_id} cannot handle this call: {reason}. Pin another Cell or a backend."
        )
    layout = _request(**kwargs)[2][0]
    try:
        _entry(kernel_id, layout)  # imports, or builds and loads, its code: once per process
    except Exception as e:  # noqa: BLE001 -- said with the Cell's ID, not run elsewhere
        raise ValueError(
            f"The pinned Kernel Cell {kernel_id} cannot be loaded here: {type(e).__name__}: {e}"
        ) from e
    return cell_backend(kernel_id)
