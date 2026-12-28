###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells in the dispatch of an operator: the one implementation, for every operator.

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
  does not take raises. Needs no switch.

What an implementation takes is known before it runs: architecture, layout, precision, ``shapes`` and
form (``takes``) from the manifest, then the Cell's ``supports(request)``. A Cell that refuses a call
after that contradicts its own contract: this is an error (``RuntimeError``), never a silent run of
another kernel, so a timing or a report is always of the implementation it names.

``PRIMUS_TURBO_KERNEL_CELLS`` (or :func:`set_kernel_cells`) makes Cells candidates of the first two
modes: ``1`` for every Cell that can be loaded here, or a comma-separated list of kernel IDs, which are
taken as named. While it is off (the default) a backend is its existing kernel or its default Cell and
nothing else, outside auto-tune: auto-tune takes those Cells without the switch, and leaves them out only
when the switch says ``0`` or the code ``set_kernel_cells(False)`` (:func:`tune_selection`). A Cell's
``results.jsonl`` is its own data: the dispatch does not read it.

An operator joins with a :class:`Cells`, which says how a call of its dispatcher reads in the words of a harness,
and a dispatcher derived from :class:`CellDispatcher`. Neither names a Cell or an architecture: a new Cell joins by
its manifest, whatever its technology. Every call goes the same way, ``CellDispatcher.dispatch``: worded once, and
without auto-tune checked against the Cells' contracts once per kind of call.
"""

import functools
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple, Type, Union

import torch

import primus_turbo.common.envs as envs
import primus_turbo.kernels._dispatch as _dispatch
import primus_turbo.kernels._tune_store as tune_store
from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager
from primus_turbo.common.logger import logger
from primus_turbo.common.operand_format import mx
from primus_turbo.kernels._cell import OPERAND_FORMAT, CellError
from primus_turbo.kernels._dispatch import AutoKernelDispatcher, Choice, KernelBackend

__all__ = [
    "OUT_NAME",
    "Call",
    "CellDispatcher",
    "CellRefused",
    "Cells",
    "adds_into",
    "aligned",
    "cell_of",
    "dtype_name",
    "kernel_cells",
    "meta_contiguous",
    "operand_formats",
    "set_kernel_cells",
    "shape_meta",
    "source_fingerprint",
    "tensor_meta",
    "tune_selection",
]

_OFF, _ALL = ("", "0", "off", "false", "no"), ("1", "on", "true", "yes", "all")
_UNSET = object()
_setting = _UNSET


# ---- the switch ----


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
    for cached in (_cell, _kind, _lacks, _load, _entry, _of_backend, _supported, _taken_above, _technologies):
        getattr(cached, "cache_clear", lambda: None)()
    AutoKernelDispatcher.clear_all_caches()  # a tuned winner may be a Cell that is no longer on


def tune_selection() -> Union[None, bool, Tuple[str, ...]]:
    """The Cells auto-tune times: those of :func:`kernel_cells` when the switch is set, and every Cell
    that can be loaded here (``True``) when it is not. ``None`` only
    when the switch turns them off explicitly (``PRIMUS_TURBO_KERNEL_CELLS=0``, ``set_kernel_cells(False)``)."""
    if _setting is _UNSET and envs.PRIMUS_TURBO_KERNEL_CELLS is None:
        return True
    return kernel_cells()


def kernel_cells() -> Union[None, bool, Tuple[str, ...]]:
    """What is in force: ``None`` (off), ``True`` (every Cell) or the kernel IDs named."""
    if _setting is not _UNSET:
        return _setting
    value = envs.PRIMUS_TURBO_KERNEL_CELLS
    if value is None:  # the default, and the path every call takes while Cells are off
        return None
    value = value.strip()
    if value.lower() in _OFF:
        return None
    if value.lower() in _ALL:
        return True
    return tuple(item.strip() for item in value.split(",") if item.strip()) or None


# ---- one call, one Cell ----


class Call(NamedTuple):
    """One call as a harness words it. The same product can have several wordings (transposed, or with the operands
    exchanged); ``how`` tells the operator's ``run`` which one this is."""

    arch: str
    layout: str
    precision: str
    shape: Tuple[Tuple[str, int], ...]
    contiguous: bool = True
    form: Tuple[Tuple[str, Union[str, bool]], ...] = ()  # what differs from the harness's default form
    how: Tuple = ()
    harness: Optional[str] = (
        None  # whose words these are, where the operator has several; None: ``Cells.harness``
    )

    def words(self) -> dict:
        shape = {"layout": self.layout, "precision": self.precision, **dict(self.shape), **dict(self.form)}
        return {**shape, "contiguous": self.contiguous}


class Worded:
    """The wordings of one request (``Cells.calls``), worked out when they are first asked for and then kept. It goes
    with the request as ``_worded``, from the choice to the launch: a call whose backend has no Cells to ask pays
    nothing, and another one is worded once."""

    __slots__ = ("_calls", "_cells", "_request", "memo")

    def __init__(self, cells: "Cells", request: dict):
        self._cells, self._request, self._calls = cells, dict(request), None
        self.memo: Dict[
            Any, Any
        ] = {}  # what one step found about this request for the next: a Cell's wording

    def __call__(self) -> Tuple[Call, ...]:
        if self._calls is None:
            self._calls = self._cells.calls(**self._request)
        return self._calls

    @classmethod
    def known(cls, kernel_id: str, call: Call) -> "Worded":
        """The wordings of a request that are known already: the one a Cell took for a call of the same kind."""
        words = cls.__new__(cls)
        words._cells = words._request = None
        words._calls, words.memo = (call,), {kernel_id: call}
        return words


class CellRefused(RuntimeError):
    """A Cell refused a call (``ValueError``, nothing written) that the words of its manifest and its ``supports``
    function say it takes."""


@functools.lru_cache(maxsize=None)
def _cell(kernel_id: str):
    from primus_turbo import kernels

    return kernels.by_id(kernel_id)


def cell_of(kernel_id: str):
    """The Cell of a kernel ID, read once per process; ``CellError`` when there is none."""
    return _cell(kernel_id)


def _span(cell) -> float:
    """How much of the shape space a Cell declares: the narrower, the more specialized."""
    return sum(
        math.prod(float(want[1] - want[0] + 1) if isinstance(want, list) else 1.0 for want in item.values())
        for item in cell.shapes
    )


def _usable(cell, arch: str) -> bool:
    """Whether a Cell can be called here on this architecture, whatever the call."""
    return arch in cell.archs and cell.status == "active" and "pytorch" in cell.frameworks


@functools.lru_cache(maxsize=None)
def _lacks(kernel_id: str) -> Optional[str]:
    """Why a Cell is a candidate only when it is named, or None for one that is without: its native code, if any, is
    built for its current source."""
    from primus_turbo import kernels

    if not kernels.available(_cell(kernel_id)):
        return "its native code is not built for its current source"
    return None


def _automatic(kernel_id: str) -> bool:
    """Whether a Cell may be a candidate without being named."""
    reason = _lacks(kernel_id)
    if reason is not None:
        logger.warning(f"Kernel Cell {kernel_id} is not a candidate: {reason}.", once=True)
    return reason is None


@functools.lru_cache(maxsize=None)
def _of_backend(selection, operator: str, harness: str, backend: str, arch: str) -> Tuple[str, ...]:
    """Kernel IDs of the usable Cells of one contract, technology and architecture, in the order the
    backend offers them: as named, or the narrowest declared shapes first."""
    return tuple(
        c.kernel_id for c in _of_contract(selection, operator, harness, arch) if c.backend == backend
    )


@functools.lru_cache(maxsize=None)
def _technologies(selection, operator: str, harness: str, arch: str) -> Tuple[str, ...]:
    """The technologies that have a usable Cell of one contract and architecture."""
    return tuple(dict.fromkeys(c.backend for c in _of_contract(selection, operator, harness, arch)))


def _of_contract(selection, operator, harness, arch):
    from primus_turbo import kernels

    if selection is True:
        cells = sorted(kernels.discover(operator=operator)[0], key=lambda cell: (_span(cell), cell.kernel_id))
    else:
        cells = [_cell(kernel_id) for kernel_id in selection]
    return [c for c in cells if (c.operator, c.harness) == (operator, harness) and _usable(c, arch)]


@functools.lru_cache(maxsize=1024)
def _kind(kernel_id: str, arch: str, layout: str, precision: str, form: tuple) -> bool:
    from primus_turbo.kernels import _cell as cells

    cell = _cell(kernel_id)
    if not _usable(cell, arch) or layout not in cell.layouts or precision not in cell.precisions:
        return False
    return _named(cells.form_values(cell), cell.takes, form)


def _named(known: dict, takes: Dict[str, list], form: tuple) -> bool:
    """Whether ``takes`` (``Cell.takes``, ``KernelBackend.TAKES``) names a form of a call (``Call.form``), over the
    fields of its harness's ``TAKES`` (``known``): a field left out of either stands for its first value."""
    given = dict(form)
    if any(value not in known.get(field, ()) for field, value in form):  # its harness has no such form
        return False
    return all(given.get(f, values[0]) in takes.get(f, values[:1]) for f, values in known.items())


@functools.lru_cache(maxsize=None)
def _harness_takes(operator: str, harness: str) -> Dict[str, tuple]:
    """The ``TAKES`` of a harness, read from its source; ``{}`` for one that defines none."""
    from primus_turbo.kernels import _cell as cells

    constants, _ = cells.harness_constants(cells.PACKAGE_ROOT, operator, harness)
    return (constants or {}).get("TAKES") or {}


@functools.lru_cache(maxsize=1024)
def _library_form(library: Type[KernelBackend], operator: str, harness: str, form: tuple) -> bool:
    """Whether a kernel outside Cells runs a form of the calls of a harness (its ``TAKES``)."""
    takes = library.TAKES.get(harness)
    return takes is not None and _named(_harness_takes(operator, harness), takes, form)


def _of_kind(kernel_id: str, call: Call) -> bool:
    """Whether a Cell takes calls of this layout, precision and form, whatever their shape."""
    return _kind(kernel_id, call.arch, call.layout, call.precision, call.form)


@functools.lru_cache(maxsize=8192)
def _supported(kernel_id: str, call: Call) -> bool:
    """Whether a Cell takes a call of its harness: what its manifest says, then its ``supports`` function."""
    if not _of_kind(kernel_id, call):  # nor one that its harness has no words for
        return False
    from primus_turbo import kernels

    cell = _cell(kernel_id)
    request = kernels.request(
        cell, dict(call.shape), call.layout, call.precision, call.contiguous, dict(call.form)
    )
    return kernels.accepts(cell, request)


@functools.lru_cache(maxsize=8192)
def _taken_above(kernel_id: str, call: Call) -> bool:
    """Whether a Cell that a backend runs above the ranges of its manifest too takes a call: one of its kind, with no
    dimension below the lower end of a range it claims, that its ``supports`` function, if it has one, accepts."""
    if not _of_kind(kernel_id, call):
        return False
    from primus_turbo import kernels

    cell, shape = _cell(kernel_id), dict(call.shape)

    def at_least(item):
        return all(
            shape.get(f, 0) >= (want[0] if isinstance(want, list) else want) for f, want in item.items()
        )

    if not any(at_least(item) for item in cell.manifest["shapes"]):
        return False
    fn = kernels.supports(cell)
    if fn is None:
        return True
    return bool(
        fn(kernels.request(cell, shape, call.layout, call.precision, call.contiguous, dict(call.form)))
    )


@functools.lru_cache(maxsize=None)
def _load(kernel_id: str, layout: str) -> Tuple[Optional[Callable], Optional[Exception]]:
    """``(entry, None)`` of a Cell, imported or loaded; ``(None, why)`` when that failed. Tried once per process;
    ``set_kernel_cells`` forgets it."""
    from primus_turbo import kernels

    try:
        return kernels.entry(_cell(kernel_id), layout), None
    except Exception as e:  # noqa: BLE001 -- raised where the Cell was to run, a warning where it was to compete
        return None, e


def _entry(kernel_id: str, layout: str) -> Callable:
    entry, error = _load(kernel_id, layout)
    if error is not None:
        raise error
    return entry


def _loads(kernel_id: str, layout: str) -> bool:
    """Whether a Cell can compete: one that does not load is left out, with one warning."""
    error = _load(kernel_id, layout)[1]
    if error is not None:
        logger.warning(
            f"Kernel Cell {kernel_id} does not compete in this process, it cannot be loaded: "
            f"{type(error).__name__}: {error}",
            once=True,
        )
    return error is None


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


def aligned(t: torch.Tensor) -> bool:
    """Whether the data starts at a multiple of 16 elements, on which launch configurations depend."""
    return t.data_ptr() % (16 * t.element_size()) == 0


def dtype_name(dtype) -> str:
    return str(dtype).replace("torch.", "")


_DTYPE_NAMES: Dict[Any, str] = {}
ALIGNMENT_CAP = 256  # bytes: no admission asks for more


def tensor_meta(t: torch.Tensor) -> tuple:
    """What a dispatch reads of a tensor (its request metadata), never its values: shape, dtype name, strides, the
    alignment of its data (the largest power of two that divides the address, up to :data:`ALIGNMENT_CAP` bytes) and
    its GPU (-1 on the host)."""
    name = _DTYPE_NAMES.get(t.dtype)
    if name is None:
        name = _DTYPE_NAMES[t.dtype] = dtype_name(t.dtype)
    ptr = t.data_ptr()
    return (
        tuple(t.shape),
        name,
        t.stride(),
        min(ptr & -ptr, ALIGNMENT_CAP) if ptr else ALIGNMENT_CAP,
        t.get_device(),
    )


def shape_meta(t: torch.Tensor) -> tuple:
    """The request metadata of a tensor whose strides and alignment no admission reads (an operand the kernels copy
    contiguous before they read it): shape, dtype name, GPU (-1 on the host) and whether it is contiguous, which the
    copy costs and which tells a tuned winner apart."""
    name = _DTYPE_NAMES.get(t.dtype)
    if name is None:
        name = _DTYPE_NAMES[t.dtype] = dtype_name(t.dtype)
    return tuple(t.shape), name, t.get_device(), t.is_contiguous()


def meta_contiguous(shape: tuple, stride: tuple) -> bool:
    """``Tensor.is_contiguous()`` of a tensor's metadata: dimensions of one element have any stride, an empty tensor
    is contiguous."""
    if 0 in shape:
        return True
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride)):
        if size != 1 and step != expected:
            return False
        expected *= size
    return True


# the dtype of an out as the harnesses name it
OUT_NAME = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def operand_formats(takes: Optional[Dict[str, list]]) -> list:
    """The operand formats (``common/operand_format``) of a kernel that ``takes`` these forms (``Cell.takes``,
    ``KernelBackend.TAKES``), its preferred one first; ``row_major`` for one that names none, and where nothing runs
    the call (None)."""
    return [mx.ROW_MAJOR] if takes is None else takes.get(OPERAND_FORMAT, [mx.ROW_MAJOR])


def adds_into(takes: Optional[Dict[str, list]], out: torch.Tensor) -> bool:
    """Whether a kernel that ``takes`` these forms (``Cell.takes``, ``KernelBackend.TAKES``; None: nothing runs the
    call) adds a product into ``out`` in its epilogue: it takes ``write: add`` and the dtype of ``out``, and ``out`` is
    contiguous and, for a kernel that reads ``block16``, aligned as that format has it."""
    if takes is None or not out.is_contiguous():
        return False
    if "add" not in takes.get("write", ()) or OUT_NAME.get(out.dtype) not in takes.get("out", ("bf16",)):
        return False
    return mx.BLOCK16 not in takes.get(OPERAND_FORMAT, ()) or out.data_ptr() % mx.ALIGNMENT == 0


# ---- the Cells of one contract ----


class Cells:
    """The Cells of an operator as implementations of its dispatcher. The operator says three things: how a call of
    the dispatcher reads in the words of a harness (:meth:`calls`), why one does not (:meth:`why_no_call`), and how
    to launch it (:meth:`run`). Most have one harness. One whose calls fall under several contracts (the FP8 GEMM, by
    its scales) lists them in ``harnesses`` and names that of a call in ``Call.harness``."""

    operator: str
    harness: Optional[str] = None
    harnesses: Tuple[str, ...] = ()

    def __init__(self):
        self._backends: Dict[str, Type[KernelBackend]] = {}

    def calls(self, **kwargs) -> Tuple[Call, ...]:
        """The wordings of a call, the preferred one first; none for a call the harness has no words for."""
        raise NotImplementedError

    def why_no_call(self, **kwargs) -> str:
        """Why :meth:`calls` is empty, for an error message: "it ..."."""
        raise NotImplementedError

    def why_no_form(self, field: str, value) -> str:
        """What to say of a Cell that does not take a form of a call: "it ..."."""
        return f"it does not take {field}={value}"

    def default_cell(
        self, technology: str, arch: str, harness: str, layout: str
    ) -> Optional[Tuple[str, bool]]:
        """The Cell that the backend of a technology runs for the calls of a harness and layout on an architecture
        while Cells are off, and whether it does so for shapes above the ranges its manifest claims too; None: it has
        none. A decision of the operator (its ``defaults/<arch>.py``)."""
        return None

    def default_backend(self, arch: str, harness: str) -> Optional[BackendType]:
        """The backend that runs the calls of a harness on an architecture when nothing is pinned and auto-tune is off;
        None: a library's. A decision of the operator (its ``defaults/<arch>.py``)."""
        return None

    def library(self, technology: str, arch: str, harness: str) -> bool:
        """Whether the backend of a technology computes the calls of a harness right on an architecture with a kernel
        outside Cells, a library's, in the forms of its ``KernelBackend.TAKES``. A decision of the operator (its
        ``defaults/<arch>.py``)."""
        return False

    def library_takes(self, library: Type[KernelBackend], request: dict) -> bool:
        """Whether a kernel outside Cells runs a call in a form it names (``KernelBackend.TAKES``), in one of the
        call's wordings. A call that no harness has words for is for its ``can_handle`` alone."""
        calls = self.worded(request)
        return not calls or any(
            _library_form(library, self.operator, self.harness_of(c), c.form) for c in calls
        )

    def why_not_library(self, library: Type[KernelBackend], request: dict) -> Optional[str]:
        """Why a kernel outside Cells does not run a call for its form, for an error message; None when the form is
        not the reason."""
        if self.library_takes(library, request):
            return None
        call = self.worded(request)[0]
        harness, form = self.harness_of(call), ", ".join(f"{f}={v}" for f, v in call.form)
        takes = library.TAKES.get(harness)
        if takes is None:
            return f"it runs no call of {harness}"
        return f"it runs {harness} in the forms {takes} (a field left out: its first value), not {form}"

    def run(self, entry: Callable, call: Call, **kwargs):
        """Allocate what the dispatcher's call returns, launch ``entry``, and return it."""
        raise NotImplementedError

    def harness_of(self, call: Call) -> str:
        return call.harness or self.harness

    def _harnesses(self, calls: Tuple[Call, ...]) -> Tuple[str, ...]:
        """The harness of a call, one for all its wordings, or every one it could have been."""
        return (self.harness_of(calls[0]),) if calls else self.harnesses or (self.harness,)

    def wording(self, kernel_id: str, calls: Iterable[Call]) -> Optional[Call]:
        """The first of ``calls`` that a Cell takes; none that is of another harness than the Cell."""
        harness = _cell(kernel_id).harness
        return next((c for c in calls if self.harness_of(c) == harness and _supported(kernel_id, c)), None)

    def worded(self, request: dict) -> Tuple[Call, ...]:
        """:meth:`calls` of a request, once for all the steps of a dispatch when the request carries a
        :class:`Worded`."""
        words = request.get("_worded")
        return self.calls(**request) if words is None else words()

    def wording_for(self, kernel_id: str, request: dict) -> Optional[Call]:
        """:meth:`wording` of a request, kept with its :class:`Worded` for the later steps of the same call."""
        words = request.get("_worded")
        if words is None:
            return self.wording(kernel_id, self.calls(**request))
        memo = words.memo
        if kernel_id not in memo:
            memo[kernel_id] = self.wording(kernel_id, words())
        return memo[kernel_id]

    def default_for(self, technology: str, request: dict) -> Optional[str]:
        """The kernel ID of :meth:`default_cell` where that Cell takes the call; kept like :meth:`wording_for`."""
        words = request.get("_worded")
        key = ("default", technology)
        if words is not None and key in words.memo:
            return words.memo[key]
        found = None
        for call in self.worded(request):
            cell = self.default_cell(technology, call.arch, self.harness_of(call), call.layout)
            if cell is None:
                continue
            # (a default Cell is of the call's contract: what wording_for would ask is _supported alone)
            if _supported(cell[0], call):
                found = cell[0]
                if words is not None:
                    words.memo.setdefault(found, call)
                break
            if cell[1] and _taken_above(cell[0], call):
                found = cell[0]
                break
        if words is not None:
            words.memo[key] = found
        return found

    def candidates(self, selection, backend: str, calls: Tuple[Call, ...]) -> Iterator[str]:
        """Kernel IDs of the Cells of a technology that take a call, in the backend's order. Those that are not named
        have to load."""
        if selection is None or not calls:
            return
        harness, arch = self.harness_of(calls[0]), calls[0].arch
        for kernel_id in _of_backend(selection, self.operator, harness, backend, arch):
            call = self.wording(kernel_id, calls)
            if call is None:
                continue
            if selection is not True or (_automatic(kernel_id) and _loads(kernel_id, call.layout)):
                yield kernel_id

    def _competing(self, selection, backend: str, calls: Tuple[Call, ...]) -> List[str]:
        """The :meth:`candidates` that auto-tune can time: a named one that does not load is left out as well."""
        found = self.candidates(selection, backend, calls)
        return [k for k in found if selection is True or _loads(k, self.wording(k, calls).layout)]

    def cell_backend(self, kernel_id: str) -> Type[KernelBackend]:
        """One Cell as an implementation the dispatcher can time, record and run."""
        if kernel_id not in self._backends:
            self._backends[kernel_id] = self._cell_backend(kernel_id)
        return self._backends[kernel_id]

    def _cell_backend(self, kernel_id: str) -> Type[KernelBackend]:
        cells = self

        class _Cell(KernelBackend):
            kernel = kernel_id
            technology = _cell(kernel_id).backend

            @staticmethod
            def can_handle(**kwargs) -> bool:
                return cells.wording_for(kernel_id, kwargs) is not None

            @staticmethod
            def execute(**kwargs):
                call = cells.wording_for(kernel_id, kwargs)
                if call is None:  # a default Cell above the ranges of its manifest: its entry is the judge
                    call = next((c for c in cells.worded(kwargs) if _taken_above(kernel_id, c)), None)
                    if call is not None:
                        return cells.run(_entry(kernel_id, call.layout), call, **kwargs)
                    raise ValueError(
                        f"Kernel Cell {kernel_id} does not take this kind of {cells.operator} call"
                    )
                try:
                    return cells.run(_entry(kernel_id, call.layout), call, **kwargs)
                except ValueError as e:
                    raise CellRefused(
                        f"Kernel Cell {kernel_id} refused a call that its manifest and its supports function "
                        f"accept ({call.words()}): {e}"
                    ) from e

        _Cell.kernel_id = staticmethod(lambda **kwargs: kernel_id)
        _Cell.__name__ = _Cell.__qualname__ = f"{cells.operator.upper()}Cell[{kernel_id}]"
        return _Cell

    def backend(
        self,
        technology: str,
        existing: Optional[Type[KernelBackend]] = None,
        default: Optional[Callable[[str], Optional[str]]] = None,
    ) -> Type[KernelBackend]:
        """The backend of one technology: its Cells in a fixed order, then what it runs while Cells are off, which is
        an ``existing`` kernel outside Cells, for the calls in the forms of its ``TAKES``, or the Cell that
        :meth:`default_cell` or ``default(arch)`` names, a decision of the operator."""
        cells = self
        own_defaults = type(self).default_cell is not Cells.default_cell and existing is None
        backend_technology, existing_backend = technology, existing

        class _Backend(existing or KernelBackend):
            technology = backend_technology
            existing_kernel = existing_backend

            @staticmethod
            def always(**kwargs) -> Optional[Type[KernelBackend]]:
                """What runs a call while Cells are off, or None: it competes in auto-tune whatever the switch says."""
                kernel_id = cells.default_for(technology, kwargs) if own_defaults else None
                if kernel_id is not None:
                    return cells.cell_backend(kernel_id)
                if default is not None:
                    calls = cells.calls(**kwargs)
                    kernel_id = default(calls[0].arch) if calls else None
                    if kernel_id is not None and cells.wording(kernel_id, calls) is not None:
                        return cells.cell_backend(kernel_id)
                if existing is None or not existing.can_handle(**kwargs):
                    return None
                return existing if cells.library_takes(existing, kwargs) else None

            @classmethod
            def select(cls, **kwargs) -> Optional[Type[KernelBackend]]:
                selection = kernel_cells()
                if selection is not None:
                    found = next(cells.candidates(selection, technology, cells.worded(kwargs)), None)
                    if found is not None:
                        return cells.cell_backend(found)
                return cls.always(**kwargs)

            @classmethod
            def can_handle(cls, **kwargs) -> bool:
                return cls.select(**kwargs) is not None

            @staticmethod
            def why_not(**kwargs) -> Optional[str]:
                if not own_defaults:
                    if existing is None:
                        return None
                    return cells.why_not_library(existing, kwargs) or existing.why_not(**kwargs)
                return cells.why_no_default(technology, **kwargs)

            @classmethod
            def kernel_id(cls, **kwargs) -> Optional[str]:
                impl = cls.select(**kwargs)
                return None if impl is None else impl.kernel_id(**kwargs)

            @classmethod
            def execute(cls, **kwargs):
                impl = cls.select(**kwargs)
                if impl is None:
                    raise ValueError(f"no kernel of {technology} takes this {cells.operator} call")
                return impl.execute(**kwargs)

        name = (
            existing.__name__
            if existing is not None
            else f"{self.operator.upper()}{technology.title()}Backend"
        )
        _Backend.__name__ = _Backend.__qualname__ = f"{name}WithCells"
        return _Backend

    def tune_candidates(self, backends, pinned=False, **kwargs) -> List[Type[KernelBackend]]:
        """What auto-tune times for a call: every implementation that takes it, once and by itself. What each backend
        runs while Cells are off, and each Cell of :func:`tune_selection`, those of a technology without a backend
        included. What a backend runs that is a Cell already in the race is not timed a second time; it stays when that
        Cell is not in the race here (it cannot be loaded). ``pinned``: ``backends`` is the one backend the user
        pinned, which competes alone and whatever its ``autotune`` flag."""
        selection = tune_selection()
        calls = self.worded(kwargs) if selection is not None else ()
        candidates = []
        for entry in backends.values():
            if not entry.autotune and not pinned:
                continue
            found = self._competing(selection, entry.impl.technology, calls)
            always = entry.impl.always(**kwargs)
            if always is not None and always.kernel_id(**kwargs) not in found:
                candidates.append(always)
            candidates += [self.cell_backend(kernel_id) for kernel_id in found]
        if calls and not pinned:
            registered = {entry.impl.technology for entry in backends.values()}
            for technology in _technologies(
                selection, self.operator, self.harness_of(calls[0]), calls[0].arch
            ):
                if technology not in registered:
                    candidates += [
                        self.cell_backend(k) for k in self._competing(selection, technology, calls)
                    ]
        return candidates

    # ---- why not ----

    def refusal(self, kernel_id: str, **kwargs) -> Optional[str]:
        """Why the Cell ``kernel_id`` cannot run a call, or None when it can: the Cell exists,
        implements this contract for this GPU, and takes the precision, the layout, the form and the shape
        of the call (its manifest, then its ``supports`` function). Loading it is not tried."""
        try:
            cell = _cell(kernel_id)
        except Exception as e:  # noqa: BLE001 -- the message says what is wrong with the ID
            return f"no Kernel Cell has this ID ({e})"
        calls = self.calls(**kwargs)
        harnesses = self._harnesses(calls)
        if cell.operator != self.operator or cell.harness not in harnesses:
            of = " or ".join(harnesses)
            return f"it is a Cell of {cell.operator} ({cell.harness}), and this call is of {of}"
        if not calls:
            return self.why_no_call(cell, **kwargs)
        reasons = [self._refusal(cell, call) for call in calls]
        return None if None in reasons else "; or ".join(dict.fromkeys(reasons))

    def _refusal(self, cell, call: Call) -> Optional[str]:
        from primus_turbo.kernels import _cell as cells

        if call.arch not in cell.archs:
            return f"it is for {', '.join(cell.archs)}, this GPU is {call.arch or 'not identified'}"
        if cell.status != "active":
            return f"its status is {cell.status}"
        if "pytorch" not in cell.frameworks:
            return f"it is for {cell.frameworks}, not PyTorch"
        if call.layout not in cell.layouts:
            return f"it has the layouts {cell.layouts}, the call is {call.layout}"
        if call.precision not in cell.precisions:
            return f"it takes {cell.precisions}, the call is {call.precision}"
        known, form = cells.form_values(cell), dict(call.form)
        for field, value in form.items():
            if value not in known.get(field, ()):  # its harness has no such form
                return self.why_no_form(field, value)
        for field, values in known.items():
            value = form.get(field, values[0])
            if value not in cell.takes.get(field, values[:1]):
                return self.why_no_form(field, value)
        if not cell.covers(dict(call.shape)):
            shape = ", ".join(f"{field}={value}" for field, value in call.shape)
            return f"{shape} is outside its shapes {cell.shapes}"
        if not _supported(cell.kernel_id, call):
            return f"its supports function refuses {call.words()} (the conditions are in its manifest's contract)"
        return None

    def why_no_default(self, technology: str, **kwargs) -> Optional[str]:
        """Why the backend of a technology does not run a call while Cells are off, for an error message."""
        calls = self.calls(**kwargs)
        found = (self.default_cell(technology, c.arch, self.harness_of(c), c.layout) for c in calls)
        found = next(filter(None, found), None)
        if found is not None:
            return f"{found[0]}: {self.refusal(found[0], **kwargs)}"
        return "no Kernel Cell of it runs this contract by default on this GPU" if calls else None

    def why_no_cell(self, backend: str, **kwargs) -> str:
        """Why no Cell of the technology ``backend`` competes for this call when auto-tune times that backend
        alone: one sentence for the switch, or one reason for each of its Cells."""
        from primus_turbo import kernels

        selection = tune_selection()
        if selection is None:
            return (
                "Its Kernel Cells are turned off (PRIMUS_TURBO_KERNEL_CELLS=0 or set_kernel_cells(False)), and no "
                "other kernel of it takes the call."
            )
        if selection is True:
            harnesses = self._harnesses(self.calls(**kwargs))
            cells = [c for c in kernels.discover(operator=self.operator)[0] if c.harness in harnesses]
        else:
            cells = [_cell(kernel_id) for kernel_id in selection]
        cells = [cell for cell in cells if cell.backend == backend]
        if not cells:
            named = "" if selection is True else f" among those named ({', '.join(selection)})"
            return f"It has no Kernel Cell for this operator{named}."
        reasons = []
        for cell in cells:
            reason = self.refusal(cell.kernel_id, **kwargs)
            if reason is None:
                call = self.wording(cell.kernel_id, self.calls(**kwargs))
                reason = _lacks(cell.kernel_id) if selection is True else None
                error = None if reason else _load(cell.kernel_id, call.layout)[1]
                reason = reason or (
                    f"it cannot be loaded: {type(error).__name__}: {error}" if error else None
                )
            reasons.append(f"{cell.kernel_id}: {reason}")
        return f"None of its Kernel Cells takes the call: {'; '.join(reasons)}."

    def kernel_backend(self, kernel_id: str, **kwargs) -> Type[KernelBackend]:
        """The implementation for a pinned kernel ID. Raises ``ValueError`` naming the Cell and the
        reason for a call this Cell does not take, or a Cell that cannot be loaded here: a pin never
        runs another kernel."""
        reason = self.refusal(kernel_id, **kwargs)
        if reason is not None:
            raise ValueError(
                f"The pinned Kernel Cell {kernel_id} cannot handle this call: {reason}. Pin another Cell or a backend."
            )
        layout = self.wording(kernel_id, self.calls(**kwargs)).layout
        try:
            _entry(kernel_id, layout)  # imports, or builds and loads, its code: once per process
        except Exception as e:  # noqa: BLE001 -- said with the Cell's ID, not run elsewhere
            raise ValueError(
                f"The pinned Kernel Cell {kernel_id} cannot be loaded here: {type(e).__name__}: {e}"
            ) from e
        return self.cell_backend(kernel_id)


# ---- the dispatcher ----


def _native_libraries():
    """The compiled libraries of the package: the code of the kernels outside Cells (``legacy/<backend>``)."""
    package = Path(__file__).resolve().parents[1]
    return sorted([*package.glob("lib/*.so"), *package.glob("pytorch/_C*.so")])


@functools.lru_cache(maxsize=None)
def _native_fingerprint() -> str:
    """Size and time of the package's compiled libraries: a rebuild makes another fingerprint."""
    stats = []
    for lib in _native_libraries():
        try:
            st = lib.stat()
            stats.append(f"{lib.name}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            stats.append(f"{lib.name}:missing")
    return ",".join(stats)


_KINDS = 4096  # kinds of call whose choice a dispatcher keeps; a process with more starts again


class CellDispatcher(AutoKernelDispatcher):
    """A dispatcher whose backends are made by ``Cells.backend``. Auto-tune times every implementation that takes a
    call, the Kernel Cells included (:func:`tune_selection`), and with a backend pinned that backend's alone. A
    subclass sets ``_cells``, ``_backends`` and, to keep the winners on disk, ``_store`` and ``_signature``. Its
    ``make_key`` holds everything that decides which implementation can run a call and how the call is worded: a
    choice is kept by it (:meth:`dispatch`)."""

    _cells: Cells
    _tune_pinned = True
    # the choice of each kind of call without auto-tune, and the wording its Cell took: one per subclass
    _chosen: Dict[tuple, Tuple[Any, Optional[Call]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "_chosen" not in cls.__dict__:
            cls._chosen = {}

    @classmethod
    def dispatch(
        cls,
        default_backend_choice: BackendChoice,
        user_backend_choice: Optional[BackendChoice] = None,
        *,
        tuning_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Any:
        """Choose the implementation of a call and run it, the call worded once for all the steps that ask
        (:class:`Worded`). Without auto-tune, which keeps its winners itself, a call is checked against the contracts
        of the Cells once per kind (:meth:`_call_kind`): later calls of that kind run what the first was given.

        A call that writes into a tensor of the caller's (``out``: an addition, a store into a gradient) is handed to
        one kernel, once: a later call of a kind is checked against the kept choice before anything runs, and chosen in
        full where that does not take it; a failure once ``out`` is handed over is raised, whatever the kernel says it
        wrote. A call whose result is allocated here and whose Cell refuses it (:class:`CellRefused`) is checked in
        full and run again: the refused run wrote nothing of the caller's."""
        meta = cls.request_meta(**kwargs)
        if meta is not None:
            kwargs["_meta"] = meta
        key = cls._call_kind(default_backend_choice, user_backend_choice, kwargs)
        known = None if key is None else cls._chosen.get(key)
        words = None
        if known is not None:
            choice, call = known
            if kwargs.get("out") is not None:  # the caller's tensor
                words = kwargs["_worded"] = Worded(cls._cells, kwargs)
                if cls._admits(choice, call is not None, kwargs):
                    return cls.run(choice, kwargs)
                # it differs in what the key does not hold: chosen below, before anything runs
                cls._chosen.pop(key, None)
            else:
                if call is not None:
                    kwargs["_worded"] = Worded.known(choice.kernel, call)
                try:
                    return cls.run(choice, kwargs)
                except CellRefused:  # it differs in what the key does not hold: checked below
                    cls._chosen.pop(key, None)
                    kwargs.pop("_worded", None)
        if words is None:
            words = kwargs["_worded"] = Worded(cls._cells, kwargs)
        choice = cls.choose(default_backend_choice, user_backend_choice, kwargs, tuning_kwargs)
        out = cls.run(choice, kwargs)
        if key is not None:
            if len(cls._chosen) >= _KINDS:
                cls._chosen.clear()
            cls._chosen[key] = (choice, words.memo.get(choice.kernel))
        return out

    @classmethod
    def request_meta(cls, **kwargs) -> Optional[tuple]:
        """The request metadata of a call (:func:`tensor_meta` of its tensors, its other arguments as they are), worked
        out once per call and passed on as ``_meta``, for a dispatcher whose words, admission and keys read it alone;
        None for one that reads the tensors still."""
        return None

    @classmethod
    def _tuning_inputs(cls, kwargs: dict) -> dict:
        inputs = super()._tuning_inputs(kwargs)
        if inputs is not kwargs:
            inputs.pop("_meta", None)  # a scratch out has metadata of its own
        return inputs

    @classmethod
    def _admits(cls, choice: Choice, worded: bool, request: dict) -> bool:
        """Whether the choice kept for a kind of call takes this call too, as it took the first: a Cell by its contract
        (``worded``: by the words of its harness, else above the ranges of its manifest, as a default may), a library by
        its ``can_handle`` and the forms of its ``TAKES``."""
        cells, impl = cls._cells, choice.impl
        kernel_id = getattr(impl, "kernel", None)  # a Cell's
        if kernel_id is None:
            return impl.can_handle(**request) and cells.library_takes(impl, request)
        if worded:
            return cells.wording_for(kernel_id, request) is not None
        return any(_taken_above(kernel_id, c) for c in cells.worded(request))

    @classmethod
    def _candidate_failed(cls, impl, error: Exception) -> None:
        # A Cell that refuses a call its contract accepts broke that contract: said once, apart from slow candidates.
        if isinstance(error, CellRefused):
            logger.warning(
                f"Auto-tune of {cls.__name__}: {error}. This is an error of the Cell's contract, not a slow candidate; "
                "it is left out of the race.",
                once=True,
            )

    @classmethod
    def _call_kind(
        cls, default: BackendChoice, user: Optional[BackendChoice], request: dict
    ) -> Optional[tuple]:
        """What the choice of a call is kept by: ``make_key``, and what the user set (a pin, the Cells switched on,
        ``PRIMUS_TURBO_STRICT_DISPATCH``, which makes a fallback an error). None, nothing kept, with auto-tune on and
        while a graph is compiled."""
        if default.auto_tune or (user is not None and user.auto_tune):
            return None
        if GlobalBackendManager.auto_tune_enabled() or torch.compiler.is_compiling():
            return None
        pinned = None if user is None else (user.backend, user.kernel)
        strict = envs.PRIMUS_TURBO_STRICT_DISPATCH
        meta = request.get("_meta")  # the key of a dispatcher that has request metadata (make_key returns it)
        return (
            default.backend,
            pinned,
            strict,
            kernel_cells(),
            meta if meta is not None else cls.make_key(**request),
        )

    @classmethod
    def takes(
        cls, arch: str, harness: str, layout: str, pinned: Optional[BackendChoice] = None
    ) -> Optional[Dict[str, list]]:
        """What the kernel that the calls of a harness and layout run on ``arch`` for what the user ``pinned`` takes,
        auto-tune aside: the ``takes`` of the pinned Cell, else of the Cell that the pinned backend runs by default, else
        of that of the default backend (``Cells.default_backend``); where that backend runs a library that computes the
        calls there (``Cells.library``), the library's ``KernelBackend.TAKES``. None where nothing runs them, or the
        pinned Cell is of another harness. Front ends ask it before they quantize, at every call: the answer is kept,
        manifests, defaults and backends do not change in a process."""
        backend, kernel = getattr(pinned, "backend", None), getattr(pinned, "kernel", None)
        return _takes(cls, arch, harness, layout, backend, kernel)

    @classmethod
    def _tune_candidates(cls, **kwargs):
        return cls._cells.tune_candidates(cls._backends, **kwargs)

    @classmethod
    def _pinned_candidates(cls, backend, **kwargs):
        return cls._cells.tune_candidates({backend: cls._backends[backend]}, pinned=True, **kwargs)

    @classmethod
    def _why_none(cls, backend, **kwargs):
        return cls._cells.why_no_cell(cls._backends[backend].impl.technology, **kwargs)

    @classmethod
    def _selector_fingerprint(cls):
        import inspect

        own = {inspect.getsourcefile(cls), inspect.getsourcefile(type(cls._cells))}
        return cls._files_fingerprint(_dispatch.__file__, tune_store.__file__, __file__, *sorted(own))

    @classmethod
    def _impl_fingerprint(cls, impl, kwargs):
        # A Cell, or an existing kernel that runs one: the Cell's source hash. Another existing kernel is code of
        # the compiled libraries (hipBLASLt's version is part of the file's runtime profile).
        return source_fingerprint(impl.kernel_id(**kwargs)) or f"native:{_native_fingerprint()}"

    @classmethod
    def _kernel_backend(cls, kernel, **kwargs):
        return cls._cells.kernel_backend(kernel, **kwargs)

    @classmethod
    def _enum_for_impl(cls, impl):
        # An implementation timed or pinned by itself is reported under the backend of its technology.
        technology = getattr(impl, "technology", None)
        for backend_enum, entry in cls._backends.items():
            if entry.impl is impl or entry.impl.existing_kernel is impl:
                return backend_enum
            if technology is not None and entry.impl.technology == technology:
                return backend_enum
        return None

    @classmethod
    def _backend_name(cls, impl):
        # A Cell of a technology that no BackendType stands for is reported under the technology.
        return super()._backend_name(impl) or getattr(impl, "technology", "").upper() or None


@functools.lru_cache(maxsize=None)
def _takes(dispatcher, arch: str, harness: str, layout: str, backend, kernel) -> Optional[Dict[str, list]]:
    if kernel is not None:
        try:
            cell = _cell(kernel)
        except CellError:  # the dispatcher says so when the call runs
            return None
        return cell.takes if cell.harness == harness else None
    cells = dispatcher._cells
    entry = dispatcher._backends.get(backend or cells.default_backend(arch, harness))
    if entry is None:
        return None
    technology = entry.impl.technology
    found = cells.default_cell(technology, arch, harness, layout)
    if found is not None:
        return _cell(found[0]).takes
    library = getattr(entry.impl, "existing_kernel", None)
    if library is None or not cells.library(technology, arch, harness):
        return None
    return library.TAKES.get(harness)
