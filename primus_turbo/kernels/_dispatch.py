###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How an operator picks the implementation that runs a call: the pinned kernel or backend, else the
auto-tuned winner, else the default, else the first backend that takes the call. ``choose`` decides it, as a
:class:`Choice` that also says why; ``run`` records the choice for ``dispatch_report()`` and executes it;
``dispatch`` does both. The backends of an operator and the rules of its own are in
``primus_turbo/kernels/<operator>/dispatch*.py``.

This module imports torch; ``primus_turbo.kernels`` does not import it."""

import atexit
import contextlib
import functools
import hashlib
import inspect
import json
import os
import statistics
import warnings
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Hashable, List, NamedTuple, Optional, Tuple, Type

import torch

import primus_turbo.common.envs as envs

# Not ``from primus_turbo.kernels import``: the FlyDSL launch cache hashes what a kernel imports, and the package
# reads every Cell by path.
import primus_turbo.kernels._gpu_lease as _gpu_lease
import primus_turbo.kernels._tune_store as tune_store
from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager
from primus_turbo.common.logger import logger

__all__ = [
    "AutoKernelDispatcher",
    "BackendEntry",
    "Choice",
    "DispatchSource",
    "KernelBackend",
    "TuneCache",
    "dispatch_report",
    "dump_dispatch_report",
    "reset_dispatch_report",
]


class KernelBackend(ABC):
    # What a kernel outside the Kernel Cells (a library's) runs of the calls of each harness of its operator, in the
    # words of a Cell's manifest (``Cell.takes``): ``{harness: {field: values}}``, a field left out standing for the
    # first value the harness's ``TAKES`` gives it (operands in row_major, an ``out`` that is replaced). The calls of a
    # harness it has no entry for, it does not run. ``can_handle`` decides the rest, within these forms.
    TAKES: Dict[str, Dict[str, list]] = {}

    @staticmethod
    @abstractmethod
    def can_handle(**kwargs) -> bool:
        raise NotImplementedError("can_handle is not implemented")

    @staticmethod
    @abstractmethod
    def execute(**kwargs):
        raise NotImplementedError("execute is not implemented")

    @classmethod
    def select(cls, **kwargs) -> Optional[Type["KernelBackend"]]:
        """The implementation that runs these arguments, or None when the backend does not take them. The backend
        itself, unless it offers several (Kernel Cells): the dispatcher records and executes what this returns."""
        return cls if cls.can_handle(**kwargs) else None

    @staticmethod
    def kernel_id(**kwargs) -> Optional[str]:
        """Which kernel ``execute`` runs for these arguments, for ``dispatch_report()``. None: the backend does not
        say, and the report names the backend only."""
        return None

    @staticmethod
    def why_not(**kwargs) -> Optional[str]:
        """Why this backend does not take these arguments, for the error of a call that nothing runs; None when
        ``can_handle`` alone knows."""
        return None

    @staticmethod
    def tuning_kwargs(**kwargs):
        """Arguments to TIME this backend with, which need not be the ones it will run on.

        A backend whose steady-state cost depends on an operand layout the pipeline chooses
        upstream is otherwise timed on whatever layout the tuning call happened to arrive with
        -- and since that layout also decides which backends can run at all, the race ends up
        ratifying a choice made before it. Restating the operands in the layout this backend
        would be fed in deployment puts every candidate on its own best contract.

        Only timing reads these, so they do not have to produce the right answer: scale bytes
        drive no control flow and cost the same whatever they hold.
        """
        return kwargs


@dataclass(frozen=True)
class BackendEntry:
    """Metadata wrapper for a registered kernel backend.

    Attributes:
        impl: The kernel backend class.
        autotune: Whether this backend participates in auto-tuning.
                  Backends with autotune=False can still be selected via
                  explicit user configuration or as a fallback.
    """

    impl: Type[KernelBackend]
    autotune: bool = True


class TuneCache:
    """LRU cache for storing tuned backend results."""

    def __init__(self, capacity: int = 1024):
        self._capacity = capacity
        self._cache: OrderedDict[Hashable, Type[KernelBackend]] = OrderedDict()

    def get(self, key: Hashable) -> Optional[Type[KernelBackend]]:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def put(self, key: Hashable, value: Type[KernelBackend]) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        elif len(self._cache) >= self._capacity:
            warnings.warn(
                f"TuneCache capacity ({self._capacity}) exceeded. "
                f"Input shapes changing frequently - AutoTune may not be beneficial. "
                f"Consider disabling AutoTune or using fixed shapes.",
                stacklevel=2,
            )
            self._cache.popitem(last=False)
        self._cache[key] = value

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._cache


def written_buffer_key(inplace_add_to_out: bool = False, out: Optional[torch.Tensor] = None) -> Hashable:
    """The part of a tune key that tells an accumulating call (``out += ...``) from one that returns its result, and
    one ``out`` from another. A cached choice runs without ``can_handle``: without this, a backend that cannot
    accumulate, chosen for the returning call, would run the accumulating one."""
    if not inplace_add_to_out or out is None:
        return bool(inplace_add_to_out)
    return out.dtype, out.is_contiguous(), out.data_ptr() % 16 == 0


def _format_kwargs(kwargs: Dict[str, Any]) -> str:
    def _format_value(v):
        if isinstance(v, torch.Tensor):
            return f"Tensor(shape={v.shape}, dtype={v.dtype})"
        if isinstance(v, Enum):
            return f"{type(v).__name__}.{v.name}"
        return repr(v)

    # (a name with an underscore is the dispatch's own, not an argument of the call)
    return ", ".join(f"{k}={_format_value(v)}" for k, v in kwargs.items() if not k.startswith("_"))


def _on_fallback(
    dispatcher: str, default_enum: Optional[BackendType], backend_enum: BackendType, kwargs: dict
) -> None:
    """Raise under PRIMUS_TURBO_STRICT_DISPATCH, otherwise say once that we fell back.

    The warning is skipped under torch.compile: dynamo cannot trace a logging.Logger call, and
    backend selection is host-side dispatch, so tracing into it would fail the compile over a
    diagnostic. Formatting the kwargs is not cheap either, and it sits inside the guard.
    """
    if envs.PRIMUS_TURBO_STRICT_DISPATCH:
        default_name = default_enum.name if default_enum is not None else None
        raise RuntimeError(
            f"{dispatcher}: default backend {default_name} cannot handle inputs: {_format_kwargs(kwargs)}; "
            f"PRIMUS_TURBO_STRICT_DISPATCH=1 forbids falling back to {backend_enum.name}."
        )
    if torch.compiler.is_compiling():
        return
    logger.warning(
        f"For inputs: {_format_kwargs(kwargs)}, the default backend is not compatible, "
        f"fallback backend {backend_enum.name} is selected. The fallback backend may hurt performance!",
        once=True,
    )


class DispatchSource(Enum):
    """Why a dispatcher picked the backend it did, in priority order."""

    USER = "user"  # set_*_backend() or PRIMUS_TURBO_*_BACKEND
    AUTOTUNE = "autotune"
    DEFAULT = "default"
    FALLBACK = "fallback"  # the default could not handle the inputs


# (dispatcher, backend, source, kernel) -> calls. Always kept: one dict update per dispatch.
# ``kernel`` is KernelBackend.kernel_id, None for a backend that does not say.
# Keyed by names, not members: Enum.__hash__ is Python code, and hashing two of them would cost
# more than the rest of the update.
_dispatch_counts: Dict[Tuple[type, str, str, Optional[str]], int] = {}
# (dispatcher, make_key(), backend, source, kernel) -> calls. Only under PRIMUS_TURBO_DISPATCH_REPORT.
_dispatch_shapes: Dict[Tuple[type, Hashable, str, str, Optional[str]], int] = {}
# The same keys -> {how: calls} for the calls whose implementation auto-tune chose: "fresh" (timed by
# this call), "memory" (this process's cache) or "disk" (a tuning file, see tune_store).
_dispatch_tunes: Dict[Tuple, Dict[str, int]] = {}
_dispatch_shape_tunes: Dict[Tuple, Dict[str, int]] = {}
# Shape-varying calls (grouped GEMMs) mint a key per batch; past this, keep counting
# totals but stop adding shapes rather than grow without bound.
_DISPATCH_SHAPES_CAPACITY = 10000
_dispatch_atexit_registered = False


class Choice(NamedTuple):
    """Which implementation runs a call, and why: what ``choose`` returns, ``run`` executes and
    ``dispatch_report()`` shows."""

    impl: Type[KernelBackend]
    # The name of its BackendType, or of the technology of a Kernel Cell that has none. None: not registered with
    # the dispatcher, and not recorded.
    backend: Optional[str]
    source: DispatchSource
    kernel: Optional[str] = None  # the kernel ID (KernelBackend.kernel_id)
    tune: Optional[str] = None  # where auto-tune had it from: "fresh", "memory" or "disk"


def _record_dispatch(dispatcher: Type["AutoKernelDispatcher"], choice: Choice, kwargs: dict) -> None:
    # Same reason as _on_fallback: nothing host-side should be traced into the graph.
    if torch.compiler.is_compiling():
        return
    _, backend_name, source, kernel, tune = choice
    source_name = source._value_
    counts_key = (dispatcher, backend_name, source_name, kernel)
    _dispatch_counts[counts_key] = _dispatch_counts.get(counts_key, 0) + 1
    if tune is not None:
        hows = _dispatch_tunes.setdefault(counts_key, {})
        hows[tune] = hows.get(tune, 0) + 1

    if envs.PRIMUS_TURBO_DISPATCH_REPORT is None:
        return
    _register_dispatch_atexit()
    try:
        shape = dispatcher.make_key(**kwargs)
    except Exception:  # noqa: BLE001 -- a diagnostic must never fail the op it describes
        shape = None
    shape_key = (dispatcher, shape, backend_name, source_name, kernel)
    seen = _dispatch_shapes.get(shape_key)
    if seen is not None:
        _dispatch_shapes[shape_key] = seen + 1
        if tune is not None:
            hows = _dispatch_shape_tunes.setdefault(shape_key, {})
            hows[tune] = hows.get(tune, 0) + 1
        return
    if len(_dispatch_shapes) >= _DISPATCH_SHAPES_CAPACITY:
        logger.warning(
            f"Dispatch report holds {_DISPATCH_SHAPES_CAPACITY} shapes; new shapes are no longer "
            f"recorded, per-dispatcher totals still are.",
            once=True,
        )
        return
    _dispatch_shapes[shape_key] = 1
    if tune is not None:
        _dispatch_shape_tunes[shape_key] = {tune: 1}
    how = f", {tune}" if tune is not None else ""
    logger.info(
        f"[dispatch] {dispatcher.__name__} {shape!r} -> {kernel or backend_name} ({source_name}{how})"
    )


def _register_dispatch_atexit() -> None:
    global _dispatch_atexit_registered
    if not _dispatch_atexit_registered:
        _dispatch_atexit_registered = True
        atexit.register(_dump_dispatch_report_at_exit)


def _dump_dispatch_report_at_exit() -> None:
    path = envs.PRIMUS_TURBO_DISPATCH_REPORT
    if path is None:
        return
    path = path.replace("{rank}", os.environ.get("RANK", "0")).replace("{pid}", str(os.getpid()))
    try:
        dump_dispatch_report(path)
    except OSError as e:
        logger.warning(f"Could not write the dispatch report to {path}: {e}")


def dispatch_report(by_shape: bool = False) -> List[Dict[str, Any]]:
    """Return the backend choices made so far, most-called first.

    Each row is ``{"dispatcher", "backend", "source", "calls"}``; ``source`` is one of the
    ``DispatchSource`` values: ``user`` (a pinned backend or kernel), ``autotune``, ``default`` or
    ``fallback``. A backend that says which kernel it ran (``KernelBackend.kernel_id``) adds
    ``"kernel"``: a Kernel Cell's ID, or ``legacy/<backend>`` for a kernel outside Cells. Calls whose
    implementation auto-tune chose add ``"tune"``, ``{how: calls}`` with ``how`` one of ``fresh``
    (timed at that call), ``memory`` (found in this process's cache) and ``disk`` (found in a tuning
    file written by an earlier process, ``PRIMUS_TURBO_AUTOTUNE_CACHE``).
    With ``by_shape=True`` the rows are per input shape (the dispatcher's ``make_key``, as a string)
    and need PRIMUS_TURBO_DISPATCH_REPORT to have been set while dispatching -- without it there are none.
    """

    def named(kernel, hows):
        return {**({} if kernel is None else {"kernel": kernel}), **({"tune": dict(hows)} if hows else {})}

    if by_shape:
        rows = [
            {
                "dispatcher": d.__name__,
                "shape": repr(s),
                "backend": b,
                "source": src,
                "calls": n,
                **named(k, _dispatch_shape_tunes.get((d, s, b, src, k))),
            }
            for (d, s, b, src, k), n in _dispatch_shapes.items()
        ]
    else:
        rows = [
            {
                "dispatcher": d.__name__,
                "backend": b,
                "source": src,
                "calls": n,
                **named(k, _dispatch_tunes.get((d, b, src, k))),
            }
            for (d, b, src, k), n in _dispatch_counts.items()
        ]
    rows.sort(key=lambda r: (-r["calls"], r["dispatcher"]))
    return rows


def dump_dispatch_report(path: str) -> None:
    """Write ``dispatch_report()`` and its per-shape rows to ``path`` as JSON."""
    report = {"totals": dispatch_report(), "shapes": dispatch_report(by_shape=True)}
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2)


def reset_dispatch_report() -> None:
    """Forget every recorded choice."""
    _dispatch_counts.clear()
    _dispatch_shapes.clear()
    _dispatch_tunes.clear()
    _dispatch_shape_tunes.clear()


class AutoKernelDispatcher(ABC):  # noqa: B024
    """
    Base class for auto kernel dispatcher.
    """

    _backends: Dict[BackendType, BackendEntry] = {}
    _cache: Optional[TuneCache] = None
    _warmup_iters: int = 10
    _profile_iters: int = 20
    # Forward-and-back passes over the candidates; each pass times every one of them.
    _tune_rounds: int = 1
    _subclasses: List[Type["AutoKernelDispatcher"]] = []

    @staticmethod
    def _is_graph_capturing() -> bool:
        fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        if fn is None:
            graphs = getattr(torch.cuda, "graphs", None)
            fn = getattr(graphs, "is_current_stream_capturing", None) if graphs is not None else None
        try:
            return bool(fn()) if fn is not None else False
        except Exception:
            return False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "_backends" not in cls.__dict__:
            cls._backends = {}
        if "_cache" not in cls.__dict__:
            cls._cache = TuneCache()
        AutoKernelDispatcher._subclasses.append(cls)

    @classmethod
    def clear_all_caches(cls) -> None:
        """Clear caches for all dispatcher subclasses."""
        for subclass in cls._subclasses:
            for cache in (subclass._cache, getattr(subclass, "_chosen", None)):
                if cache is not None:
                    cache.clear()

    @classmethod
    def make_key(cls, **kwargs) -> Hashable:
        raise NotImplementedError("Subclass should implement make_key")

    @classmethod
    @torch.no_grad()
    def profile(cls, backend: Type[KernelBackend], **kwargs) -> float:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        # warm-up
        for _ in range(cls._warmup_iters):
            backend.execute(**kwargs)
            torch.cuda.synchronize()

        torch.cuda.synchronize()
        start.record()
        for _ in range(cls._profile_iters):
            backend.execute(**kwargs)
        end.record()
        torch.cuda.synchronize()

        return start.elapsed_time(end) / cls._profile_iters

    @classmethod
    def _tune_candidates(cls, **kwargs) -> List[Type[KernelBackend]]:
        """The backends ``tune`` times for these arguments: the registered ones with ``autotune`` on that can handle
        them. A dispatcher overrides this where a backend joins the race only for some calls."""
        return [
            entry.impl
            for entry in cls._backends.values()
            if entry.autotune and entry.impl.can_handle(**kwargs)
        ]

    @classmethod
    def _pinned_candidates(cls, backend: BackendType, **kwargs) -> List[Type[KernelBackend]]:
        """What auto-tune times for a call when the user pinned ``backend`` (``_tune_pinned``): the
        implementations of that backend alone. By default the one it selects."""
        impl = cls._backends[backend].impl.select(**kwargs)
        return [] if impl is None else [impl]

    @classmethod
    def _candidates_for(cls, kwargs: dict, restrict: Optional[BackendType]) -> List[Type[KernelBackend]]:
        if restrict is None:
            return cls._tune_candidates(**kwargs)
        return cls._pinned_candidates(restrict, **kwargs)

    @classmethod
    def _tuning_inputs(cls, kwargs: dict) -> dict:
        """The arguments the candidates are timed with. Each is launched many times, so a call that adds to a
        buffer it was given (``out += ...``) is timed on a scratch buffer of the same dtype and strides, and the
        caller's ``out`` is written once, by the winner. Zeroed, not empty: beta=1 reads it, and NaNs would skew
        the times."""
        if kwargs.get("inplace_add_to_out") and kwargs.get("out") is not None:
            return {**kwargs, "out": torch.zeros_like(kwargs["out"])}
        return kwargs

    @classmethod
    def tune(cls, **kwargs) -> Optional[Type[KernelBackend]]:
        """The fastest compatible backend for these arguments: from this process's cache, from the
        tuning file when the dispatcher keeps one (``_store``), or timed now and kept in both."""
        device = cls._input_device(kwargs)
        with contextlib.nullcontext() if device is None else torch.cuda.device(device):
            return cls._tune(kwargs)[0]

    @classmethod
    def _tune_key(cls, kwargs: dict, restrict: Optional[BackendType]) -> Hashable:
        key = kwargs.get("_meta")  # the request metadata, where the dispatcher worked it out: its make_key
        if key is None:
            key = cls.make_key(**kwargs)
        return key if restrict is None else (key, "pinned", restrict.name)

    @classmethod
    def _tune(
        cls, kwargs: dict, restrict: Optional[BackendType] = None
    ) -> Tuple[Optional[Type[KernelBackend]], Optional[str]]:
        """``(winner, how)``, ``how`` being ``"memory"``, ``"disk"`` or ``"fresh"``; ``(None, why)``
        when no candidate ran, ``why`` saying what became of each. ``restrict``: the backend the user pinned, whose
        implementations alone compete, under a key of their own."""
        key = cls._tune_key(kwargs, restrict)
        cached = cls._cache.get(key)
        if cached is not None:
            return cached, "memory"
        return cls._tune_miss(key, kwargs, restrict)

    @classmethod
    def _tuned_before(
        cls, kwargs: dict, restrict: Optional[BackendType] = None
    ) -> Tuple[Optional[Type[KernelBackend]], Optional[str]]:
        """What :func:`_tune` finds in this process's cache, and nothing else: no file is read or locked, and no
        candidate is timed. A dispatcher that replaced ``tune`` keeps its choices its own way: none is found."""
        if restrict is None and cls._overrides_tune():
            return None, None
        cached = cls._cache.get(cls._tune_key(kwargs, restrict))
        return cached, None if cached is None else "memory"

    # ---- the tuning file (tune_store); a dispatcher keeps one by setting ``_store`` ----

    # The TuneStore of this dispatcher, or None: its winners last as long as the process.
    _store: Optional[tune_store.TuneStore] = None
    # Whether auto-tune also times the implementations of a pinned backend (that backend's alone).
    _tune_pinned: bool = False

    @classmethod
    def _signature(cls, kwargs: dict, restrict: Optional[BackendType]) -> Dict[str, Any]:
        """What a record in the tuning file is for: every property of a call that decides which
        implementation can run it or which one is the fastest, as JSON values. No address."""
        raise NotImplementedError(f"{cls.__name__} keeps a tuning file but does not define _signature")

    @classmethod
    def _input_device(cls, kwargs: dict) -> Optional[int]:
        """The GPU of a call: the one its first GPU operand is on, or None for a call without one."""
        for value in kwargs.values():
            if isinstance(value, torch.Tensor) and value.is_cuda:
                return value.get_device()
        return None

    @classmethod
    def _device_index(cls, kwargs: dict) -> int:
        device = cls._input_device(kwargs)
        return torch.cuda.current_device() if device is None else device

    @classmethod
    def _impl_id(cls, impl: Type[KernelBackend], kwargs: dict) -> Optional[str]:
        """The stable name of an implementation in the tuning file: its kernel ID."""
        return impl.kernel_id(**kwargs)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _files_fingerprint(*files: str) -> str:
        digest = hashlib.sha256()
        for file in files:
            try:
                digest.update(file.encode() + b"\0" + open(file, "rb").read() + b"\0")
            except OSError:
                digest.update(file.encode() + b"\0missing\0")
        return digest.hexdigest()

    @classmethod
    def _selector_fingerprint(cls) -> str:
        """A hash of the code that decides which implementations compete and how they are timed:
        this module and the dispatcher's. A record of other code is not used."""
        return cls._files_fingerprint(__file__, inspect.getsourcefile(cls) or "")

    @classmethod
    def _impl_fingerprint(cls, impl: Type[KernelBackend], kwargs: dict) -> str:
        """A hash of the code of one implementation; a record whose candidates had other code is not used."""
        return cls._selector_fingerprint()

    @classmethod
    def _ids(cls, impls: List[Type[KernelBackend]], kwargs: dict) -> Optional[Dict[str, Type[KernelBackend]]]:
        """``{kernel ID: implementation}``, or None when two share an ID or one has none."""
        ids = {cls._impl_id(impl, kwargs): impl for impl in impls}
        return None if None in ids or len(ids) != len(impls) else ids

    @classmethod
    def _resolve(
        cls, record: dict, kwargs: dict, restrict: Optional[BackendType]
    ) -> Tuple[Optional[Type[KernelBackend]], Optional[str]]:
        """The implementation a record names, if the record holds for this call here: tuned by the
        same dispatch code, among the same candidates with the same code. Else ``(None, why)``."""
        if record.get("selector") != cls._selector_fingerprint():
            return None, "the dispatch code is not the code that tuned it"
        ids = cls._ids(cls._candidates_for(kwargs, restrict), kwargs)
        if ids is None:
            return None, "the candidates of this call have no distinct kernel IDs"
        recorded = record.get("candidates")
        if not isinstance(recorded, dict):
            return None, "it lists no candidates"
        current = {name: cls._impl_fingerprint(impl, kwargs) for name, impl in ids.items()}
        if current != recorded:
            added, removed = sorted(set(current) - set(recorded)), sorted(set(recorded) - set(current))
            changed = sorted(name for name in set(current) & set(recorded) if current[name] != recorded[name])
            return None, f"its candidates changed (new: {added}, gone: {removed}, other code: {changed})"
        winner = ids.get(record.get("winner"))
        if winner is None:
            return None, f"its winner {record.get('winner')!r} is not one of its candidates"
        return winner, None

    @classmethod
    def _from_disk(cls, path, record_key: str, kwargs: dict, restrict) -> Optional[Type[KernelBackend]]:
        record = cls._store.lookup(path, record_key)
        if record is None:
            return None
        if envs.PRIMUS_TURBO_AUTOTUNE_FORCE and not tune_store.tuned_this_run(record):
            logger.info(
                f"Auto-tune: PRIMUS_TURBO_AUTOTUNE_FORCE=1, so the records of {path} tuned before this run "
                "are timed again.",
                once=True,
            )
            return None
        winner, why = cls._resolve(record, kwargs, restrict)
        if winner is None:
            logger.warning(
                f"Auto-tune: the record of {record_key} in {path} is not used: {why}. Tuning it again.",
                once=True,
            )
        return winner

    @classmethod
    def _tune_miss(
        cls, key: Hashable, kwargs: dict, restrict: Optional[BackendType]
    ) -> Tuple[Optional[Type[KernelBackend]], Optional[str]]:
        path = record_key = None
        if cls._store is not None:
            try:
                path = cls._store.path(cls._device_index(kwargs))
                record_key = json.dumps(
                    cls._signature(kwargs, restrict), sort_keys=True, separators=(",", ":")
                )
            except Exception as e:  # noqa: BLE001 -- the file is an optimization: tune without it
                logger.warning(
                    f"Auto-tune: {cls.__name__} tunes without its file: {type(e).__name__}: {e}", once=True
                )
                path = None
        if path is None:
            return cls._tune_now(key, kwargs, restrict, None, None)
        winner = cls._from_disk(path, record_key, kwargs, restrict)
        if winner is None:
            with cls._store.signature_lock(path, record_key):
                # Another process may have tuned it while this one waited for the lock.
                winner = cls._from_disk(path, record_key, kwargs, restrict)
                if winner is None:
                    return cls._tune_now(key, kwargs, restrict, path, record_key)
        cls._cache.put(key, winner)
        return winner, "disk"

    @classmethod
    def _tune_now(cls, key, kwargs, restrict, path, record_key):
        def waiting(holder):
            logger.warning(f"Auto-tune of {cls.__name__} waits for the GPU, which {holder} measures on.")

        with _gpu_lease.lease(cls._input_device(kwargs), _gpu_lease.TUNE_WAIT_S, waiting) as alone:
            winner, times, failures, cands = cls._race(kwargs, restrict)
        if winner is None:
            why = (
                "; ".join(f"{impl.__name__}: {type(e).__name__}: {e}" for impl, e in failures.items())
                or "no candidate takes the call"
            )
            logger.warning(f"Auto-tune of {cls.__name__} chose nothing for {key!r}: {why}.", once=True)
            return None, why
        cls._cache.put(key, winner)
        if alone is False:
            logger.warning(
                f"Auto-tune of {cls.__name__} timed {key!r} while another process measured on the GPU: "
                "the winner is kept for this process only.",
                once=True,
            )
        elif path is not None:
            cls._save(path, record_key, kwargs, restrict, winner, times, failures, cands)
        return winner, "fresh"

    @classmethod
    def _save(cls, path, record_key, kwargs, restrict, winner, times, failures, cands) -> None:
        ids = cls._ids(cands, kwargs)
        if ids is None:
            logger.warning(
                f"Auto-tune: {cls.__name__} cannot name its candidates; {record_key} is not saved.", once=True
            )
            return
        name = {impl: n for n, impl in ids.items()}
        record = {
            "signature": json.loads(record_key),
            "winner": name[winner],
            "times_ms": {name[impl]: round(t, 6) for impl, t in times.items()},
            "failed": {name[impl]: str(e)[:500] for impl, e in failures.items()},
            "candidates": {n: cls._impl_fingerprint(impl, kwargs) for n, impl in ids.items()},
            "selector": cls._selector_fingerprint(),
            "timing": {
                "warmup_calls": cls._warmup_iters,
                "timed_calls": cls._profile_iters,
                "passes": 2 * cls._tune_rounds,
                "statistic": "median of the passes, ms per call",
            },
            "tuned_at": datetime.now(timezone.utc).strftime(tune_store.TUNED_AT),
        }
        _, device = tune_store.device_profile(cls._device_index(kwargs))
        _, runtime = tune_store.runtime_profile()
        header = {
            "operator": cls._store.name,
            "commit": tune_store.turbo_commit(),
            "device": device,
            "runtime": runtime,
        }
        if cls._store.save(path, record_key, record, header):
            logger.info(f"[autotune] {cls.__name__} {record_key} -> {record['winner']}; saved to {path}")

    @classmethod
    def _race(cls, kwargs: dict, restrict: Optional[BackendType] = None):
        """Time every candidate; ``(winner, {impl: median ms}, {impl: exception}, candidates)``."""
        # Asked about the caller's arguments, timed on the dispatcher's: a scratch buffer may be one that a backend
        # takes where it does not take the caller's (its alignment).
        cands = cls._candidates_for(kwargs, restrict)
        if not cands:
            return None, {}, {}, cands
        kwargs = cls._tuning_inputs(kwargs)

        # Resolved once per candidate, not once per timing: a backend that allocates its own
        # operands here would otherwise get fresh pages on every read, and the variance that
        # comes with them would land on that backend alone.
        tune_args: Dict[Type[KernelBackend], dict] = {}
        failures: Dict[Type[KernelBackend], Exception] = {}

        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

        def _time(impl):
            sync()
            try:
                if impl not in tune_args:
                    tune_args[impl] = impl.tuning_kwargs(**kwargs)
                return cls.profile(impl, **tune_args[impl])
            except Exception as e:  # noqa: BLE001 -- a backend that cannot run is not a candidate
                if impl not in failures:
                    failures[impl] = e
                    cls._candidate_failed(impl, e)
                return float("inf")
            finally:
                sync()

        # Timing each candidate's whole batch before starting the next one puts the card's
        # drift on whichever ran later, which is worth several percent here -- more than the
        # margin between backends on most shapes. Interleaving instead, once forward and once
        # back, gives every candidate every position, and the median drops a one-off excursion.
        samples = {impl: [] for impl in cands}
        for _ in range(cls._tune_rounds):
            for impl in cands:
                samples[impl].append(_time(impl))
            for impl in reversed(cands):
                samples[impl].append(_time(impl))

        # A backend that raised is not a winner, however alone it is: dropping it here leaves
        # the caller to fall through to its default rather than dispatch to something that
        # just failed. One raise is disqualifying: `min` would keep a backend that succeeded
        # once, and a median over its good samples could then win and be cached.
        times = {impl: statistics.median(v) for impl, v in samples.items() if max(v) != float("inf")}
        if not times:
            return None, {}, failures, cands
        return min(times, key=times.get), times, failures, cands

    @classmethod
    def _candidate_failed(cls, impl: Type[KernelBackend], error: Exception) -> None:
        """A candidate raised while auto-tune timed it, on the dispatcher's scratch buffers: it is not a winner. A
        dispatcher whose candidates have contracts says which of them broke theirs."""
        return None

    @classmethod
    def _overrides_tune(cls) -> bool:
        """Whether a subclass replaced ``tune`` (and with it how a choice is found)."""
        return getattr(cls.tune, "__func__", None) is not AutoKernelDispatcher.tune.__func__

    @classmethod
    def dispatch(
        cls,
        default_backend_choice: BackendChoice,
        user_backend_choice: Optional[BackendChoice] = None,
        *,
        tuning_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Any:
        """Choose the implementation of a call (:meth:`choose`) and run it (:meth:`run`)."""
        choice = cls.choose(default_backend_choice, user_backend_choice, kwargs, tuning_kwargs)
        return cls.run(choice, kwargs)

    @classmethod
    def run(cls, choice: Choice, request: Dict[str, Any]) -> Any:
        """Record a choice for ``dispatch_report()`` and execute it, on the GPU of the operands: that GPU is the
        current one meanwhile, and the caller's is again afterwards. Kernels launch on the current GPU's stream and
        allocate there; with another GPU current they read the operands remotely, or fault."""
        if choice.backend is not None:
            _record_dispatch(cls, choice, request)
        device = cls._input_device(request)
        if device is None or device == torch.cuda.current_device():
            return choice.impl.execute(**request)
        with torch.cuda.device(device):
            return choice.impl.execute(**request)

    @classmethod
    def choose(
        cls,
        default: BackendChoice,
        user: Optional[BackendChoice],
        request: Dict[str, Any],
        tuning_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Choice:
        """Which implementation runs a call (``request``: its arguments), and why. The first of these that applies:

        1. ``user.kernel``, a Kernel Cell the user pinned: that Cell, or ``ValueError`` with the reason;
        2. ``user.backend``, a backend the user pinned: an implementation of it, or ``ValueError``. With auto-tune
           on, its implementations compete, and only they;
        3. auto-tune, when it is on: the fastest of all the implementations that take the call;
        4. ``default``, the operator's own choice;
        5. the first registered backend that takes the call, with a warning.

        ``DispatchSource`` names them: ``user``, ``user``, ``autotune``, ``default``, ``fallback``. Only auto-tune
        runs anything: a call it has not seen is timed here. ``tuning_kwargs``: the arguments to time it with, where
        they differ from the call's."""
        device = cls._input_device(request)
        if device is None or device == torch.cuda.current_device():
            return cls._choose(default, user, request, tuning_kwargs)
        # The timer records its events and synchronizes on the current GPU, so that has to be the operands'. A graph
        # captured on the caller's GPU does not capture a call that runs on another one, but nothing may synchronize
        # while it is captured.
        capturing = cls._is_graph_capturing()
        with torch.cuda.device(device):
            return cls._choose(default, user, request, tuning_kwargs, capturing)

    @classmethod
    def _choose(
        cls,
        default: BackendChoice,
        user: Optional[BackendChoice],
        request: Dict[str, Any],
        tuning_kwargs: Optional[Dict[str, Any]] = None,
        capturing: bool = False,
    ) -> Choice:
        def chosen(
            impl, backend: Optional[str], source: DispatchSource, tune: Optional[str] = None
        ) -> Choice:
            # Nothing host-side should be traced into a graph (see _record_dispatch).
            kernel = None if torch.compiler.is_compiling() else impl.kernel_id(**request)
            return Choice(impl, backend, source, kernel, tune)

        # 1. The kernel the user pinned: one Kernel Cell, for a dispatcher that has Cells. Nothing is tuned for it.
        if user is not None and user.kernel is not None:
            impl = cls._kernel_backend(user.kernel, **request)
            return chosen(impl, cls._backend_name(impl), DispatchSource.USER)

        auto_tune = (
            (user is not None and user.auto_tune)
            or default.auto_tune
            or GlobalBackendManager.auto_tune_enabled()
        )

        # 2. The backend the user pinned. With auto-tune on, its implementations compete, and only they. They may take
        # calls that the backend's own choice does not: a Cell competes without being turned on.
        if user is not None and user.backend is not None:
            if user.backend not in cls._backends:
                raise ValueError(
                    f"User specified backend {user.backend.name} is not registered for {cls.__name__}. "
                    f"Available backends: {[b.name for b in cls._backends.keys()]}"
                )
            impl = how = None
            tunes = cls._tune_pinned and auto_tune
            if tunes:
                impl, how = cls._tuned(request, tuning_kwargs, user.backend, capturing)
            if impl is None:
                impl, why = cls._backends[user.backend].impl.select(**request), how
                if impl is None:
                    raise cls._pin_error(user.backend, request, tunes, why)
                how = None
            return chosen(impl, user.backend._name_, DispatchSource.USER, how)

        # 3. Auto-tune
        if auto_tune:
            impl, how = cls._tuned(request, tuning_kwargs, None, capturing)
            if impl is not None:
                return chosen(impl, cls._backend_name(impl), DispatchSource.AUTOTUNE, how)

        # 4. The default
        entry = cls._backends.get(default.backend)
        impl = None if entry is None else entry.impl.select(**request)
        if impl is not None:
            return chosen(impl, default.backend._name_, DispatchSource.DEFAULT)

        # 5. Whatever else takes the call
        for backend, entry in cls._backends.items():
            impl = entry.impl.select(**request)
            if impl is not None:
                _on_fallback(cls.__name__, default.backend, backend, request)
                return chosen(impl, backend._name_, DispatchSource.FALLBACK)

        reasons = {backend.name: entry.impl.why_not(**request) for backend, entry in cls._backends.items()}
        reasons = "".join(f" {name}: {why}." for name, why in reasons.items() if why)
        raise ValueError(
            f"No compatible backend found for {cls.__name__} with inputs: {_format_kwargs(request)}.{reasons}"
        )

    @classmethod
    def _tuned(
        cls,
        request: Dict[str, Any],
        tuning_kwargs: Optional[Dict[str, Any]],
        restrict: Optional[BackendType],
        capturing: bool,
    ) -> Tuple[Optional[Type[KernelBackend]], Optional[str]]:
        """Auto-tune's ``(winner, how)`` for a call, or ``(None, why)``."""
        # Mutating ops can profile with scratch tensors while executing with the call's own.
        tune_args = tuning_kwargs if tuning_kwargs is not None else request
        # A timing synchronizes, which a CUDA graph cannot capture: a captured call runs what the calls before the
        # capture found, or goes on as without auto-tune.
        if capturing or cls._is_graph_capturing():
            winner, how = cls._tuned_before(tune_args, restrict)
            if winner is None:
                how = (
                    "the call was not tuned before this CUDA graph capture, and nothing is timed during one. "
                    "Run the call once before the capture"
                )
                logger.warning(f"Auto-tune chose nothing for a call of {cls.__name__}: {how}.", once=True)
            return winner, how
        if restrict is None and cls._overrides_tune():
            return cls.tune(**tune_args), None
        return cls._tune(tune_args, restrict)

    @classmethod
    def _pin_error(cls, backend: BackendType, kwargs: dict, tunes: bool, why: Optional[str]) -> Exception:
        """What to raise for a call the pinned ``backend`` cannot run. ``tunes``: its implementations were to compete,
        and auto-tune says ``why`` it chose none. When one of them takes the call, its inputs are not the reason."""
        call = _format_kwargs(kwargs)
        if tunes and cls._candidates_for(kwargs, backend):
            return RuntimeError(
                f"User specified backend {backend.name} has an implementation for the given inputs, but auto-tune, "
                f"which has to choose it, chose none: {why}. Inputs: {call}"
            )
        why_not = cls._backends[backend].impl.why_not
        reasons = cls._why_none(backend, **kwargs) if tunes else why_not(**kwargs)
        return ValueError(
            f"User specified backend {backend.name} cannot handle the given inputs: {call}. "
            + (f"{reasons.rstrip('.')}. " if reasons else "")
            + "Please check input constraints or choose a different backend."
        )

    @classmethod
    def _why_none(cls, backend: BackendType, **kwargs) -> str:
        """Why none of the implementations of a pinned ``backend`` that compete in auto-tune takes a call, for the
        error message. A dispatcher that knows overrides this."""
        return ""

    @classmethod
    def _kernel_backend(cls, kernel: str, **kwargs) -> Type[KernelBackend]:
        """The backend that runs the Kernel Cell ``kernel`` for these arguments, when the user pinned that Cell. Raises
        when the Cell cannot run them: a pinned kernel never falls back. A dispatcher that has Cells overrides this."""
        raise ValueError(f"{cls.__name__} has no Kernel Cells: {kernel!r} cannot be pinned for it.")

    @classmethod
    def _enum_for_impl(cls, impl: Type[KernelBackend]) -> Optional[BackendType]:
        """Reverse-lookup the BackendType enum for a registered backend impl class."""
        for backend_enum, entry in cls._backends.items():
            if entry.impl is impl:
                return backend_enum
        return None

    @classmethod
    def _backend_name(cls, impl: Type[KernelBackend]) -> Optional[str]:
        """What ``dispatch_report()`` calls the backend of an implementation, None for one it does not record."""
        backend = cls._enum_for_impl(impl)
        return None if backend is None else backend._name_


GlobalBackendManager.on_reset(AutoKernelDispatcher.clear_all_caches)
