###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import atexit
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
from enum import Enum, auto
from typing import Any, Dict, Hashable, List, Optional, Tuple, Type

import torch

import primus_turbo.common.envs as envs

# by module, not from its package: the FlyDSL launch cache keys on what this file imports
import primus_turbo.pytorch.core.tune_store as tune_store
from primus_turbo.common.logger import logger

__all__ = [
    "BackendChoice",
    "BackendEntry",
    "BackendType",
    "DispatchSource",
    "GlobalBackendManager",
    "KernelBackend",
    "PrecisionType",
    "TuneCache",
    "AutoKernelDispatcher",
    "dispatch_report",
    "dump_dispatch_report",
    "reset_dispatch_report",
]


class PrecisionType(Enum):
    FP4 = auto()
    FP6 = auto()
    FP8 = auto()
    BF16_FP16_FP32 = auto()


_PRECISION_TYPE_MAPPING = {
    "FP4": PrecisionType.FP4,
    "FP6": PrecisionType.FP6,
    "FP8": PrecisionType.FP8,
    "BF16": PrecisionType.BF16_FP16_FP32,
    "FP16": PrecisionType.BF16_FP16_FP32,
    "FP32": PrecisionType.BF16_FP16_FP32,
}
_PRECISION_TYPE_SET = set(_PRECISION_TYPE_MAPPING.values())
_OTHER_PRECISION_HOLDER = "OTHER"
# Accepted wherever a backend name is, to auto-tune that op/precision alone.
_AUTO_TUNE_HOLDER = "AUTOTUNE"


class BackendType(Enum):
    CK = auto()
    HIPBLASLT = auto()
    AITER = auto()
    TRITON = auto()
    TURBO = auto()
    FLYDSL = auto()
    # The tile of HipKittens' CDNA4 GEMM (a Kernel Cell, gfx950).
    HIPKITTENS = auto()
    # New members go last: ``BackendType.value`` travels as an int through the custom ops' ``default_backend``
    # arguments, so the values of the members above must not change.


@dataclass
class BackendChoice:
    backend: Optional[BackendType] = None
    auto_tune: bool = False
    # A Kernel Cell (primus_turbo/kernels) by its kernel ID, "<operator>/<arch>/<cell>": the one implementation to
    # run, where ``backend`` names a technology. Only for dispatchers that have Cells (``_kernel_backend``).
    kernel: Optional[str] = None


class GlobalBackendManager:
    """
    Global Backend manager.

    Priority (high to low):
    1. Code settings - set_gemm_backend(), etc.
    2. Environment variables - PRIMUS_TURBO_GEMM_BACKEND, etc.
    3. Auto-tune - PRIMUS_TURBO_AUTO_TUNE=1 for every op, or
       set_*_backend(auto_tune=True) to auto-tune a single op/precision.
    4. Code defaults
    5. Fallback: try all backends
    """

    _gemm_backend: Optional[Dict[PrecisionType, BackendChoice]] = None
    _grouped_gemm_backend: Optional[Dict[PrecisionType, BackendChoice]] = None
    _auto_tune: Optional[bool] = None
    _env_cache: Dict[str, Dict["PrecisionType", "BackendChoice"]] = {}

    @staticmethod
    def _parse_backend_choice(name: str) -> BackendChoice:
        """Turn one backend name from an env var into a ``BackendChoice``.

        Raises ``KeyError`` for names that are neither ``AUTOTUNE`` nor a
        ``BackendType`` member; callers decide whether that is fatal.
        """
        name = name.strip().upper()
        if name == _AUTO_TUNE_HOLDER:
            return BackendChoice(auto_tune=True)
        if "/" in name:  # a kernel ID; they are lowercase, and the env parser upper-cased it
            return BackendChoice(kernel=name.lower())
        return BackendChoice(backend=BackendType[name])

    @classmethod
    def _extract_backend_from_env(cls, env_value: str) -> Dict[PrecisionType, BackendChoice]:
        """
        Extract the backend from the environment variable.
        Support formats. Example:
        1. ENV_KEY=backend -> All precison use the same backend
        2. ENV_KEY=<precision1>:<backend1>,<precision2>:<backend2>,... -> Each precision uses a different backend
        3. ENV_KEY=<precision1>:<backend1>,other:<backend2>,... -> precision1 use backend1, other precisions use backend2

        Precision types are defined in the _PRECISION_TYPE_MAPPING. Any backend
        slot also accepts "autotune" to auto-tune that precision alone.

        Format 1 and "other" cover every precision of the mapping, FP6 included: a backend the FP6 dispatchers do
        not register (e.g. HIPBLASLT) pins MXFP6 to it, and the MXFP6 ops then raise. Name the precisions to pin.
        """
        if env_value in cls._env_cache:
            return cls._env_cache[env_value]

        precision_backend_dict = {}

        # Parse format 2 & 3
        env_lower = env_value.lower()
        if any(key_word in env_lower for key_word in ("fp4", "fp6", "fp8", "bf16", "fp16", "fp32", "other")):
            precision_backend_pairs = env_value.split(",")
            other_precision_backend = None
            for pair in precision_backend_pairs:
                if pair.strip() == "":
                    continue
                precision, backend = pair.split(":")
                precision, backend = precision.strip().upper(), backend.strip().upper()
                if precision == _OTHER_PRECISION_HOLDER:
                    other_precision_backend = cls._parse_backend_choice(backend)
                    continue
                assert precision in _PRECISION_TYPE_MAPPING, f"Precision {precision} not supported."
                precision_backend_dict[_PRECISION_TYPE_MAPPING[precision]] = cls._parse_backend_choice(
                    backend
                )

            # Set rest precisions to the other precision backend
            for precision in _PRECISION_TYPE_MAPPING.values():
                if precision not in precision_backend_dict:
                    precision_backend_dict[precision] = other_precision_backend
        else:
            # Parse format 1: ENV_KEY=backend -> All precison use the same backend
            choice = cls._parse_backend_choice(env_value)
            for value in _PRECISION_TYPE_MAPPING.values():
                precision_backend_dict[value] = choice

        cls._env_cache[env_value] = precision_backend_dict
        return precision_backend_dict

    @classmethod
    def _clear_env_cache(cls) -> None:
        """Clear the cached parses of backend env vars.

        Replaces the previous ``_extract_backend_from_env.cache_clear()``
        contract from when this method was wrapped with ``functools.lru_cache``.
        Tests and any external callers that need to invalidate the cache
        should call this instead.
        """
        cls._env_cache.clear()

    @staticmethod
    def _updated_backend_table(
        table: Optional[Dict[PrecisionType, BackendChoice]],
        backend: Optional[BackendType],
        precision: Optional[PrecisionType],
        auto_tune: bool,
        kernel: Optional[str] = None,
    ) -> Dict[PrecisionType, BackendChoice]:
        """Build the per-precision table produced by one ``set_*_backend`` call.

        ``precision=None`` applies the choice to every precision; otherwise only
        that precision is updated and the rest of ``table`` is kept.
        """
        if auto_tune:
            assert backend is None, "Backend must be None when auto-tune is enabled"

        if kernel is not None:
            assert backend is None and not auto_tune, "A kernel is pinned alone: no backend and no auto-tune"

        choice = BackendChoice(backend=backend, auto_tune=auto_tune, kernel=kernel)
        if precision is None:
            return {p: choice for p in _PRECISION_TYPE_SET}

        table = table if table is not None else {}
        table[precision] = choice
        return table

    @classmethod
    def _backend_from_env(
        cls, env_key: str, precision: PrecisionType, allow_unknown_backend: bool = False
    ) -> Optional[BackendChoice]:
        """Read one precision's backend out of ``env_key``. None if unset or unusable.

        With ``allow_unknown_backend``, a name that is not a ``BackendType`` yields
        None instead of raising, for ops whose backends are not all modelled by the
        enum (MoE dispatch/combine accepts custom EP names such as ``UCCL_EP``).
        """
        # envs reads an empty / whitespace-only value as None (else
        # _extract_backend_from_env raises KeyError on BackendType['']).
        env_value = getattr(envs, env_key)
        if env_value is None:
            return None

        try:
            choice = cls._extract_backend_from_env(env_value).get(precision, None)
        except KeyError:
            if allow_unknown_backend:
                return None
            raise

        if choice is None:
            logger.warning(
                f"Precision {precision.name} not found in the environment variable {env_key}. "
                f"Using default backend.",
                once=True,
            )
            return None

        return choice

    @classmethod
    def set_gemm_backend(
        cls,
        backend: Optional[BackendType] = None,
        precision: Optional[PrecisionType] = None,
        auto_tune: bool = False,
        kernel: Optional[str] = None,
    ) -> None:
        """Set the GEMM backend in code. ``kernel`` pins one Kernel Cell by its kernel ID instead of a backend."""
        cls._gemm_backend = cls._updated_backend_table(
            cls._gemm_backend, backend, precision, auto_tune, kernel
        )

    @classmethod
    def set_grouped_gemm_backend(
        cls,
        backend: Optional[BackendType] = None,
        precision: Optional[PrecisionType] = None,
        auto_tune: bool = False,
    ) -> None:
        """Set the Grouped GEMM backend in code."""
        cls._grouped_gemm_backend = cls._updated_backend_table(
            cls._grouped_gemm_backend, backend, precision, auto_tune
        )

    @classmethod
    def set_auto_tune(cls, enabled: Optional[bool]) -> None:
        """Set whether auto-tune is enabled in code."""
        cls._auto_tune = enabled

    @classmethod
    def get_gemm_backend(cls, precision: PrecisionType) -> Optional[BackendChoice]:
        """Get the GEMM backend configuration. Returns None if not set."""
        if cls._gemm_backend is not None:
            # .get(): setting one precision leaves the others unconfigured.
            return cls._gemm_backend.get(precision)
        return cls._backend_from_env("PRIMUS_TURBO_GEMM_BACKEND", precision)

    @classmethod
    def get_grouped_gemm_backend(cls, precision: PrecisionType) -> Optional[BackendChoice]:
        """Get the Grouped GEMM backend configuration. Returns None if not set."""
        if cls._grouped_gemm_backend is not None:
            return cls._grouped_gemm_backend.get(precision)
        return cls._backend_from_env("PRIMUS_TURBO_GROUPED_GEMM_BACKEND", precision)

    @classmethod
    def auto_tune_enabled(cls) -> bool:
        """Check whether the global auto-tune switch is on.

        This is the process-wide switch only; an op may still be auto-tuned
        through a per-op request while this returns False.
        """
        if cls._auto_tune is not None:
            return cls._auto_tune
        return envs.PRIMUS_TURBO_AUTO_TUNE

    @classmethod
    def reset(cls) -> None:
        """Reset all backend settings and clear all dispatcher caches.

        The backend and auto-tune environment variables are read again at their next use.
        """
        cls._gemm_backend = None
        cls._grouped_gemm_backend = None
        cls._auto_tune = None
        cls._env_cache = {}
        envs.reset_cache(
            "PRIMUS_TURBO_GEMM_BACKEND",
            "PRIMUS_TURBO_GROUPED_GEMM_BACKEND",
            "PRIMUS_TURBO_AUTO_TUNE",
        )
        AutoKernelDispatcher.clear_all_caches()


class KernelBackend(ABC):
    @staticmethod
    @abstractmethod
    def can_handle(**kwargs) -> bool:
        raise NotImplementedError("can_handle is not implemented")

    @staticmethod
    @abstractmethod
    def execute(**kwargs):
        raise NotImplementedError("execute is not implemented")

    @classmethod
    def select(cls, **kwargs) -> Type["KernelBackend"]:
        """The implementation that runs these arguments, once ``can_handle`` has accepted them. The backend itself,
        unless it offers several (Kernel Cells): the dispatcher records and executes what this returns."""
        return cls

    @staticmethod
    def kernel_id(**kwargs) -> Optional[str]:
        """Which kernel ``execute`` runs for these arguments, for ``dispatch_report()``. None: the backend does not
        say, and the report names the backend only."""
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


def _format_kwargs(kwargs: Dict[str, Any]) -> str:
    def _format_value(v):
        if isinstance(v, torch.Tensor):
            return f"Tensor(shape={v.shape}, dtype={v.dtype})"
        if isinstance(v, Enum):
            return f"{type(v).__name__}.{v.name}"
        return repr(v)

    return ", ".join(f"{k}={_format_value(v)}" for k, v in kwargs.items())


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


def _record_dispatch(
    dispatcher: Type["AutoKernelDispatcher"],
    backend: BackendType,
    source: DispatchSource,
    kwargs: dict,
    impl: Optional[Type[KernelBackend]] = None,
    tune: Optional[str] = None,
) -> None:
    # Same reason as _on_fallback: nothing host-side should be traced into the graph.
    if torch.compiler.is_compiling():
        return
    backend_name, source_name = backend._name_, source._value_
    kernel = impl.kernel_id(**kwargs) if impl is not None else None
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
    With ``by_shape=True`` the rows are per input shape (the dispatcher's ``make_key``, as a string) and need PRIMUS_TURBO_DISPATCH_REPORT to have been
    set while dispatching -- without it there are none.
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
            if subclass._cache is not None:
                subclass._cache.clear()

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
        entry = cls._backends[backend]
        return [entry.impl.select(**kwargs)] if entry.impl.can_handle(**kwargs) else []

    @classmethod
    def _candidates_for(cls, kwargs: dict, restrict: Optional[BackendType]) -> List[Type[KernelBackend]]:
        if restrict is None:
            return cls._tune_candidates(**kwargs)
        return cls._pinned_candidates(restrict, **kwargs)

    @classmethod
    def _tuning_inputs(cls, kwargs: dict) -> dict:
        """The arguments the candidates are timed with: a dispatcher whose call writes into a buffer
        it was given (``out += ...``) returns a scratch buffer of the same kind in its place."""
        return kwargs

    @classmethod
    def tune(cls, **kwargs) -> Optional[Type[KernelBackend]]:
        """The fastest compatible backend for these arguments: from this process's cache, from the
        tuning file when the dispatcher keeps one (``_store``), or timed now and kept in both."""
        return cls._tune(kwargs)[0]

    @classmethod
    def _tune_key(cls, kwargs: dict, restrict: Optional[BackendType]) -> Hashable:
        key = cls.make_key(**kwargs)
        return key if restrict is None else (key, "pinned", restrict.name)

    @classmethod
    def _tune(
        cls, kwargs: dict, restrict: Optional[BackendType] = None
    ) -> Tuple[Optional[Type[KernelBackend]], Optional[str]]:
        """``(winner, how)``, ``how`` being ``"memory"``, ``"disk"`` or ``"fresh"``; ``(None, None)``
        when no candidate ran. ``restrict``: the backend the user pinned, whose implementations alone
        compete, under a key of their own."""
        key = cls._tune_key(kwargs, restrict)
        cached = cls._cache.get(key)
        if cached is not None:
            return cached, "memory"
        return cls._tune_miss(key, kwargs, restrict)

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
    def _device_index(cls, kwargs: dict) -> int:
        for value in kwargs.values():
            if isinstance(value, torch.Tensor) and value.is_cuda:
                return value.device.index
        return torch.cuda.current_device()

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
        winner, times, failures, cands = cls._race(kwargs, restrict)
        if winner is None:
            why = (
                "; ".join(f"{impl.__name__}: {e}" for impl, e in failures.items())
                or "no candidate takes the call"
            )
            logger.warning(
                f"Auto-tune of {cls.__name__} chose nothing for {key!r} ({why}); the call goes on without it.",
                once=True,
            )
            return None, None
        cls._cache.put(key, winner)
        if path is not None:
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
            "tuned_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
        kwargs = cls._tuning_inputs(kwargs)
        cands = cls._candidates_for(kwargs, restrict)
        if not cands:
            return None, {}, {}, cands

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
                failures.setdefault(impl, e)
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
        # 0. User specified kernel: one Kernel Cell, for a dispatcher that has Cells. Nothing is tuned for it.
        if user_backend_choice is not None and user_backend_choice.kernel is not None:
            kernel_impl = cls._kernel_backend(user_backend_choice.kernel, **kwargs)
            kernel_enum = cls._enum_for_impl(kernel_impl)
            if kernel_enum is not None:
                _record_dispatch(cls, kernel_enum, DispatchSource.USER, kwargs, kernel_impl)
            return kernel_impl.execute(**kwargs)

        def auto_tune() -> bool:
            # NOTE: Skip autotune during cuda graph capture.
            return (
                (user_backend_choice is not None and user_backend_choice.auto_tune)
                or default_backend_choice.auto_tune
                or GlobalBackendManager.auto_tune_enabled()
            ) and not cls._is_graph_capturing()

        # 1. User specified backend (env or code) - highest priority
        if user_backend_choice is not None and user_backend_choice.backend is not None:
            user_backend_enum = user_backend_choice.backend
            if user_backend_enum not in cls._backends:
                raise ValueError(
                    f"User specified backend {user_backend_enum.name} is not registered for {cls.__name__}. "
                    f"Available backends: {[b.name for b in cls._backends.keys()]}"
                )
            entry = cls._backends[user_backend_enum]
            if not entry.impl.can_handle(**kwargs):
                raise ValueError(
                    f"User specified backend {user_backend_enum.name} cannot handle the given inputs: {_format_kwargs(kwargs)}. "
                    f"Please check input constraints or choose a different backend."
                )
            impl, how = entry.impl.select(**kwargs), None
            # With auto-tune on, the implementations of the pinned backend compete, and only they.
            if cls._tune_pinned and auto_tune():
                tuned, how = cls._tune(
                    tuning_kwargs if tuning_kwargs is not None else kwargs, user_backend_enum
                )
                impl = tuned if tuned is not None else impl
            _record_dispatch(cls, user_backend_enum, DispatchSource.USER, kwargs, impl, how)
            return impl.execute(**kwargs)

        # 2. Auto tune
        if auto_tune():
            # Mutating ops can profile with scratch tensors while executing with ``kwargs``.
            tune_args = tuning_kwargs if tuning_kwargs is not None else kwargs
            if cls._overrides_tune():
                backend_cls, how = cls.tune(**tune_args), None
            else:
                backend_cls, how = cls._tune(tune_args)
            if backend_cls is not None:
                tuned_enum = cls._enum_for_impl(backend_cls)
                if tuned_enum is not None:
                    _record_dispatch(cls, tuned_enum, DispatchSource.AUTOTUNE, kwargs, backend_cls, how)
                return backend_cls.execute(**kwargs)

        # 3. Default backend
        default_entry = cls._backends.get(default_backend_choice.backend)
        if default_entry is not None and default_entry.impl.can_handle(**kwargs):
            impl = default_entry.impl.select(**kwargs)
            _record_dispatch(cls, default_backend_choice.backend, DispatchSource.DEFAULT, kwargs, impl)
            return impl.execute(**kwargs)

        # 4. Fallback: try all backends
        for fallback_backend_enum, fallback_backend_entry in cls._backends.items():
            if fallback_backend_entry.impl.can_handle(**kwargs):
                _on_fallback(cls.__name__, default_backend_choice.backend, fallback_backend_enum, kwargs)
                impl = fallback_backend_entry.impl.select(**kwargs)
                _record_dispatch(cls, fallback_backend_enum, DispatchSource.FALLBACK, kwargs, impl)
                return impl.execute(**kwargs)

        raise ValueError(
            f"No compatible backend found for {cls.__name__} with inputs: {_format_kwargs(kwargs)}"
        )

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
