###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import atexit
import json
import os
import statistics
import warnings
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, Dict, Hashable, List, Optional, Tuple, Type, Union

import torch

import primus_turbo.common.envs as envs
from primus_turbo.common.logger import logger
from primus_turbo.triton.utils.origami import origami_clear_caches

try:
    HAVE_DEEP_EP = True
    import deep_ep  # noqa: F401
except ImportError:
    HAVE_DEEP_EP = False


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
    DEEP_EP = auto()
    TURBO = auto()
    FLYDSL = auto()
    # HipKittens attention. gfx950-only at runtime: the kernels are built into the shared extension
    # in all arch configurations but are guarded on __gfx950__ and must be capability-gated before
    # launch (see is_gfx950()/hipkittens_attn_supported_impl).
    HIPKITTENS = auto()
    GLUON = auto()
    # Appended, not inserted: ``BackendType.value`` travels as an int through the custom ops' ``default_backend``
    # arguments, so the values of the members above must not change.
    # FlyDSL kernels whose hot loop is one generated inline-asm block (see flydsl/utils/asm_block.py), gfx950. Opt-in:
    # an op that registers one keeps its native FLYDSL kernel as the default, so the pair can be raced, pinned or
    # fallen back to per op (where the two are bit-identical; an op whose FLYDSL entry only matches within tolerance
    # never races them). Accepted wherever a backend name is: "flydsl_hybrid".
    FLYDSL_HYBRID = auto()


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
    _moe_dispatch_combine_backend: Optional[Dict[PrecisionType, BackendChoice]] = None
    _attn_backend: Optional[Dict[PrecisionType, Optional[BackendType]]] = None
    _sparse_attn_backend: Optional[Dict[PrecisionType, BackendChoice]] = None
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
    def set_moe_dispatch_combine_backend(
        cls,
        backend: Optional[BackendType] = None,
        precision: Optional[PrecisionType] = None,
        auto_tune: bool = False,
    ) -> None:
        """Set the MoE dispatch/combine backend in code."""
        assert auto_tune is False, "Auto-tune is not supported for MOE dispatch combine backend"

        cls._moe_dispatch_combine_backend = cls._updated_backend_table(
            cls._moe_dispatch_combine_backend, backend, precision, auto_tune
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
    def set_attn_backend(
        cls, backend: Optional[BackendType] = None, precision: Optional[PrecisionType] = None
    ) -> None:
        """Set the flash-attention backend in code (dense and varlen alike)."""
        if backend is None:
            cls._attn_backend = None
            return

        if cls._attn_backend is None:
            cls._attn_backend = {}

        if precision is None:
            cls._attn_backend = {precision: backend for precision in _PRECISION_TYPE_SET}
        else:
            cls._attn_backend[precision] = backend

    @classmethod
    def get_attn_backend(cls, precision: PrecisionType) -> Optional[BackendType]:
        """Get the flash-attention backend configuration. Returns None if not set."""
        if cls._attn_backend is not None:
            return cls._attn_backend.get(precision)
        # env parsing yields BackendChoice; attn dispatch consumes the bare enum.
        choice = cls._backend_from_env("PRIMUS_TURBO_ATTN_BACKEND", precision)
        return choice.backend if choice is not None else None

    @classmethod
    def set_sparse_attn_backend(
        cls,
        backend: Optional[BackendType] = None,
        precision: Optional[PrecisionType] = None,
        auto_tune: bool = False,
    ) -> None:
        """Set the sparse-attention backend in code."""
        cls._sparse_attn_backend = cls._updated_backend_table(
            cls._sparse_attn_backend, backend, precision, auto_tune
        )

    @classmethod
    def get_sparse_attn_backend(cls, precision: PrecisionType) -> Optional[BackendChoice]:
        """Get the sparse-attention backend configuration. Returns None if not set.

        Unlike get_attn_backend this hands back the whole BackendChoice, so
        PRIMUS_TURBO_SPARSE_ATTN_BACKEND=AUTOTUNE reaches dispatch() as an auto-tune
        request instead of being flattened to "no preference".
        """
        if cls._sparse_attn_backend is not None:
            return cls._sparse_attn_backend.get(precision)
        return cls._backend_from_env("PRIMUS_TURBO_SPARSE_ATTN_BACKEND", precision)

    @classmethod
    def get_moe_dispatch_combine_backend(cls, precision: PrecisionType) -> Optional[BackendChoice]:
        """Get the MoE dispatch combine backend configuration. Returns None if not set.

        If the environment variable contains a value that is not a valid ``BackendType``
        (e.g. a custom EP backend name like ``UCCL_EP``), this method returns ``None`` so
        the EP-specific backend registry in ``moe_dispatch_combine_impl`` can handle it.
        """
        if cls._moe_dispatch_combine_backend is not None:
            return cls._moe_dispatch_combine_backend.get(precision)

        choice = cls._backend_from_env(
            "PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND", precision, allow_unknown_backend=True
        )
        if choice is None:
            return None

        # Dispatch/combine picks an EP backend that owns persistent communication
        # buffers, so there is nothing to profile and swap per call.
        assert not choice.auto_tune, (
            "PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND=AUTOTUNE is not supported: "
            "MoE dispatch/combine has no auto-tune path."
        )

        if choice.backend == BackendType.DEEP_EP:
            assert HAVE_DEEP_EP, (
                "DeepEP is required for this module. Install from https://github.com/uccl-project/uccl or https://github.com/ROCm/DeepEP"
            )
        return choice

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
        cls._moe_dispatch_combine_backend = None
        cls._attn_backend = None
        cls._sparse_attn_backend = None
        cls._auto_tune = None
        cls._env_cache = {}
        envs.reset_cache(
            "PRIMUS_TURBO_GEMM_BACKEND",
            "PRIMUS_TURBO_GROUPED_GEMM_BACKEND",
            "PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND",
            "PRIMUS_TURBO_ATTN_BACKEND",
            "PRIMUS_TURBO_SPARSE_ATTN_BACKEND",
            "PRIMUS_TURBO_AUTO_TUNE",
        )
        AutoKernelDispatcher.clear_all_caches()
        origami_clear_caches()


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
# Shape-varying ops (varlen attention, MoE) mint a key per batch; past this, keep counting
# totals but stop adding shapes rather than grow without bound.
_DISPATCH_SHAPES_CAPACITY = 10000
_dispatch_atexit_registered = False


def _record_dispatch(
    dispatcher: Type["AutoKernelDispatcher"],
    backend: BackendType,
    source: DispatchSource,
    kwargs: Union[dict, Callable[[], dict]],
    impl: Optional[Type[KernelBackend]] = None,
) -> None:
    # ``kwargs`` may be a zero-argument callable: it is only called when the by-shape report is on, so a caller's own
    # fast path does not build a dict per call for a report nobody asked for.
    # Same reason as _on_fallback: nothing host-side should be traced into the graph.
    if torch.compiler.is_compiling():
        return
    backend_name, source_name = backend._name_, source._value_
    kernel = impl.kernel_id(**kwargs) if impl is not None else None
    counts_key = (dispatcher, backend_name, source_name, kernel)
    _dispatch_counts[counts_key] = _dispatch_counts.get(counts_key, 0) + 1

    if envs.PRIMUS_TURBO_DISPATCH_REPORT is None:
        return
    _register_dispatch_atexit()
    try:
        shape = dispatcher.make_key(**(kwargs() if callable(kwargs) else kwargs))
    except Exception:  # noqa: BLE001 -- a diagnostic must never fail the op it describes
        shape = None
    shape_key = (dispatcher, shape, backend_name, source_name, kernel)
    seen = _dispatch_shapes.get(shape_key)
    if seen is not None:
        _dispatch_shapes[shape_key] = seen + 1
        return
    if len(_dispatch_shapes) >= _DISPATCH_SHAPES_CAPACITY:
        logger.warning(
            f"Dispatch report holds {_DISPATCH_SHAPES_CAPACITY} shapes; new shapes are no longer "
            f"recorded, per-dispatcher totals still are.",
            once=True,
        )
        return
    _dispatch_shapes[shape_key] = 1
    logger.info(f"[dispatch] {dispatcher.__name__} {shape!r} -> {kernel or backend_name} ({source_name})")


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
    ``DispatchSource`` values. A backend that says which kernel it ran (``KernelBackend.kernel_id``)
    adds ``"kernel"``: a Kernel Cell's ID, or ``legacy/<backend>`` for a kernel outside Cells.
    With ``by_shape=True`` the rows are per input shape (the dispatcher's ``make_key``, as a string) and need PRIMUS_TURBO_DISPATCH_REPORT to have been
    set while dispatching -- without it there are none.
    """

    def named(kernel):
        return {} if kernel is None else {"kernel": kernel}

    if by_shape:
        rows = [
            {"dispatcher": d.__name__, "shape": repr(s), "backend": b, "source": src, "calls": n, **named(k)}
            for (d, s, b, src, k), n in _dispatch_shapes.items()
        ]
    else:
        rows = [
            {"dispatcher": d.__name__, "backend": b, "source": src, "calls": n, **named(k)}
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
    def tune(cls, **kwargs) -> Optional[Type[KernelBackend]]:
        """Profile all compatible backends and cache the fastest one."""
        key = cls.make_key(**kwargs)

        cached_backend = cls._cache.get(key)
        if cached_backend is not None:
            return cached_backend

        # Resolved once per candidate, not once per timing: a backend that allocates its own
        # operands here would otherwise get fresh pages on every read, and the variance that
        # comes with them would land on that backend alone.
        tune_args: Dict[Type[KernelBackend], dict] = {}

        def _time(impl):
            torch.cuda.synchronize()
            try:
                if impl not in tune_args:
                    tune_args[impl] = impl.tuning_kwargs(**kwargs)
                return cls.profile(impl, **tune_args[impl])
            except Exception:  # noqa: BLE001 -- a backend that cannot run is not a candidate
                return float("inf")
            finally:
                torch.cuda.synchronize()

        cands = cls._tune_candidates(**kwargs)
        if not cands:
            return None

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
        ranked = [(statistics.median(v), impl) for impl, v in samples.items() if max(v) != float("inf")]
        if not ranked:
            return None

        best_backend = min(ranked, key=lambda t: t[0])[1]
        cls._cache.put(key, best_backend)
        return best_backend

    @classmethod
    def dispatch(
        cls,
        default_backend_choice: BackendChoice,
        user_backend_choice: Optional[BackendChoice] = None,
        *,
        tuning_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Any:
        # 0. User specified kernel: one Kernel Cell, for a dispatcher that has Cells
        if user_backend_choice is not None and user_backend_choice.kernel is not None:
            kernel_impl = cls._kernel_backend(user_backend_choice.kernel, **kwargs)
            kernel_enum = cls._enum_for_impl(kernel_impl)
            if kernel_enum is not None:
                _record_dispatch(cls, kernel_enum, DispatchSource.USER, kwargs, kernel_impl)
            return kernel_impl.execute(**kwargs)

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
            impl = entry.impl.select(**kwargs)
            _record_dispatch(cls, user_backend_enum, DispatchSource.USER, kwargs, impl)
            return impl.execute(**kwargs)

        # 2. Auto tune
        # NOTE: Skip autotune during cuda graph capture.
        if (
            (user_backend_choice is not None and user_backend_choice.auto_tune)
            or default_backend_choice.auto_tune
            or GlobalBackendManager.auto_tune_enabled()
        ) and not cls._is_graph_capturing():
            # Mutating ops can profile with scratch tensors while executing with ``kwargs``.
            backend_cls = cls.tune(**(tuning_kwargs if tuning_kwargs is not None else kwargs))
            if backend_cls is not None:
                tuned_enum = cls._enum_for_impl(backend_cls)
                if tuned_enum is not None:
                    _record_dispatch(cls, tuned_enum, DispatchSource.AUTOTUNE, kwargs, backend_cls)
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
    def record_pick(
        cls, backend: BackendType, source: DispatchSource, kwargs: Union[dict, Callable[[], dict]]
    ) -> None:
        """Record a pick that a caller made without going through ``dispatch`` (an op's own fast path for the
        default backend), as ``dispatch`` would: the same counters and by-shape report. ``kwargs`` is what ``dispatch``
        would have received (or a zero-argument callable returning it: only called when the by-shape report is on).
        The caller must only do this for a pick ``dispatch`` itself would make."""
        _record_dispatch(cls, backend, source, kwargs)

    @classmethod
    def _enum_for_impl(cls, impl: Type[KernelBackend]) -> Optional[BackendType]:
        """Reverse-lookup the BackendType enum for a registered backend impl class."""
        for backend_enum, entry in cls._backends.items():
            if entry.impl is impl:
                return backend_enum
        return None

    @classmethod
    def resolve(
        cls,
        default_backend_enum: BackendType,
        user_backend_enum: Optional[BackendType] = None,
        *,
        auto_tune: bool = False,
        record: bool = True,
        **kwargs,
    ) -> BackendType:
        """Select (but do not execute) the backend enum for the given inputs.

        Follows the same priority order as ``dispatch``: user > autotune >
        default > fallback. Exposed so callers that run a kernel across multiple
        passes (e.g. an autograd forward/backward pair) can pin the *same*
        backend for every pass by resolving once and threading the enum through.
        The choice is recorded in ``dispatch_report()`` as if it had been dispatched.

        ``auto_tune``: a per-op autotune request (``BackendChoice.auto_tune`` of the op's setting), on top of the
        process-wide switch, as in ``dispatch``. ``record=False`` leaves the choice out of ``dispatch_report()``: for
        a caller that only plans (it picks an operand layout from the answer, before the operands exist) and whose
        calls to ``dispatch`` are then the ones the report should count. The warned fallback and
        ``PRIMUS_TURBO_STRICT_DISPATCH`` apply either way.
        """
        # 1. User specified backend (env or code) - highest priority
        if user_backend_enum is not None:
            if user_backend_enum not in cls._backends:
                raise ValueError(
                    f"User specified backend {user_backend_enum.name} is not registered for {cls.__name__}. "
                    f"Available backends: {[b.name for b in cls._backends.keys()]}"
                )
            if not cls._backends[user_backend_enum].impl.can_handle(**kwargs):
                raise ValueError(
                    f"User specified backend {user_backend_enum.name} cannot handle the given inputs: {_format_kwargs(kwargs)}. "
                    f"Please check input constraints or choose a different backend."
                )
            if record:
                _record_dispatch(cls, user_backend_enum, DispatchSource.USER, kwargs)
            return user_backend_enum

        # 2. Auto tune
        # NOTE: Skip autotune during cuda graph capture.
        if (auto_tune or GlobalBackendManager.auto_tune_enabled()) and not cls._is_graph_capturing():
            backend_cls = cls.tune(**kwargs)
            tuned_enum = cls._enum_for_impl(backend_cls) if backend_cls is not None else None
            if tuned_enum is not None:
                if record:
                    _record_dispatch(cls, tuned_enum, DispatchSource.AUTOTUNE, kwargs)
                return tuned_enum

        # 3. Default backend
        default_entry = cls._backends.get(default_backend_enum)
        if default_entry is not None and default_entry.impl.can_handle(**kwargs):
            if record:
                _record_dispatch(cls, default_backend_enum, DispatchSource.DEFAULT, kwargs)
            return default_backend_enum

        # 4. Fallback: try all backends
        for fallback_backend_enum, fallback_backend_entry in cls._backends.items():
            if fallback_backend_entry.impl.can_handle(**kwargs):
                _on_fallback(cls.__name__, default_backend_enum, fallback_backend_enum, kwargs)
                if record:
                    _record_dispatch(cls, fallback_backend_enum, DispatchSource.FALLBACK, kwargs)
                return fallback_backend_enum

        raise ValueError(
            f"No compatible backend found for {cls.__name__} with inputs: {_format_kwargs(kwargs)}"
        )
