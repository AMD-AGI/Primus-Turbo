###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What a caller sets about the kernels that run: a backend or one Kernel Cell per operator family and
precision, and auto-tune, in code (``GlobalBackendManager``) or by environment variable. Each
operator's dispatch (``primus_turbo.kernels.<operator>``) reads it. Importing this imports no framework."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Dict, List, Optional

import primus_turbo.common.envs as envs
from primus_turbo.common.logger import logger

__all__ = ["BackendChoice", "BackendType", "GlobalBackendManager", "PrecisionType"]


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
    _reset_hooks: List[Callable[[], None]] = []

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
        kernel: Optional[str] = None,
    ) -> None:
        """Set the Grouped GEMM backend in code. ``kernel`` pins one Kernel Cell by its kernel ID instead of a
        backend, for the calls of its harness: the forward and dgrad, or the variable-K wgrad."""
        cls._grouped_gemm_backend = cls._updated_backend_table(
            cls._grouped_gemm_backend, backend, precision, auto_tune, kernel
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
        """Reset all backend settings and what was chosen under them (``on_reset``).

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
        for forget in cls._reset_hooks:
            forget()

    @classmethod
    def on_reset(cls, forget: Callable[[], None]) -> None:
        """Have ``reset`` call ``forget``: the dispatchers drop the choices they made under the old settings."""
        cls._reset_hooks.append(forget)
