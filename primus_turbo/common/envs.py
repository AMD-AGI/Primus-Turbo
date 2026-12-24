###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vLLM (https://github.com/vllm-project/vllm), file vllm/envs.py.
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""The environment variables Primus-Turbo reads, declared in one place.

Read a value through the module attribute of the same name::

    import primus_turbo.common.envs as envs

    if envs.PRIMUS_TURBO_AUTO_TUNE:
        ...

Each variable is parsed by its getter in ``environment_variables`` the first time it is read, and
that value is returned for the rest of the process: setting the variable afterwards has no effect.
Code that changes one of these variables at run time writes it with ``set_env()``, which also
drops the cached value. Tests that set variables call ``reset_cache()`` (the repo's test conftest
does so around every test), or ``disable_envs_cache()`` to read on every access.

Build-time variables (``setup.py``, ``tools/``) are not declared here, nor are variables owned by
other projects (FlyDSL, Triton, NVSHMEM, the launcher's ``RANK`` / ``WORLD_SIZE``): code reads or
writes those through ``os.environ`` directly. The C++ extension reads its variables with
``getenv``; they are declared below so Python can discover and inspect them, but C++ reads and
caches them itself, so ``set_env()`` reaches C++ only before C++ first reads the variable.

``docs/env.md`` is generated from the declarations and the comments above each entry below: after
changing either, run ``python tools/gen_env_docs.py`` (the ``check-env-docs`` pre-commit hook fails
until the two agree).
"""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    PRIMUS_TURBO_LOG_LEVEL: str = "WARNING"
    PRIMUS_TURBO_GEMM_BACKEND: str | None = None
    PRIMUS_TURBO_GROUPED_GEMM_BACKEND: str | None = None
    PRIMUS_TURBO_AUTO_TUNE: bool = False
    PRIMUS_TURBO_KERNEL_CACHE: str | None = None
    PRIMUS_TURBO_KERNEL_CELLS: str | None = None
    PRIMUS_TURBO_DISPATCH_REPORT: str | None = None
    PRIMUS_TURBO_STRICT_DISPATCH: bool = False
    PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT: bool = False
    PRIMUS_TURBO_WGRAD_ACCUM_MERGE: int = 0
    PRIMUS_TURBO_CACHE: str = "~/.cache/primus_turbo"
    PRIMUS_TURBO_HB_GG_TUNE: str = "subprocess"
    PRIMUS_TURBO_HB_GG_TUNE_CANDIDATES: int = 256
    PRIMUS_TURBO_HB_GG_TUNE_CACHE: str = "~/.cache/primus_turbo/hipblaslt_grouped_gemm_tune.json"
    PRIMUS_TURBO_HB_GG_DEBUG: bool = False
    PRIMUS_FLYDSL_ROWS_CAP_DIV: int = 0
    PRIMUS_FLYDSL_ZERO_PAD: bool = True
    PRIMUS_FLYDSL_ALLOW_NOZERO: bool = False
    PRIMUS_FLYDSL_WG_MAX_G: int = 64
    PRIMUS_FLYDSL_NN: str = ""
    PRIMUS_FLYDSL_NT: str = ""
    PRIMUS_FLYDSL_WG: str = ""
    PRIMUS_FP8_BWD: str = "all"
    PRIMUS_FP8_ROW_QUANT: bool = True
    PRIMUS_TURBO_HB_GG_TUNE_MAX_ROWS: int = 131072
    PRIMUS_TURBO_HB_GG_HOST_ROWS: str | None = None
    PRIMUS_TURBO_HB_GG_PICK_NN: int = 0
    PRIMUS_TURBO_HB_GG_PICK_NT: int = 0
    PRIMUS_TURBO_HB_GG_PICK_TN: int = 0
    PRIMUS_TURBO_HB_GG_VERBOSE: bool = False


def backend_spec(name: str) -> Callable[[], str | None]:
    """A getter for a backend selection string; unset, empty and whitespace-only all read as None.

    Parsing the value needs ``BackendType``, so ``primus_turbo.pytorch.core.backend`` does it.
    """

    def _get() -> str | None:
        value = os.getenv(name)
        return value if value is not None and value.strip() else None

    return _get


def _int_at_least(name: str, raw: str, what: str, minimum: int) -> int:
    try:
        value = int(raw)
    except ValueError:
        value = minimum - 1
    if value < minimum:
        raise ValueError(f"{name}={raw!r}: {what}")
    return value


def env_non_negative_int(
    name: str, default: int, what: str = "must be a non-negative integer"
) -> Callable[[], int]:
    """A getter for a non-negative integer; unset or empty reads as ``default``, anything else that is
    not a non-negative integer raises ``ValueError`` naming the variable."""

    def _get() -> int:
        raw = os.getenv(name)
        return _int_at_least(name, raw, what, 0) if raw else default

    return _get


def env_clamped_int(name: str, default: int, lo: int, hi: int) -> Callable[[], int]:
    """A getter mirroring the C++ ``atoi`` + clamp idiom: a non-integer reads as 0 before clamping."""

    def _get() -> int:
        raw = os.getenv(name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            value = 0
        return min(max(value, lo), hi)

    return _get


environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Logging ==================
    # Level of the ``primus_turbo`` logger: DEBUG, INFO, WARNING, ERROR or CRITICAL (any case).
    # An unknown name falls back to WARNING. Read once, when the logger singleton is created.
    "PRIMUS_TURBO_LOG_LEVEL": lambda: os.getenv("PRIMUS_TURBO_LOG_LEVEL", "WARNING").upper(),
    # ================== Backend selection ==================
    # GEMM backend, e.g. HIPBLASLT, AITER. Either one backend for every precision or a
    # per-precision list: "FP4:HIPBLASLT,FP6:FLYDSL_HYBRID,FP8:AITER", with "other:<backend>" for the rest. Any slot
    # also accepts "autotune" to auto-tune that precision only, e.g. "FP8:autotune,other:HIPBLASLT".
    # A single backend (no precision) and "other:<backend>" apply to every precision they cover, MXFP6 (FP6)
    # included: PRIMUS_TURBO_GEMM_BACKEND=hipblaslt or "...,other:hipblaslt" pins MXFP6 to a backend its dispatchers
    # do not register, so every MXFP6 GEMM then raises; name the precisions you pin
    # ("FP8:hipblaslt,FP6:FLYDSL") or leave FP6 unset.
    # Unset (or blank) leaves the choice to the dispatcher. Read at the first dispatch that has no
    # code-level setting (``GlobalBackendManager.set_gemm_backend``); the five backend variables
    # and PRIMUS_TURBO_AUTO_TUNE are read again after ``GlobalBackendManager.reset()``.
    "PRIMUS_TURBO_GEMM_BACKEND": backend_spec("PRIMUS_TURBO_GEMM_BACKEND"),
    # Grouped GEMM backend. Same format as PRIMUS_TURBO_GEMM_BACKEND.
    "PRIMUS_TURBO_GROUPED_GEMM_BACKEND": backend_spec("PRIMUS_TURBO_GROUPED_GEMM_BACKEND"),
    # ================== Auto-tune ==================
    # "1" turns auto-tuning across registered kernel backends on for every op, and the FlyDSL
    # kernel-level tuners with it. An explicit per-op backend still wins over it, and so does
    # ``GlobalBackendManager.set_auto_tune``. Read at the first dispatch or FlyDSL launch. The MXFP6 GEMM's
    # opt-in FLYDSL_HYBRID backend is not tuned by this switch alone: name it for FP6 (a pin,
    # ``Float6QuantConfig.default_backend``, or "fp6:autotune").
    "PRIMUS_TURBO_AUTO_TUNE": lambda: os.getenv("PRIMUS_TURBO_AUTO_TUNE", "0") == "1",
    # ================== Dispatch diagnostics ==================
    # A file path: record which backend every dispatcher picked for every input shape, and why
    # (user, autotune, default or fallback), log each new choice at INFO, and write the report
    # there as JSON when the process exits. "{rank}" in the path is replaced by $RANK (0 when
    # unset) and "{pid}" by the process id. Unset keeps only the per-dispatcher totals of
    # ``dispatch_report()``.
    "PRIMUS_TURBO_DISPATCH_REPORT": lambda: os.getenv("PRIMUS_TURBO_DISPATCH_REPORT") or None,
    # "1" makes a fallback an error: when the default backend cannot handle the inputs, dispatch
    # raises RuntimeError instead of warning and running another registered backend.
    "PRIMUS_TURBO_STRICT_DISPATCH": lambda: os.getenv("PRIMUS_TURBO_STRICT_DISPATCH", "0") == "1",
    # ================== Kernel behavior ==================
    # "1" lets the FP4 variable-K grouped GEMM (wgrad) overwrite ``out`` with beta=0 instead of
    # accumulating into it, when the caller allows it and no CUDA graph is being captured. The
    # dense MXFP6 wgrad (``gemm_fp6`` with a fused ``main_grad``) follows the same switch for a
    # bf16 ``main_grad``. Both replace ``out`` on every write: one write per optimizer step only.
    # On gfx1250 three fused wgrads into an fp32 ``main_grad`` follow it too, for the first write of
    # a step alone (``core.grad_ownership.first_write_due``), so several micro-batches per step
    # still add up: the MXFP8 expert wgrad (``grouped_mlp_fp8``), the dense MXFP8 wgrad
    # (``gemm_fp8``) and the BF16 ``grouped_gemm`` wgrad with its backend pinned
    # (``PRIMUS_TURBO_GROUPED_GEMM_BACKEND``).
    "PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT": lambda: (
        os.getenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", "0") == "1"
    ),
    # The most micro-batches whose fused expert wgrads run as one GEMM over all their rows, so
    # that ``main_grad`` is read and written once for them instead of once per micro-batch (0 and
    # 1: off). On gfx1250 the BF16 ``grouped_gemm`` follows it where it derives the group offsets
    # itself (``group_offs=None``), and so does the fused MXFP8 ``grouped_mlp_fp8``. It needs a
    # consumer that gives ``core.grad_ownership.begin_step`` the step's micro-batch count and calls
    # ``flush_held`` before it reads a gradient buffer (Primus's gradient-buffer ownership patch);
    # without one nothing is merged. Every micro-batch that is held keeps its wgrad operands alive
    # until the merged GEMM, and an operand that arrives in the storage of one still held raises.
    # A value that is not a non-negative integer raises ValueError.
    "PRIMUS_TURBO_WGRAD_ACCUM_MERGE": env_non_negative_int(
        "PRIMUS_TURBO_WGRAD_ACCUM_MERGE", 0, "expected a non-negative integer (micro-batches)"
    ),
    # ================== JAX grouped GEMM (hipBLASLt / FlyDSL) ==================
    # Directory for the FlyDSL FFI trampoline library (libflydsl_launch.so), built with hipcc on
    # first use. Read when the trampoline is first built.
    "PRIMUS_TURBO_CACHE": lambda: os.getenv(
        "PRIMUS_TURBO_CACHE", os.path.expanduser("~/.cache/primus_turbo")
    ),
    # How the hipBLASLt grouped GEMM picks its kernel at trace time: "subprocess" (the default;
    # time the candidates in a child process on the same GPU), "inproc", or "0" to keep
    # hipBLASLt's heuristic choice.
    "PRIMUS_TURBO_HB_GG_TUNE": lambda: os.getenv("PRIMUS_TURBO_HB_GG_TUNE", "subprocess"),
    # Maximum number of hipBLASLt grouped GEMM candidates the tuner times.
    "PRIMUS_TURBO_HB_GG_TUNE_CANDIDATES": lambda: int(os.getenv("PRIMUS_TURBO_HB_GG_TUNE_CANDIDATES", "256")),
    # On-disk cache of tuned hipBLASLt grouped GEMM algorithms (JSON).
    "PRIMUS_TURBO_HB_GG_TUNE_CACHE": lambda: os.getenv(
        "PRIMUS_TURBO_HB_GG_TUNE_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "primus_turbo", "hipblaslt_grouped_gemm_tune.json"),
    ),
    # Any non-empty value prints the tuner's results and its subprocess's stderr.
    "PRIMUS_TURBO_HB_GG_DEBUG": lambda: bool(os.getenv("PRIMUS_TURBO_HB_GG_DEBUG")),
    # d > 1: with ring-of-experts EP, launch the FlyDSL grouped GEMM with a tile grid for M/d rows
    # when sum(group_lens) <= M/d, and the full grid otherwise. 0 (the default) always uses the
    # full grid. Read once, at import of grouped_gemm_flydsl.
    "PRIMUS_FLYDSL_ROWS_CAP_DIV": lambda: int(os.getenv("PRIMUS_FLYDSL_ROWS_CAP_DIV", "0")),
    # Whether the FlyDSL grouped GEMM zeroes output rows past sum(group_lens) when the caller does
    # not say. Only "0" turns it off.
    "PRIMUS_FLYDSL_ZERO_PAD": lambda: os.getenv("PRIMUS_FLYDSL_ZERO_PAD", "1") != "0",
    # "1" honours zero_pad=False in grouped_gemm_flydsl (valid only when sum(group_lens) == M);
    # otherwise the output is always zero-padded.
    "PRIMUS_FLYDSL_ALLOW_NOZERO": lambda: os.getenv("PRIMUS_FLYDSL_ALLOW_NOZERO") == "1",
    # Largest group count the FlyDSL variable-K (wgrad) kernel is used for. It ranks groups with
    # one 64-lane wave, so 64 is the correct value; larger values are for sensitivity tests only.
    # Read once, at import of grouped_gemm_flydsl.
    "PRIMUS_FLYDSL_WG_MAX_G": lambda: int(os.getenv("PRIMUS_FLYDSL_WG_MAX_G", "64")),
    # FlyDSL grouped GEMM tile overrides for the forward (NN), input-gradient (NT) and
    # weight-gradient (WG) kernels, e.g. "BM=128,GROUP_M=2"; they apply to every shape.
    "PRIMUS_FLYDSL_NN": lambda: os.getenv("PRIMUS_FLYDSL_NN", ""),
    "PRIMUS_FLYDSL_NT": lambda: os.getenv("PRIMUS_FLYDSL_NT", ""),
    "PRIMUS_FLYDSL_WG": lambda: os.getenv("PRIMUS_FLYDSL_WG", ""),
    # Backward of the FlyDSL FP8 grouped GEMM: "all" (FP8 dA and dW, the default), "dgrad" (FP8 dA,
    # bf16 dW) or "bf16" (bf16 for both). Read once, at import of grouped_gemm_flydsl_fp8.
    "PRIMUS_FP8_BWD": lambda: os.getenv("PRIMUS_FP8_BWD", "all"),
    # Per-tensor FP8 quantization of the activation (forward) and output gradient (backward) of the
    # FlyDSL FP8 grouped GEMM with the HIP kernel that reads only the rows below sum(group_lens), not
    # the masked XLA reduction + convert over the whole buffer. Only "0" turns it off (bit-identical
    # either way). Read once, at import of grouped_gemm_flydsl_fp8.
    "PRIMUS_FP8_ROW_QUANT": lambda: os.getenv("PRIMUS_FP8_ROW_QUANT", "1") != "0",
    # ================== Read by the C++ extension ==================
    # JAX hipBLASLt grouped GEMM (csrc/jax/grouped_gemm/hipblaslt_grouped_gemm.cpp).
    #
    # Rows of the tuning problem; larger M share one tuned entry. Python's tuner reads it too.
    "PRIMUS_TURBO_HB_GG_TUNE_MAX_ROWS": lambda: int(os.getenv("PRIMUS_TURBO_HB_GG_TUNE_MAX_ROWS", "131072")),
    # "max" sizes the launch for M rows per group instead of ceil(M/G) plus one macro tile.
    "PRIMUS_TURBO_HB_GG_HOST_ROWS": lambda: os.getenv("PRIMUS_TURBO_HB_GG_HOST_ROWS"),
    # k: use the k-th supported heuristic candidate for the forward (NN), input-gradient (NT) or
    # weight-gradient (TN) product instead of the first (kernel sweeps). C++ reads it at every call.
    "PRIMUS_TURBO_HB_GG_PICK_NN": env_clamped_int("PRIMUS_TURBO_HB_GG_PICK_NN", 0, -(2**31), 2**31 - 1),
    "PRIMUS_TURBO_HB_GG_PICK_NT": env_clamped_int("PRIMUS_TURBO_HB_GG_PICK_NT", 0, -(2**31), 2**31 - 1),
    "PRIMUS_TURBO_HB_GG_PICK_TN": env_clamped_int("PRIMUS_TURBO_HB_GG_PICK_TN", 0, -(2**31), 2**31 - 1),
    # Set (to any value): log the plans and tuning of the hipBLASLt grouped GEMM.
    "PRIMUS_TURBO_HB_GG_VERBOSE": lambda: os.getenv("PRIMUS_TURBO_HB_GG_VERBOSE") is not None,
    # ================== Kernel Cells ==================
    # Directory where the native code of Kernel Cells (``primus_turbo/kernels``) is built and
    # cached, one subdirectory per Cell and build key (source, toolchain, libraries). Unset: ``~/.cache/primus_turbo/kernels``.
    # Read at the first build or load of a Cell.
    "PRIMUS_TURBO_KERNEL_CACHE": lambda: os.getenv("PRIMUS_TURBO_KERNEL_CACHE") or None,
    # Kernel Cells (primus_turbo/kernels) in the dispatch. Unset or "0": off, every backend runs its
    # existing kernel. "1": each Cell that can run a call is an auto-tune candidate of its own, and
    # a backend (HIPBLASLT, TRITON, FLYDSL, HIPKITTENS) runs the Cells of its technology before its
    # existing kernel; only Cells with a passing correctness record for their current source that
    # can be loaded here. A comma-separated list of kernel IDs: only those Cells, as named. One Cell
    # is pinned with its kernel ID in PRIMUS_TURBO_GEMM_BACKEND ("BF16:<kernel id>"), which needs no
    # switch and never falls back to another kernel.
    # So far for the bf16 / fp16 / fp32 GEMM.
    "PRIMUS_TURBO_KERNEL_CELLS": lambda: os.getenv("PRIMUS_TURBO_KERNEL_CELLS") or None,
}


_cache: dict[str, Any] = {}
_cache_enabled = True


def __getattr__(name: str):
    """The value of ``name``, parsed at its first read and cached from then on."""
    if name not in environment_variables:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return _cache[name]
    except KeyError:
        pass
    value = environment_variables[name]()
    if _cache_enabled:
        _cache[name] = value
    return value


def __dir__():
    return list(environment_variables.keys())


def _check_declared(name: str) -> None:
    if name not in environment_variables:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_set(name: str) -> bool:
    """Whether ``name`` is present in the environment right now (never cached)."""
    _check_declared(name)
    return name in os.environ


def reset_cache(*names: str) -> None:
    """Drop the cached values of ``names`` (all variables if none are given).

    The next read of each one parses the environment again.
    """
    if not names:
        _cache.clear()
        return
    for name in names:
        _check_declared(name)
        _cache.pop(name, None)
