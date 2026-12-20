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
    PRIMUS_TURBO_ATTN_BACKEND: str | None = None
    PRIMUS_TURBO_SPARSE_ATTN_BACKEND: str | None = None
    PRIMUS_TURBO_MLA_BWD_IMPL: str = "flydsl"
    PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB: int = 5120
    PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND: str | None = None
    PRIMUS_TURBO_AUTO_TUNE: bool = False
    PRIMUS_TURBO_DISPATCH_REPORT: str | None = None
    PRIMUS_TURBO_STRICT_DISPATCH: bool = False
    PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32: bool = True
    PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT: bool = False
    PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM: bool = False
    PRIMUS_TURBO_JAX_DEEPEP_MODE: str | None = None
    PT_MEGA_FP8_COMBINE_AUTOTUNE: bool = True
    PT_MEGA_FP8_COMBINE_AUTOTUNE_VERBOSE: bool = True
    PT_MEGA_FP8_COMBINE_CU_CANDIDATES: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 128)
    PT_MEGA_FP8_COMBINE_TUNE_REPS: int = 3
    PT_MEGA_FP8_L1_COMBINE_CU: int | None = None
    PT_MEGA_FP8_L2_COMBINE_CU: int | None = None
    PRIMUS_TURBO_DEEPEP_CPU_TIMEOUT: int = 300
    PRIMUS_TURBO_DEEPEP_DISABLE_CHEAP_FENCE: bool = False
    PRIMUS_TURBO_DEEPEP_V2_TDM_GUARD: str = "off"
    PRIMUS_TURBO_ODC_GDA_BLOCK: int = 256
    PRIMUS_TURBO_ODC_GDA_PIPE: int = 1
    PRIMUS_TURBO_ODC_GDA_NUM_QP: int = 1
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
    PRIMUS_TURBO_HB_GG_TUNE_MAX_ROWS: int = 131072
    PRIMUS_TURBO_HB_GG_HOST_ROWS: str | None = None
    PRIMUS_TURBO_HB_GG_PICK_NN: int = 0
    PRIMUS_TURBO_HB_GG_PICK_NT: int = 0
    PRIMUS_TURBO_HB_GG_PICK_TN: int = 0
    PRIMUS_TURBO_HB_GG_VERBOSE: bool = False
    PRIMUS_TURBO_DGATE_ACC_ATOMIC: bool = True
    PRIMUS_GLUON: bool = True
    PRIMUS_TURBO_MOE_FP8BLK_GG: str = "mxp"
    PRIMUS_TURBO_MOE_FP8BLK_WGRAD: str = "vkq"
    PRIMUS_TURBO_MOE_FP8BLK_VERIFY: bool = False
    PRIMUS_TURBO_FP8_BLOCK_UE8M0: bool = False
    PRIMUS_TURBO_FP8_BLOCK_KERNEL: str = "dsv4up"
    PRIMUS_TURBO_FP8_WCACHE: bool = True
    PRIMUS_TURBO_FP8_WCACHE_VERIFY: bool = False
    PRIMUS_TURBO_FP8_WCACHE_FUSED_REFRESH: bool = True
    PRIMUS_TURBO_MXFP8_WEIGHT_2D_BLOCK: bool = False
    PRIMUS_TURBO_DSV4UP_CLUSTER: str = "2"
    PRIMUS_TURBO_GEMM_EVICT_SAFE: bool = False
    PRIMUS_TURBO_GEMM_TDM_VNOP: bool = True
    PRIMUS_TURBO_GEMM_TDM_DUP: str = "0"
    PRIMUS_TURBO_GEMM_TDM_WAITCAP: int = 10
    PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS: int = 256
    PRIMUS_TURBO_DSV4UP_SMALLTILE: str = "4096x1024x32768:256x128s3,4096x1536x4096:256x128s3,1536x4096x4096:256x128s3,1536x4096x4096a:256x128s3,1536x4096x16384:256x128s3,1536x4096x16384a:256x128s3"
    PRIMUS_MB_QDUAL: str = "f1024:t2w8,f2048:t2w8,f4096:t2w8,f8192:t2w8,c4096:t2w8"
    PRIMUS_OVERLAP: bool = False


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


def _positive_int(name: str, raw: str, what: str) -> int:
    return _int_at_least(name, raw, what, 1)


def env_choice(name: str, default: str, choices: tuple[str, ...]) -> Callable[[], str]:
    """A getter for one of ``choices``; unset or empty reads as ``default``."""

    def _get() -> str:
        value = (os.getenv(name) or default).strip().lower()
        if value not in choices:
            raise ValueError(f"{name}={value!r}: must be one of {', '.join(choices)}")
        return value

    return _get


def env_positive_int(
    name: str, default: int | None, what: str = "must be a positive integer"
) -> Callable[[], int | None]:
    """A getter for a positive integer; unset or empty reads as ``default``, anything else that is
    not a positive integer raises ``ValueError`` naming the variable."""

    def _get() -> int | None:
        raw = os.getenv(name)
        return _positive_int(name, raw, what) if raw else default

    return _get


def env_non_negative_int(
    name: str, default: int, what: str = "must be a non-negative integer"
) -> Callable[[], int]:
    """A getter for a non-negative integer; unset or empty reads as ``default``, anything else that is
    not a non-negative integer raises ``ValueError`` naming the variable."""

    def _get() -> int:
        raw = os.getenv(name)
        return _int_at_least(name, raw, what, 0) if raw else default

    return _get


def env_positive_int_list(
    name: str, default: tuple[int, ...], what: str, empty_what: str
) -> Callable[[], tuple[int, ...]]:
    """A getter for a comma- or space-separated list of positive integers; unset or empty reads as
    ``default``, a value with no integers in it raises ``ValueError``."""

    def _get() -> tuple[int, ...]:
        raw = os.getenv(name)
        if not raw:
            return default
        values = tuple(_positive_int(name, v, what) for v in raw.replace(",", " ").split())
        if not values:
            raise ValueError(f"{name}={raw!r}: {empty_what}")
        return values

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


def _mla_bwd_impl() -> str:
    """PRIMUS_TURBO_MLA_BWD_IMPL: "flydsl" (also unset or blank) or "hk", any case."""
    raw = os.getenv("PRIMUS_TURBO_MLA_BWD_IMPL", "")
    value = raw.strip().lower() or "flydsl"
    if value not in ("flydsl", "hk"):
        raise ValueError(f"PRIMUS_TURBO_MLA_BWD_IMPL={raw!r}: expected flydsl or hk")
    return value


def _deepep_cpu_timeout() -> int:
    raw = os.getenv("PRIMUS_TURBO_DEEPEP_CPU_TIMEOUT")
    if not raw:
        return 300
    try:
        return int(raw)
    except ValueError:
        return 300


environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Logging ==================
    # Level of the ``primus_turbo`` logger: DEBUG, INFO, WARNING, ERROR or CRITICAL (any case).
    # An unknown name falls back to WARNING. Read once, when the logger singleton is created.
    "PRIMUS_TURBO_LOG_LEVEL": lambda: os.getenv("PRIMUS_TURBO_LOG_LEVEL", "WARNING").upper(),
    # ================== Backend selection ==================
    # GEMM backend, e.g. HIPBLASLT, AITER. Either one backend for every precision or a
    # per-precision list: "FP4:HIPBLASLT,FP8:AITER", with "other:<backend>" for the rest. Any slot
    # also accepts "autotune" to auto-tune that precision only, e.g. "FP8:autotune,other:HIPBLASLT".
    # Unset (or blank) leaves the choice to the dispatcher. Read at the first dispatch that has no
    # code-level setting (``GlobalBackendManager.set_gemm_backend``); the five backend variables
    # and PRIMUS_TURBO_AUTO_TUNE are read again after ``GlobalBackendManager.reset()``.
    "PRIMUS_TURBO_GEMM_BACKEND": backend_spec("PRIMUS_TURBO_GEMM_BACKEND"),
    # Grouped GEMM backend. Same format as PRIMUS_TURBO_GEMM_BACKEND.
    "PRIMUS_TURBO_GROUPED_GEMM_BACKEND": backend_spec("PRIMUS_TURBO_GROUPED_GEMM_BACKEND"),
    # Flash-attention backend (dense and varlen share it). Same per-precision format as
    # PRIMUS_TURBO_GEMM_BACKEND. Unset auto-selects: FLYDSL when eligible, else the op's fallback.
    # GLUON is explicit and forward-only, never auto-selected; it is dense-only, so selecting it
    # makes varlen dispatch fail before launch. Flash and sparse attention keep separate keys
    # because their backend sets differ (only flash has AITER, only sparse has TRITON).
    "PRIMUS_TURBO_ATTN_BACKEND": backend_spec("PRIMUS_TURBO_ATTN_BACKEND"),
    # Sparse-attention (DeepSeek-V4 sparse-MLA) backend, e.g. FLYDSL, TRITON, or "autotune".
    "PRIMUS_TURBO_SPARSE_ATTN_BACKEND": backend_spec("PRIMUS_TURBO_SPARSE_ATTN_BACKEND"),
    # Kernels of the gfx1250 DeepSeek-V3 MLA attention backward (qk 192 / v 128) under the FLYDSL
    # backend: "flydsl" (unset or blank) or "hk", the HipKittens kernels, which hand a call they
    # cannot take to FlyDSL (e.g. seqlen_q % 384 not 0 or 256, see their README). Read at the first
    # MLA backward (attention_flydsl_gfx1250_mla_impl.mla_bwd_impl); another value raises ValueError.
    "PRIMUS_TURBO_MLA_BWD_IMPL": _mla_bwd_impl,
    # Most dS scratch, in MiB, the FlyDSL gfx1250 MLA backward holds at once (5120 when unset). The backward stores dS
    # between its dK / dV and dQ kernels, about batch * heads * seqlen_q * seqlen_kv bytes in all (4.33 GB at b2 s4096
    # h128): all heads on one scratch when that is within this, else the heads in chunks, two in flight, that are
    # (gfx1250_mla.bwd.ds_chunkings; a few percent slower); below two heads' scratch (0 included) it runs one head at
    # a time, on that one head's scratch even when it is over this (about batch * seqlen_q * seqlen_kv bytes: 16 GiB
    # at seqlen 131072; a device without that much free memory raises torch.OutOfMemoryError). Read at every MLA
    # backward (through the cache); a value that is not a non-negative integer raises ValueError.
    "PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB": env_non_negative_int(
        "PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", 5120, "expected a non-negative integer (MiB)"
    ),
    # MoE dispatch/combine EP backend: TURBO (the default when unset), DEEP_EP, or a custom EP name
    # such as UCCL_EP. "autotune" is rejected with an AssertionError.
    "PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend_spec("PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND"),
    # ================== Auto-tune ==================
    # "1" turns auto-tuning across registered kernel backends on for every op, and the FlyDSL
    # kernel-level tuners with it. An explicit per-op backend still wins over it, and so does
    # ``GlobalBackendManager.set_auto_tune``. Read at the first dispatch or FlyDSL launch.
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
    # Whether the attention V3 (CK) backward accumulates with FP32 atomics. Only "0" disables it;
    # unset, "1" and any other value keep it on. Read at the first forward that does not pass
    # ``is_v3_atomic_fp32`` explicitly.
    "PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32": lambda: os.getenv("PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32", "1") != "0",
    # "1" lets the FP4 variable-K grouped GEMM (wgrad) overwrite ``out`` with beta=0 instead of
    # accumulating into it, when the caller allows it and no CUDA graph is being captured.
    "PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT": lambda: (
        os.getenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", "0") == "1"
    ),
    # ================== Expert parallel ==================
    # A non-zero integer runs the EP dispatch/combine kernels on the caller's current stream
    # instead of the Buffer's comm stream. Parsed as C++ does (``is_ep_force_current_stream`` in
    # deep_ep/configs.h, which caches it once per process): unset is off, and an empty
    # or non-integer value is an error (ValueError here, std::stoi throws in C++). On gfx1250
    # the intranode runtime reads it when it is constructed.
    # ``DeepEPTokenDispatcher`` writes "1" with ``set_env()`` when a dispatcher asks for
    # ``deepep_use_comm_stream=False``.
    "PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM": lambda: (
        int(os.getenv("PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM", "0")) != 0
    ),
    # JAX DeepEP launch mode: "inproc" (the default when unset) or "per_process"; case and "-"/"_"
    # are normalized by ``LaunchMode.from_str``. ``auto_detect_mode`` and ``setup(mode=...)`` write
    # it with ``set_env()``, ``reset_runtime()`` clears it, and the mode locks at the first DeepEP
    # call.
    "PRIMUS_TURBO_JAX_DEEPEP_MODE": lambda: os.getenv("PRIMUS_TURBO_JAX_DEEPEP_MODE"),
    # ================== Mega MoE (FlyDSL FP8 combine) ==================
    # Online tuning of the FP8 combine's CU split. On unless set to "0", "false" or "False".
    # Read once, when ``primus_turbo.flydsl.mega.fp8.combine_autotune`` is imported.
    "PT_MEGA_FP8_COMBINE_AUTOTUNE": lambda: (
        os.getenv("PT_MEGA_FP8_COMBINE_AUTOTUNE", "1") not in ("0", "false", "False")
    ),
    # One log line per shape when the tuned CU split locks in. Same values and timing as above.
    "PT_MEGA_FP8_COMBINE_AUTOTUNE_VERBOSE": lambda: (
        os.getenv("PT_MEGA_FP8_COMBINE_AUTOTUNE_VERBOSE", "1") not in ("0", "false", "False")
    ),
    # Candidate CU splits the combine tuner tries, comma- or space-separated positive integers.
    # Read once, at import of combine_autotune. A bad value raises ValueError there. 0 is not
    # "off" for a CU split: the combine reads it as "no PUSH role", and with the reduce on, as in
    # every production call, the reduce would then wait forever for arrivals nobody sends.
    "PT_MEGA_FP8_COMBINE_CU_CANDIDATES": env_positive_int_list(
        "PT_MEGA_FP8_COMBINE_CU_CANDIDATES",
        (16, 32, 48, 64, 80, 96, 128),
        "the combine CU split must be a positive block count",
        "need at least one candidate CU split",
    ),
    # Timed samples per candidate CU split. Read once, at import of combine_autotune. Must be
    # positive: an empty schedule would lock in at the first call, on a candidate never measured.
    "PT_MEGA_FP8_COMBINE_TUNE_REPS": env_positive_int("PT_MEGA_FP8_COMBINE_TUNE_REPS", 3),
    # Pin the stage-1 (L1) / stage-2 (L2) combine CU split and skip tuning for it. A positive
    # block count; unset leaves it to the tuner. Read once, at import of the fused_mega_moe
    # stage-1 / stage-2 FP8 impl modules.
    "PT_MEGA_FP8_L1_COMBINE_CU": env_positive_int(
        "PT_MEGA_FP8_L1_COMBINE_CU", None, "the combine CU split must be a positive block count"
    ),
    "PT_MEGA_FP8_L2_COMBINE_CU": env_positive_int(
        "PT_MEGA_FP8_L2_COMBINE_CU", None, "the combine CU split must be a positive block count"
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
    # ================== Read by the C++ extension ==================
    # These getters mirror the C++ parsing so Python can report the effective value; C++ reads
    # the variable itself and caches it once per process.
    #
    # DeepEP host-side timeout in seconds (deep_ep/configs.h). Unset, empty or a non-integer
    # reads as 300.
    "PRIMUS_TURBO_DEEPEP_CPU_TIMEOUT": _deepep_cpu_timeout,
    # A non-zero integer makes the intranode dispatch/combine channels publish their tails with
    # a full system-scope release/acquire instead of the cheap per-warp fence (gfx1250 always does).
    # C++ caches it separately in the dispatch and combine launchers, each at its first call.
    "PRIMUS_TURBO_DEEPEP_DISABLE_CHEAP_FENCE": lambda: (
        int(os.getenv("PRIMUS_TURBO_DEEPEP_DISABLE_CHEAP_FENCE") or "0") != 0
    ),
    # The guards of DeepEP V2 (MI455X) for TDM operations lost while KFD evicts a queue.
    # "off" (default): neither guard; "redo": move a row again when one pass takes more than
    # 0.5 ms; "all": also compare 32 words of every TDM load with its source and reload stale data.
    "PRIMUS_TURBO_DEEPEP_V2_TDM_GUARD": env_choice(
        "PRIMUS_TURBO_DEEPEP_V2_TDM_GUARD", "off", ("off", "redo", "all")
    ),
    # ODC (on-demand-comm) rocSHMEM GDA device-kernel knobs, consumed by
    # csrc/kernels/odc_rocshmem/odc_rocshmem_gda.cu for the multi-node reduce-scatter /
    # all-gather device kernels.
    #
    # Threads per block of the ODC GDA device kernels, clamped to [32, 1024].
    "PRIMUS_TURBO_ODC_GDA_BLOCK": env_clamped_int("PRIMUS_TURBO_ODC_GDA_BLOCK", 256, 32, 1024),
    # Reduce-scatter peer-pipeline batch depth (1 = serial), clamped to [1, 64].
    "PRIMUS_TURBO_ODC_GDA_PIPE": env_clamped_int("PRIMUS_TURBO_ODC_GDA_PIPE", 1, 1, 64),
    # rocSHMEM QPs/contexts for multi-QP NIC concurrency, clamped to [1, 256]; above 1 selects
    # the multi-QP path.
    "PRIMUS_TURBO_ODC_GDA_NUM_QP": env_clamped_int("PRIMUS_TURBO_ODC_GDA_NUM_QP", 1, 1, 256),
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
    # ================== gfx1250 Gluon kernels ==================
    # "0" turns off every gfx1250 Gluon (cdna5) kernel and selects the non-Gluon fallbacks (dsv4up
    # -> g90 FlyDSL GEMM, bf16g2 / bf16grp -> hipBLASLt, quant2 -> Triton quant). Unset and any
    # other value leave them on when the device is gfx1250 and Triton is 3.9 or newer
    # (``primus_turbo.gluon.gate.gluon_ok``).
    "PRIMUS_GLUON": lambda: os.getenv("PRIMUS_GLUON", "1") != "0",
    # ================== Block-FP8 dense GEMM (gfx1250) ==================
    # "1" makes the 128-block FP8 quantization round every scale to a power of two (UE8M0, the
    # DeepSeek-V3 / V4 recipe). Scales stay fp32 tensors holding 2^k, so every blockwise GEMM
    # consumes them unchanged. The dsv4up / g90 dense GEMMs and the FP8 weight cache require it.
    "PRIMUS_TURBO_FP8_BLOCK_UE8M0": lambda: (
        os.getenv("PRIMUS_TURBO_FP8_BLOCK_UE8M0", "0").strip().lower() in ("1", "true")
    ),
    # Dense block-FP8 GEMM kernel on gfx1250 (UE8M0 scales, 2-D inputs): "dsv4up" (Gluon, per pass
    # where the shape allows, else g90), "g90" (FlyDSL), or "off" (the generic Triton blockwise
    # kernels). "dsv4up" runs as "g90" when the Gluon kernels are off (``primus_turbo.gluon.gate``).
    "PRIMUS_TURBO_FP8_BLOCK_KERNEL": env_choice(
        "PRIMUS_TURBO_FP8_BLOCK_KERNEL", "dsv4up", ("dsv4up", "g90", "off")
    ),
    # "0" ignores the per-step FP8 weight cache that the optimizer fills (W, W^T and UE8M0 scales);
    # without a filled cache the GEMMs quantize the weight themselves either way.
    "PRIMUS_TURBO_FP8_WCACHE": lambda: os.getenv("PRIMUS_TURBO_FP8_WCACHE", "1") != "0",
    # "1" re-quantizes every weight-cache hit and raises on any byte difference (debugging; syncs).
    "PRIMUS_TURBO_FP8_WCACHE_VERIFY": lambda: os.getenv("PRIMUS_TURBO_FP8_WCACHE_VERIFY", "0") == "1",
    # "0": refresh_unmanaged() takes the unfused quant + copies path instead of one fused kernel per weight
    # (same bytes).
    "PRIMUS_TURBO_FP8_WCACHE_FUSED_REFRESH": lambda: os.getenv("PRIMUS_TURBO_FP8_WCACHE_FUSED_REFRESH", "1")
    != "0",
    # ================== MXFP8 weights ==================
    # "1" quantizes MXFP8 weights with one E8M0 scale per 32x32 tile, shared by the row-wise (forward)
    # and column-wise (dgrad) copies: the previous default. Unset or "0": 1x32 blocks along the GEMM's
    # K, as for activations and as in Transformer Engine / the OCP MX format -- a row-wise copy with
    # blocks along the input features for the forward and a column-wise copy with blocks along the
    # output features for dgrad. Read when a weight is quantized (grouped and dense MX GEMMs, the
    # grouped MLP, ``create_quantized_weight``); block-FP8 and MXFP4 weights do not read it.
    "PRIMUS_TURBO_MXFP8_WEIGHT_2D_BLOCK": lambda: (
        os.getenv("PRIMUS_TURBO_MXFP8_WEIGHT_2D_BLOCK", "0").strip().lower() in ("1", "true")
    ),
    # dsv4up CTA cluster edge (gemm_fp8blk_kernel.cluster_of): 2 (default) or 4 = c x c CTAs per 256c x 256c output tile with
    # TDM multicast of A / B (bit-identical to 1); 1 = one CTA per 256x256 tile. Shapes whose M / N are not multiples
    # of 256c or with fewer than PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS 256x256 tiles use a smaller edge.
    "PRIMUS_TURBO_DSV4UP_CLUSTER": env_choice("PRIMUS_TURBO_DSV4UP_CLUSTER", "2", ("1", "2", "4")),
    # "1": eviction-safe dsv4up GEMMs (default "0"). A gfx1250 queue eviction (CWSR save / restore) that lands while
    # the warp-pipelined kernel has TDM loads in flight can corrupt its output (cluster 1, phase-shifted warp groups)
    # or fault it (cluster > 1, multicast TDM). "1" forces cluster edge 1 and drops the one-barrier phase shift between
    # the two warp groups at compile time (gemm_fp8blk_kernel._lockstep_llir); bit-identical results, slower.
    "PRIMUS_TURBO_GEMM_EVICT_SAFE": lambda: os.getenv("PRIMUS_TURBO_GEMM_EVICT_SAFE", "0") == "1",
    # CWSR-safe TDM issue (primus_turbo.gluon.tdm_cwsr, amdgcn-stage hook on every compile that contains a TDM):
    # a queue eviction (CWSR save / restore) that lands on a TDM in flight can replay the instruction after it (fix:
    # v_nop after each TDM, PRIMUS_TURBO_GEMM_TDM_VNOP) or drop the TDM (mitigation: issue it twice, the copies
    # 4 x s_nop 0xf apart, and double the s_wait_tensorcnt counts, capped at PRIMUS_TURBO_GEMM_TDM_WAITCAP;
    # PRIMUS_TURBO_GEMM_TDM_DUP=1 (= all / nop / dupnop) loads and stores, "loads" loads only, "b2b" / "b2b_loads" the
    # copies back to back (the original dup), 0 off; other values are an error). Bit-identical results; v_nop on by
    # default, dup opt-in.
    "PRIMUS_TURBO_GEMM_TDM_VNOP": lambda: os.getenv("PRIMUS_TURBO_GEMM_TDM_VNOP", "1") == "1",
    "PRIMUS_TURBO_GEMM_TDM_DUP": lambda: os.getenv("PRIMUS_TURBO_GEMM_TDM_DUP", "0"),
    "PRIMUS_TURBO_GEMM_TDM_WAITCAP": env_non_negative_int("PRIMUS_TURBO_GEMM_TDM_WAITCAP", 10),
    "PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS": env_non_negative_int("PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS", 256),
    # dsv4up GEMMs that run on the dsv4s smaller-output-tile kernel (bit-identical, more CUs busy):
    # comma-separated "MxNxK[a]:tile", the GEMM dims of the call, "a" for the beta-1 accumulate
    # call, tile from ``gemm_fp8blk_smalltile_kernel.TILES``. The default is the DSv4-Flash table; set it to the
    # empty string to turn the table off.
    "PRIMUS_TURBO_DSV4UP_SMALLTILE": lambda: os.getenv(
        "PRIMUS_TURBO_DSV4UP_SMALLTILE",
        "4096x1024x32768:256x128s3,4096x1536x4096:256x128s3,1536x4096x4096:256x128s3,1536x4096x4096a:256x128s3,1536x4096x16384:256x128s3,1536x4096x16384a:256x128s3",
    ),
    # Per-site kernel variant of the Triton dual quantization (non-Gluon fallback), comma-separated
    # "<f|c><K>:t2w<warps>". The default is the DSv4-Flash table; the empty string turns it off.
    "PRIMUS_MB_QDUAL": lambda: os.getenv(
        "PRIMUS_MB_QDUAL", "f1024:t2w8,f2048:t2w8,f4096:t2w8,f8192:t2w8,c4096:t2w8"
    ),
    # ================== Side-stream overlap (gfx1250 training step) ==================
    # "1" lets the training framework run independent chains (deferred wgrads, shared expert,
    # indexer, compressor) on side streams. Only for a framework that calls
    # ``primus_turbo.pytorch.core.overlap.join()`` after each backward: an un-joined deferred wgrad
    # is silently wrong. Always off when torch.distributed has more than one rank.
    "PRIMUS_OVERLAP": lambda: os.getenv("PRIMUS_OVERLAP", "0") == "1",
    # ================== fp8_block MegaMoE (gfx1250) ==================
    # Grouped fwd / dgrad GEMM of the fp8_block MegaMoE operator: "mxp" (persistent, fragment
    # pipeline), "k256" (K % 256 = 0 TDM kernel) or "tile". Each falls back to the next when its shape
    # test fails (mxp -> k256 -> tile). Read when the operator is built.
    "PRIMUS_TURBO_MOE_FP8BLK_GG": env_choice("PRIMUS_TURBO_MOE_FP8BLK_GG", "mxp", ("mxp", "k256", "tile")),
    # Variable-K wgrad GEMM of the fp8_block MegaMoE operator: "vkq" (persistent, scale planes through
    # async VMEM) or "vk" (the simple kernel). Read when the operator is built.
    "PRIMUS_TURBO_MOE_FP8BLK_WGRAD": env_choice("PRIMUS_TURBO_MOE_FP8BLK_WGRAD", "vkq", ("vkq", "vk")),
    # "1" checks every fp8_block MegaMoE GEMM against a reference and logs the result (slow; debugging).
    "PRIMUS_TURBO_MOE_FP8BLK_VERIFY": lambda: os.getenv("PRIMUS_TURBO_MOE_FP8BLK_VERIFY", "0") == "1",
    # ================== Flux ==================
    # "0" makes the Flux dgate epilogue accumulate without atomics. Unset and any other value
    # keep the atomic path. Read once, when the MXFP4 quant kernel module is imported.
    "PRIMUS_TURBO_DGATE_ACC_ATOMIC": lambda: os.getenv("PRIMUS_TURBO_DGATE_ACC_ATOMIC", "1") != "0",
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


def set_env(name: str, value: str | None) -> None:
    """Write ``name`` into ``os.environ`` (``None`` removes it) and drop its cached value.

    The next read of ``envs.<name>`` parses the new value. C++ sees the write only if it has not
    read and cached the variable yet.
    """
    _check_declared(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    _cache.pop(name, None)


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


def disable_envs_cache() -> None:
    """Read every variable from the environment on each access, until ``enable_envs_cache()``."""
    global _cache_enabled
    _cache_enabled = False
    _cache.clear()


def enable_envs_cache() -> None:
    """Go back to the default: cache each variable at its first read."""
    global _cache_enabled
    _cache_enabled = True
