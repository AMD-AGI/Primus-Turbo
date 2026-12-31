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
    PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB: int = 16384
    PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND: str | None = None
    PRIMUS_TURBO_AUTO_TUNE: bool = False
    PRIMUS_TURBO_FUSED_GEMM_CONFIG: str | None = None
    PRIMUS_TURBO_DISPATCH_REPORT: str | None = None
    PRIMUS_TURBO_STRICT_DISPATCH: bool = False
    PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32: bool = True
    PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT: bool = False
    PRIMUS_TURBO_WGRAD_ACCUM_MERGE: int = 0
    PRIMUS_TURBO_ATTN_BWD_IMPL: str = "stock"
    PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM: bool = False
    PRIMUS_TURBO_JAX_DEEPEP_MODE: str | None = None
    PT_MEGA_FP8_COMBINE_AUTOTUNE: bool = True
    PT_MEGA_FP8_COMBINE_AUTOTUNE_VERBOSE: bool = True
    PT_MEGA_FP8_COMBINE_CU_CANDIDATES: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 128)
    PT_MEGA_FP8_COMBINE_TUNE_REPS: int = 3
    PT_MEGA_FP8_L1_COMBINE_CU: int | None = None
    PT_MEGA_FP8_L2_COMBINE_CU: int | None = None
    PRIMUS_TURBO_MEGA_DISPATCH_TDM: bool = True
    PRIMUS_TURBO_MEGA_COMBINE_TDM: bool = True
    PRIMUS_TURBO_DEEPEP_CPU_TIMEOUT: int = 300
    PRIMUS_TURBO_DEEPEP_DISABLE_CHEAP_FENCE: bool = False
    PRIMUS_TURBO_DEEPEP_V2_TDM_GUARD: str = "off"
    PRIMUS_TURBO_ZERO_SDMA_LANES: str | None = None
    PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES: int = 16
    PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE: int = 4
    PRIMUS_TURBO_ZERO_SDMA_WATCHDOG: int = 0
    PRIMUS_TURBO_ZERO_BANK_MB: int | None = None
    PRIMUS_TURBO_ZERO_SEQ_RESTART: int = 0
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
    PRIMUS_FLYDSL_ATTN_ITEMS: bool = True
    PRIMUS_FLYDSL_ATTN_FWD_ITEMS: bool = True
    PRIMUS_FLYDSL_ATTN_WSQ_BUDGET_GB: float = 16.0
    PRIMUS_FLYDSL_ATTN_DQ_F32: bool = False
    PRIMUS_FLYDSL_ATTN_DKV_F32: bool = True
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
    PRIMUS_TURBO_DGATE_ACC_ATOMIC: bool = True
    PRIMUS_TURBO_FLEX_ATTENTION_BACKEND: str = "TRITON"
    PRIMUS_TURBO_FLEX_ATTENTION_AUTOTUNE: bool = True
    PRIMUS_TURBO_FLEX_ATTENTION_FWD_CONFIG_JSON: str | None = None
    PRIMUS_TURBO_FLEX_ATTENTION_DEBUG: int = 0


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
    # Flash-attention backend (dense and varlen share it). Same per-precision format as
    # PRIMUS_TURBO_GEMM_BACKEND. Unset auto-selects: FLYDSL when eligible, else the op's fallback.
    # GLUON is explicit, never auto-selected, and its backward covers head dims 128 and 192/128
    # only (other inputs that need gradients are refused before launch); it is dense-only, so selecting it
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
    # (gfx1250.mla.bwd.ds_chunkings; a few percent slower); below two heads' scratch (0 included) it runs one head at
    # a time, on that one head's scratch even when it is over this (about batch * seqlen_q * seqlen_kv bytes: 16 GiB
    # at seqlen 131072; a device without that much free memory raises torch.OutOfMemoryError). Read at every MLA
    # backward (through the cache); a value that is not a non-negative integer raises ValueError.
    "PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB": env_non_negative_int(
        "PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", 5120, "expected a non-negative integer (MiB)"
    ),
    # Most per-slot scratch, in MiB, the FlyDSL gfx950 sparse-MLA backward of the has_rope form holds at once (16384
    # when unset). The backward stores, per (token, top-k slot) pair, one 576-wide row and two 64-wide rows between
    # its kernels: 1408 bytes, so 2.75 GiB per 1024 tokens at top-k 2048. It runs the tokens in chunks that fit this
    # budget, and one token's slots at least (below that, 0 included). Read at every such backward (through the
    # cache); a value that is not a non-negative integer raises ValueError.
    "PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB": env_non_negative_int(
        "PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB", 16384, "expected a non-negative integer (MiB)"
    ),
    # MoE dispatch/combine EP backend: TURBO (the default when unset), DEEP_EP, or a custom EP name
    # such as UCCL_EP. "autotune" is rejected with an AssertionError.
    "PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend_spec("PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND"),
    # ================== Auto-tune ==================
    # "1" turns auto-tuning across registered kernel backends on for every op, and the FlyDSL
    # kernel-level tuners with it. An explicit per-op backend still wins over it, and so does
    # ``GlobalBackendManager.set_auto_tune``. Read at the first dispatch or FlyDSL launch. The MXFP6 GEMM's
    # opt-in FLYDSL_HYBRID backend is not tuned by this switch alone: name it for FP6 (a pin,
    # ``Float6QuantConfig.default_backend``, or "fp6:autotune").
    "PRIMUS_TURBO_AUTO_TUNE": lambda: os.getenv("PRIMUS_TURBO_AUTO_TUNE", "0") == "1",
    # ================== Fused collective GEMMs ==================
    # Path of a JSON file of launch-knob rules for the fused collective GEMMs (GemmA2A, A2AGemm,
    # AgGemm, GemmRS) behind the Ulysses ops; format in
    # ``primus_turbo/flydsl/fused_collective_gemm/launch_config.py``. Unset: the kernels' shape
    # heuristics. Every rank of a group must read the same file: the ranks launch one kernel
    # together, and ranks with different rules can hang. Read at the first fused launch.
    "PRIMUS_TURBO_FUSED_GEMM_CONFIG": lambda: os.getenv("PRIMUS_TURBO_FUSED_GEMM_CONFIG") or None,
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
    # accumulating into it, when the caller allows it and no CUDA graph is being captured. The
    # dense MXFP6 wgrad (``gemm_fp6`` with a fused ``main_grad``) follows the same switch for a
    # bf16 ``main_grad``. Both replace ``out`` on every write: one write per optimizer step only.
    # On gfx1250 the fused wgrads into an fp32 or bf16 ``main_grad`` follow it too (into bf16 the
    # store rounds the fp32 sums once, the bits of an add into a cleared ``main_grad``), for the
    # first write of a step alone (``core.grad_ownership.first_write_due``), so several
    # micro-batches per step still add up: the MXFP8 expert wgrad (``grouped_mlp_fp8``), the dense
    # MXFP8 wgrad (``gemm_fp8``), the BF16 ``grouped_gemm`` wgrad with its backend pinned
    # (``PRIMUS_TURBO_GROUPED_GEMM_BACKEND``), the BF16 Mega MoE's dW1 / dW2 into an fp32
    # ``main_grad`` and the MXFP8 Mega MoE's dW1 / dW2 into a bf16 one.
    "PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT": lambda: (
        os.getenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", "0") == "1"
    ),
    # The most micro-batches whose fused expert wgrads run as one GEMM over all their rows, so
    # that ``main_grad`` is read and written once for them instead of once per micro-batch (0 and
    # 1: off). On gfx1250 the BF16 ``grouped_gemm`` follows it where it derives the group offsets
    # itself (``group_offs=None``), and so do the fused MXFP8 ``grouped_mlp_fp8`` and the BF16 Mega MoE's dW1 /
    # dW2 into an fp32 ``main_grad``. It needs a
    # consumer that gives ``core.grad_ownership.begin_step`` the step's micro-batch count and calls
    # ``flush_held`` before it reads a gradient buffer (Primus's gradient-buffer ownership patch);
    # without one nothing is merged. Every micro-batch that is held keeps its wgrad operands alive
    # until the merged GEMM, and an operand that arrives in the storage of one still held raises.
    # A value that is not a non-negative integer raises ValueError.
    "PRIMUS_TURBO_WGRAD_ACCUM_MERGE": env_non_negative_int(
        "PRIMUS_TURBO_WGRAD_ACCUM_MERGE", 0, "expected a non-negative integer (micro-batches)"
    ),
    # Implementation behind primus_turbo.flydsl.attention.flash_attn_bwd: "stock" (unset or empty;
    # the FLUX fork when FLUX_ATTN_FLYDSL=1) or "mlperf", the fork carrying the MLPerf
    # Llama2-70B LoRA backward (bf16, D 128, dense causal SBHD, a16 dQ);
    # other shapes still run the stock module. Read once, at import of that module; another
    # value, or "mlperf" together with FLUX_ATTN_FLYDSL=1, raises ValueError.
    "PRIMUS_TURBO_ATTN_BWD_IMPL": env_choice("PRIMUS_TURBO_ATTN_BWD_IMPL", "stock", ("stock", "mlperf")),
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
    # ================== Mega MoE (FlyDSL BF16, gfx1250) ==================
    # The dispatch moves its token rows to the peer GPUs with TDM (a CU copy to a peer GPU is much
    # slower on gfx1250). "0" keeps the per-warp copy, for comparison. Read once, at import of
    # ``primus_turbo.flydsl.mega.gfx1250.bf16.dispatch_gemm_kernel``.
    "PRIMUS_TURBO_MEGA_DISPATCH_TDM": lambda: os.getenv("PRIMUS_TURBO_MEGA_DISPATCH_TDM", "1") == "1",
    # The combine moves its rows to the peer GPUs with TDM. "0" keeps the per-lane stores, for
    # comparison. Read once, at import of ``primus_turbo.flydsl.mega.gfx1250.bf16.gemm_combine_kernel``.
    "PRIMUS_TURBO_MEGA_COMBINE_TDM": lambda: os.getenv("PRIMUS_TURBO_MEGA_COMBINE_TDM", "1") == "1",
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
    # JAX FlyDSL varlen attention backward: run the fused dK/dV body over a device-built list of live
    # (segment, kv tile, q split) items ("1", default) or over the dense per-slot grid ("0").
    "PRIMUS_FLYDSL_ATTN_ITEMS": lambda: os.getenv("PRIMUS_FLYDSL_ATTN_ITEMS", "1") != "0",
    # The same for the forward: one CTA per live (head group, q block, segment) job ("1") or the dense grid.
    "PRIMUS_FLYDSL_ATTN_FWD_ITEMS": lambda: os.getenv("PRIMUS_FLYDSL_ATTN_FWD_ITEMS", "1") != "0",
    # JAX FlyDSL varlen attention backward: budget (GB) of the dQ split-K partial workspace; past it the band
    # axis is walked in groups (flash_attn_bwd._band_span_for; the PyTorch path uses 16).
    "PRIMUS_FLYDSL_ATTN_WSQ_BUDGET_GB": lambda: float(os.getenv("PRIMUS_FLYDSL_ATTN_WSQ_BUDGET_GB", "16")),
    # JAX FlyDSL varlen attention backward: keep the per-kv-band dQ split-K partials in fp32 ("1") instead of
    # bf16 ("0", default), so dQ is rounded once instead of once per band. Twice the partial traffic: about
    # 1.5x the backward time for ~10 % lower dQ error, so off by default.
    "PRIMUS_FLYDSL_ATTN_DQ_F32": lambda: os.getenv("PRIMUS_FLYDSL_ATTN_DQ_F32", "0") == "1",
    # JAX FlyDSL varlen attention backward: keep the per-q-split dK/dV slots in fp32 ("1") instead of bf16 ("0"),
    # so dK/dV are rounded once after the slot sum (twice the slot bytes).
    "PRIMUS_FLYDSL_ATTN_DKV_F32": lambda: os.getenv("PRIMUS_FLYDSL_ATTN_DKV_F32", "1") != "0",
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
    # The gfx1250 SDMA queue registry of Zero (csrc/kernels/zero/common/sdma/registry.cuh), which
    # reads these once per process and GPU, at the first Zero queue of the GPU. A value that is not
    # a non-negative integer is an error (ValueError here, a RuntimeError from C++).
    #
    # Lanes of the registry, "name:queues,...": ZeroEP leases its queues on "ep", the collectives on
    # "collective" if those exist, else on "main". Posts on one lane run in post order across
    # streams (every rank must post in the same order), and one launch's queues fit its lane.
    # Unset: "main:<PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES>".
    "PRIMUS_TURBO_ZERO_SDMA_LANES": lambda: os.getenv("PRIMUS_TURBO_ZERO_SDMA_LANES") or None,
    # The lanes' queues together at most, at most 16 (a 17th active queue of a process waits up to
    # ~2.57 ms for an engine slot).
    "PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES": lambda: min(
        env_non_negative_int("PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES", 16)(), 16
    ),
    # Queues leased on one SDMA engine at most, at most 6 (what KFD gives a process).
    "PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE": lambda: min(
        env_non_negative_int("PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE", 4)(), 6
    ),
    # Seconds: report on stderr every leased queue whose engine has not moved that long, with the
    # packet it stopped at. 0 (unset): off.
    "PRIMUS_TURBO_ZERO_SDMA_WATCHDOG": env_non_negative_int("PRIMUS_TURBO_ZERO_SDMA_WATCHDOG", 0),
    # The Zero standalone collectives (primus_turbo.pytorch.ops.zero_collective): MiB of the bank one
    # segment of a call may use. Unset: 1 GiB.
    "PRIMUS_TURBO_ZERO_BANK_MB": env_positive_int("PRIMUS_TURBO_ZERO_BANK_MB", None),
    # With CP join (GPU_STREAMOPS_CP_WAIT=1, gfx1250), the post number at which a collective poster's
    # numbering starts again, read by each poster when it is created (for tests). 0 (unset): 2^30.
    "PRIMUS_TURBO_ZERO_SEQ_RESTART": env_non_negative_int("PRIMUS_TURBO_ZERO_SEQ_RESTART", 0),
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
    # ================== Flux ==================
    # "0" makes the Flux dgate epilogue accumulate without atomics. Unset and any other value
    # keep the atomic path. Read once, when the MXFP4 quant kernel module is imported.
    "PRIMUS_TURBO_DGATE_ACC_ATOMIC": lambda: os.getenv("PRIMUS_TURBO_DGATE_ACC_ATOMIC", "1") != "0",
    # ================== Flex attention ==================
    # Default flex attention backend when ``kernel_options`` has no BACKEND: TRITON (unset),
    # FLYDSL, or AUTO (FlyDSL when the call is supported, else Triton). Any case.
    "PRIMUS_TURBO_FLEX_ATTENTION_BACKEND": lambda: os.getenv(
        "PRIMUS_TURBO_FLEX_ATTENTION_BACKEND", "TRITON"
    ).upper(),
    # Whether the Triton flex kernels autotune over their config tables and the first call per
    # mask and shape times the candidate paths: on unless set to something other than 1 / true /
    # yes / on. The test conftest sets it to 0. Read when the Triton flex kernels are imported.
    "PRIMUS_TURBO_FLEX_ATTENTION_AUTOTUNE": lambda: (
        os.getenv("PRIMUS_TURBO_FLEX_ATTENTION_AUTOTUNE", "1").lower() in ("1", "true", "yes", "on")
    ),
    # JSON of one Triton forward config (block sizes, waves_per_eu, num_stages, num_warps) that
    # replaces the flex forward's table when autotuning is off. Read at import, like the above.
    "PRIMUS_TURBO_FLEX_ATTENTION_FWD_CONFIG_JSON": lambda: os.getenv(
        "PRIMUS_TURBO_FLEX_ATTENTION_FWD_CONFIG_JSON"
    ),
    # Flex attention (Triton) debug level: 0 off, 1 shapes / stats / kernel parameters and the
    # autotune results, 2 also the Triton interpreter's in-kernel prints. Read at import.
    "PRIMUS_TURBO_FLEX_ATTENTION_DEBUG": lambda: int(os.getenv("PRIMUS_TURBO_FLEX_ATTENTION_DEBUG", "0")),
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
