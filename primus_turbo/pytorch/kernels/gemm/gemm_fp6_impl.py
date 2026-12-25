###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 (E2M3) GEMM on packed operands: ``out[M, N] = A[M, K] @ B[N, K].T``.

The signature differs from ``gemm_fp4_impl`` because both operands are opaque 1-D byte buffers packed by the
MXFP6 packers (see ``quantization_fp6_impl``):

- M, N and K are passed explicitly. A buffer does not carry them, and a wrong value would make
  the GEMM read at the wrong strides, so ``_validate_blobs`` checks every buffer's size against
  them before launch.
- There is no transpose option: each buffer already fixes its contraction axis when it is
  packed, so the caller picks the row or column pack per operand and this always computes
  ``A @ B.T``.

Operand layouts (``layout``), each the pack layout of (a, b) in ``MXFP6_GEMM_LAYOUTS``:

- ``"aiter"``: AITER's packed A6W6 blob (``"aiter"`` packs).
- ``"tilescale"``: the tilescale layout (``a`` packed as ``"ts_a"``, ``b`` as ``"ts_b"``), M, N and K multiples
  of 256.
- ``"fp4"``: the same GEMM in MXFP4 (A4W4) on MXFP4 directions of the MXFP6 packers, see below.

Which layout a GEMM's operands are packed in is planned before packing (``mxfp6_gemm_layout``,
``mxfp6_linear_plan``; ``Float6QuantConfig.operand_layout``), from the backend the dispatcher resolves for the GEMM
(``GEMMFP6KernelDispatcher.resolve`` on AITER's layout, ``mxfp6_resolved_backend``): each pack is written once in the
layout its GEMM reads, and the tilescale layout, which only FLYDSL_HYBRID reads, is planned only where that backend
is the resolved one and takes the shape. A blob does not encode its layout, so the layout is an explicit argument
(``layout=``): it is in the tune key and every backend's ``can_handle`` checks it, as #536's ``b_k_blocked`` kwarg is
checked at the op level. The packers also record the pack layout as a Python attribute of each blob they return
(``quantization_fp6_impl.tag_mxfp6_pack``; MXFP6 packs are raw byte buffers, not ``QuantizedTensor`` s) and
``can_handle`` checks that too (``_pack_tags_ok``), which catches an A/B role swap or a ``layout`` that does not match
the packs: operands packed for another layout make dispatch raise (an explicit choice) or skip the backend, never
misread the bytes. The attribute is an eager-only extra that fails open: it is lost on a view, slice, clone or copy and
never exists under torch.compile, and a blob without it is judged by its size alone.

Backends (hipBLASLt has no MXFP6 entry point), the usual dispatcher order (an explicit choice, autotune, the
default, then a warned fallback; an error under ``PRIMUS_TURBO_STRICT_DISPATCH``):

- ``FLYDSL`` (default): the native FlyDSL A6W6 GEMM (``gemm_mxfp6_native_kernel``; no inline assembly), AITER's layout
  only. On its first call of a shape it builds and times every candidate tile walk (on a scratch copy of the output):
  run each shape once eagerly before capturing a CUDA graph.
- ``FLYDSL_HYBRID`` (opt-in): FlyDSL kernels whose hot loop is one generated inline-asm block. On AITER's layout the
  ``gemm_mxfp6_hybrid_kernel`` aiter entry (K padded to 128 a multiple of 256, 16-byte aligned buffers); on the
  tilescale layout the tilescale kernels where their table serves the shape and the same GEMM's ``kblk`` entry
  elsewhere, chosen by FlyDSL kernel-level autotune (``primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_op``). It compiles
  once per new (M, N, K) on AITER's layout and for ``kblk``, once per K class for the tilescale kernels: run each shape
  once eagerly before capturing a CUDA graph. It runs only when the MXFP6 setting names it (``_fp6_hybrid_opted_in``):
  pinned (``set_gemm_backend`` / ``PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid``), made the default of a config
  (``Float6QuantConfig.default_backend``: soft, it falls back through the dispatcher where it cannot take a call) or
  raced by an MXFP6 autotune request (``fp6:autotune``). ``PRIMUS_TURBO_AUTO_TUNE=1`` alone is not an opt-in: it tunes
  the native FLYDSL kernel on AITER's layout. There is no CI on gfx950 for it yet: it is not the default until it
  has run in training.
- ``AITER``: AITER's ``gemm_a6w6`` / ``gemm_a6w6_asm``, AITER's layout only.

Both FlyDSL backends on either layout return the same bits for the same codes and scales, and AITER the same bits
without a bias. Autotune (``PRIMUS_TURBO_AUTO_TUNE=1`` or ``fp6:autotune``) times the native FLYDSL kernel, and, where
the setting opted into the hybrid, races the two FlyDSL backends, which are bit-identical: on AITER's layout, where
both read the operands, and, to plan the layout, FLYDSL_HYBRID on the tilescale layout (which only it reads) against
the native kernel on AITER's layout, so each candidate is timed on the kernel that would run
(``_hybrid_on_tilescale_wins``). FLYDSL_HYBRID and AITER are registered with ``autotune=False`` (as the MXFP4 GEMM
registers AITER): AITER runs when it is chosen explicitly or as the warned fallback, so the tuned result has the bits
of the untuned one with a bias too, and the hybrid joins a race only for an opted-in call
(``GEMMFP6KernelDispatcher._tune_candidates``). ``Float6QuantConfig.default_backend`` makes ``gemm_fp6`` try another
backend first.

An optional ``bias[N]`` goes into the store epilogue: both FlyDSL backends' always, AITER's when the
installed aiter has one (a ``bias`` parameter on ``gemm_a6w6`` / ``gemm_a6w6_asm``) and
otherwise as a separate elementwise pass. Callers pass a bias unconditionally and never branch
on the aiter version. Both FlyDSL epilogues add in fp32 and round once and agree bit for bit; the separate pass rounds
twice and may differ from them by one bf16 step. That an aiter's own bias epilogue equals them bit for bit has not been
checked (the pinned images have none), so only the bias-free results are promised equal across all three backends.

``layout="fp4"`` is the same GEMM in MXFP4 (A4W4): operands an MXFP6 packer wrote as MXFP4 directions (``a`` as
``"fp4_a"``, ``b`` as ``"fp4_b"``, see ``quantization_fp6_impl``) -- for example a backward GEMM whose forward ran
MXFP6, with its operands taken from the same dual packs. M, N and K multiples of 256
(``mxfp6_fp4_gemm_supported``). It runs through Turbo's MXFP4 GEMM dispatcher (``GEMMFP4KernelDispatcher``) with
``preshuffled=True``: the scale slabs are FlyDSL's packed layout for the 256 x 256 tile, so the FLYDSL MXFP4 backend
reads them as they are (no repack per call) where it tiles the shape that way. These GEMMs launch with the
contention-aware N tile (``allow_narrow_n_tile=False``, the launch ``Float4QuantConfig.use_contention_aware_launch``
asks for): a backward GEMM runs alongside its gradient reduce-scatter, and the packers write the 256-wide tile that
launch always takes. No backend takes a shape it would tile otherwise; ``mxfp6_linear_plan`` raises
``ValueError`` for such a backward GEMM (``_backward_precision``), in forward and before any pack is made, so
``gemm_fp6`` never reaches a ``layout="fp4"`` GEMM no backend can run. It does not run that GEMM in MXFP6
instead: a precision change is not a backend fallback (the warned fallbacks above swap a kernel at the same
precision), so it is the caller's choice (``E2M3`` for that backward GEMM). An MXFP4 GEMM backend set
explicitly to anything but FLYDSL (``PRIMUS_TURBO_GEMM_BACKEND=fp4:hipblaslt``, ``fp4:aiter``, or
``set_gemm_backend(..., PrecisionType.FP4)``) cannot read these operands: planning an ``E2M1_X2`` backward
GEMM, and a direct ``layout="fp4"`` call, raise ``ValueError`` naming the setting (no silent fallback). It has
no bias epilogue, so a bias is added in a second pass.
"""

import collections
import enum
import functools
import inspect
import operator
import statistics
from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import torch

from primus_turbo.common.aiter_utils import get_aiter

# The stock module, not the selector: FLUX_* settings must not swap a Flux fork or the P3 backend under the MXFP6 paths.
from primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock import (
    gemm_mxfp4_prepacked_out,
    mxfp4_packed_scale_tile,
)
from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_kernel import (
    gemm_mxfp6_aiter_launch,
    gemm_mxfp6_check_shape,
    gemm_mxfp6_hybrid_flydsl_kernel,
)
from primus_turbo.flydsl.gemm.gemm_mxfp6_native_kernel import (
    gemm_mxfp6_native_flydsl_kernel,
)
from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_op import (
    gemm_mxfp6_tilescale_flydsl_kernel,
    kblk_takes,
)
from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    BackendChoice,
    BackendEntry,
    BackendType,
    DispatchSource,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
    TuneCache,
    _record_dispatch,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_K_TILE_SIZE,
    MXFP6_OPERAND_LAYOUTS,
    MXFP6_TILE_SIZE,
    Float6QuantConfig,
    Format,
    ScalingGranularity,
    float4_e2m1fn_x2,
    mxfp6_fprop_is_a6w4,
)
from primus_turbo.pytorch.core.tilescale import ts_b_ilv
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock import (
    GEMMFP4FlyDSLBackend,
    GEMMFP4KernelDispatcher,
)
from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_utils import tilescale_kernel_for
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    mxfp6_pack_layout,
    mxfp6_pack_sizes,
    tag_mxfp6_pack,
)

__all__ = [
    "GEMMFP6AITERBackend",
    "GEMMFP6FlydslBackend",
    "GEMMFP6FlydslHybridBackend",
    "GEMMFP6KernelDispatcher",
    "MXFP6PlanReport",
    "MXFP6PlanRow",
    "MXFP6_GEMM_LAYOUTS",
    "Mxfp6Plan",
    "gemm_fp6_impl",
    "gemm_fp6_out_impl",
    "mxfp6_hybrid_reads_tilescale",
    "mxfp6_a6w4_plan",
    "mxfp6_fp4_gemm_supported",
    "mxfp6_gemm_layout",
    "mxfp6_linear_plan",
    "mxfp6_pack_role",
    "mxfp6_resolved_backend",
    "mxfp6_shared_pack_layout",
    "mxfp6_tilescale_supported",
]

# Operand layouts gemm_fp6_impl takes, and the pack layout of (a, b) for each.
MXFP6_GEMM_LAYOUTS = {"aiter": ("aiter", "aiter"), "tilescale": ("ts_a", "ts_b"), "fp4": ("fp4_a", "fp4_b")}


def _pack_tags_mismatch(a, a_scale, b, b_scale, layout: str) -> Optional[str]:
    """What is wrong with the pack tags of a GEMM's operands in ``layout``, or None. A blob a packer tagged
    (``quantization_fp6_impl.tag_mxfp6_pack``) must carry the pack layout its role (A or B) has in ``layout``; a blob
    with no tag (built by a caller, or through a compiled region) is judged by its size alone."""
    roles = MXFP6_GEMM_LAYOUTS.get(layout)
    if roles is None:
        return f"layout {layout!r} is not one of {sorted(MXFP6_GEMM_LAYOUTS)}"
    for name, blob, role in (
        ("a", a, roles[0]),
        ("a_scale", a_scale, roles[0]),
        ("b", b, roles[1]),
        ("b_scale", b_scale, roles[1]),
    ):
        tag = mxfp6_pack_layout(blob)
        if tag is not None and tag != role:
            return f"operand {name} is packed as {tag!r}, but layout {layout!r} reads {role!r} there"
    return None


def _pack_tags_ok(a, a_scale, b, b_scale, layout: str) -> bool:
    """``_pack_tags_mismatch`` is None: the check every MXFP6 backend's ``can_handle`` makes first, so operands packed
    for another layout make the dispatcher raise (a pin) or skip the backend instead of misreading them."""
    return _pack_tags_mismatch(a, a_scale, b, b_scale, layout) is None


def mxfp6_fp4_gemm_supported(m: int, n: int, k: int) -> bool:
    """Whether ``layout="fp4"`` serves ``[m, n] = A[m, k] @ B[n, k]^T``: M, N and K multiples of 256 (the packers'
    tilescale layout and the A4W4 GEMMs' 256 x 256 tile), the output below 2 GiB and every operand below 4 GiB.
    Plain arithmetic, safe inside compiled regions."""
    if m <= 0 or n <= 0 or k <= 0 or m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_TILE_SIZE:
        return False
    return m * n * 2 < 1 << 31 and max(m, n) * k // 2 < 1 << 32


def mxfp6_tilescale_supported(m: int, n: int, k: int, bias: bool = False) -> bool:
    """Whether a tilescale A6W6 kernel serves ``[m, n] = A[m, k] @ B[n, k]^T``: plain arithmetic on the
    shipped kernel table, safe inside compiled regions. The kernels address each operand and the output
    through a 32-bit byte range, so a GEMM with any of them at 4 GiB or more is not served."""
    return _ts_kcls_of(m, n, k, bool(bias)) is not None


def _ts_kcls_of(m: int, n: int, k: int, bias: bool) -> Optional[int]:
    """The K class of the tilescale A6W6 kernel that serves this GEMM, or None."""
    if max(m * n * 2, m * k * 3 // 4, n * k * 3 // 4) >= 1 << 32:
        return None
    kern = tilescale_kernel_for(m, n, k, bias=bias)
    return None if kern is None else kern.kcls


def mxfp6_hybrid_reads_tilescale(m: int, n: int, k: int, bias: bool = False) -> bool:
    """Whether the FLYDSL_HYBRID backend runs ``[m, n] = A[m, k] @ B[n, k]^T`` on tilescale operands: a tilescale
    kernel serves it, or the MXFP6 GEMM's ``kblk`` entry takes it (M, N and K multiples of 256, row-chunked past
    2 GiB of output). Plain arithmetic."""
    return _ts_kcls_of(m, n, k, bool(bias)) is not None or kblk_takes(m, n, k)


# The same answers, cached for the per-call dispatch (the plan above stays plain: torch.compile traces it).
_ts_kcls = functools.lru_cache(maxsize=4096)(_ts_kcls_of)
_hybrid_reads_ts = functools.lru_cache(maxsize=4096)(mxfp6_hybrid_reads_tilescale)


# ── the layout plan ──────────────────────────────────────────────────────────────────────────────────────────

# The off-table rule of ``operand_layout="auto"``, in one place: whether a GEMM the tilescale kernels do not serve
# (K not a multiple of 512, K below its class minimum, a buffer of 4 GiB or more) still packs the tilescale layout
# and runs the MXFP6 GEMM's ``kblk`` entry, or packs AITER's blob for the aiter entry. ``kblk`` gives the aiter
# entry's bits and was as fast or faster than it on every such shape measured, so it is on.
_AUTO_TILESCALE_OFF_TABLE = True


def _auto_tilescale(m: int, n: int, k: int, bias: bool) -> bool:
    if _ts_kcls_of(m, n, k, bias) is not None:
        return True
    return _AUTO_TILESCALE_OFF_TABLE and kblk_takes(m, n, k)


_HYBRID_VALUE = BackendType.FLYDSL_HYBRID.value


def _fp6_hybrid_opted_in(default_backend=None) -> bool:
    """Whether the MXFP6 setting in force names FLYDSL_HYBRID: the one rule of its opt-in. The hybrid is raced in an
    autotune (the dispatcher's ``tune`` and the layout plan's race) and gets the tilescale layout planned for it only
    for a call that opted in, that is when FLYDSL_HYBRID is pinned (``set_gemm_backend(BackendType.FLYDSL_HYBRID,
    PrecisionType.FP6)``, ``PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid``); or, with no pin (a pin to another backend
    decides alone), the MXFP6 slot asks for autotune (``fp6:autotune``,
    ``set_gemm_backend(auto_tune=True, precision=PrecisionType.FP6)``); or ``default_backend``
    (``Float6QuantConfig.default_backend``: a ``BackendType`` or its value, None for none) is FLYDSL_HYBRID. The
    process-wide ``PRIMUS_TURBO_AUTO_TUNE=1`` alone is not an opt-in: it leaves the native FLYDSL kernel on AITER's
    layout, as it did before the hybrid existed.

    Plain Python on the setting (the reads ``_plan_resolve`` makes), so ``torch.compile`` guards it."""
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP6)
    if choice is not None and choice.backend is not None:
        return choice.backend.value == _HYBRID_VALUE
    if choice is not None and choice.auto_tune:
        return True
    if default_backend is None:
        return False
    value = default_backend.value if isinstance(default_backend, BackendType) else int(default_backend)
    return value == _HYBRID_VALUE


def _opt_in_kwargs(opted_in: bool) -> dict:
    """The dispatcher keyword of an opted-in call (``GEMMFP6KernelDispatcher._tune_candidates`` reads it): present only
    when the call opted in, so the other calls' arguments, tune keys and messages are the ones they always had."""
    return {"hybrid_opt_in": True} if opted_in else {}


# ``resolve`` asks the dispatcher which backend a GEMM runs on, before the operands exist: the layout a pack is written
# in decides which backends can read it, so asking after the packing only confirms a choice already made (the same
# plan-time question ``resolve_fp4_backend`` asks for the MXFP4 GEMM). Cached per (shape, device, the backend setting,
# autotune, the default): the answer cannot change between two calls with those arguments, and a race is not cheap.
# A least-recently-used cache of at most ``_PLAN_CACHE_SIZE`` entries (as ``_ts_kcls``): a workload with a variable M
# would otherwise add an entry per new shape. Two threads planning one shape both compute it (the answer is the same),
# and the cache never raises on a concurrent evict: reads and evictions use ``dict.pop(key, None)`` /
# ``popitem`` guarded against an empty or changed dict, never a ``get`` followed by a ``move_to_end`` of a key that may
# be gone. The plan is per process and per rank: each rank races on its own (the GEMM bits are the same on either
# layout, so ranks that plan different layouts still return the same results; ``mxfp6_cat_supported`` never asks a
# race, see there).
_PLAN_CACHE_SIZE = 4096
_PLAN_BACKEND: "collections.OrderedDict[tuple, Tuple[int, bool, str]]" = collections.OrderedDict()


def clear_mxfp6_plan_cache() -> None:
    """Forget every planned backend (``mxfp6_gemm_layout`` re-resolves the next call): for tests and for a process that
    changes a setting the plan's key does not carry. ``AutoKernelDispatcher.clear_all_caches()`` calls it too (the
    MXFP6 dispatcher's tune cache clears it), so a re-tune does not keep the old layout."""
    _PLAN_BACKEND.clear()


def _plan_cache_get(key: tuple) -> Optional[Tuple[int, bool, str]]:
    # pop + reinsert is the recency update; a concurrent evict between the two only costs a recompute
    hit = _PLAN_BACKEND.pop(key, None)
    if hit is not None:
        _PLAN_BACKEND[key] = hit
    return hit


def _plan_cache_put(key: tuple, value: Tuple[int, bool, str]) -> Tuple[int, bool, str]:
    _PLAN_BACKEND.pop(key, None)
    _PLAN_BACKEND[key] = value
    while len(_PLAN_BACKEND) > _PLAN_CACHE_SIZE:
        try:
            _PLAN_BACKEND.popitem(last=False)
        except KeyError:  # another thread emptied it
            break
    return value


def _plan_device(device) -> torch.device:
    if device is not None:
        return torch.device(device)
    return (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )


def _plan_kwargs(m: int, n: int, k: int, bias: bool, layout: str, device: torch.device) -> dict:
    """The dispatcher's keyword arguments for an ``[m, n, k]`` GEMM in ``layout`` on operands that exist only as their
    sizes (uninitialised, tagged as the packers tag them): what ``resolve`` and ``can_handle`` read is shape, dtype,
    device and alignment, and a race times its candidates on them as on the call's own."""
    a_role, b_role = MXFP6_GEMM_LAYOUTS[layout]
    blobs = []
    for rows, role in ((m, a_role), (n, b_role)):
        pair = tuple(
            torch.empty(size, dtype=torch.uint8, device=device) for size in mxfp6_pack_sizes(rows, k, role)
        )
        tag_mxfp6_pack(role, *pair)
        blobs += pair
    a, a_scale, b, b_scale = blobs
    bias_t = torch.empty(n, dtype=torch.bfloat16, device=device) if bias else None
    return dict(
        a=a, a_scale=a_scale, b=b, b_scale=b_scale, m=m, n=n, k=k, out_dtype=torch.bfloat16,
        granularity=ScalingGranularity.MX_BLOCKWISE, bias=bias_t, layout=layout,
    )  # fmt: skip


def _hybrid_on_tilescale_wins(m: int, n: int, k: int, bias: bool, device: torch.device) -> bool:
    """The autotune race of the plan: FLYDSL_HYBRID on the tilescale layout, where the GEMM would run it, against the
    native FLYDSL kernel on AITER's layout, which is what runs when the hybrid does not win. The two give the same
    bits (the hybrid on tilescale packs returns AITER-layout bits), so the dispatcher's rule for autotune allows the
    race, and each runs the kernel its operands select: a race on the hybrid's aiter entry would ratify a tilescale
    kernel that was never timed. Timed as ``AutoKernelDispatcher.tune`` does (interleaved forward and back, the median,
    a candidate that raises loses), on uninitialised operands of the GEMM's sizes and one shared output buffer, all
    freed on return (the caching allocator keeps the blocks)."""
    cls = GEMMFP6KernelDispatcher
    ts_kwargs = _plan_kwargs(m, n, k, bias, "tilescale", device)
    aiter_kwargs = _plan_kwargs(m, n, k, bias, "aiter", device)
    if not (
        GEMMFP6FlydslHybridBackend.can_handle(**ts_kwargs) and GEMMFP6FlydslBackend.can_handle(**aiter_kwargs)
    ):
        return False
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    ts_kwargs["out"] = aiter_kwargs["out"] = out
    candidates = ((GEMMFP6FlydslBackend, aiter_kwargs), (GEMMFP6FlydslHybridBackend, ts_kwargs))
    samples = {impl: [] for impl, _ in candidates}

    def _time(impl, kwargs) -> float:
        torch.cuda.synchronize()
        try:
            return cls.profile(impl, **kwargs)
        except Exception:  # noqa: BLE001 -- a backend that cannot run is not a candidate
            return float("inf")
        finally:
            torch.cuda.synchronize()

    for _ in range(cls._tune_rounds):
        for impl, kwargs in candidates:
            samples[impl].append(_time(impl, kwargs))
        for impl, kwargs in reversed(candidates):
            samples[impl].append(_time(impl, kwargs))
    if max(samples[GEMMFP6FlydslHybridBackend]) == float("inf"):
        return False
    # a tie goes to the native kernel, the default (``tune`` keeps the first of equals, and FLYDSL is registered first)
    return statistics.median(samples[GEMMFP6FlydslHybridBackend]) < statistics.median(
        samples[GEMMFP6FlydslBackend]
    )


@torch._dynamo.assume_constant_result
def _plan_resolve_const(
    m: int,
    n: int,
    k: int,
    bias: bool,
    default: int,
    user: int,
    tune: bool,
    auto_tune_on: bool,
    hybrid_opt_in: bool,
    device,
) -> Tuple[int, bool, str]:
    """``(backend value, takes_tilescale, backend name)`` of the plan: the backend ``GEMMFP6KernelDispatcher.resolve``
    picks for the GEMM on AITER's layout, which every backend reads (a user choice ``user``, then autotune -- the
    FLYDSL / FLYDSL_HYBRID race, where the two are bit-identical --, then ``default``, then the warned fallback;
    ``PRIMUS_TURBO_STRICT_DISPATCH`` applies; BackendType values, 0 for none), and whether FLYDSL_HYBRID would take the
    same GEMM on tilescale operands. Neither is recorded in ``dispatch_report()``: the GEMM's own dispatch is.

    Under autotune (``tune``: the op's request, ``auto_tune_on``: the process-wide switch; neither applies while a
    CUDA graph is captured or when a backend is chosen explicitly) where the hybrid could take the GEMM on tilescale
    operands, and only if the setting opted into the hybrid (``hybrid_opt_in``, ``_fp6_hybrid_opted_in``), the layout is
    decided by one race, of what would run: FLYDSL_HYBRID on the tilescale layout against the native FLYDSL kernel on
    AITER's layout (``_hybrid_on_tilescale_wins``). The hybrid wins: tilescale. It loses: AITER's layout, where
    ``resolve``'s own race (native against the hybrid's aiter entry, the latter only for an opted-in call) names the
    backend the GEMM's dispatch will pick again from the same timings. Without the opt-in neither race times the hybrid.

    Run eagerly even under ``torch.compile`` (``assume_constant_result``: the answer is a constant of the traced graph,
    whose arguments carry the settings the caller read -- the backend choice, ``tune``, ``auto_tune_on`` and
    ``hybrid_opt_in`` -- so a changed setting recompiles). ``PRIMUS_TURBO_STRICT_DISPATCH`` is read inside (by the
    dispatcher's fallback): a plan that succeeded is a plan with no fallback in it, so turning the variable on later
    at most keeps a valid plan, and a plan that needed the fallback raised and was not cached."""
    default_backend = BackendType(default) if default else _DEFAULT_BACKEND.backend
    user_backend = BackendType(user) if user else None
    device = _plan_device(device)
    capturing = GEMMFP6KernelDispatcher._is_graph_capturing()
    autotuned = user_backend is None and (tune or auto_tune_on) and not capturing
    key = (m, n, k, bias, str(device), user, tune, auto_tune_on, capturing, default_backend.value)
    hit = _plan_cache_get(key)
    if hit is not None:
        return hit
    if (
        autotuned
        and hybrid_opt_in
        and mxfp6_hybrid_reads_tilescale(m, n, k, bias)
        and _hybrid_on_tilescale_wins(m, n, k, bias, device)
    ):
        return _plan_cache_put(key, (BackendType.FLYDSL_HYBRID.value, True, BackendType.FLYDSL_HYBRID.name))
    backend = GEMMFP6KernelDispatcher.resolve(
        default_backend,
        user_backend,
        auto_tune=tune,
        record=False,
        **_opt_in_kwargs(hybrid_opt_in),
        **_plan_kwargs(m, n, k, bias, "aiter", device),
    )
    # Tilescale operands only where the hybrid is the resolved backend and nothing raced it on them: an autotuned
    # plan that reaches here lost (or could not run) that race, and its AITER-layout resolve is the timed answer.
    takes_ts = (
        not autotuned
        and backend == BackendType.FLYDSL_HYBRID
        and mxfp6_hybrid_reads_tilescale(m, n, k, bias)
        and GEMMFP6FlydslHybridBackend.can_handle(**_plan_kwargs(m, n, k, bias, "tilescale", device))
    )
    return _plan_cache_put(key, (backend.value, takes_ts, backend.name))


def _plan_resolve(m: int, n: int, k: int, bias: bool, default_backend, device) -> Tuple[int, bool, str]:
    """``_plan_resolve_const`` for the setting in force: the MXFP6 backend choice and the autotune switch are read here
    (plain Python, so ``torch.compile`` guards them), everything else in the constant."""
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP6)
    user = 0 if choice is None or choice.backend is None else choice.backend.value
    tune = choice is not None and choice.auto_tune
    if default_backend is None:
        default = 0
    elif isinstance(default_backend, BackendType):
        default = default_backend.value
    else:
        default = int(default_backend)
    # operator.index: a symbolic dimension (automatic dynamic shapes) is specialised to its value, as the shape rules'
    # branches already did, so the constant's arguments are plain ints
    return _plan_resolve_const(
        operator.index(m),
        operator.index(n),
        operator.index(k),
        bias,
        default,
        user,
        tune,
        GlobalBackendManager.auto_tune_enabled(),
        _fp6_hybrid_opted_in(default_backend),
        device,
    )


def mxfp6_resolved_backend(m: int, n: int, k: int, *, bias: bool = False, default_backend=None, device=None):
    """The backend the MXFP6 dispatcher picks for ``[m, n] = A[m, k] @ B[n, k]^T`` (``_plan_resolve_const``), as a
    ``BackendType``: the answer the operand layout is planned from. ``default_backend``: a ``BackendType`` (or its
    value), ``Float6QuantConfig.default_backend``; ``None`` is the built-in default, FLYDSL."""
    return BackendType(_plan_resolve(m, n, k, bool(bias), default_backend, device)[0])


def mxfp6_gemm_layout(
    m: int,
    n: int,
    k: int,
    *,
    bias: bool = False,
    operand_layout: str = "auto",
    precision: str = "fp6",
    default_backend=None,
    device=None,
) -> str:
    """The layout of the GEMM ``out[m, n] = A[m, k] @ B[n, k]^T`` (``gemm_fp6_impl``'s ``layout``), planned before the
    operands are packed from the backend the dispatcher resolves for it.

    1. ``precision="fp4"``: ``"fp4"`` (MXFP4 directions); raises where ``mxfp6_fp4_gemm_supported`` is false.
    2. ``operand_layout="aiter"``: AITER's layout, which every backend reads.
    3. ``operand_layout="auto"`` / ``"tilescale"``: the dispatcher's backend for the GEMM is resolved first
       (``mxfp6_resolved_backend``: a pinned backend, autotune, ``default_backend``, the built-in default FLYDSL, the
       warned fallback). Only the FLYDSL_HYBRID backend reads the tilescale layout, so the layout is ``"tilescale"``
       where that backend is the resolved one and takes the GEMM on it (a tilescale kernel serves the GEMM, or ``kblk``
       does: ``_AUTO_TILESCALE_OFF_TABLE``), else ``"aiter"``. ``"tilescale"`` raises where it cannot be that layout:
       no hybrid kernel reads the shape, or another backend is the resolved one.

    FLYDSL_HYBRID is opt-in: it is planned for, and raced in an autotune, only where the MXFP6 setting names it
    (``_fp6_hybrid_opted_in``): ``set_gemm_backend(BackendType.FLYDSL_HYBRID, PrecisionType.FP6)`` /
    ``PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid`` (a pin), ``default_backend=BackendType.FLYDSL_HYBRID``
    (``Float6QuantConfig.default_backend``, a default that falls back through the dispatcher), or an autotune request
    for MXFP6 (``fp6:autotune``); the process-wide ``PRIMUS_TURBO_AUTO_TUNE=1`` alone is not one. Without the opt-in the
    layout of ``"auto"`` is AITER's, answered without a resolve: nothing is allocated and the plan cache gets no entry.
    A layout is planned for the call that will use it, so a GEMM the hybrid cannot take is never packed in the one
    layout only it reads.

    Where the opt-in resolves, this reads the backend setting and may allocate (uninitialised, then freed) the GEMM's
    operand sizes once per shape and setting: about 30-40 MB per operand blob at Flux shapes, one set per layout, and
    under autotune the race adds one ``M x N`` bf16 output (about 400 MB at 16384 x 12288) -- freed on return, but the
    caching allocator keeps the blocks. The answers are kept in a bounded least-recently-used cache. Warm each shape
    up eagerly before capturing a CUDA graph: the race is skipped under capture, and so is the allocation's cost.
    Under ``torch.compile`` the resolution runs eagerly at trace time and its answer is a constant of the graph (the
    backend setting and the autotune switch are read in the traced code and guarded, so changing them recompiles).

    The plan does not model ``out``: a GEMM planned as tilescale and written into a buffer that is not 16-byte aligned
    (e.g. a ``main_grad`` slice at an odd offset) is refused by FLYDSL_HYBRID's ``can_handle``, and no other backend
    reads the tilescale layout, so it raises. Keep the output buffers 16-byte aligned (the framework's
    gradient buffers are)."""
    if precision == "fp4":
        if not mxfp6_fp4_gemm_supported(m, n, k):
            raise ValueError(
                f"no MXFP4 GEMM for the {m}x{n}x{k} GEMM (M, N, K multiples of {MXFP6_TILE_SIZE}, output below 2 GiB)"
            )
        return "fp4"
    if precision != "fp6":
        raise ValueError(f"MXFP6 GEMM precision must be 'fp6' or 'fp4', got {precision!r}")
    if operand_layout not in MXFP6_OPERAND_LAYOUTS:
        raise ValueError(
            f"MXFP6 operand_layout must be one of {MXFP6_OPERAND_LAYOUTS}, got {operand_layout!r}"
        )
    if operand_layout == "aiter":
        return "aiter"
    if operand_layout == "tilescale" and not mxfp6_hybrid_reads_tilescale(m, n, k, bool(bias)):
        raise ValueError(
            f"no MXFP6 kernel reads tilescale operands for the {m}x{n}x{k} GEMM: M, N and K must be multiples "
            f"of {MXFP6_TILE_SIZE} and the output and operands within the kernels' range"
        )
    # Nothing opted into the hybrid, so the native FLYDSL kernel runs on AITER's layout whatever the dispatcher would
    # resolve: answered here, before the resolve allocates operand blobs of the GEMM's size to ask ``can_handle``.
    if operand_layout == "auto" and not (
        _auto_tilescale(m, n, k, bool(bias)) and _fp6_hybrid_opted_in(default_backend)
    ):
        return "aiter"
    _, takes_tilescale, backend_name = _plan_resolve(m, n, k, bool(bias), default_backend, device)
    if takes_tilescale:
        return "tilescale"
    if operand_layout == "tilescale":
        raise ValueError(
            "MXFP6 operand_layout='tilescale' needs the FLYDSL_HYBRID backend (the tilescale layout's only reader) to "
            f"run the {m}x{n}x{k} GEMM, but the MXFP6 GEMM backend resolves to {backend_name}: select "
            "FLYDSL_HYBRID (set_gemm_backend, PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid, or "
            "Float6QuantConfig.default_backend) and use a shape it takes"
        )
    return "aiter"


def mxfp6_pack_role(gemm_layout: str, is_a: bool) -> str:
    """The pack layout (``quantization_fp6_impl``) of a GEMM's A (``is_a``) or B operand in ``gemm_layout``."""
    if gemm_layout not in MXFP6_GEMM_LAYOUTS:
        raise ValueError(
            f"MXFP6 GEMM layout must be one of {sorted(MXFP6_GEMM_LAYOUTS)}, got {gemm_layout!r}"
        )
    return MXFP6_GEMM_LAYOUTS[gemm_layout][0 if is_a else 1]


def mxfp6_shared_pack_layout(gemm_layouts: Sequence[str], is_a: bool) -> Optional[str]:
    """The pack layout one pack read by several GEMMs (as each one's A, or each one's B operand) must have, or
    None when the GEMMs' layouts give it different ones (the pack cannot be shared)."""
    roles = {mxfp6_pack_role(g, is_a) for g in gemm_layouts}
    return roles.pop() if len(roles) == 1 else None


class Mxfp6Plan(NamedTuple):
    """The GEMM layouts of a linear's forward, dgrad and wgrad, and the pack layout of each of its six packs: a_k,
    b_k (forward), a_m, b_n (saved for backward), g_n, g_m (grad_out)."""

    fwd: str
    dgrad: str
    wgrad: str
    packs: Dict[str, str]


class MXFP6PlanReport:
    """Not a dispatcher: the key of the plan-time rows of ``dispatch_report()`` (``dispatcher`` ``"MXFP6PlanReport"``).
    ``mxfp6_a6w4_plan`` adds a row, with ``source`` ``default``, for each A6W4 forward it plans (the row's ``backend`` is
    ``MXFP6PlanRow.A6W4``, its shape the plan's ``(m, n, k)``). The A6W6 default adds nothing, so a default run's report
    is the one it always was. A row counts plans (one per trace under ``torch.compile``, one per call in eager mode), not
    GEMM calls.

    Why the A6W4 forward has a row at all: its GEMM is one fixed FlyDSL kernel inside the op, not a dispatched backend, so
    no dispatcher records it (the A6W6 forwards are recorded by their dispatcher, the A6W4 backward GEMMs by
    ``GEMMFP4KernelDispatcher``). The plan is the one host-side place that knows an A6W4 forward was set up, and a
    report that cannot show the recipe a run used would let a run that fell back to A6W6 look the same as one that did
    not. Under ``torch.compile`` the plan runs once per trace, in a function dynamo runs eagerly where
    ``torch.compiler.is_compiling()`` is true, which is why ``_record_dispatch`` takes ``at_trace_time``."""

    @classmethod
    def make_key(cls, **kwargs):
        return tuple(kwargs.values())


class MXFP6PlanRow(enum.Enum):
    """The ``backend`` column of the ``MXFP6PlanReport`` rows."""

    A6W4 = "a6w4"  # Float6QuantConfig.fprop_weight_format=E2M1_X2


@torch._dynamo.assume_constant_result
def _record_plan_row(row: str, source: str, m: int, n: int, k: int) -> bool:
    """Add a row to ``dispatch_report()`` (``MXFP6PlanReport``). Run eagerly even under ``torch.compile``
    (``assume_constant_result``, as ``_plan_resolve_const``): the plan is made at trace time, where ``_record_dispatch``
    records nothing unless it is told (``at_trace_time``) that this is such a function."""
    _record_dispatch(
        MXFP6PlanReport, MXFP6PlanRow[row], DispatchSource(source), dict(m=m, n=n, k=k), at_trace_time=True
    )
    return True


def mxfp6_a6w4_plan(m: int, n: int, k: int, *, config: Float6QuantConfig) -> None:
    """The plan of ``gemm_fp6``'s A6W4 forward (``config.fprop_weight_format == E2M1_X2``): there is no layout to plan
    (the A6W4 GEMMs read the one layout their packers write, see ``gemm_fp6_a6w4_impl``), so this re-checks the config
    (``mxfp6_fprop_is_a6w4``: a field set after the config was made is refused here, naming it) and adds the plan's row
    to ``dispatch_report()`` (``MXFP6PlanReport``, ``A6W4``, ``default``, the shape ``(m, n, k)``). ``ValueError``
    naming ``fprop_weight_format`` for a config of the A6W6 forward. An explicit MXFP6 backend setting other than FLYDSL
    raises as well, naming the backend (the A6W4 forward has no MXFP6 backend to dispatch), and so does one for MXFP4
    (``_check_fp4_backend``: the backward GEMMs run on FlyDSL only). Made once per call in eager mode, once per trace
    under ``torch.compile``."""
    if not mxfp6_fprop_is_a6w4(config):
        raise ValueError(
            "mxfp6_a6w4_plan plans the A6W4 forward, but the config's fprop_weight_format is "
            f"{config.fprop_weight_format} (A6W4 is fprop_weight_format=E2M1_X2)"
        )
    # The forward runs the FlyDSL A6W4 GEMM, which no MXFP6 backend setting selects, and the backward GEMMs pin FLYDSL
    # (``gemm_mxfp4_h16_bwd_impl._mxfp4_gemm``): an explicit setting that either would not honour is refused here, before
    # anything is packed, not ignored or overridden.
    fp6 = GlobalBackendManager.get_gemm_backend(PrecisionType.FP6)
    if fp6 is not None and fp6.backend is not None and fp6.backend != BackendType.FLYDSL:
        raise ValueError(
            f"the MXFP6 GEMM backend is set to {fp6.backend.name} (PRIMUS_TURBO_GEMM_BACKEND or set_gemm_backend), but "
            "the A6W4 forward (Float6QuantConfig fprop_weight_format=E2M1_X2) runs its own FlyDSL kernel and has no "
            f"MXFP6 backend to dispatch, so {fp6.backend.name} would be ignored: set the MXFP6 backend to FLYDSL or "
            "leave it unset"
        )
    _check_fp4_backend()
    # operator.index: a symbolic dimension is specialised to its value, as ``_plan_resolve`` does
    _record_plan_row("A6W4", "default", operator.index(m), operator.index(n), operator.index(k))


def mxfp6_linear_plan(
    m: int,
    n: int,
    k: int,
    *,
    trans_a: bool = False,
    trans_b: bool = True,
    bias: bool = False,
    config: Optional[Float6QuantConfig] = None,
    device=None,
) -> Mxfp6Plan:
    """The plan of ``out[M, N] = op(a) @ op(b) (+ bias)`` with autograd (``gemm_fp6``'s operand convention): the
    layout of each GEMM (``mxfp6_gemm_layout``, the bias on the forward only, ``config``'s ``dgrad_format`` /
    ``wgrad_format`` for the backward precision, ``_backward_precision``) and of each pack (its role in its GEMM).
    Made once in forward, so backward reads packs already in its layouts. Each GEMM's layout comes from the backend
    the dispatcher resolves for it (``mxfp6_gemm_layout``): with ``config.default_backend`` as its default.

    The config is re-checked here (``mxfp6_fprop_is_a6w4``: a field set after it was made is refused where it is used).
    There is no A6W4 forward in this plan: ``fprop_weight_format=E2M1_X2`` raises, naming the field, because ``gemm_fp6``,
    ``mlp_fp6`` and ``mlp_proj_fp6`` route it to their A6W4 ops before they plan (``mxfp6_a6w4_plan``) and nothing planned
    here can run it."""
    if config is not None and mxfp6_fprop_is_a6w4(config):
        raise ValueError(
            "mxfp6_linear_plan has no A6W4 forward: Float6QuantConfig fprop_weight_format=E2M1_X2 is the A6W4 recipe, "
            "which gemm_fp6, mlp_fp6 and mlp_proj_fp6 run on their own ops (mxfp6_a6w4_plan) and which the GEMMs planned "
            "here (gemm_fp6_impl) cannot run; use fprop_weight_format=E2M3 there"
        )
    policy = "auto" if config is None else config.operand_layout
    default_backend = None if config is None else config.default_backend
    plan_kw = dict(operand_layout=policy, default_backend=default_backend, device=device)
    fwd = mxfp6_gemm_layout(m, n, k, bias=bias, **plan_kw)
    dgrad_mnk = (k, m, n) if trans_a else (m, k, n)
    wgrad_mnk = (n, k, m) if trans_b else (k, n, m)
    dgrad_prec = _backward_precision(None if config is None else config.dgrad_format, dgrad_mnk, "dgrad")
    wgrad_prec = _backward_precision(None if config is None else config.wgrad_format, wgrad_mnk, "wgrad")
    dgrad = mxfp6_gemm_layout(*dgrad_mnk, precision=dgrad_prec, **plan_kw)
    wgrad = mxfp6_gemm_layout(*wgrad_mnk, precision=wgrad_prec, **plan_kw)
    packs = {
        "a_k": mxfp6_pack_role(fwd, True),
        "b_k": mxfp6_pack_role(fwd, False),
        "b_n": mxfp6_pack_role(dgrad, trans_a),  # dgrad's A when grad_a is computed transposed
        "g_n": mxfp6_pack_role(dgrad, not trans_a),
        "g_m": mxfp6_pack_role(wgrad, trans_b),  # wgrad's A when grad_b is [N, K]
        "a_m": mxfp6_pack_role(wgrad, not trans_b),
    }
    return Mxfp6Plan(fwd, dgrad, wgrad, packs)


def _backward_precision(fmt: Optional[Format], mnk: Tuple[int, int, int], role: str) -> str:
    """The precision a backward GEMM of ``mxfp6_linear_plan`` runs in: ``"fp4"`` for an ``E2M1_X2`` format, ``"fp6"``
    otherwise. ``role`` (``"dgrad"`` / ``"wgrad"``) only names the GEMM in an error.

    An ``E2M1_X2`` GEMM raises ``ValueError`` where the FlyDSL MXFP4 GEMM (the only reader of the packers' MXFP4
    directions) would tile the shape other than 256 x 256 (``_flydsl_reads_tilescale``): no backend can read the
    packers' operands there. It is never run in MXFP6 instead, with or without a warning: a precision change is not a
    backend fallback (a backend swap runs another kernel at the same precision, and warns or, under
    ``PRIMUS_TURBO_STRICT_DISPATCH=1``, raises, in ``backend.py``). The plan raises in forward, before any pack is
    made, not in backward after a forward that ran; the message names the GEMM and the two ways out (``E2M3`` for that
    backward GEMM, or a shape the FlyDSL MXFP4 GEMM tiles 256 x 256). A shape that fails ``mxfp6_fp4_gemm_supported``
    stays ``"fp4"`` and raises in ``mxfp6_gemm_layout`` as before. An explicit MXFP4 GEMM backend setting other than
    FLYDSL raises here as well (``_check_fp4_backend``).

    With today's tile rule (every ``layout="fp4"`` GEMM launches with ``allow_narrow_n_tile=False``) the narrow-tile
    branch cannot be reached for a shape ``mxfp6_fp4_gemm_supported`` accepts. It guards the rule that is spread over
    three modules (that launch option, FlyDSL's tile policy, the interleave of ``core.tilescale.ts_b_ilv``): a change
    in any of them raises in forward, with an action for the user, rather than failing in backward.

    Reads the FLYDSL MXFP4 GEMM's tile choice (host arithmetic on the shape, cached), so it may run inside compiled
    regions."""
    if fmt != Format.E2M1_X2:
        return "fp6"
    _check_fp4_backend()
    m, n, k = mnk
    if mxfp6_fp4_gemm_supported(m, n, k) and not _flydsl_reads_tilescale(m, n, k):
        field = f"{role}_format"
        raise ValueError(
            f"MXFP6 {role} GEMM {m}x{n}x{k} is set to MXFP4 (Float6QuantConfig.{field} = E2M1_X2), but the FlyDSL "
            f"MXFP4 GEMM reads the tile (block_m, block_n, b_ilv) = {_flydsl_packed_scale_tile(m, n, k)} here and the "
            f"packers wrote their MXFP4 operands for the tile {_fp4_packed_scale_tile(k)} (the 256 x 256 tilescale "
            "layout), so no backend can read them. Running it in MXFP6 instead would change the GEMM's precision. "
            f"Use E2M3 for this backward GEMM ({field} = Format.E2M3), or a shape the FlyDSL MXFP4 GEMM reads at "
            "the packers' tile."
        )
    return "fp4"


@functools.lru_cache(maxsize=None)
def aiter_has_a6w6_bias_epilogue(entry_point: str = "gemm_a6w6") -> bool:
    """Whether aiter's ``entry_point`` takes a ``bias`` for its store epilogue.

    Probed by parameter rather than by symbol or version: the entry point exists either way,
    only its signature changes. Cached (it cannot change within a process); tests that fake an
    aiter must ``cache_clear()``. Never raises.
    """
    try:
        fn = getattr(get_aiter(), entry_point, None)
        return fn is not None and "bias" in inspect.signature(fn).parameters
    except (ImportError, TypeError, ValueError):
        return False


def _check_bias(bias: Optional[torch.Tensor], n: int, device: torch.device) -> None:
    if bias is None:
        return
    if bias.ndim != 1 or bias.numel() != n:
        raise ValueError(f"MXFP6 GEMM bias must be a 1D tensor of length N={n}, got {tuple(bias.shape)}.")
    if bias.dtype != torch.bfloat16:
        raise TypeError(f"MXFP6 GEMM bias must be bf16 like the output, got {bias.dtype}.")
    if bias.device != device:
        raise ValueError(f"MXFP6 GEMM bias is on {bias.device}, operands on {device}.")
    if not bias.is_contiguous():
        raise ValueError("MXFP6 GEMM bias must be contiguous.")


def _blob_contract_ok(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
) -> bool:
    """The packed-operand contract every MXFP6 backend shares: AITER's A6W6 blobs for [M, K]
    and [N, K] on one gfx950 device, MX scaling, bf16 out, tile-multiple dimensions."""
    if m <= 0 or n <= 0 or k <= 0:
        return False
    operands = (a, a_scale, b, b_scale)
    if any(t.dtype != torch.uint8 or t.ndim != 1 or not t.is_contiguous() for t in operands):
        return False
    if len({t.device for t in operands}) != 1 or not is_gfx950_device(a.device):
        return False
    if granularity != ScalingGranularity.MX_BLOCKWISE:
        return False
    # The A6W6 GEMMs write bf16 only.
    if out_dtype != torch.bfloat16:
        return False
    if a.numel() != mxfp6_pack_sizes(m, k)[0] or a_scale.numel() != mxfp6_pack_sizes(m, k)[1]:
        return False
    if b.numel() != mxfp6_pack_sizes(n, k)[0] or b_scale.numel() != mxfp6_pack_sizes(n, k)[1]:
        return False
    # gemm_a6w6 pads internally and is correct on unaligned shapes; this rejects shapes that
    # would spend most of a tile on padding.
    return m % MXFP6_TILE_SIZE == 0 and n % MXFP6_TILE_SIZE == 0 and k % MXFP6_K_TILE_SIZE == 0


def _bias_out_ok(bias: Optional[torch.Tensor], out: Optional[torch.Tensor], m: int, n: int, device) -> bool:
    """A bias and an out buffer the op bodies accept (``_check_bias``, the out checks): bf16, ``[N]`` / ``[M, N]``,
    contiguous, on the operands' device."""
    if bias is not None and (
        bias.dtype != torch.bfloat16
        or bias.ndim != 1
        or bias.numel() != n
        or not bias.is_contiguous()
        or bias.device != device
    ):
        return False
    return out is None or (
        out.dtype == torch.bfloat16
        and out.ndim == 2
        and tuple(out.shape) == (m, n)
        and out.is_contiguous()
        and out.device == device
    )


def _aiter_gemm_out(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    k: int,
    bias: Optional[torch.Tensor],
    tuned_m: Optional[int] = None,
) -> None:
    """AITER into a caller-owned ``[M, N]`` buffer.

    The tuned kernel for this shape (for ``tuned_m`` rows when given: a row chunk of a larger
    GEMM runs that GEMM's kernel), as ``gemm_a6w6`` itself would pick it; aiter's own default
    when the shape is untuned. M and N are tile multiples, so the launch needs no padding and
    stores straight into ``out``; K is a 128 multiple, i.e. already the padded K.
    """
    aiter = get_aiter()
    m, n = out.shape
    m = tuned_m if tuned_m is not None else m
    config = aiter.get_GEMM_A6W6_config(m, n, k) if hasattr(aiter, "get_GEMM_A6W6_config") else None
    kernel_name = str(config["kernelName"]) if config is not None else None
    if bias is not None and aiter_has_a6w6_bias_epilogue("gemm_a6w6_asm"):
        aiter.gemm_a6w6_asm(a, b, a_scale, b_scale, out, k, kernel_name, bias=bias)
    else:
        aiter.gemm_a6w6_asm(a, b, a_scale, b_scale, out, k, kernel_name)
        if bias is not None:
            out.add_(bias)


# Both A6W6 kernels, AITER's and FlyDSL's, address their output with 32-bit buffer offsets, so
# one launch writes less than 2 GiB of it. AITER does not refuse a larger output: it leaves every
# byte past 2 GiB unwritten (a 98304 x 12288 bf16 output keeps its last 11% as whatever the
# allocator handed out). Both backends therefore compute such outputs in row chunks.
_MAX_OUT_BYTES = 1 << 31


def _chunk_rows(n: int) -> int:
    """The most output rows, a multiple of the 256-row tile, one A6W6 launch can write."""
    rows = (_MAX_OUT_BYTES - 1) // (n * 2)
    return rows // MXFP6_TILE_SIZE * MXFP6_TILE_SIZE


def _row_chunks(a: torch.Tensor, a_scale: torch.Tensor, m: int, n: int, k: int):
    """``(a, a_scale, m0, m1)`` per launch of a GEMM whose output reaches 2 GiB.

    A 256-row tile of the A blob and of its scales is a contiguous byte range, so a chunk of
    whole tiles is a slice of each; output rows do not depend on one another, so the chunks
    give the same bits as one launch would.
    """
    rows = _chunk_rows(n)
    tile_bytes, tile_scale_bytes = mxfp6_pack_sizes(MXFP6_TILE_SIZE, k)
    for m0 in range(0, m, rows):
        m1 = min(m, m0 + rows)
        t0, t1 = m0 // MXFP6_TILE_SIZE, m1 // MXFP6_TILE_SIZE  # M is a tile multiple
        yield (
            a[t0 * tile_bytes : t1 * tile_bytes],
            a_scale[t0 * tile_scale_bytes : t1 * tile_scale_bytes],
            m0,
            m1,
        )


def _launch_blobs_in_range(m: int, n: int, k: int) -> bool:
    """Whether every blob one A6W6 launch reads is below 2 GiB. The kernel addresses its operands with 32-bit
    buffer offsets as it does its output (and AITER's own packer refuses larger blobs), so it may read a larger
    blob wrong without an error. Every launch reads B and its scales whole, and A and its scales one row chunk
    (``_row_chunks``)."""
    rows = min(m, _chunk_rows(n))
    if rows <= 0:
        return False
    return max(*mxfp6_pack_sizes(rows, k), *mxfp6_pack_sizes(n, k)) < _MAX_OUT_BYTES


class GEMMFP6AITERBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {ScalingGranularity.MX_BLOCKWISE}
    SUPPORTED_OUT_DTYPES = {torch.bfloat16}

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        m: int,
        n: int,
        k: int,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        layout: str = "aiter",
        **kwargs,
    ) -> bool:
        if layout != "aiter" or not _pack_tags_ok(a, a_scale, b, b_scale, layout):
            return False
        if not _blob_contract_ok(a, a_scale, b, b_scale, m, n, k, out_dtype, granularity):
            return False
        if not _bias_out_ok(bias, out, m, n, a.device):
            return False
        # A width at which not even one tile row fits in a launch's 2 GiB, or an operand blob a launch reads that
        # reaches 2 GiB.
        return _chunk_rows(n) > 0 and _launch_blobs_in_range(m, n, k)

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        m: int,
        n: int,
        k: int,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if m > _chunk_rows(n):
            if out is None:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
            for a_c, a_scale_c, m0, m1 in _row_chunks(a, a_scale, m, n, k):
                _aiter_gemm_out(a_c, a_scale_c, b, b_scale, out[m0:m1], k, bias, tuned_m=m)
            return out
        if out is not None:
            _aiter_gemm_out(a, a_scale, b, b_scale, out, k, bias)
            return out
        aiter = get_aiter()
        if bias is None:
            return aiter.gemm_a6w6(a, b, a_scale, b_scale, m, n, k)
        if aiter_has_a6w6_bias_epilogue("gemm_a6w6"):
            return aiter.gemm_a6w6(a, b, a_scale, b_scale, m, n, k, bias=bias)
        # One extra pass over the output. Rounds twice (GEMM to bf16, then the add) where an
        # epilogue rounds once, so the two differ by at most a last-bit step.
        return aiter.gemm_a6w6(a, b, a_scale, b_scale, m, n, k) + bias


def _ts_contract_ok(a, a_scale, b, b_scale, m, n, k, out_dtype, granularity, bias, out) -> bool:
    """Tilescale FP6 operands for [M, K] (role A) and [N, K] (role B) on one gfx950 device, MX scaling, bf16 out,
    M, N and K multiples of 256, every buffer 16-byte aligned (the bias 4-byte)."""
    if m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_TILE_SIZE or m <= 0 or n <= 0 or k <= 0:
        return False
    if granularity != ScalingGranularity.MX_BLOCKWISE or out_dtype != torch.bfloat16:
        return False
    operands = (a, a_scale, b, b_scale)
    if any(
        t.dtype != torch.uint8 or t.ndim != 1 or not t.is_contiguous() or t.data_ptr() % 16 for t in operands
    ):
        return False
    # The sizes identify the layout: AITER's blob of the same rows and K is larger (it carries guard tiles).
    if (a.numel(), a_scale.numel()) != (m * k * 3 // 4, m * k // 32):
        return False
    if (b.numel(), b_scale.numel()) != (n * k * 3 // 4, n * k // 32):
        return False
    if len({t.device for t in operands}) != 1 or not is_gfx950_device(a.device):
        return False
    if out is not None and out.data_ptr() % 16:
        return False
    return bias is None or bias.data_ptr() % 4 == 0


@functools.lru_cache(maxsize=4096)
def _aiter_entry_shape_ok(m: int, n: int, k: int) -> bool:
    return gemm_mxfp6_check_shape(m, n, k) is None


def _hybrid_aiter_shape_ok(m: int, n: int, k: int) -> bool:
    """Whether the aiter entry takes the shape (row-chunked past 2 GiB of output)."""
    return _aiter_entry_shape_ok(min(m, _chunk_rows(n)), n, k)


def _hybrid_takes(a, a_scale, b, b_scale, m, n, k, bias, out, layout) -> bool:
    """FLYDSL_HYBRID's ``can_handle`` on operands that meet the dtype / size / device contract of ``layout`` (the rest
    of ``_blob_contract_ok`` / ``_ts_contract_ok``, which the caller has checked): every buffer 16-byte aligned (the
    bias 4-byte), and the shape."""
    if layout not in ("aiter", "tilescale"):
        return False
    if a.data_ptr() % 16 or a_scale.data_ptr() % 16 or b.data_ptr() % 16 or b_scale.data_ptr() % 16:
        return False
    if out is not None and out.data_ptr() % 16:
        return False
    if bias is not None and bias.data_ptr() % 4:
        return False
    if layout == "aiter":
        return _hybrid_aiter_shape_ok(m, n, k)
    if bias is not None and bias.data_ptr() % 16:
        return kblk_takes(m, n, k)  # the tilescale kernels read the bias with 16-byte loads
    return _hybrid_reads_ts(m, n, k, bias is not None)


def _hybrid_run(a, a_scale, b, b_scale, m, n, k, bias, out, layout, checked=False) -> torch.Tensor:
    """``GEMMFP6FlydslHybridBackend.execute``. ``checked``: the op body checked the call (``_args_ok`` and
    ``_hybrid_takes`` hold), which covers every check of the aiter entry, so a GEMM it runs in one launch goes straight
    to the launch on the buffers' addresses."""
    if layout == "tilescale":
        if out is None:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        kcls = _ts_kcls(m, n, k, bias is not None)
        if bias is not None and bias.data_ptr() % 16:
            kcls = None  # the tilescale kernels read the bias with 16-byte loads; kblk takes it
        gemm_mxfp6_tilescale_flydsl_kernel(a, a_scale, b, b_scale, out, k, ts_kcls=kcls, bias=bias)
        return out
    # One output tile per workgroup, the kernel's default: walking several only pays on an
    # otherwise idle GPU (so the aiter entry has no variant to tune).
    if m <= _chunk_rows(n):
        if not checked:
            return gemm_mxfp6_hybrid_flydsl_kernel(a, a_scale, b, b_scale, m=m, n=n, k=k, bias=bias, out=out)
        if out is None:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        pbias = None if bias is None else bias.data_ptr()
        ptrs = (a.data_ptr(), a_scale.data_ptr(), b.data_ptr(), b_scale.data_ptr(), out.data_ptr())
        gemm_mxfp6_aiter_launch(*ptrs, m, n, k, pbias, a.device)
        return out
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for a_c, a_scale_c, m0, m1 in _row_chunks(a, a_scale, m, n, k):
        gemm_mxfp6_hybrid_flydsl_kernel(
            a_c, a_scale_c, b, b_scale, m=m1 - m0, n=n, k=k, bias=bias, out=out[m0:m1]
        )
    return out


class GEMMFP6FlydslHybridBackend(KernelBackend):
    """Turbo's FlyDSL A6W6 GEMMs whose hot loop is one generated inline-asm block (gfx950), on either operand layout.

    ``layout="aiter"``: the ``gemm_mxfp6_hybrid_kernel`` aiter entry on AITER's blobs. Bit-identical to AITER wherever
    both run (with a bias: to AITER's bias epilogue) and to the native FLYDSL backend. Narrower: K padded to 128 a
    multiple of 256 and every buffer 16-byte aligned (the bias 4-byte). An output of 2 GiB or more (e.g. 98304 x
    12288 tokens x features) is computed in row chunks, one launch each, as on the AITER backend (see ``_row_chunks``).

    ``layout="tilescale"``: ``gemm_mxfp6_tilescale_flydsl_kernel``, the tilescale kernel where its table serves
    the shape (and the bias is 16-byte aligned) and the ``kblk`` entry otherwise, by FlyDSL kernel-level autotune;
    the same bits either way.

    ``can_handle`` checks every constraint, so an explicitly selected backend that cannot take a GEMM raises in the
    dispatcher instead of inside the kernel.
    """

    SUPPORTED_GRANULARITIES = {ScalingGranularity.MX_BLOCKWISE}
    SUPPORTED_OUT_DTYPES = {torch.bfloat16}

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        m: int,
        n: int,
        k: int,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        layout: str = "aiter",
        **kwargs,
    ) -> bool:
        if not _pack_tags_ok(a, a_scale, b, b_scale, layout):
            return False
        if layout == "tilescale":
            if not _ts_contract_ok(a, a_scale, b, b_scale, m, n, k, out_dtype, granularity, bias, out):
                return False
        elif layout != "aiter" or not _blob_contract_ok(
            a, a_scale, b, b_scale, m, n, k, out_dtype, granularity
        ):
            return False
        if not _bias_out_ok(bias, out, m, n, a.device):
            return False
        return _hybrid_takes(a, a_scale, b, b_scale, m, n, k, bias, out, layout)

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        m: int,
        n: int,
        k: int,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        layout: str = "aiter",
        **kwargs,
    ) -> torch.Tensor:
        return _hybrid_run(a, a_scale, b, b_scale, m, n, k, bias, out, layout)


def _native_takes(a, a_scale, b, b_scale, bias, out, layout) -> bool:
    """FLYDSL's own constraints on operands that meet the blob contract (``_blob_contract_ok``, which the caller has
    checked): AITER's layout, and every operand, scale and output buffer 16-byte aligned (the kernel's global-to-LDS
    loads)."""
    if layout != "aiter":
        return False
    if a.data_ptr() % 16 or a_scale.data_ptr() % 16 or b.data_ptr() % 16 or b_scale.data_ptr() % 16:
        return False
    return out is None or out.data_ptr() % 16 == 0


def _native_run(a, a_scale, b, b_scale, m, n, k, bias, out) -> torch.Tensor:
    """``GEMMFP6FlydslBackend.execute``: one launch, or one per row chunk past 2 GiB of output."""
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    if m <= _chunk_rows(n):
        return gemm_mxfp6_native_flydsl_kernel(a, a_scale, b, b_scale, m, n, k, bias=bias, out=out)
    for a_c, a_scale_c, m0, m1 in _row_chunks(a, a_scale, m, n, k):
        gemm_mxfp6_native_flydsl_kernel(a_c, a_scale_c, b, b_scale, m1 - m0, n, k, bias=bias, out=out[m0:m1])
    return out


class GEMMFP6FlydslBackend(KernelBackend):
    """Turbo's native FlyDSL A6W6 GEMM (gfx950): no inline assembly, AITER's packed operand blobs only.

    The FLYDSL fallback of FLYDSL_HYBRID for the same op. Bit-identical to AITER and to FLYDSL_HYBRID's aiter entry
    wherever they run (with a bias: ``fp32(acc) + fp32(bias)`` rounded once, as their epilogues). Every buffer must
    start 16-byte aligned. An output of 2 GiB or more is computed in row chunks, as on the other backends.
    """

    SUPPORTED_GRANULARITIES = {ScalingGranularity.MX_BLOCKWISE}
    SUPPORTED_OUT_DTYPES = {torch.bfloat16}

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        m: int,
        n: int,
        k: int,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        layout: str = "aiter",
        **kwargs,
    ) -> bool:
        if (
            layout != "aiter"
            or not _pack_tags_ok(a, a_scale, b, b_scale, layout)
            or not _blob_contract_ok(a, a_scale, b, b_scale, m, n, k, out_dtype, granularity)
        ):
            return False
        if not _bias_out_ok(bias, out, m, n, a.device):
            return False
        if not (_chunk_rows(n) > 0 and _launch_blobs_in_range(m, n, k)):
            return False
        return _native_takes(a, a_scale, b, b_scale, bias, out, layout)

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        m: int,
        n: int,
        k: int,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        layout: str = "aiter",
        **kwargs,
    ) -> torch.Tensor:
        return _native_run(a, a_scale, b, b_scale, m, n, k, bias, out)


# The dict order is the fallback order: the default FLYDSL (native) leads, AITER is its warned fallback where it cannot
# take a GEMM (as before the hybrid existed), and FLYDSL_HYBRID is last: opt-in, so a call that falls back reaches it
# only when nothing else can read its operands (tilescale ones, which only it reads). ``autotune=False`` for the hybrid
# too: the process-wide ``PRIMUS_TURBO_AUTO_TUNE=1`` tunes the native kernel only (as before the hybrid existed), and
# an opted-in call adds the hybrid to the race (``GEMMFP6KernelDispatcher._tune_candidates``).
_GEMM_FP6_BACKENDS = {
    BackendType.FLYDSL: BackendEntry(GEMMFP6FlydslBackend),
    BackendType.AITER: BackendEntry(GEMMFP6AITERBackend, autotune=False),
    BackendType.FLYDSL_HYBRID: BackendEntry(GEMMFP6FlydslHybridBackend, autotune=False),
}

_DEFAULT_BACKEND = BackendChoice(backend=BackendType.FLYDSL)


class _Fp6TuneCache(TuneCache):
    """The dispatcher's tune cache; clearing it (``AutoKernelDispatcher.clear_all_caches()``) also clears the layout
    plan, whose autotune race is the same kind of cached timing."""

    def clear(self) -> None:
        super().clear()
        clear_mxfp6_plan_cache()


class GEMMFP6KernelDispatcher(AutoKernelDispatcher):
    """The MXFP6 GEMM dispatcher. A call that opted into FLYDSL_HYBRID (``_fp6_hybrid_opted_in``) passes
    ``hybrid_opt_in=True``: the hybrid is then a candidate of the autotune race (it is registered with
    ``autotune=False``), and the tune key tells such a call from one without."""

    _backends = _GEMM_FP6_BACKENDS
    _cache = _Fp6TuneCache(1024)

    @classmethod
    def _tune_candidates(cls, **kwargs):
        candidates = super()._tune_candidates(**kwargs)
        if kwargs.get("hybrid_opt_in") and GEMMFP6FlydslHybridBackend.can_handle(**kwargs):
            candidates.append(GEMMFP6FlydslHybridBackend)  # last, as in the registered (fallback) order
        return candidates

    @classmethod
    def make_key(
        cls,
        m,
        n,
        k,
        out_dtype,
        granularity,
        bias=None,
        out=None,
        layout="aiter",
        a=None,
        a_scale=None,
        b=None,
        b_scale=None,
        hybrid_opt_in=False,
        **kwargs,
    ):
        # The blobs carry no shape, so the key is the explicit M, N, K. A choice tuned for the allocating GEMM is not
        # reused for the out-variant or the bias epilogue, nor across layouts (only FLYDSL_HYBRID reads the tilescale
        # layout), nor for buffers of another alignment: a cache hit skips can_handle, and the FlyDSL backends need
        # every buffer 16-byte aligned where AITER does not. Nor is a choice tuned with the hybrid among the candidates
        # reused for a call that did not opt into it.
        aligned = tuple(t.data_ptr() % 16 == 0 for t in (a, a_scale, b, b_scale, bias, out) if t is not None)
        flags = (bias is not None, out is not None)
        return (m, n, k, out_dtype, granularity, *flags, layout, aligned, bool(hybrid_opt_in))


def _dispatch_kwargs(a, a_scale, b, b_scale, m, n, k, bias, out, layout) -> dict:
    kwargs = dict(a=a, a_scale=a_scale, b=b, b_scale=b_scale, m=m, n=n, k=k, out_dtype=torch.bfloat16)
    kwargs.update(granularity=ScalingGranularity.MX_BLOCKWISE, bias=bias, layout=layout)
    if out is not None:
        kwargs["out"] = out
    return kwargs


def _dispatch_checked(
    a, a_scale, b, b_scale, m, n, k, bias, out, layout, default_backend=None
) -> Optional[torch.Tensor]:
    """``_dispatch`` for operands that passed ``_args_ok``, i.e. the contract every backend's ``can_handle`` starts
    with. A host fast path for the default pick: it mirrors the dispatcher's step 3 (no choice set, autotune off, the
    default backend where its ``can_handle`` holds), held to it by a test
    (``test_gemm_fp6_host_dispatch.py``), to keep the per-call host cost down. With no MXFP6 backend set and autotune off the dispatcher's pick is the default backend (FLYDSL, or
    ``default_backend``) wherever its own constraints (``_hybrid_takes`` / ``_native_takes``) hold: that pick
    runs here, without the dispatcher's keyword plumbing, and is recorded in the dispatch report as the dispatcher
    would. Elsewhere (a backend set, autotune, a GEMM for the fallback) the dispatcher runs it."""
    default = _DEFAULT_BACKEND.backend if default_backend is None else BackendType(default_backend)
    if (
        GlobalBackendManager.get_gemm_backend(PrecisionType.FP6) is None
        and not GlobalBackendManager.auto_tune_enabled()
    ):
        if default == BackendType.FLYDSL_HYBRID:
            if _hybrid_takes(a, a_scale, b, b_scale, m, n, k, bias, out, layout):
                GEMMFP6KernelDispatcher.record_pick(
                    default,
                    DispatchSource.DEFAULT,
                    lambda: _dispatch_kwargs(a, a_scale, b, b_scale, m, n, k, bias, out, layout),
                )
                return _hybrid_run(a, a_scale, b, b_scale, m, n, k, bias, out, layout, checked=True)
        elif (
            default == BackendType.FLYDSL
            and _chunk_rows(n) > 0
            and _native_takes(a, a_scale, b, b_scale, bias, out, layout)
        ):
            GEMMFP6KernelDispatcher.record_pick(
                default,
                DispatchSource.DEFAULT,
                lambda: _dispatch_kwargs(a, a_scale, b, b_scale, m, n, k, bias, out, layout),
            )
            return _native_run(a, a_scale, b, b_scale, m, n, k, bias, out)
    return _dispatch(
        **_dispatch_kwargs(a, a_scale, b, b_scale, m, n, k, bias, out, layout),
        default_backend=default_backend,
    )


# The prefix of the base dispatcher's error when no backend can take a call (``AutoKernelDispatcher.dispatch`` /
# ``resolve``). ``_dispatch`` recognises a refused tilescale GEMM by it, so a test pins that the base message
# still starts with it (``test_the_refusal_explanation_is_keyed_on_the_dispatchers_message``).
_NO_COMPATIBLE_BACKEND = "No compatible backend"


def _dispatch(default_backend=None, **kwargs) -> torch.Tensor:
    """Run on the configured MXFP6 backend: an explicit choice (env or code) must be able to take the GEMM and
    raises otherwise; then autotune when on (FLYDSL_HYBRID is a candidate only where the setting opted into it,
    ``_fp6_hybrid_opted_in``); then the default (FLYDSL, or ``default_backend``, a ``BackendType`` value); then a
    warned fallback in the registered order (FLYDSL, AITER, then FLYDSL_HYBRID; an error under strict dispatch). Every
    pick is recorded in the dispatch report."""
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP6)
    default = (
        _DEFAULT_BACKEND if default_backend is None else BackendChoice(backend=BackendType(default_backend))
    )
    try:
        return GEMMFP6KernelDispatcher.dispatch(
            default, choice, **_opt_in_kwargs(_fp6_hybrid_opted_in(default_backend)), **kwargs
        )
    except ValueError as exc:
        if kwargs.get("layout") == "tilescale" and str(exc).startswith(_NO_COMPATIBLE_BACKEND):
            raise ValueError(
                "gemm_fp6: the FLYDSL_HYBRID backend does not take this tilescale GEMM at run time (e.g. an "
                "``out`` buffer that is not 16-byte aligned, or an operand blob the kernel refuses) and no other "
                "backend reads the tilescale layout, so nothing can read the operands. Pack them in AITER's layout "
                "(operand_layout='aiter'), fix the buffer, or plan them with mxfp6_gemm_layout, which picks "
                "tilescale only where the hybrid is the resolved backend and takes the shape"
            ) from exc
        raise


@functools.lru_cache(maxsize=4096)  # keyed on (m, n, k): bounded for a variable-M workload, like ``_ts_kcls``
def _flydsl_reads_tilescale(m: int, n: int, k: int) -> bool:
    """Whether FlyDSL's MXFP4 GEMM reads the tilescale MXFP4 scale slabs as its prepacked scales for this shape:
    the slab is its packed layout on a 256 x 256 tile with role B at its interleave, which it picks from the shape
    (a narrower N tile, or a launch that does not fold the C store, would read the same bytes differently). The
    same test as ``GEMMFP4FlyDSLBackend.can_handle`` on ``_fp4_gemm_out``'s arguments (bf16 out, beta = 0, the
    contention-aware N tile)."""
    return _fp4_packed_scale_tile(k) == _flydsl_packed_scale_tile(m, n, k)


def _flydsl_packed_scale_tile(m: int, n: int, k: int):
    """The tile ``(block_m, block_n, b_ilv)`` FlyDSL's MXFP4 GEMM reads its packed scales for on this shape, with the
    options of ``_fp4_gemm_out``'s call (bf16 out, beta = 0, the contention-aware N tile)."""
    return mxfp4_packed_scale_tile(
        m, n, k, out_dtype=torch.bfloat16, accum=False, allow_narrow_n_tile=_FP4_ALLOW_NARROW_N_TILE
    )


def _fp4_packed_scale_tile(k: int):
    """The tile the MXFP6 packers' MXFP4 directions are packed for: 256 x 256, role B at ``ts_b_ilv``."""
    return (MXFP6_TILE_SIZE, MXFP6_TILE_SIZE, ts_b_ilv(k))


_FP4_DEFAULT_BACKEND = BackendChoice(backend=BackendType.FLYDSL)
# The N-tile option of every ``layout="fp4"`` GEMM: the contention-aware launch (never the 192-wide tile), so the plan
# (``_flydsl_reads_tilescale``), the dispatch (``_fp4_kwargs``) and the replay (``_fp4_replay``) agree on the tile.
_FP4_ALLOW_NARROW_N_TILE = False


def _check_fp4_backend() -> None:
    """Raise if the MXFP4 GEMM backend is set explicitly (env or code) to a backend other than FLYDSL: only FLYDSL's
    MXFP4 GEMM reads the MXFP6 packers' MXFP4 directions (their scale slabs are its prepacked layout). No setting,
    ``fp4:flydsl`` and MXFP4 autotune without a backend are fine."""
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
    if choice is not None and choice.backend is not None and choice.backend != BackendType.FLYDSL:
        raise ValueError(
            f"the MXFP4 GEMM backend is set to {choice.backend.name} (PRIMUS_TURBO_GEMM_BACKEND or "
            "set_gemm_backend), but an MXFP6 backward GEMM in MXFP4 (Float6QuantConfig dgrad_format / wgrad_format "
            "= E2M1_X2, gemm_fp6_impl layout='fp4') reads operands only the FLYDSL MXFP4 GEMM can read: set the "
            "MXFP4 backend to FLYDSL or leave it unset, or use E2M3 for that backward GEMM"
        )


# Byte alignment of every ``layout="fp4"`` operand and scale blob (the packers' allocations have it).
_FP4_ALIGN = 16

# (device index, M, N, K) of the ``layout="fp4"`` GEMMs whose MXFP4 dispatch, with no MXFP4 backend set and autotune
# off, picked FLYDSL (its ``can_handle`` on the operands ``_fp4_gemm_out`` builds): the dispatcher's step 3. The
# callers validated the blobs and ``out``, so every input of that ``can_handle`` other than M, N, K and the device is
# the same on every call.
_FP4_ON_FLYDSL: set = set()


def _fp4_kwargs(a, a_scale, b, b_scale, out, m: int, n: int, k: int) -> dict:
    return dict(
        a=a.view(m, k // 2).view(float4_e2m1fn_x2),
        a_scale_inv=a_scale.view(torch.int32),
        trans_a=False,
        b=b.view(n, k // 2).view(float4_e2m1fn_x2),
        b_scale_inv=b_scale.view(torch.int32),
        trans_b=True,
        out_dtype=torch.bfloat16,
        trans_c=False,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        preshuffled=True,
        out=out,
        packed_scale_tile=_fp4_packed_scale_tile(k),
        allow_narrow_n_tile=_FP4_ALLOW_NARROW_N_TILE,
    )


def _fp4_replay(a, a_scale, b, b_scale, out, m: int, n: int, k: int) -> bool:
    """The GEMM on FLYDSL's recorded launch (``gemm_mxfp4_prepacked_out``) where the dispatcher would pick FLYDSL
    (``_FP4_ON_FLYDSL``, no MXFP4 backend set, autotune off) and FLYDSL's entry has recorded its launch; False (nothing
    run) otherwise. A host fast path that mirrors the dispatcher's default pick (step 3) for the MXFP4 GEMM, held to it
    by ``test_fp4_replays_the_dispatched_flydsl_launch`` and ``test_fp4_replay_steps_aside_when_the_entry_is_repicked``.
    The operands go in as the entry's own launch takes them: int8 ``[rows, K/2]`` codes, flat int32 scale slabs."""
    if (a.get_device(), m, n, k) not in _FP4_ON_FLYDSL:
        return False
    if (
        GlobalBackendManager.get_gemm_backend(PrecisionType.FP4) is not None
        or GlobalBackendManager.auto_tune_enabled()
    ):
        return False
    i8 = torch.int8
    ran = gemm_mxfp4_prepacked_out(
        a.view(i8).view(m, k // 2),
        a_scale.view(torch.int32),
        b.view(i8).view(n, k // 2),
        b_scale.view(torch.int32),
        out,
        m,
        n,
        k,
        allow_narrow_n_tile=_FP4_ALLOW_NARROW_N_TILE,
    )
    if ran:  # the dispatcher's default pick (FLYDSL), recorded as its first dispatch was: the report counts every GEMM
        GEMMFP4KernelDispatcher.record_pick(
            BackendType.FLYDSL,
            DispatchSource.DEFAULT,
            lambda: _fp4_kwargs(a, a_scale, b, b_scale, out, m, n, k),
        )
    return ran


def _fp4_gemm_out(a, a_scale, b, b_scale, out, m: int, n: int, k: int, bias: Optional[torch.Tensor]) -> None:
    """``out[M, N] = A @ B^T (+ bias)`` on tilescale MXFP4 operands (``layout="fp4"``), stored with beta = 0.

    Through Turbo's MXFP4 GEMM dispatcher with ``preshuffled=True``: the scale slabs are prepacked for the 256 x 256
    tile (``packed_scale_tile``), so FLYDSL is the backend that reads them, where it tiles the shape that way (its
    ``can_handle``); the MXFP4 backend setting and autotune apply as for any MXFP4 GEMM. A repeat of a GEMM the
    dispatcher sent to FLYDSL replays FLYDSL's launch (``_fp4_replay``): same kernel, same arguments. An explicit
    MXFP4 backend other than FLYDSL raises (``_check_fp4_backend``)."""
    _check_fp4_backend()
    if not _fp4_replay(a, a_scale, b, b_scale, out, m, n, k):
        kwargs = _fp4_kwargs(a, a_scale, b, b_scale, out, m, n, k)
        choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
        GEMMFP4KernelDispatcher.dispatch(_FP4_DEFAULT_BACKEND, choice, **kwargs)
        dev = a.get_device()
        if (
            dev >= 0
            and choice is None
            and not GlobalBackendManager.auto_tune_enabled()
            and GEMMFP4FlyDSLBackend.can_handle(**kwargs)
        ):
            _FP4_ON_FLYDSL.add((dev, m, n, k))
    if bias is not None:
        # No A4W4 bias epilogue: one more pass, rounding twice.
        out.add_(bias)


def _check_fp4(m: int, n: int, k: int) -> None:
    if not mxfp6_fp4_gemm_supported(m, n, k):
        raise ValueError(
            f"MXFP4 GEMM on tilescale MXFP4 operands needs M, N and K multiples of {MXFP6_TILE_SIZE} (and the output "
            f"below 2 GiB), got M={m} N={n} K={k}."
        )


def _validate_blobs(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    layout: str = "aiter",
) -> None:
    """Reject malformed packed operands with a specific error before they reach AITER.

    The blobs carry neither shape nor dtype, so a wrong M/N/K is otherwise invisible: the
    GEMM derives its strides from the dimensions it is handed. Sizing every blob with the
    packer's own size arithmetic is the one place that is catchable.
    """
    for name, blob in (("a", a), ("a_scale", a_scale), ("b", b), ("b_scale", b_scale)):
        if blob.dtype != torch.uint8:
            raise TypeError(f"MXFP6 GEMM operand {name} must be a uint8 blob, got {blob.dtype}.")
        if blob.ndim != 1:
            raise ValueError(f"MXFP6 GEMM operand {name} must be a 1-D blob, got {blob.ndim}-D.")
        if not blob.is_contiguous():
            raise ValueError(f"MXFP6 GEMM operand {name} must be contiguous.")
    devices = {blob.device for blob in (a, a_scale, b, b_scale)}
    if len(devices) != 1:
        raise ValueError(f"MXFP6 GEMM operands must share one device, got {sorted(str(d) for d in devices)}.")
    for name, dim in (("M", m), ("N", n), ("K", k)):
        if dim <= 0:
            raise ValueError(f"MXFP6 GEMM needs positive dimensions, got {name}={dim}.")
    # a is the [M, K] operand and b the [N, K] one in every GEMM direction.
    if layout not in MXFP6_GEMM_LAYOUTS:
        raise ValueError(f"MXFP6 GEMM layout must be one of {sorted(MXFP6_GEMM_LAYOUTS)}, got {layout!r}")
    mismatch = _pack_tags_mismatch(a, a_scale, b, b_scale, layout)
    if mismatch is not None:
        raise ValueError(f"MXFP6 GEMM: {mismatch}.")
    if layout in ("tilescale", "fp4") and k % MXFP6_TILE_SIZE:
        raise ValueError(f"MXFP6 {layout} GEMM needs K a multiple of {MXFP6_TILE_SIZE}, got K={k}.")
    a_layout, b_layout = MXFP6_GEMM_LAYOUTS[layout]
    for name, (operand, scale), (want_operand, want_scale) in (
        ("a", (a, a_scale), mxfp6_pack_sizes(m, k, a_layout)),
        ("b", (b, b_scale), mxfp6_pack_sizes(n, k, b_layout)),
    ):
        if operand.numel() != want_operand or scale.numel() != want_scale:
            raise ValueError(
                f"MXFP6 GEMM operand {name} does not match M={m} N={n} K={k}: expected "
                f"{want_operand} operand and {want_scale} scale bytes, got "
                f"{operand.numel()} and {scale.numel()}."
            )
    if layout == "aiter" and not _launch_blobs_in_range(m, n, k):
        raise ValueError(
            f"MXFP6 GEMM M={m} N={n} K={k}: a packed operand one launch reads (B, or a row chunk of A) reaches "
            "2 GiB, past the A6W6 kernels' 32-bit buffer offsets."
        )
    if layout == "fp4":
        # The MXFP4 GEMM reads the codes and the int32 scale slabs with wide loads from their base addresses.
        for name, blob in (("a", a), ("a_scale", a_scale), ("b", b), ("b_scale", b_scale)):
            if blob.data_ptr() % _FP4_ALIGN:
                raise ValueError(f"MXFP6 fp4 GEMM operand {name} must start {_FP4_ALIGN}-byte aligned.")


def _check_shape_support(out_dtype: torch.dtype, granularity: ScalingGranularity, m: int, n: int, k: int):
    if granularity not in GEMMFP6AITERBackend.SUPPORTED_GRANULARITIES:
        raise ValueError(f"MXFP6 GEMM needs MX_BLOCKWISE scaling, got {granularity}.")
    if out_dtype not in GEMMFP6AITERBackend.SUPPORTED_OUT_DTYPES:
        raise ValueError(f"MXFP6 GEMM writes bf16 only, got out_dtype={out_dtype}.")
    if m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_K_TILE_SIZE:
        raise ValueError(
            f"MXFP6 GEMM needs M and N multiples of {MXFP6_TILE_SIZE} and K a multiple of "
            f"{MXFP6_K_TILE_SIZE}, got M={m} N={n} K={k}."
        )


# ── the op bodies ────────────────────────────────────────────────────────────────────────────────────────────

_MX_VALUE = ScalingGranularity.MX_BLOCKWISE.value
_GFX950_BY_INDEX: Dict[int, bool] = {}  # CUDA device index -> is_gfx950_device


@functools.lru_cache(maxsize=4096)
def _blob_bytes(m: int, n: int, k: int, layout: str) -> Optional[tuple]:
    """Byte sizes (a, a_scale, b, b_scale) of a GEMM whose M, N, K and layout pass every arithmetic check of the op
    bodies (``_validate_blobs``, ``_check_shape_support``, ``_check_fp4``); None otherwise."""
    try:
        if layout not in MXFP6_GEMM_LAYOUTS or m <= 0 or n <= 0 or k <= 0:
            return None
        if m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_K_TILE_SIZE:
            return None
        if layout in ("tilescale", "fp4") and k % MXFP6_TILE_SIZE:
            return None
        if layout == "fp4" and not mxfp6_fp4_gemm_supported(m, n, k):
            return None
        if layout == "aiter" and not _launch_blobs_in_range(m, n, k):
            return None
        a_layout, b_layout = MXFP6_GEMM_LAYOUTS[layout]
        return (*mxfp6_pack_sizes(m, k, a_layout), *mxfp6_pack_sizes(n, k, b_layout))
    except (TypeError, ValueError):
        return None


def _args_ok(a, a_scale, b, b_scale, m, n, k, granularity, bias, layout, out) -> bool:
    """Whether a call passes every check of the op body (``_validate_blobs``, ``_check_shape_support``,
    ``_check_bias``, the out checks, gfx950, ``_check_fp4``): the common case -- every buffer on one CUDA device --
    tested with integer compares and the shape arithmetic cached. False sends the call through those checks, which
    raise the specific error (or pass a case this test leaves out, such as CPU tensors in off-GPU tests)."""
    if granularity != _MX_VALUE or type(layout) is not str or not a.is_cuda:
        return False
    sizes = _blob_bytes(m, n, k, layout)
    if sizes is None:
        return False
    dev = a.get_device()
    u8 = torch.uint8
    for t, size in zip((a, a_scale, b, b_scale), sizes):
        if (
            t.dtype != u8
            or t.dim() != 1
            or t.numel() != size
            or not t.is_contiguous()
            or t.get_device() != dev
        ):
            return False
    if (
        layout == "fp4"
        and (a.data_ptr() | a_scale.data_ptr() | b.data_ptr() | b_scale.data_ptr()) % _FP4_ALIGN
    ):
        return False
    bf16 = torch.bfloat16
    if bias is not None and (
        bias.dtype != bf16
        or bias.dim() != 1
        or bias.numel() != n
        or not bias.is_contiguous()
        or bias.get_device() != dev
    ):
        return False
    if out is not None and (
        out.dtype != bf16
        or out.dim() != 2
        or out.shape[0] != m
        or out.shape[1] != n
        or not out.is_contiguous()
        or out.get_device() != dev
    ):
        return False
    if not _pack_tags_ok(a, a_scale, b, b_scale, layout):
        return False  # the op body's _validate_blobs raises the mismatch
    gfx950 = _GFX950_BY_INDEX.get(dev)
    if gfx950 is None:
        gfx950 = _GFX950_BY_INDEX[dev] = is_gfx950_device(a.device)
    return gfx950


def _gemm_fp6(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    granularity: int,
    bias: Optional[torch.Tensor],
    layout: str = "aiter",
    default_backend: Optional[int] = None,
) -> torch.Tensor:
    """Body of ``gemm_fp6_impl``, kept as a plain function so it is testable off-GPU."""
    if out_dtype == torch.bfloat16 and _args_ok(
        a, a_scale, b, b_scale, m, n, k, granularity, bias, layout, None
    ):
        if layout == "fp4":
            out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
            _fp4_gemm_out(a, a_scale, b, b_scale, out, m, n, k, bias)
            return out
        return _dispatch_checked(a, a_scale, b, b_scale, m, n, k, bias, None, layout, default_backend)
    granularity_enum = ScalingGranularity(granularity)
    _validate_blobs(a, a_scale, b, b_scale, m, n, k, layout)
    _check_shape_support(out_dtype, granularity_enum, m, n, k)
    _check_bias(bias, n, a.device)
    if not is_gfx950_device(a.device):
        raise RuntimeError(f"MXFP6 GEMM requires gfx950, got {a.device}.")
    if layout == "fp4":
        _check_fp4(m, n, k)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        _fp4_gemm_out(a, a_scale, b, b_scale, out, m, n, k, bias)
        return out
    return _dispatch(
        a=a,
        a_scale=a_scale,
        b=b,
        b_scale=b_scale,
        m=m,
        n=n,
        k=k,
        out_dtype=out_dtype,
        granularity=granularity_enum,
        bias=bias,
        layout=layout,
        default_backend=default_backend,
    )


@torch.library.custom_op("primus_turbo::gemm_fp6_impl", mutates_args=(), device_types="cuda")
def gemm_fp6_impl(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    granularity: int,
    bias: Optional[torch.Tensor] = None,
    layout: str = "aiter",
    default_backend: Optional[int] = None,
) -> torch.Tensor:
    """``A[M, K] @ B[N, K].T (+ bias[N])`` on packed operands in ``layout``, into a new ``[M, N]`` tensor.

    ``layout="aiter"`` / ``"tilescale"`` run on the configured MXFP6 backend (FLYDSL by default; FLYDSL_HYBRID or AITER where
    selected or as warned fallbacks; see the module docstring); ``layout="fp4"`` (MXFP4
    operands) on an A4W4 GEMM. ``default_backend``: a ``BackendType`` value the dispatcher tries first
    (``Float6QuantConfig.default_backend``); ``None`` is FLYDSL. An explicit backend choice and autotune still
    take precedence."""
    return _gemm_fp6(a, a_scale, b, b_scale, m, n, k, out_dtype, granularity, bias, layout, default_backend)


@gemm_fp6_impl.register_fake
def _gemm_fp6_impl_fake(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    granularity: int,
    bias: Optional[torch.Tensor] = None,
    layout: str = "aiter",
    default_backend: Optional[int] = None,
) -> torch.Tensor:
    # Arithmetic only: must not reach into aiter, whose kernel selection reads tuning tables.
    return a.new_empty((m, n), dtype=out_dtype)


def _gemm_fp6_out(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    granularity: int,
    bias: Optional[torch.Tensor],
    record_ownership: bool,
    layout: str = "aiter",
    default_backend: Optional[int] = None,
) -> None:
    """Body of ``gemm_fp6_out_impl``, kept as a plain function so it is testable off-GPU."""
    if _args_ok(a, a_scale, b, b_scale, m, n, k, granularity, bias, layout, out):
        if layout == "fp4":
            _fp4_gemm_out(a, a_scale, b, b_scale, out, m, n, k, bias)
        else:
            _dispatch_checked(a, a_scale, b, b_scale, m, n, k, bias, out, layout, default_backend)
    else:
        _gemm_fp6_out_checked(
            a, a_scale, b, b_scale, out, m, n, k, granularity, bias, layout, default_backend
        )

    # The GEMM stores with beta=0, i.e. it replaces every element of ``out``. Recorded so a
    # training framework that tracks gradient-buffer ownership (Primus's selective
    # ``main_grad`` clear) may skip zeroing this slice. Not under CUDA graph capture: the
    # record is a Python side effect that a graph replay would not repeat.
    if record_ownership and not torch.cuda.is_current_stream_capturing():
        from primus_turbo.pytorch.core import grad_ownership

        grad_ownership.record_overwrite(out)


def _gemm_fp6_out_checked(
    a, a_scale, b, b_scale, out, m, n, k, granularity, bias, layout, default_backend=None
) -> None:
    """``_gemm_fp6_out``'s GEMM with every check, each raising its own error."""
    granularity_enum = ScalingGranularity(granularity)
    _validate_blobs(a, a_scale, b, b_scale, m, n, k, layout)
    _check_shape_support(torch.bfloat16, granularity_enum, m, n, k)
    _check_bias(bias, n, a.device)
    if out.dtype != torch.bfloat16:
        raise TypeError(f"MXFP6 out-GEMM writes bf16 only, got an out of dtype {out.dtype}.")
    if out.ndim != 2 or tuple(out.shape) != (m, n):
        raise ValueError(f"MXFP6 out-GEMM expects a 2-D [{m}, {n}] out, got {tuple(out.shape)}.")
    if not out.is_contiguous():
        raise ValueError("MXFP6 out-GEMM needs a contiguous out: the GEMM stores into it directly.")
    if out.device != a.device:
        raise ValueError(f"MXFP6 out-GEMM out is on {out.device}, operands on {a.device}.")
    if not is_gfx950_device(a.device):
        raise RuntimeError(f"MXFP6 GEMM requires gfx950, got {a.device}.")
    if layout == "fp4":
        _check_fp4(m, n, k)
        _fp4_gemm_out(a, a_scale, b, b_scale, out, m, n, k, bias)
    else:
        _dispatch(
            a=a,
            a_scale=a_scale,
            b=b,
            b_scale=b_scale,
            m=m,
            n=n,
            k=k,
            out_dtype=torch.bfloat16,
            granularity=granularity_enum,
            bias=bias,
            out=out,
            layout=layout,
            default_backend=default_backend,
        )


@torch.library.custom_op("primus_turbo::gemm_fp6_out_impl", mutates_args=("out",), device_types="cuda")
def gemm_fp6_out_impl(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    granularity: int,
    bias: Optional[torch.Tensor] = None,
    record_ownership: bool = False,
    layout: str = "aiter",
    default_backend: Optional[int] = None,
) -> None:
    """``out[M, N] = A[M, K] @ B[N, K].T (+ bias[N])``, written into a caller-owned buffer.

    The A6W6 GEMM stores with beta=0, so this **overwrites** ``out``; it does not accumulate.
    Writing a weight gradient straight into ``main_grad`` with it is only correct when the
    step has a single contribution to that buffer -- the caller decides that.

    M and N must be multiples of 256 and K of 128, so the launch covers ``out`` exactly
    (``gemm_a6w6`` otherwise allocates a padded output and slices it). Runs on the configured
    MXFP6 backend like ``gemm_fp6_impl``; ``bias`` goes into the store epilogue where the
    backend has one and is added in place afterwards otherwise.

    ``layout`` and ``default_backend``: as for ``gemm_fp6_impl``.

    ``record_ownership=True`` reports ``out`` to ``primus_turbo.pytorch.core.grad_ownership``
    as fully overwritten (except under CUDA graph capture). Pass it only when ``out`` is a
    gradient buffer the framework may then skip clearing.
    """
    _gemm_fp6_out(
        a, a_scale, b, b_scale, out, m, n, k, granularity, bias, record_ownership, layout, default_backend
    )


@gemm_fp6_out_impl.register_fake
def _gemm_fp6_out_impl_fake(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    granularity: int,
    bias: Optional[torch.Tensor] = None,
    record_ownership: bool = False,
    layout: str = "aiter",
    default_backend: Optional[int] = None,
) -> None:
    return None
