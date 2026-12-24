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

Operand layouts (``layout``), each the pack layout of both operands (``quantization_fp6_impl.MXFP6_LAYOUTS``):

- ``"aiter"``: AITER's packed A6W6 blob.
- ``"fp4"``: the same GEMM in MXFP4 (A4W4) on MXFP4 directions of the MXFP6 packers, see below.

A blob does not encode its layout, so the layout is an explicit argument (``layout=``): it is in the tune key
and AITER's ``can_handle`` checks it, as #536's ``b_k_blocked`` kwarg is checked at the op level. The packers
also record the pack layout as a Python attribute of each blob they return
(``quantization_fp6_impl.tag_mxfp6_pack``; MXFP6 packs are raw byte buffers, not ``QuantizedTensor`` s) and
the op checks that too (``_pack_tags_ok``): operands packed for another layout make it raise, never misread
the bytes. The attribute is an eager-only extra that fails open: it is lost on a view, slice, clone or copy
and never exists under torch.compile, and a blob without it is judged by its size alone.

``layout="aiter"`` runs on AITER's ``gemm_a6w6`` / ``gemm_a6w6_asm`` (hipBLASLt has no MXFP6 entry point),
through the usual dispatcher: an explicit choice (``PRIMUS_TURBO_GEMM_BACKEND=fp6:...`` /
``set_gemm_backend``) must be able to take the GEMM and raises otherwise, AITER is the default. An optional
``bias[N]`` goes into AITER's store epilogue when the installed aiter has one (a ``bias`` parameter on
``gemm_a6w6`` / ``gemm_a6w6_asm``) and otherwise into a separate elementwise pass, which rounds twice. Callers
pass a bias unconditionally and never branch on the aiter version.

``layout="fp4"`` is the same GEMM in MXFP4 (A4W4): operands an MXFP6 packer wrote as MXFP4 directions
(``"fp4"``: codes ``[rows, K/2]`` and raw E8M0 scales ``[rows, K/32]``, see ``quantization_fp6_impl``) -- for
example a backward GEMM whose forward ran MXFP6, with its operands taken from the same dual packs. M, N and K
multiples of 256 (``mxfp6_fp4_gemm_supported``). It runs on Turbo's MXFP4 GEMM (``gemm_fp4_impl``, HIPBLASLT
by default; the MXFP4 backend setting and autotune apply as for any MXFP4 GEMM). It has no bias epilogue, so a
bias is added in a second pass.
"""

import functools
import inspect
from typing import Dict, NamedTuple, Optional, Tuple

import torch

from primus_turbo.common.aiter_utils import get_aiter
from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    BackendChoice,
    BackendEntry,
    BackendType,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
    TuneCache,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_K_TILE_SIZE,
    MXFP6_TILE_SIZE,
    Float6QuantConfig,
    Format,
    ScalingGranularity,
    float4_e2m1fn_x2,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl import gemm_fp4_impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6_LAYOUTS,
    mxfp6_pack_layout,
    mxfp6_pack_sizes,
)

__all__ = [
    "GEMMFP6AITERBackend",
    "GEMMFP6KernelDispatcher",
    "Mxfp6Plan",
    "gemm_fp6_impl",
    "gemm_fp6_out_impl",
    "mxfp6_fp4_gemm_supported",
    "mxfp6_linear_plan",
]


def _pack_tags_mismatch(a, a_scale, b, b_scale, layout: str) -> Optional[str]:
    """What is wrong with the pack tags of a GEMM's operands in ``layout``, or None. A blob a packer tagged
    (``quantization_fp6_impl.tag_mxfp6_pack``) must carry ``layout``; a blob with no tag (built by a caller,
    or through a compiled region) is judged by its size alone."""
    if layout not in MXFP6_LAYOUTS:
        return f"layout {layout!r} is not one of {sorted(MXFP6_LAYOUTS)}"
    for name, blob in (("a", a), ("a_scale", a_scale), ("b", b), ("b_scale", b_scale)):
        tag = mxfp6_pack_layout(blob)
        if tag is not None and tag != layout:
            return f"operand {name} is packed as {tag!r}, but the GEMM reads layout {layout!r}"
    return None


def _pack_tags_ok(a, a_scale, b, b_scale, layout: str) -> bool:
    """``_pack_tags_mismatch`` is None: the check AITER's ``can_handle`` makes first, so operands packed for
    another layout make the dispatcher refuse the call instead of misreading them."""
    return _pack_tags_mismatch(a, a_scale, b, b_scale, layout) is None


def mxfp6_fp4_gemm_supported(m: int, n: int, k: int) -> bool:
    """Whether ``layout="fp4"`` serves ``[m, n] = A[m, k] @ B[n, k]^T``: M, N and K multiples of 256 (the
    extents the packers' MXFP4 directions are written for), the output below 2 GiB and every operand below
    4 GiB. Plain arithmetic, safe inside compiled regions."""
    if m <= 0 or n <= 0 or k <= 0 or m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_TILE_SIZE:
        return False
    return m * n * 2 < 1 << 31 and max(m, n) * k // 2 < 1 << 32


# ── the plan ────────────────────────────────────────────────────────────────────────────────────────────────


class Mxfp6Plan(NamedTuple):
    """The GEMM layouts of a linear's forward, dgrad and wgrad, and the pack layout of each of its six packs: a_k,
    b_k (forward), a_m, b_n (saved for backward), g_n, g_m (grad_out)."""

    fwd: str
    dgrad: str
    wgrad: str
    packs: Dict[str, str]


def mxfp6_linear_plan(
    m: int,
    n: int,
    k: int,
    *,
    trans_a: bool = False,
    trans_b: bool = True,
    config: Optional[Float6QuantConfig] = None,
) -> Mxfp6Plan:
    """The plan of ``out[M, N] = op(a) @ op(b)`` with autograd (``gemm_fp6``'s operand convention): the
    forward in AITER's layout, each backward GEMM in the precision ``config``'s ``dgrad_format`` /
    ``wgrad_format`` asks for (``_backward_layout``), and each pack in the layout of the GEMM that reads it.
    Made once in forward, so backward reads packs already in its layouts."""
    dgrad_mnk = (k, m, n) if trans_a else (m, k, n)
    wgrad_mnk = (n, k, m) if trans_b else (k, n, m)
    dgrad = _backward_layout(None if config is None else config.dgrad_format, dgrad_mnk)
    wgrad = _backward_layout(None if config is None else config.wgrad_format, wgrad_mnk)
    packs = {"a_k": "aiter", "b_k": "aiter", "b_n": dgrad, "g_n": dgrad, "g_m": wgrad, "a_m": wgrad}
    return Mxfp6Plan("aiter", dgrad, wgrad, packs)


def _backward_layout(fmt: Optional[Format], mnk: Tuple[int, int, int]) -> str:
    """The layout a backward GEMM of ``mxfp6_linear_plan`` runs in: ``"fp4"`` (MXFP4) for an ``E2M1_X2``
    format, AITER's MXFP6 layout otherwise. An MXFP4 GEMM ``mxfp6_fp4_gemm_supported`` refuses raises."""
    if fmt != Format.E2M1_X2:
        return "aiter"
    m, n, k = mnk
    if not mxfp6_fp4_gemm_supported(m, n, k):
        raise ValueError(
            f"no MXFP4 GEMM for the {m}x{n}x{k} GEMM (M, N, K multiples of {MXFP6_TILE_SIZE}, "
            "output below 2 GiB)"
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
    """The packed-operand contract of the A6W6 GEMM: AITER's A6W6 blobs for [M, K] and [N, K]
    on one gfx950 device, MX scaling, bf16 out, tile-multiple dimensions."""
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


# AITER's A6W6 kernel addresses its output with 32-bit buffer offsets, so one launch writes less
# than 2 GiB of it. It does not refuse a larger output: it leaves every byte past 2 GiB unwritten
# (a 98304 x 12288 bf16 output keeps its last 11% as whatever the allocator handed out). The
# backend therefore computes such outputs in row chunks.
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


# AITER is the only A6W6 GEMM, registered with ``autotune=False``: an autotune request has nothing to race,
# and it runs as the default.
_GEMM_FP6_BACKENDS = {
    BackendType.AITER: BackendEntry(GEMMFP6AITERBackend, autotune=False),
}

_DEFAULT_BACKEND = BackendChoice(backend=BackendType.AITER)


class GEMMFP6KernelDispatcher(AutoKernelDispatcher):
    _backends = _GEMM_FP6_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, m, n, k, out_dtype, granularity, bias=None, out=None, layout="aiter", **kwargs):
        # The blobs carry no shape, so the key is the explicit M, N, K.
        return (m, n, k, out_dtype, granularity, bias is not None, out is not None, layout)


def _dispatch(a, a_scale, b, b_scale, m, n, k, bias, out, layout) -> torch.Tensor:
    """Run on the configured MXFP6 backend: an explicit choice (env or code) must be able to take the GEMM and
    raises otherwise; then the default, AITER. The pick is recorded in the dispatch report."""
    kwargs = dict(a=a, a_scale=a_scale, b=b, b_scale=b_scale, m=m, n=n, k=k, out_dtype=torch.bfloat16)
    kwargs.update(granularity=ScalingGranularity.MX_BLOCKWISE, bias=bias, layout=layout)
    if out is not None:
        kwargs["out"] = out
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP6)
    return GEMMFP6KernelDispatcher.dispatch(_DEFAULT_BACKEND, choice, **kwargs)


_MX_VALUE = ScalingGranularity.MX_BLOCKWISE.value

# The MXFP4 GEMM backend ``layout="fp4"`` tries first (a ``BackendType`` value, as ``gemm_fp4_impl`` takes
# it): the one ``gemm_fp4`` defaults to for raw E8M0 scales.
_FP4_DEFAULT_BACKEND = BackendType.HIPBLASLT.value


def _fp4_gemm(a, a_scale, b, b_scale, m: int, n: int, k: int, bias: Optional[torch.Tensor]) -> torch.Tensor:
    """``A @ B^T (+ bias)`` on MXFP4 operands (``layout="fp4"``), into a new bf16 ``[M, N]`` tensor.

    Turbo's MXFP4 GEMM (``gemm_fp4_impl``) on the codes, as ``[rows, K/2]`` E2M1 pairs, and their raw E8M0
    scales, ``[rows, K/32]``; the MXFP4 backend setting and autotune apply as for any MXFP4 GEMM. No A4W4 bias
    epilogue: a bias is added in a second pass, rounding twice."""
    out = gemm_fp4_impl(
        a.view(m, k // 2).view(float4_e2m1fn_x2),
        a_scale.view(m, k // 32).view(torch.float8_e8m0fnu),
        False,
        b.view(n, k // 2).view(float4_e2m1fn_x2),
        b_scale.view(n, k // 32).view(torch.float8_e8m0fnu),
        True,
        torch.bfloat16,
        False,
        _MX_VALUE,
        _FP4_DEFAULT_BACKEND,
    )
    if bias is not None:
        out.add_(bias)
    return out


def _check_fp4(m: int, n: int, k: int) -> None:
    if not mxfp6_fp4_gemm_supported(m, n, k):
        raise ValueError(
            f"MXFP4 GEMM on the packers' MXFP4 operands needs M, N and K multiples of {MXFP6_TILE_SIZE} "
            f"(and the output below 2 GiB), got M={m} N={n} K={k}."
        )


# Byte alignment of every ``layout="fp4"`` operand and scale blob (the packers' allocations have it).
_FP4_ALIGN = 16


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
    """Reject malformed packed operands with a specific error before they reach a GEMM.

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
    if layout not in MXFP6_LAYOUTS:
        raise ValueError(f"MXFP6 GEMM layout must be one of {sorted(MXFP6_LAYOUTS)}, got {layout!r}")
    mismatch = _pack_tags_mismatch(a, a_scale, b, b_scale, layout)
    if mismatch is not None:
        raise ValueError(f"MXFP6 GEMM: {mismatch}.")
    if layout == "fp4" and k % MXFP6_TILE_SIZE:
        raise ValueError(f"MXFP6 {layout} GEMM needs K a multiple of {MXFP6_TILE_SIZE}, got K={k}.")
    for name, (operand, scale), (want_operand, want_scale) in (
        ("a", (a, a_scale), mxfp6_pack_sizes(m, k, layout)),
        ("b", (b, b_scale), mxfp6_pack_sizes(n, k, layout)),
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

_GFX950_BY_INDEX: Dict[int, bool] = {}  # CUDA device index -> is_gfx950_device


@functools.lru_cache(maxsize=4096)
def _blob_bytes(m: int, n: int, k: int, layout: str) -> Optional[tuple]:
    """Byte sizes (a, a_scale, b, b_scale) of a GEMM whose M, N, K and layout pass every arithmetic check of the op
    bodies (``_validate_blobs``, ``_check_shape_support``, ``_check_fp4``); None otherwise."""
    try:
        if layout not in MXFP6_LAYOUTS or m <= 0 or n <= 0 or k <= 0:
            return None
        if m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_K_TILE_SIZE:
            return None
        if layout == "fp4" and not mxfp6_fp4_gemm_supported(m, n, k):
            return None
        if layout == "aiter" and not _launch_blobs_in_range(m, n, k):
            return None
        return (*mxfp6_pack_sizes(m, k, layout), *mxfp6_pack_sizes(n, k, layout))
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
) -> torch.Tensor:
    """Body of ``gemm_fp6_impl``, kept as a plain function so it is testable off-GPU."""
    if out_dtype == torch.bfloat16 and _args_ok(
        a, a_scale, b, b_scale, m, n, k, granularity, bias, layout, None
    ):
        if layout == "fp4":
            return _fp4_gemm(a, a_scale, b, b_scale, m, n, k, bias)
        return _dispatch(a, a_scale, b, b_scale, m, n, k, bias, None, layout)
    granularity_enum = ScalingGranularity(granularity)
    _validate_blobs(a, a_scale, b, b_scale, m, n, k, layout)
    _check_shape_support(out_dtype, granularity_enum, m, n, k)
    _check_bias(bias, n, a.device)
    if not is_gfx950_device(a.device):
        raise RuntimeError(f"MXFP6 GEMM requires gfx950, got {a.device}.")
    if layout == "fp4":
        _check_fp4(m, n, k)
        return _fp4_gemm(a, a_scale, b, b_scale, m, n, k, bias)
    return _dispatch(a, a_scale, b, b_scale, m, n, k, bias, None, layout)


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
) -> torch.Tensor:
    """``A[M, K] @ B[N, K].T (+ bias[N])`` on packed operands in ``layout``, into a new ``[M, N]`` tensor.

    ``layout="aiter"`` runs on AITER's A6W6 GEMM, ``layout="fp4"`` (MXFP4 operands) on Turbo's MXFP4 GEMM; see
    the module docstring."""
    return _gemm_fp6(a, a_scale, b, b_scale, m, n, k, out_dtype, granularity, bias, layout)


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
) -> None:
    """Body of ``gemm_fp6_out_impl``, kept as a plain function so it is testable off-GPU."""
    if _args_ok(a, a_scale, b, b_scale, m, n, k, granularity, bias, layout, out):
        if layout == "fp4":
            out.copy_(_fp4_gemm(a, a_scale, b, b_scale, m, n, k, bias))
        else:
            _dispatch(a, a_scale, b, b_scale, m, n, k, bias, out, layout)
    else:
        _gemm_fp6_out_checked(a, a_scale, b, b_scale, out, m, n, k, granularity, bias, layout)

    # The GEMM stores with beta=0, i.e. it replaces every element of ``out``. Recorded so a
    # training framework that tracks gradient-buffer ownership (Primus's selective
    # ``main_grad`` clear) may skip zeroing this slice. Not under CUDA graph capture: the
    # record is a Python side effect that a graph replay would not repeat.
    if record_ownership and not torch.cuda.is_current_stream_capturing():
        from primus_turbo.pytorch.core import grad_ownership

        grad_ownership.record_overwrite(out)


def _gemm_fp6_out_checked(a, a_scale, b, b_scale, out, m, n, k, granularity, bias, layout) -> None:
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
        out.copy_(_fp4_gemm(a, a_scale, b, b_scale, m, n, k, bias))
    else:
        _dispatch(a, a_scale, b, b_scale, m, n, k, bias, out, layout)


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
) -> None:
    """``out[M, N] = A[M, K] @ B[N, K].T (+ bias[N])``, written into a caller-owned buffer.

    The A6W6 GEMM stores with beta=0, so this **overwrites** ``out``; it does not accumulate.
    Writing a weight gradient straight into ``main_grad`` with it is only correct when the
    step has a single contribution to that buffer -- the caller decides that.

    M and N must be multiples of 256 and K of 128, so the launch covers ``out`` exactly
    (``gemm_a6w6`` otherwise allocates a padded output and slices it). Runs like
    ``gemm_fp6_impl``; ``bias`` goes into the store epilogue where AITER has one and is added in
    place afterwards otherwise. ``layout="fp4"`` computes into a new tensor and copies it into
    ``out``.

    ``layout``: as for ``gemm_fp6_impl``.

    ``record_ownership=True`` reports ``out`` to ``primus_turbo.pytorch.core.grad_ownership``
    as fully overwritten (except under CUDA graph capture). Pass it only when ``out`` is a
    gradient buffer the framework may then skip clearing.
    """
    _gemm_fp6_out(a, a_scale, b, b_scale, out, m, n, k, granularity, bias, record_ownership, layout)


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
) -> None:
    return None
