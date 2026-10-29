###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 (E2M3) GEMM on packed operands: ``out[M, N] = A[M, K] @ B[N, K].T``.

The signature differs from ``gemm_fp4_impl`` because both operands are opaque 1-D blobs in
AITER's packed A6W6 layout (see ``quantization_fp6_impl``):

- M, N and K are passed explicitly. A blob does not carry them, and a wrong value would make
  the GEMM read at the wrong strides, so ``_validate_blobs`` checks every blob's size against
  them before launch.
- There is no transpose option: each blob already fixes its contraction axis when it is
  packed, so the caller picks the row or column pack per operand and this always computes
  ``A @ B.T``.

AITER's ``gemm_a6w6`` is the only backend; hipBLASLt has no MXFP6 entry point.

An optional ``bias[N]`` goes into AITER's store epilogue when the installed aiter has one (a
``bias`` parameter on ``gemm_a6w6`` / ``gemm_a6w6_asm``) and is otherwise added by a separate
elementwise pass. Callers pass a bias unconditionally and never branch on the aiter version.
"""

import functools
import inspect
from typing import Optional

import torch

from primus_turbo.common.aiter_utils import get_aiter
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_K_TILE_SIZE,
    MXFP6_TILE_SIZE,
    ScalingGranularity,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    mxfp6_pack_sizes,
)

__all__ = ["GEMMFP6AITERBackend", "gemm_fp6_impl", "gemm_fp6_out_impl"]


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
# than 2 GiB of it, and it does not refuse a larger output: it leaves every byte past 2 GiB
# unwritten (a 98304 x 12288 bf16 output keeps its last 11% as whatever the allocator handed
# out). The backend therefore computes such outputs in row chunks.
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
        **kwargs,
    ) -> bool:
        if m <= 0 or n <= 0 or k <= 0:
            return False
        operands = (a, a_scale, b, b_scale)
        if any(t.dtype != torch.uint8 or t.ndim != 1 or not t.is_contiguous() for t in operands):
            return False
        if len({t.device for t in operands}) != 1 or not is_gfx950_device(a.device):
            return False
        if granularity not in GEMMFP6AITERBackend.SUPPORTED_GRANULARITIES:
            return False
        # The A6W6 GEMM writes bf16 only.
        if out_dtype not in GEMMFP6AITERBackend.SUPPORTED_OUT_DTYPES:
            return False
        if a.numel() != mxfp6_pack_sizes(m, k)[0] or a_scale.numel() != mxfp6_pack_sizes(m, k)[1]:
            return False
        if b.numel() != mxfp6_pack_sizes(n, k)[0] or b_scale.numel() != mxfp6_pack_sizes(n, k)[1]:
            return False
        # gemm_a6w6 pads internally and is correct on unaligned shapes; this rejects shapes that
        # would spend most of a tile on padding.
        if m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_K_TILE_SIZE:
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


_GEMM_FP6_BACKENDS = {BackendType.AITER: GEMMFP6AITERBackend}


def _resolve_backend() -> type:
    """MXFP6 has one backend: honour an explicit request for it, reject any other.

    Not an ``AutoKernelDispatcher``: with one backend there is nothing to tune, and the
    dispatcher derives its key from operand shapes, which blobs do not carry.
    """
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP6)
    backend = BackendType.AITER if choice is None or choice.backend is None else choice.backend
    if backend not in _GEMM_FP6_BACKENDS:
        raise ValueError(
            f"{backend.name} has no MXFP6 GEMM. Supported: {sorted(b.name for b in _GEMM_FP6_BACKENDS)}"
        )
    return _GEMM_FP6_BACKENDS[backend]


def _validate_blobs(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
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
    for name, (operand, scale), (want_operand, want_scale) in (
        ("a", (a, a_scale), mxfp6_pack_sizes(m, k)),
        ("b", (b, b_scale), mxfp6_pack_sizes(n, k)),
    ):
        if operand.numel() != want_operand or scale.numel() != want_scale:
            raise ValueError(
                f"MXFP6 GEMM operand {name} does not match M={m} N={n} K={k}: expected "
                f"{want_operand} operand and {want_scale} scale bytes, got "
                f"{operand.numel()} and {scale.numel()}."
            )
    if not _launch_blobs_in_range(m, n, k):
        raise ValueError(
            f"MXFP6 GEMM M={m} N={n} K={k}: a packed operand one launch reads (B, or a row chunk of A) reaches "
            "2 GiB, past the A6W6 kernels' 32-bit buffer offsets."
        )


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
) -> torch.Tensor:
    """``A[M, K] @ B[N, K].T (+ bias[N])`` on packed operands, into a new ``[M, N]`` tensor."""
    granularity_enum = ScalingGranularity(granularity)
    _validate_blobs(a, a_scale, b, b_scale, m, n, k)
    _check_shape_support(out_dtype, granularity_enum, m, n, k)
    _check_bias(bias, n, a.device)
    if not is_gfx950_device(a.device):
        raise RuntimeError(f"MXFP6 GEMM requires gfx950, got {a.device}.")
    backend = _resolve_backend()
    kwargs = dict(
        a=a,
        a_scale=a_scale,
        b=b,
        b_scale=b_scale,
        m=m,
        n=n,
        k=k,
        out_dtype=out_dtype,
        granularity=granularity_enum,
    )
    if not backend.can_handle(**kwargs):  # pragma: no cover - the checks above cover can_handle
        raise ValueError(f"MXFP6 GEMM backend cannot handle M={m} N={n} K={k}.")
    # bias is not part of the can_handle key: it does not change which shapes a backend takes.
    return backend.execute(**kwargs, bias=bias)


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
) -> None:
    """Body of ``gemm_fp6_out_impl``, kept as a plain function so it is testable off-GPU."""
    granularity_enum = ScalingGranularity(granularity)
    _validate_blobs(a, a_scale, b, b_scale, m, n, k)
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
    backend = _resolve_backend()
    kwargs = dict(
        a=a,
        a_scale=a_scale,
        b=b,
        b_scale=b_scale,
        m=m,
        n=n,
        k=k,
        out_dtype=torch.bfloat16,
        granularity=granularity_enum,
    )
    if not backend.can_handle(**kwargs):  # pragma: no cover - the checks above cover can_handle
        raise ValueError(f"MXFP6 GEMM backend cannot handle M={m} N={n} K={k}.")
    backend.execute(**kwargs, bias=bias, out=out)

    # The GEMM stores with beta=0, i.e. it replaces every element of ``out``. Recorded so a
    # training framework that tracks gradient-buffer ownership (Primus's selective
    # ``main_grad`` clear) may skip zeroing this slice. Not under CUDA graph capture: the
    # record is a Python side effect that a graph replay would not repeat.
    if record_ownership and not torch.cuda.is_current_stream_capturing():
        from primus_turbo.pytorch.core import grad_ownership

        grad_ownership.record_overwrite(out)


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
) -> None:
    """``out[M, N] = A[M, K] @ B[N, K].T (+ bias[N])``, written into a caller-owned buffer.

    The A6W6 GEMM stores with beta=0, so this **overwrites** ``out``; it does not accumulate.
    Writing a weight gradient straight into ``main_grad`` with it is only correct when the
    step has a single contribution to that buffer -- the caller decides that.

    M and N must be multiples of 256 and K of 128, so the launch covers ``out`` exactly
    (``gemm_a6w6`` otherwise allocates a padded output and slices it). ``bias`` goes into the
    store epilogue when aiter has one and is added in place afterwards otherwise.

    ``record_ownership=True`` reports ``out`` to ``primus_turbo.pytorch.core.grad_ownership``
    as fully overwritten (except under CUDA graph capture). Pass it only when ``out`` is a
    gradient buffer the framework may then skip clearing.
    """
    _gemm_fp6_out(a, a_scale, b, b_scale, out, m, n, k, granularity, bias, record_ownership)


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
) -> None:
    return None
