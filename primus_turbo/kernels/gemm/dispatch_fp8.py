###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dense GEMM for FP8 operands (tensorwise, rowwise, blockwise and MXFP8 scales): which kernel runs a call.

:func:`gemm_fp8` returns the product and :func:`gemm_fp8_add` adds it to a tensor. The operands come quantized,
as codes and inverse scales. The caller may name a backend to try first (``preferred``, a user's
``Float8QuantConfig.default_backend``); without one the operator has a default per granularity.
"""

import functools
import importlib

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of, build_ck, is_gfx942, is_gfx950, is_gfx1250
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.kernels._dispatch import (
    AutoKernelDispatcher,
    BackendEntry,
    DispatchSource,
    KernelBackend,
    TuneCache,
    _record_dispatch,
    written_buffer_key,
)
from primus_turbo.kernels.gemm.dispatch import get_gemm_logical_shape

__all__ = ["adds_mx_into", "gemm_fp8", "gemm_fp8_add", "gemm_mxfp8_direct", "prefers_nt"]

# ---- which kernel by default ----

_DEFAULT = {
    ScalingGranularity.TENSORWISE: BackendType.HIPBLASLT,
    ScalingGranularity.ROWWISE: BackendType.TRITON,
    ScalingGranularity.BLOCKWISE: BackendType.TRITON,
    # The Turbo HIP Cell is faster on most shapes but does not repeat bit for bit, so it runs only where it is asked
    # for.
    ScalingGranularity.MX_BLOCKWISE: BackendType.HIPBLASLT,
}


def _default(granularity: ScalingGranularity, preferred: BackendType | None) -> BackendChoice:
    """The default backend: the caller's ``preferred`` one, else the granularity's. gfx1250 has one MXFP8 kernel, its
    FlyDSL Cell (hipBLASLt's MX GEMM is not correct there), so nothing else is tried first."""
    if granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250():
        return BackendChoice(backend=BackendType.FLYDSL)
    return BackendChoice(backend=preferred or _DEFAULT[granularity])


def prefers_nt() -> bool:
    """Whether the gradients of an NT product are better computed as NT products of transposed operands: only
    gfx942 has kernels tuned for the other layouts."""
    return not is_gfx942()


# ---- the backends ----


_COMMON_SUPPORTED_DTYPES = (
    (float8_e4m3, float8_e4m3, torch.float16),
    (float8_e4m3, float8_e4m3, torch.bfloat16),
    (float8_e5m2, float8_e5m2, torch.float16),
    (float8_e5m2, float8_e5m2, torch.bfloat16),
)

_HYBRID_SUPPORTED_DTYPES = (
    (float8_e4m3, float8_e5m2, torch.float16),
    (float8_e4m3, float8_e5m2, torch.bfloat16),
    (float8_e5m2, float8_e4m3, torch.float16),
    (float8_e5m2, float8_e4m3, torch.bfloat16),
)


class GEMMFP8HipBLASLtBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    # (trans_a, trans_b, trans_c)
    SUPPORTED_LAYOUTS = (
        (False, False, False),
        (False, True, False),
        (True, False, False),
    )

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        supported = True
        if granularity == ScalingGranularity.MX_BLOCKWISE:
            supported &= not is_gfx942()
            supported &= not is_gfx1250()  # its MX GEMM is not correct there
            # NT, or the same with the operands exchanged, in whole blocks: the binding refuses the rest
            supported &= not trans_a and trans_b
            m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
            supported &= m % 16 == 0 and n % 16 == 0 and k % 128 == 0
            # it finds no algorithm for an output of 2**32 bytes or more
            written = out.dtype if inplace_add_to_out and out is not None else out_dtype
            supported &= m * n * written.itemsize < 1 << 32
        # check ScalingGranularity
        supported &= granularity in GEMMFP8HipBLASLtBackend.SUPPORTED_GRANULARITIES
        # check dtype
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8HipBLASLtBackend.SUPPORTED_DTYPES

        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and out.dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            )

        # TODO:
        # check layout
        # supported &= (trans_a, trans_b, trans_c) in GEMMFP8HipBLASLtBackend.SUPPORTED_LAYOUTS
        # TODO:
        # check shape

        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        beta = 1.0 if inplace_add_to_out else 0.0
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm_fp8(
            a,
            a_scale_inv,
            b,
            b_scale_inv,
            out_dtype,
            trans_a,
            trans_b,
            trans_c,
            granularity.name,
            beta,
            out,
        )


class GEMMFP8CKBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
        ScalingGranularity.BLOCKWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        **kwargs,
    ) -> bool:
        supported = True
        # This backend has no beta=1 accumulate epilogue.
        supported &= not inplace_add_to_out
        # check the CK backend was compiled into this build
        supported &= build_ck()
        supported &= not is_gfx1250()
        # check ScalingGranularity
        supported &= granularity in GEMMFP8CKBackend.SUPPORTED_GRANULARITIES
        # check dtype
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8CKBackend.SUPPORTED_DTYPES

        if trans_c:
            lhs, rhs = b, a
            trans_lhs, trans_rhs = (not trans_b), (not trans_a)
        else:
            lhs, rhs = a, b
            trans_lhs, trans_rhs = trans_a, trans_b

        k = lhs.shape[0] if trans_lhs else lhs.shape[1]
        n = rhs.shape[0] if trans_rhs else rhs.shape[1]

        # NT / NN layout (transA == False): the contraction dim k must be a
        # multiple of 32.
        if not trans_lhs:
            supported &= k % 32 == 0
            # BLOCKWISE additionally requires k, n multiples of 128.
            if granularity == ScalingGranularity.BLOCKWISE:
                supported &= (k % 128 == 0) and (n % 128 == 0)

        # BLOCKWISE runs CK's ABQuant CompV3 pipeline built with its default
        # HasHotLoop = true, TailNum = Full variant, which computes at least two
        # K tiles (K_Tile = 128 in every BLOCKWISE tile config). With a single
        # K tile (k <= 128) it adds a second, out-of-range tile: wrong results
        # in the NT layout. Leave those shapes to another backend.
        if granularity == ScalingGranularity.BLOCKWISE:
            supported &= k > 128

        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
    ):
        if trans_c:
            lhs, rhs = b, a
            lhs_scale_inv, rhs_scale_inv = b_scale_inv, a_scale_inv
            trans_lhs = not trans_b
            trans_rhs = not trans_a
        else:
            lhs, rhs = a, b
            lhs_scale_inv, rhs_scale_inv = a_scale_inv, b_scale_inv
            trans_lhs = trans_a
            trans_rhs = trans_b

        return torch.ops.primus_turbo_cpp_extension.ck_gemm_fp8(
            lhs, rhs, lhs_scale_inv, rhs_scale_inv, trans_lhs, trans_rhs, out_dtype, granularity.name
        )


_TRITON_CELLS = {
    ScalingGranularity.TENSORWISE: "fp8_tensorwise_persistent_triton",
    ScalingGranularity.ROWWISE: "fp8_rowwise_persistent_triton",
    ScalingGranularity.BLOCKWISE: "fp8_blockwise_autotune_triton",
}


@functools.lru_cache(maxsize=None)
def _triton_cell(granularity: ScalingGranularity, arch: str):
    # Imported at the first call, by module path: a manifest is not needed to run a Cell (nor PyYAML).
    cell = f"primus_turbo.kernels.gemm.{arch}.{_TRITON_CELLS[granularity]}"
    return importlib.import_module(f"{cell}.src.entry").gemm_fp8_into


class GEMMFP8TritonBackend(KernelBackend):
    """Triton persistent-kernel backend for FP8 GEMM: one Kernel Cell per granularity and architecture.

    Supports:
      - TENSORWISE: per-tensor scaling (all layouts), including HYBRID format
      - ROWWISE: per-row/per-col vector scaling (all layouts)
      - BLOCKWISE: block-wise scaling with three layouts:
          NT/RCR (forward), NN/RRR (grad_X), TN/CRR (grad_W)
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
        ScalingGranularity.BLOCKWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(a: torch.Tensor, granularity: ScalingGranularity, **kwargs) -> str:
        return f"gemm/{arch_of(a.device.index)}/{_TRITON_CELLS[granularity]}"

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= granularity in GEMMFP8TritonBackend.SUPPORTED_GRANULARITIES
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8TritonBackend.SUPPORTED_DTYPES
        # Only the TENSORWISE kernel implements the beta=1 epilogue; the ROWWISE /
        # BLOCKWISE ones would ignore `out` and silently produce no gradient.
        if inplace_add_to_out:
            supported &= granularity == ScalingGranularity.TENSORWISE
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        kernel = _triton_cell(granularity, arch_of(a.device.index))
        if granularity == ScalingGranularity.TENSORWISE:
            if trans_c:  # C^T = op(B)^T @ op(A)^T: the kernel writes, and reads back, a row-major output
                a, a_scale_inv, b, b_scale_inv = b, b_scale_inv, a, a_scale_inv
                trans_a, trans_b = not trans_b, not trans_a
            if out is None:
                out = torch.empty(
                    get_gemm_logical_shape(a, b, trans_a, trans_b)[:2], dtype=out_dtype, device=a.device
                )
            kernel(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b, 1.0 if inplace_add_to_out else 0.0)
            return out

        assert not inplace_add_to_out, (
            f"Fused accumulation into `out` is only implemented for TENSORWISE, got {granularity}"
        )
        m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
        out = torch.empty((n, m) if trans_c else (m, n), dtype=out_dtype, device=a.device)
        kernel(a, a_scale_inv, b, b_scale_inv, out.T if trans_c else out, trans_a, trans_b)
        return out


class GEMMFP8TurboBackend(KernelBackend):
    """Hand-tuned MXFP8 GEMM kernel for GFX950 (MI350/MI355).

    Supports MX_BLOCKWISE only. NT layout. Tile 256x256x128.
    Shape constraints: m,n % 16 == 0, k % 128 == 0, k >= 384.
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "gemm/gfx950/mxfp8_nt_4wave_hip"  # its source, compiled into the extension

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        **kwargs,
    ) -> bool:
        supported = True
        # This backend has no beta=1 accumulate epilogue.
        supported &= not inplace_add_to_out
        supported &= is_gfx950()
        supported &= granularity in GEMMFP8TurboBackend.SUPPORTED_GRANULARITIES
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8TurboBackend.SUPPORTED_DTYPES
        supported &= not trans_a and trans_b and not trans_c
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        supported &= m % 16 == 0 and n % 16 == 0 and k % 128 == 0 and k >= 384
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
    ):
        return torch.ops.primus_turbo_cpp_extension.turbo_gemm_fp8(
            a, a_scale_inv, b, b_scale_inv, out_dtype, trans_a, trans_b, trans_c, granularity.name
        )


# The Kernel Cell that runs every dense MXFP8 GEMM on gfx1250
MX1250_CELL = "gemm/gfx1250/mxfp8_nt_tdm_flydsl"


def mx1250_operands_ok(a, a_scale_inv, b, b_scale_inv, batch: tuple = ()) -> bool:
    """Operands in gfx1250's MX GEMM layout, the one its FlyDSL MX GEMMs are given: E4M3 ``a [M, K]`` and
    ``b [*batch, N, K]`` in dense 16x16 blocks (K % 128 == 0 as the quantizers pad it, N % 16 == 0; ``a``'s storage
    holding its last 16-row block, as the quantizers allocate it), both 16-byte aligned, with packed E8M0 scales
    ``[.., ceil(rows / 32), K / 128, 32, 4]``."""
    k = a.shape[-1]
    ok = b.shape[-1] == k and k % 128 == 0 and b.shape[-2] % 16 == 0 and b.is_contiguous()
    ok = ok and a.is_contiguous()
    for t, scale, lead in ((a, a_scale_inv, ()), (b, b_scale_inv, batch)):
        ok = ok and t.dtype == torch.float8_e4m3fn and t.data_ptr() % 16 == 0 and scale.is_contiguous()
        ok = ok and scale.shape == (*lead, -(-t.shape[-2] // 32), k // 128, 32, 4)
    return ok


def mx1250_out_ok(shape: tuple, out_dtype, inplace_add_to_out: bool, out) -> bool:
    """What gfx1250's MX GEMMs write: a bf16 result, or beta=1 into a contiguous bf16 / fp32 ``out`` of ``shape``."""
    if not inplace_add_to_out:
        return out_dtype == torch.bfloat16
    ok = out is not None and out.dtype in (torch.bfloat16, torch.float32) and out.shape == shape
    return ok and out.is_contiguous() and out.data_ptr() % 16 == 0


def mx1250_only_flydsl(choice: BackendChoice | None) -> bool:
    """Whether a user's choice leaves gfx1250's MXFP8 GEMMs to their one backend, FlyDSL."""
    return choice is None or (choice.backend in (None, BackendType.FLYDSL) and not choice.auto_tune)


def _mx1250_can_handle(a, a_scale_inv, b, b_scale_inv, out_dtype, inplace_add_to_out, out) -> bool:
    """Whether gfx1250's MX GEMM (``MX1250_CELL``) takes this NT GEMM."""
    if a.dim() != 2 or b.dim() != 2:
        return False
    shape = (a.shape[0], b.shape[0])
    ok = mx1250_operands_ok(a, a_scale_inv, b, b_scale_inv)
    return ok and mx1250_out_ok(shape, out_dtype, inplace_add_to_out, out)


class GEMMFP8FlyDSLBackend(KernelBackend):
    """The dense MXFP8 GEMM of gfx1250 (``MX1250_CELL``): NT, operands in gfx1250's MX GEMM layout."""

    @staticmethod
    def kernel_id(**kwargs) -> str | None:
        return MX1250_CELL if is_gfx1250() else None

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        if granularity != ScalingGranularity.MX_BLOCKWISE or not is_gfx1250():
            return False
        nt = not trans_a and trans_b and not trans_c
        return nt and _mx1250_can_handle(a, a_scale_inv, b, b_scale_inv, out_dtype, inplace_add_to_out, out)

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.entry import gemm_nt_into

        if not inplace_add_to_out:
            out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
        gemm_nt_into(a, a_scale_inv, b, b_scale_inv, out, inplace_add_to_out)
        return out


_GEMM_FP8_BACKENDS = {
    BackendType.TURBO: BackendEntry(GEMMFP8TurboBackend),
    BackendType.HIPBLASLT: BackendEntry(GEMMFP8HipBLASLtBackend),
    BackendType.CK: BackendEntry(GEMMFP8CKBackend),
    BackendType.TRITON: BackendEntry(GEMMFP8TritonBackend),
    BackendType.FLYDSL: BackendEntry(GEMMFP8FlyDSLBackend),
}


class GEMMFP8KernelDispatcher(AutoKernelDispatcher):
    _backends = _GEMM_FP8_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
        cls,
        a,
        b,
        trans_a,
        trans_b,
        trans_c,
        out_dtype,
        granularity,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        into = written_buffer_key(inplace_add_to_out, out)
        return (m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity, into)


# ---- the calls ----


def _pinned() -> BackendChoice | None:
    return GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)


def gemm_fp8(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: ScalingGranularity,
    preferred: BackendType | None = None,
) -> torch.Tensor:
    """``op(a) @ op(b)`` in ``out_dtype``, transposed when ``trans_c``."""
    return GEMMFP8KernelDispatcher.dispatch(
        _default(granularity, preferred),
        _pinned(),
        a=a,
        b=b,
        a_scale_inv=a_scale_inv,
        b_scale_inv=b_scale_inv,
        out_dtype=out_dtype,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        granularity=granularity,
    )


def gemm_fp8_add(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: ScalingGranularity,
    out: torch.Tensor,
    preferred: BackendType | None = None,
) -> None:
    """``out += op(a) @ op(b)`` (transposed when ``trans_c``) in one kernel, its epilogue at beta=1.

    hipBLASLt, the tensorwise Triton Cell and gfx1250's MXFP8 Cell accumulate. Another backend does not take the
    call: pinned, it raises, and auto-tune leaves it out."""
    GEMMFP8KernelDispatcher.dispatch(
        _default(granularity, preferred),
        _pinned(),
        a=a,
        b=b,
        a_scale_inv=a_scale_inv,
        b_scale_inv=b_scale_inv,
        out_dtype=out_dtype,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        granularity=granularity,
        inplace_add_to_out=True,
        out=out,
    )


def adds_mx_into(out: torch.Tensor) -> bool:
    """Whether gfx1250's MXFP8 GEMM adds into ``out`` in its epilogue: a bf16 or fp32 tensor, contiguous and 16-byte
    aligned, with the Cell's backend the one that runs (no other pinned) and no auto-tune asked for this
    operator."""
    return mx1250_only_flydsl(_pinned()) and mx1250_out_ok(out.shape, None, True, out)


def gemm_mxfp8_direct(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
    out: torch.Tensor | None = None,
    may_store: bool = False,
) -> tuple[torch.Tensor, bool] | None:
    """gfx1250's MXFP8 GEMM (NT) without the steps of the dispatcher, where they could only end at its Cell: with no
    backend pinned, no auto-tune, and operands the Cell takes; ``None`` otherwise, and on another architecture.
    The call is recorded as the dispatcher's.

    Returns the result, a new tensor or ``out`` with the product added, and whether ``out`` was replaced instead,
    which ``may_store`` allows: the store runs the accumulating kernel's config without the read of ``out``, so
    it leaves the bits of an add into a cleared ``out``."""
    if not is_gfx1250():
        return None
    pinned = _pinned()
    if pinned is not None and (pinned.backend is not None or pinned.auto_tune):
        return None
    if GlobalBackendManager.auto_tune_enabled():
        return None
    accumulate = out is not None
    if not _mx1250_can_handle(a, a_scale_inv, b, b_scale_inv, out_dtype, accumulate, out):
        return None
    from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.entry import gemm_nt_into

    mx = ScalingGranularity.MX_BLOCKWISE
    key = dict(a=a, b=b, trans_a=False, trans_b=True, trans_c=False, out_dtype=out_dtype, granularity=mx)
    _record_dispatch(
        GEMMFP8KernelDispatcher, BackendType.FLYDSL, DispatchSource.DEFAULT, key, GEMMFP8FlyDSLBackend
    )
    res = out if accumulate else torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
    stored = accumulate and may_store
    gemm_nt_into(a, a_scale_inv, b, b_scale_inv, res, accumulate and not stored)
    return res, stored
