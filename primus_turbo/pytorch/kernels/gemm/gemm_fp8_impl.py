###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
import importlib
from typing import Tuple

import torch

from primus_turbo.pytorch.core import grad_ownership

_torch_custom_op_wrapper = torch.library.custom_op

from primus_turbo.flydsl.gemm.gemm_fp8_kernel import gemm_fp8_tensorwise_flydsl_kernel
from primus_turbo.flydsl.gemm.gemm_mxfp8_kernel import gemm_mxfp8_flydsl_kernel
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
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.utils import (
    build_ck,
    is_gfx942,
    is_gfx950,
    is_gfx1250,
)
from primus_turbo.pytorch.kernels.gemm.gemm_cell import arch_of


def get_gemm_logical_shape(
    a: torch.Tensor, b: torch.Tensor, trans_a: bool, trans_b: bool
) -> Tuple[int, int, int]:
    assert a.ndim == 2 and b.ndim == 2, (
        f"Expected both a and b to be 2D tensors, but got a.ndim={a.ndim}, b.ndim={b.ndim}"
    )
    M = a.shape[1] if trans_a else a.shape[0]
    Ka = a.shape[0] if trans_a else a.shape[1]
    Kb = b.shape[1] if trans_b else b.shape[0]
    N = b.shape[0] if trans_b else b.shape[1]
    assert Ka == Kb, f"GEMM K mismatch: a has K={Ka}, b has K={Kb}"
    return M, N, Ka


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


def _mx1250_can_handle(a, a_scale_inv, b, b_scale_inv, out_dtype, inplace_add_to_out, out) -> bool:
    """Whether gfx1250's MX GEMM (``MX1250_CELL``) takes this NT GEMM."""
    if a.dim() != 2 or b.dim() != 2:
        return False
    shape = (a.shape[0], b.shape[0])
    ok = mx1250_operands_ok(a, a_scale_inv, b, b_scale_inv)
    return ok and mx1250_out_ok(shape, out_dtype, inplace_add_to_out, out)


class GEMMFP8FlyDSLBackend(KernelBackend):
    """FlyDSL fp8 dense GEMM backend: the 8-wave kernels (gfx950); on gfx1250, MX_BLOCKWISE only.

    TENSORWISE: scalar a_scale/b_scale, bf16/fp16 out, arbitrary M/N/K, layouts
    NT/NN/TN (TT unsupported). trans_c via post-hoc transpose.

    MX_BLOCKWISE: NT only, per-operand E4M3/E5M2 (incl. hybrid), bf16/fp16 out,
    per-1x32 raw E8M0 2D scales [M,K//32]/[N,K//32]. The kernel repacks the scales
    to its preshuffled layout, so execute() does no host-side padding.
    """

    SUPPORTED_GRANULARITIES = {ScalingGranularity.TENSORWISE, ScalingGranularity.MX_BLOCKWISE}
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(granularity: ScalingGranularity, **kwargs) -> str | None:
        return MX1250_CELL if granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250() else None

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
        if granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250():
            # ``MX1250_CELL``: NT, operands in gfx1250's MX GEMM layout
            mx_args = (a, a_scale_inv, b, b_scale_inv, out_dtype, inplace_add_to_out, out)
            return not trans_a and trans_b and not trans_c and _mx1250_can_handle(*mx_args)
        supported = True
        if inplace_add_to_out:
            supported &= out is not None and out.dtype == out_dtype
            supported &= out_dtype in (torch.bfloat16, torch.float16)
        # gfx950 (CDNA4) only: kernel uses mfma_f32_16x16x128_f8f6f4, absent on gfx942-.
        supported &= is_gfx950()
        supported &= granularity in GEMMFP8FlyDSLBackend.SUPPORTED_GRANULARITIES
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8FlyDSLBackend.SUPPORTED_DTYPES
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)

        if granularity == ScalingGranularity.MX_BLOCKWISE:
            # NT only; per-operand E4M3/E5M2; raw E8M0 2D scales [M,K//32]/[N,K//32].
            supported &= (not trans_a) and trans_b
            supported &= k % 128 == 0 and k >= 256
            supported &= a_scale_inv.shape == (m, k // 32) and b_scale_inv.shape == (n, k // 32)
            supported &= a_scale_inv.element_size() == 1 and b_scale_inv.element_size() == 1
            supported &= not (inplace_add_to_out and trans_c)
            return supported

        # TENSORWISE: NT/NN/TN native (TT unsupported), scalar per-tensor scales.
        supported &= not (trans_a and trans_b)
        supported &= k > 128  # software pipeline needs >= 2 K tiles: ceil(K/128) >= 2
        supported &= a_scale_inv.numel() == 1 and b_scale_inv.numel() == 1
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
        if granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250():
            from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.entry import gemm_nt_into

            if not inplace_add_to_out:
                out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
            gemm_nt_into(a, a_scale_inv, b, b_scale_inv, out, inplace_add_to_out)
            return out
        if granularity == ScalingGranularity.MX_BLOCKWISE:
            res = gemm_mxfp8_flydsl_kernel(
                a,
                a_scale_inv.view(torch.uint8),
                b,
                b_scale_inv.view(torch.uint8),
                out_dtype=out_dtype,
                beta=1.0 if inplace_add_to_out else 0.0,
                out=out if inplace_add_to_out else None,
            )
            return res.t().contiguous() if trans_c else res

        if trans_c:
            lhs, rhs = b, a
            lhs_scale_inv, rhs_scale_inv = b_scale_inv, a_scale_inv
            trans_lhs, trans_rhs = (not trans_b), (not trans_a)
        else:
            lhs, rhs = a, b
            lhs_scale_inv, rhs_scale_inv = a_scale_inv, b_scale_inv
            trans_lhs, trans_rhs = trans_a, trans_b
        return gemm_fp8_tensorwise_flydsl_kernel(
            lhs,
            lhs_scale_inv,
            rhs,
            rhs_scale_inv,
            trans_a=trans_lhs,
            trans_b=trans_rhs,
            out_dtype=out_dtype,
            trans_c=False,
            beta=1.0 if inplace_add_to_out else 0.0,
            out=out if inplace_add_to_out else None,
        )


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
    def make_key(cls, a, b, trans_a, trans_b, trans_c, out_dtype, granularity, **kwargs):
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        return (m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity)


def mx1250_gemm_direct(a, a_scale_inv, b, b_scale_inv, out_dtype, out=None, allow_overwrite=False):
    """gfx1250's MX GEMM (NT) called directly, as ``gemm_fp8_impl`` or, with ``out``, ``gemm_fp8_accum_impl`` (beta=1
    into ``out``) run it through their default backend (FlyDSL), without torch.library's per-call dispatch or the
    dispatcher's. Returns None where the custom op has to run: off gfx1250, under torch.compile, for tensor
    subclasses (e.g. fake tensors), with an FP8 GEMM backend pinned or auto-tune on, or for a call the FlyDSL
    backend does not take. A torch dispatch mode over real tensors (an op counter, make_fx) and a profiler's op
    rows see the custom op only, not this call. ``allow_overwrite``: ``out`` is a weight's main_grad with this
    wgrad as its only writer, so the first write of a step may replace it
    (``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT``)."""
    if not is_gfx1250() or torch.compiler.is_compiling():
        return None
    if any(t is not None and type(t) is not torch.Tensor for t in (a, a_scale_inv, b, b_scale_inv, out)):
        return None
    pinned = GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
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
    # The store runs the accumulating kernel's config without the read of ``out``: the first write of a step
    # leaves the bits of an add into a cleared ``out``.
    overwrite = accumulate and grad_ownership.first_write_stores(out, allow_overwrite)
    res = out if accumulate else torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
    gemm_nt_into(a, a_scale_inv, b, b_scale_inv, res, accumulate and not overwrite)
    if accumulate:
        torch.autograd.graph.increment_version(out)  # as the custom op's mutation of ``out`` does
    if overwrite:
        # Recorded after the launch: the consumer skips clearing only the slices that were really replaced.
        grad_ownership.record_overwrite(out, first_write=True)
    return res


@_torch_custom_op_wrapper("primus_turbo::gemm_fp8_impl", mutates_args=(), device_types="cuda")
def gemm_fp8_impl(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    default_backend: int,
) -> torch.Tensor:
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
    granularity_enum = ScalingGranularity(granularity)

    kwargs = dict(
        a=a,
        b=b,
        a_scale_inv=a_scale_inv,
        b_scale_inv=b_scale_inv,
        out_dtype=out_dtype,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        granularity=granularity_enum,
    )

    return GEMMFP8KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@_torch_custom_op_wrapper("primus_turbo::gemm_fp8_accum_impl", mutates_args={"out"}, device_types="cuda")
def gemm_fp8_accum_impl(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    out: torch.Tensor,
    default_backend: int,
) -> None:
    """Dense FP8 GEMM that accumulates into ``out`` instead of returning.

    Computes ``out += op(A) @ op(B)``, folding the accumulation into the GEMM
    epilogue (beta=1)
    """
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
    granularity_enum = ScalingGranularity(granularity)

    kwargs = dict(
        a=a,
        b=b,
        a_scale_inv=a_scale_inv,
        b_scale_inv=b_scale_inv,
        out_dtype=out_dtype,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        granularity=granularity_enum,
        inplace_add_to_out=True,
        out=out,
    )

    # The tuner benchmarks a backend by launching it repeatedly, so letting it tune on
    # the caller's buffer would accumulate the wgrad once per warmup and timing
    # iteration.
    if GlobalBackendManager.auto_tune_enabled() and not GEMMFP8KernelDispatcher._is_graph_capturing():
        GEMMFP8KernelDispatcher.tune(**{**kwargs, "out": torch.zeros_like(out)})

    GEMMFP8KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@gemm_fp8_impl.register_fake
def gemm_fp8_impl_meta(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    default_backend: int,
) -> torch.Tensor:
    m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
    if trans_c:
        m, n = n, m
    return torch.empty(m, n, dtype=out_dtype, device=a.device)


@gemm_fp8_accum_impl.register_fake
def gemm_fp8_accum_impl_meta(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    out: torch.Tensor,
    default_backend: int,
) -> None:
    m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
    if trans_c:
        m, n = n, m
    assert tuple(out.shape) == (m, n), f"out shape {tuple(out.shape)} must equal {(m, n)}"
    return None
