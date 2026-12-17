###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Tuple

import torch

from primus_turbo.flydsl.gemm.gemm_mxfp4_kernel import gemm_mxfp4_flydsl_kernel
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
from primus_turbo.pytorch.core.low_precision import ScalingGranularity, float4_e2m1fn_x2
from primus_turbo.pytorch.core.utils import is_gfx942, is_gfx950
from primus_turbo.pytorch.kernels.gemm.gemm_fp4_op_registry import custom_op_once, register_fake_once


def ceil_div(a, b):
    return (a + b - 1) // b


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
    (float4_e2m1fn_x2, float4_e2m1fn_x2, torch.float16),
    (float4_e2m1fn_x2, float4_e2m1fn_x2, torch.bfloat16),
)


class GEMMFP4HipBLASLtBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES)

    # (trans_a, trans_b, trans_c)
    SUPPORTED_LAYOUTS = ((False, True, False),)

    HIPBLASLT_M_MULTIPLE = 16
    HIPBLASLT_N_MULTIPLE = 16
    HIPBLASLT_K_MULTIPLE = 128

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        # HipBLASLt vendor wrapper has no preshuffle plumbing (see
        # csrc/kernels/gemm/hipblaslt_gemm.cu) and would silently produce
        # garbage on AITER-preshuffled inputs. Refuse the layout cleanly.
        if preshuffled:
            return False

        supported = True
        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and out.dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            )
        # No fused-bias epilogue here (only FlyDSL has one, optimize round 7 / P3):
        # reject rather than silently drop the bias, so dispatch falls through instead.
        supported &= kwargs.get("bias") is None
        supported &= not is_gfx942()
        written_dtype = out.dtype if inplace_add_to_out and out is not None else out_dtype
        supported &= fp4_gemm_out_fits(a, b, written_dtype)  # see FP4_GEMM_MAX_OUT_BYTES
        # check ScalingGranularity
        supported &= granularity in GEMMFP4HipBLASLtBackend.SUPPORTED_GRANULARITIES
        # check dtype
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP4HipBLASLtBackend.SUPPORTED_DTYPES
        supported &= (trans_a, trans_b, trans_c) in GEMMFP4HipBLASLtBackend.SUPPORTED_LAYOUTS

        # check dimension. Assume layout is NT.
        supported &= (
            a.size(0) % GEMMFP4HipBLASLtBackend.HIPBLASLT_M_MULTIPLE == 0
            and b.size(0) % GEMMFP4HipBLASLtBackend.HIPBLASLT_N_MULTIPLE == 0
        )

        # NOTE: The k dim is packed for FP4. So it need to multiply 2.
        supported &= (a.size(1) * 2) % GEMMFP4HipBLASLtBackend.HIPBLASLT_K_MULTIPLE == 0 and (
            b.size(1) * 2
        ) % GEMMFP4HipBLASLtBackend.HIPBLASLT_K_MULTIPLE == 0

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        # preshuffled is accepted only so the dispatcher's uniform
        # execute(**kwargs) call works; can_handle already rejected the
        # preshuffled=True case.
        del preshuffled
        # TODO(ruibin): Add padding
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm_fp4(
            a,
            a_scale_inv,
            b,
            b_scale_inv,
            out_dtype,
            trans_a,
            trans_b,
            trans_c,
            granularity.name,
            1.0 if inplace_add_to_out else 0.0,
            out if inplace_add_to_out else None,
        )


class GEMMFP4AITERBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES)

    # (trans_a, trans_b, trans_c)
    SUPPORTED_LAYOUTS = ((False, True, False),)

    AITER_FP4GEMM_M_MULTIPLE = 16
    AITER_FP4GEMM_N_MULTIPLE = 16
    AITER_FP4GEMM_K_MULTIPLE = 32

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        **kwargs,
    ) -> bool:
        del preshuffled  # AITER handles both layouts
        supported = True
        # TODO: this backend has no beta=1 accumulate epilogue yet.
        supported &= not inplace_add_to_out
        # No fused-bias epilogue here (only FlyDSL has one, optimize round 7 / P3):
        # reject rather than silently drop the bias, so dispatch falls through instead.
        supported &= kwargs.get("bias") is None
        # TODO(ruibin): add gfx1250 support for aiter backend.
        supported &= is_gfx950()
        supported &= fp4_gemm_out_fits(a, b, out_dtype)  # see FP4_GEMM_MAX_OUT_BYTES
        # check ScalingGranularity
        supported &= granularity in GEMMFP4AITERBackend.SUPPORTED_GRANULARITIES
        # check dtype
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP4AITERBackend.SUPPORTED_DTYPES
        supported &= (trans_a, trans_b, trans_c) in GEMMFP4AITERBackend.SUPPORTED_LAYOUTS

        # check dimension
        supported &= (
            a.size(0) % GEMMFP4AITERBackend.AITER_FP4GEMM_M_MULTIPLE == 0
            and b.size(0) % GEMMFP4AITERBackend.AITER_FP4GEMM_N_MULTIPLE == 0
            and a.size(1) * 2 % GEMMFP4AITERBackend.AITER_FP4GEMM_K_MULTIPLE == 0
        )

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
        preshuffled: bool = False,
        **kwargs,
    ):
        # gemm_fp4_impl builds the dispatcher kwargs (bias=None always; packed scales only when both are
        # present) and passes all of them to every backend; this backend uses neither, as the stock one.
        # can_handle rejects a non-None bias, so dropping it here is safe.
        assert kwargs.get("bias") is None
        if preshuffled:
            # Fast path: caller guarantees a_scale_inv, b_scale_inv, and b
            # were already produced in the AITER 16x16-tile layout (e.g. via
            # quantize_mxfp4{,_dual}(shuffle_scale=True, shuffle_out=True)).
            # Skip the 3 standalone shuffle kernel launches.
            return aiter_gemm_a4w4(a, b, a_scale_inv, b_scale_inv, out_dtype)

        # NOTE: AITER FP4 GEMM requires shuffled scale and B
        a_scale_inv_shuffled = torch.ops.primus_turbo_cpp_extension.shuffle_scale(a_scale_inv, [16, 16])
        b_scale_inv_shuffled = torch.ops.primus_turbo_cpp_extension.shuffle_scale(b_scale_inv, [16, 16])
        b_shuffled = torch.ops.primus_turbo_cpp_extension.shuffle_weight(b, [16, 16])
        return aiter_gemm_a4w4(a, b_shuffled, a_scale_inv_shuffled, b_scale_inv_shuffled, out_dtype)


class GEMMFP4FlyDSLBackend(KernelBackend):
    """FlyDSL 4-wave MXFP4 dense GEMM backend (gfx950 / CDNA4 only).

    NT only (trans_a=F, trans_b=T), E2M1 fp4 operands, bf16/fp16 out. Per-1x32 E8M0
    block scales [M,K//32]/[N,K//32] are passed straight to ``gemm_mxfp4_flydsl_kernel``,
    which repacks them into the lane-contiguous VGPR-direct layout via a separate
    FlyDSL preshuffle kernel (quant stays generic, mirroring the mxfp8 GEMM). The
    kernel is a whole-loop bare-asm path tuned for 256x256x256 tiles, so M/N/K must
    all be multiples of 256.
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES)

    # (trans_a, trans_b, trans_c)
    SUPPORTED_LAYOUTS = ((False, True, False),)

    FLYDSL_FP4_MN_MULTIPLE = 64
    FLYDSL_FP4_K_MULTIPLE = 64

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:

        # No path for AITER-preshuffled inputs (this backend preshuffles raw E8M0 itself).
        if preshuffled:
            return False

        supported = True
        if inplace_add_to_out:
            supported &= out is not None and out.dtype == out_dtype
            supported &= out_dtype in (torch.bfloat16, torch.float16)
            supported &= not trans_c
        # optimize round 7 / P3: fp32 [N] bias fused into the GEMM epilogue. N comes from
        # b (the NT-layout weight operand), same as the output's column count.
        bias = kwargs.get("bias")
        if bias is not None:
            supported &= bias.ndim == 1 and bias.shape[0] == b.size(0) and not trans_c
        # gfx950 (CDNA4) only: mfma_scale_f32_16x16x128_f8f6f4 is absent below.
        supported &= is_gfx950()
        supported &= granularity in GEMMFP4FlyDSLBackend.SUPPORTED_GRANULARITIES
        supported &= a.ndim == 2 and b.ndim == 2
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP4FlyDSLBackend.SUPPORTED_DTYPES
        supported &= (trans_a, trans_b, trans_c) in GEMMFP4FlyDSLBackend.SUPPORTED_LAYOUTS
        if not supported:
            return False

        m, n = a.size(0), b.size(0)
        k = a.size(1) * 2  # FP4 K dim is packed (2 values / byte)
        mn_mul = GEMMFP4FlyDSLBackend.FLYDSL_FP4_MN_MULTIPLE
        supported &= (m % mn_mul == 0) and (n % mn_mul == 0)
        supported &= k % GEMMFP4FlyDSLBackend.FLYDSL_FP4_K_MULTIPLE == 0

        # Raw E8M0 block scales, 1 byte/elem, [DIM, K//32] (the GEMM wrapper preshuffles
        # them into its lane-contiguous layout).
        def _scale_ok(s, dim):
            return s.ndim == 2 and s.shape[0] == dim and s.shape[1] * 64 <= k * 2 and s.element_size() == 1

        supported &= _scale_ok(a_scale_inv, m)
        supported &= _scale_ok(b_scale_inv, n)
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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        # preshuffled accepted only so the dispatcher's uniform execute(**kwargs)
        # call works; can_handle already rejected the preshuffled=True case.
        del preshuffled
        # Raw E8M0 block scales ([DIM, K/32], 1 byte/elem) are passed straight through;
        # the FlyDSL GEMM wrapper repacks them into its lane-contiguous layout via a
        # separate preshuffle kernel on the same stream (quant stays generic). The
        # whole-loop kernel consumes any K % 256 (KI//2 pairs + MFMA-only odd tail).
        return gemm_mxfp4_flydsl_kernel(
            a,
            a_scale_inv,
            b,
            b_scale_inv,
            out_dtype=out_dtype,
            trans_c=trans_c,
            beta=1.0 if inplace_add_to_out else 0.0,
            out=out if inplace_add_to_out else None,
            bias=kwargs.get("bias"),  # optimize round 7 / P3: fused into the _CSTORE epilogue
            a_scale_packed=kwargs.get("a_scale_packed"),
            b_scale_packed=kwargs.get("b_scale_packed"),
        )


def _add_packed_scales(kwargs, a_scale_packed, b_scale_packed):
    # Only the FlyDSL backend takes these (as ready-made preshuffle output); left out
    # entirely otherwise so backends without **kwargs never see them.
    if a_scale_packed is not None and b_scale_packed is not None:
        kwargs.update(a_scale_packed=a_scale_packed, b_scale_packed=b_scale_packed)


_GEMM_FP4_BACKENDS = {
    BackendType.AITER: BackendEntry(GEMMFP4AITERBackend, autotune=False),
    BackendType.HIPBLASLT: BackendEntry(GEMMFP4HipBLASLtBackend),
    BackendType.FLYDSL: BackendEntry(GEMMFP4FlyDSLBackend, autotune=False),
}


class GEMMFP4KernelDispatcher(AutoKernelDispatcher):
    _backends = _GEMM_FP4_BACKENDS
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
        preshuffled=False,
        inplace_add_to_out=False,
        **kwargs,
    ):
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        # Not every backend carries the beta=1 epilogue, so a choice tuned for the
        # plain GEMM must not be reused for the accumulating one (a cache hit skips
        # can_handle and would call a backend that ignores `out`). Same reasoning
        # for bias (optimize round 7 / P3): only FlyDSL fuses it.
        return (
            m,
            n,
            k,
            a.dtype,
            b.dtype,
            out_dtype,
            trans_a,
            trans_b,
            trans_c,
            granularity,
            preshuffled,
            inplace_add_to_out,
            kwargs.get("bias") is not None,
        )


# Registered through gemm_fp4_op_registry: when the stock module's op is already there, its schema lacks this one's bias
# and packed scales, so this definition stays a plain Python function instead of replacing it.
@custom_op_once("primus_turbo::gemm_fp4_impl", mutates_args=(), device_types="cuda", on_duplicate="plain")
def gemm_fp4_impl(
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
    preshuffled: bool = False,
    bias: Optional[torch.Tensor] = None,
    a_scale_packed: Optional[torch.Tensor] = None,
    b_scale_packed: Optional[torch.Tensor] = None,
    allow_narrow_n_tile: bool = True,
) -> torch.Tensor:
    del allow_narrow_n_tile  # the P3 kernel has no narrow-tile choice
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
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
        preshuffled=preshuffled,
        bias=bias,
    )
    _add_packed_scales(kwargs, a_scale_packed, b_scale_packed)

    return GEMMFP4KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@register_fake_once(gemm_fp4_impl, "gemm_fp4_impl")
def gemm_fp4_impl_meta(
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
    preshuffled: bool = False,
    bias: Optional[torch.Tensor] = None,
    a_scale_packed: Optional[torch.Tensor] = None,
    b_scale_packed: Optional[torch.Tensor] = None,
    allow_narrow_n_tile: bool = True,
) -> torch.Tensor:
    del allow_narrow_n_tile  # the P3 kernel has no narrow-tile choice
    m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
    if trans_c:
        m, n = n, m
    return torch.empty(m, n, dtype=out_dtype, device=a.device)


@custom_op_once("primus_turbo::gemm_fp4_accum_impl", mutates_args={"out"}, device_types="cuda")
def gemm_fp4_accum_impl(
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
    preshuffled: bool = False,
    allow_narrow_n_tile: bool = True,
) -> None:
    """Dense FP4 GEMM that accumulates into ``out`` instead of returning.

    Computes ``out += op(A) @ op(B)``, folding the accumulation into the GEMM
    epilogue (beta=1)
    """
    del allow_narrow_n_tile  # the P3 kernel has no narrow-tile choice
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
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
        preshuffled=preshuffled,
        inplace_add_to_out=True,
        out=out,
    )

    # The tuner benchmarks a backend by launching it repeatedly, so letting it tune on
    # the caller's buffer would accumulate the wgrad once per warmup and timing
    # iteration. Prime the cache on a scratch buffer first: the tune key ignores `out`,
    # so the dispatch below hits that cache and runs exactly once on the real buffer.
    # Zeroed, not empty -- beta=1 reads the buffer back and NaNs would skew the timings.
    if GlobalBackendManager.auto_tune_enabled() and not GEMMFP4KernelDispatcher._is_graph_capturing():
        GEMMFP4KernelDispatcher.tune(**{**kwargs, "out": torch.zeros_like(out)})

    GEMMFP4KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@register_fake_once(gemm_fp4_accum_impl, "gemm_fp4_accum_impl")
def gemm_fp4_accum_impl_meta(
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
    preshuffled: bool = False,
    allow_narrow_n_tile: bool = True,
) -> None:
    del allow_narrow_n_tile  # the P3 kernel has no narrow-tile choice
    m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
    if trans_c:
        m, n = n, m
    assert tuple(out.shape) == (m, n), f"out shape {tuple(out.shape)} must equal {(m, n)}"
    return None


def _gemm_fp4_impl_eager(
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
    preshuffled: bool = False,
    bias: Optional[torch.Tensor] = None,
    a_scale_packed: Optional[torch.Tensor] = None,
    b_scale_packed: Optional[torch.Tensor] = None,
    allow_narrow_n_tile: bool = True,
) -> torch.Tensor:
    """Host-dispatch body: same kwargs as gemm_fp4_impl, no torch.library wrapper.

    ``preshuffled`` is forwarded to the dispatcher exactly like the custom-op path. Only the AITER backend
    shuffles raw inputs itself and so would shuffle preshuffled ones twice; hipBLASLt and FlyDSL would read
    shuffled data as raw, so their ``can_handle`` rejects ``preshuffled=True``.
    """
    del allow_narrow_n_tile  # the P3 kernel has no narrow-tile choice
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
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
        preshuffled=preshuffled,
        bias=bias,
    )
    _add_packed_scales(kwargs, a_scale_packed, b_scale_packed)
    return GEMMFP4KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


import os as _os_fp4_dispatch

if (
    _os_fp4_dispatch.getenv("FLUX_FP4_DISPATCH", "").strip().lower() == "host_dispatch"
    or _os_fp4_dispatch.getenv("FLUX_FP4_HOST_DISPATCH", "0") == "1"
):
    # Keep the registered custom op for torch.compile tracing (fullgraph).
    # Eager (non-compiled) calls skip the torch.library dispatcher.
    _gemm_fp4_impl_custom_op = gemm_fp4_impl

    def gemm_fp4_impl(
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
        preshuffled: bool = False,
        bias: Optional[torch.Tensor] = None,
        a_scale_packed: Optional[torch.Tensor] = None,
        b_scale_packed: Optional[torch.Tensor] = None,
        allow_narrow_n_tile: bool = True,
    ) -> torch.Tensor:
        del allow_narrow_n_tile  # the P3 kernel has no narrow-tile choice
        if torch.compiler.is_compiling():
            return _gemm_fp4_impl_custom_op(
                a,
                a_scale_inv,
                trans_a,
                b,
                b_scale_inv,
                trans_b,
                out_dtype,
                trans_c,
                granularity,
                default_backend,
                preshuffled=preshuffled,
                bias=bias,
                a_scale_packed=a_scale_packed,
                b_scale_packed=b_scale_packed,
            )
        return _gemm_fp4_impl_eager(
            a,
            a_scale_inv,
            trans_a,
            b,
            b_scale_inv,
            trans_b,
            out_dtype,
            trans_c,
            granularity,
            default_backend,
            preshuffled,
            bias,
            a_scale_packed,
            b_scale_packed,
        )


# Last in the module, after the ops above are defined: the stock module registers the primus_turbo::gemm_fp4_* ops when it
# loads, so a module-level import at the top would define them before this module's (gemm_fp4_op_registry). The names stay
# attributes of this module because execute and the can_handle methods above call them and the selector exposes them.
from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock import (  # noqa: E402
    aiter_gemm_a4w4,
    fp4_gemm_out_fits,
)
