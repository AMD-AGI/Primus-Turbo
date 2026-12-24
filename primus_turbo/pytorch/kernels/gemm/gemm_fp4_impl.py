###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Tuple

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
from primus_turbo.pytorch.core.low_precision import ScalingGranularity, float4_e2m1fn_x2
from primus_turbo.pytorch.core.utils import is_gfx942, is_gfx950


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


# The hipBLASLt and AITER FP4 GEMMs cannot write an output of 2**32 bytes or more: 2**31 elements of a 16-bit
# output, 2**30 of an fp32 one (hipBLASLt accumulating into an fp32 buffer). hipBLASLt finds no algorithm, and AITER
# writes wrong values into the rows of the tile that crosses the boundary. Both refuse such a GEMM.
FP4_GEMM_MAX_OUT_BYTES = 1 << 32


def fp4_gemm_out_fits(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> bool:
    """Whether the NT GEMM ``[M, N] = a [M, K] @ b [N, K]^T`` writes fewer than ``FP4_GEMM_MAX_OUT_BYTES`` bytes of
    ``out_dtype``. Plain arithmetic, safe inside compiled regions."""
    return a.size(0) * b.size(0) * out_dtype.itemsize < FP4_GEMM_MAX_OUT_BYTES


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
        # primus_turbo/common/hip/hipblaslt_matmul/hipblaslt_gemm.cu) and would silently produce
        # garbage on AITER-preshuffled inputs. Refuse the layout cleanly.
        if preshuffled:
            return False
        # It returns a new tensor unless it accumulates: no plain store into a caller's buffer.
        if out is not None and not inplace_add_to_out:
            return False

        supported = True
        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and out.dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            )
        supported &= not is_gfx942()
        written_dtype = out.dtype if inplace_add_to_out and out is not None else out_dtype
        supported &= fp4_gemm_out_fits(a, b, written_dtype)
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
        # hipBLASLt takes the leading dimension off the shape: a row-pitched fp4 operand (the
        # FlyDSL dual quant's) has to be compacted first.
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm_fp4(
            a.contiguous(),
            a_scale_inv,
            b.contiguous(),
            b_scale_inv,
            out_dtype,
            trans_a,
            trans_b,
            trans_c,
            granularity.name,
            1.0 if inplace_add_to_out else 0.0,
            out if inplace_add_to_out else None,
        )


def aiter_gemm_a4w4(a, b, a_scale_inv, b_scale_inv, out_dtype):
    """``aiter.gemm_a4w4`` on a shuffled ``b`` whose rows are padded to whole 256-wide N tiles.

    AITER's 192x256, 224x256, 256x256 and 128x512 asm kernels store the whole last N tile with no
    mask at N, so at a ragged N the extra columns overwrite the start of the next output row
    (ROCm/aiter#9151). Zero rows appended after the shuffle are zero 16-row shuffle blocks, and the
    shuffled scales already have 256-row padding.
    """
    n = b.size(0)
    n_pad = ceil_div(n, 256) * 256
    if n_pad != n:
        pad = b.new_zeros((n_pad - n, b.size(1)), dtype=torch.uint8)
        b = torch.cat((b.view(torch.uint8), pad)).view(b.dtype)
    out = get_aiter().gemm_a4w4(a, b, a_scale_inv, b_scale_inv, dtype=out_dtype, bpreshuffle=True)
    return out if n_pad == n else out[:, :n].contiguous()


class GEMMFP4AITERBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype): it writes bf16 only
    SUPPORTED_DTYPES = {(float4_e2m1fn_x2, float4_e2m1fn_x2, torch.bfloat16)}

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
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        # No store into a caller's buffer.
        if out is not None:
            return False
        # A pre-shuffled scale tensor keeps the canonical shape in uint8.
        if preshuffled and not (
            a_scale_inv.ndim == 2 and a_scale_inv.element_size() == 1 and b_scale_inv.ndim == 2
        ):
            return False
        supported = True
        # TODO: this backend has no beta=1 accumulate epilogue yet.
        supported &= not inplace_add_to_out
        # TODO(ruibin): add gfx1250 support for aiter backend.
        supported &= is_gfx950()
        supported &= fp4_gemm_out_fits(a, b, out_dtype)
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
    def tuning_kwargs(**kwargs):
        # In deployment the quantiser hands this backend its own layout, so the three shuffle
        # launches the raw-E8M0 path pays are not part of its steady state. Time it without
        # them: the bytes are the wrong permutation, which costs nothing and is never read for
        # anything but their timing.
        return {**kwargs, "preshuffled": True}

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
        a, b = a.contiguous(), b.contiguous()  # the row pitch is not an argument here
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


# Both race on raw E8M0, where they take the same operands and each converts them its own way.
# AITER's three shuffle launches are its real cost under that contract; a caller that wants to
# skip them passes `preshuffled=True`, and is then AITER's alone to serve.
_GEMM_FP4_BACKENDS = {
    BackendType.AITER: BackendEntry(GEMMFP4AITERBackend),
    BackendType.HIPBLASLT: BackendEntry(GEMMFP4HipBLASLtBackend),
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
        # An fp4 row is K/2 bytes, so whether it starts on a 128-byte line is the caller's
        # allocation to decide, and the backends do not pay for the misaligned case equally.
        # Same logical shape, two allocations, two answers -- so the stride is part of the key.
        # Not every backend carries the beta=1 epilogue, so a choice tuned for the
        # plain GEMM must not be reused for the accumulating one (a cache hit skips
        # can_handle and would call a backend that ignores `out`).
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
            a.stride(0),
            b.stride(0),
        )


_FP4_BACKEND_FOR_SHAPE: dict = {}


@torch.library.custom_op("primus_turbo::gemm_fp4_impl", mutates_args=(), device_types="cuda")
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
) -> torch.Tensor:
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
    )

    return GEMMFP4KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@gemm_fp4_impl.register_fake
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
) -> torch.Tensor:
    m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
    if trans_c:
        m, n = n, m
    return torch.empty(m, n, dtype=out_dtype, device=a.device)


@torch.library.custom_op("primus_turbo::gemm_fp4_accum_impl", mutates_args={"out"}, device_types="cuda")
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
) -> None:
    """Dense FP4 GEMM that accumulates into ``out`` instead of returning.

    Computes ``out += op(A) @ op(B)``, folding the accumulation into the GEMM
    epilogue (beta=1)
    """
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


@gemm_fp4_accum_impl.register_fake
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
) -> None:
    m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
    if trans_c:
        m, n = n, m
    assert tuple(out.shape) == (m, n), f"out shape {tuple(out.shape)} must equal {(m, n)}"
    return None
