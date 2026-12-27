###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP4 GEMM: its two backends, hipBLASLt and AITER, and the dispatcher that has them. ``dispatch.py`` chooses.

The operands come quantized, as packed codes and E8M0 inverse scales, raw or already in AITER's layout
(``preshuffled``), two contracts (:func:`contract_of`). There is no harness for MXFP4 GEMMs, so no Kernel Cells either:
both kernels are of a library.
"""

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity, float4_e2m1fn_x2
from primus_turbo.kernels._dispatch import (
    AutoKernelDispatcher,
    BackendEntry,
    KernelBackend,
    TuneCache,
    written_buffer_key,
)
from primus_turbo.kernels.gemm import defaults
from primus_turbo.kernels.gemm.dispatch_aiter import aiter_gemm_a4w4
from primus_turbo.kernels.gemm.dispatch_request import get_gemm_logical_shape

__all__ = ["FP4_GEMM_MAX_OUT_BYTES", "GEMMFP4KernelDispatcher", "contract_of", "fp4_gemm_out_fits"]


def contract_of(preshuffled: bool) -> str:
    """The contract of MXFP4 operands, its key in ``defaults``: raw E8M0 scales, or scales and ``b`` already in
    AITER's layout."""
    return "gemm_mxfp4_preshuffled" if preshuffled else "gemm_mxfp4"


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
    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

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
        supported &= defaults.library(arch_of(a.device.index), "hipblaslt", "gemm_mxfp4")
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


class GEMMFP4AITERBackend(KernelBackend):
    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/aiter"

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
        supported &= defaults.library(arch_of(a.device.index), "aiter", contract_of(preshuffled))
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
        out=None,
        **kwargs,
    ):
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        # An fp4 row is K/2 bytes, so whether it starts on a 128-byte line is the caller's
        # allocation to decide, and the backends do not pay for the misaligned case equally.
        # Same logical shape, two allocations, two answers -- so the stride is part of the key.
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
            written_buffer_key(inplace_add_to_out, out),
            a.stride(0),
            b.stride(0),
        )
