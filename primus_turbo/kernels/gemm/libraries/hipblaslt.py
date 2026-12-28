###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hipBLASLt's GEMMs as the dense GEMM runs them: bf16 / fp16 / fp32, FP8 (tensorwise and MXFP8) and MXFP4, one backend
each. A backend's admission reads the request metadata of its contract where the contract has words
(``kernels/gemm/contracts``), and the forms it runs are its ``TAKES``. Where hipBLASLt computes a contract right is
:data:`~primus_turbo.kernels.gemm.libraries.COMPUTES`."""

import functools

import torch

from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity, float4_e2m1fn_x2
from primus_turbo.kernels._library import KernelBackend
from primus_turbo.kernels._request import meta_contiguous
from primus_turbo.kernels.gemm.contracts._dense import request_meta as dense_request_meta
from primus_turbo.kernels.gemm.contracts._fp4 import contract_of
from primus_turbo.kernels.gemm.contracts._fp8 import _CONTRACT
from primus_turbo.kernels.gemm.contracts._fp8 import request_meta as fp8_request_meta
from primus_turbo.kernels.gemm.libraries import FP8_DTYPES, computes, fp4_gemm_out_fits

__all__ = ["GEMMFP4HipBLASLtBackend", "GEMMFP8HipBLASLtBackend", "GEMMHipBLASLtBackend"]


# ---- bf16 / fp16 / fp32 (the harness gemm) ----

_BF16_DTYPES = ("float32", "float16", "bfloat16")


@functools.lru_cache(maxsize=4096)
def _bf16_takes(meta: tuple) -> bool:
    """Whether hipBLASLt runs a bf16 / fp16 / fp32 call, from its request metadata alone
    (``contracts._dense.request_meta``)."""
    _, (a_shape, a_dtype, *_), _, (b_shape, b_dtype, *_), _, out_dtype, _, add, into = meta
    supported = len(a_shape) == 2 and len(b_shape) == 2
    supported &= a_dtype in _BF16_DTYPES and a_dtype == b_dtype
    written = into[1] if add and into is not None else out_dtype
    supported &= written in (a_dtype, "float32")
    if add:
        supported &= into is not None and meta_contiguous(into[0], into[2])
    return supported


class GEMMHipBLASLtBackend(KernelBackend):
    TAKES = {"gemm": {"write": ["overwrite", "add"], "out": ["same", "fp32"]}}

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(_meta=None, **kwargs) -> bool:
        return _bf16_takes(_meta if _meta is not None else dense_request_meta(**kwargs))

    @staticmethod
    def execute(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        beta = 1.0 if inplace_add_to_out else 0.0
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(
            a, b, out_dtype, trans_a, trans_b, trans_c, beta, out
        )


# ---- FP8: tensorwise and MXFP8 scales (the harnesses gemm_fp8_tensorwise, gemm_mxfp8) ----

_ITEMSIZE = {"float32": 4, "bfloat16": 2, "float16": 2}


@functools.lru_cache(maxsize=4096)
def _fp8_takes(meta: tuple) -> bool:
    """Whether hipBLASLt runs an FP8 call, from its request metadata alone (``contracts._fp8.request_meta``; where it
    computes the contract is :func:`~primus_turbo.kernels.gemm.libraries.computes`, asked apart)."""
    _, a, _, trans_a, b, _, trans_b, out_dtype, trans_c, granularity, add, into, _ = meta
    if len(a[0]) != 2 or len(b[0]) != 2:
        return False
    supported = True
    # the binding takes contiguous operands, and NN, NT or TN once trans_c has exchanged them
    exchanged = (not trans_b, not trans_a) if trans_c else (trans_a, trans_b)
    supported &= meta_contiguous(a[0], a[2]) and meta_contiguous(b[0], b[2]) and exchanged != (True, True)
    if granularity == "MX_BLOCKWISE":
        # NT, or the same with the operands exchanged, in whole blocks: the binding refuses the rest
        supported &= not trans_a and trans_b
        m, k = (a[0][1], a[0][0]) if trans_a else (a[0][0], a[0][1])
        n = b[0][0] if trans_b else b[0][1]
        supported &= m % 16 == 0 and n % 16 == 0 and k % 128 == 0
        # it finds no algorithm for an output of 2**32 bytes or more
        written = into[1] if add and into is not None else out_dtype
        supported &= m * n * _ITEMSIZE.get(written, 4) < 1 << 32
    supported &= granularity in ("TENSORWISE", "MX_BLOCKWISE")
    supported &= (a[1], b[1], out_dtype) in FP8_DTYPES
    if add:
        supported &= into is not None and meta_contiguous(into[0], into[2])
        supported &= into is not None and into[1] in _ITEMSIZE
    return supported


class GEMMFP8HipBLASLtBackend(KernelBackend):
    # row-major operands; an fp32 out only to add into
    TAKES = {
        "gemm_fp8_tensorwise": {"write": ["overwrite", "add"], "out": ["bf16", "fp16", "fp32"]},
        "gemm_mxfp8": {"write": ["overwrite", "add"], "out": ["bf16", "fp16", "fp32"]},
    }

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(
        a,
        a_scale_inv,
        trans_a,
        b,
        b_scale_inv,
        trans_b,
        out_dtype,
        trans_c,
        granularity,
        inplace_add_to_out=False,
        out=None,
        _meta=None,
        **kwargs,
    ) -> bool:
        if _meta is None:
            _meta = fp8_request_meta(
                a,
                a_scale_inv,
                trans_a,
                b,
                b_scale_inv,
                trans_b,
                out_dtype,
                trans_c,
                granularity,
                inplace_add_to_out,
                out,
            )
        arch = _meta[0]
        return bool(arch) and computes(arch, "hipblaslt", _CONTRACT[_meta[9]]) and _fp8_takes(_meta)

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


# ---- MXFP4 on raw E8M0 scales (gemm_mxfp4, no harness) ----

_FP4_DTYPES = (
    (float4_e2m1fn_x2, float4_e2m1fn_x2, torch.float16),
    (float4_e2m1fn_x2, float4_e2m1fn_x2, torch.bfloat16),
)


class GEMMFP4HipBLASLtBackend(KernelBackend):
    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_FP4_DTYPES)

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
        supported &= computes(arch_of(a.device.index), "hipblaslt", contract_of(False))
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
