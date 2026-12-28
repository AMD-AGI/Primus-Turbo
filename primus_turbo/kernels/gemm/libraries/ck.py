###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CK's GEMMs as the dense GEMM runs them: FP8 with tensorwise, rowwise or blockwise scales. Its admission reads the
request metadata of the contract (``kernels/gemm/contracts/_fp8.py``), and the forms it runs are its ``TAKES``. CK
runs only where it is built (``build_ck``); where it computes a contract right is
:data:`~primus_turbo.kernels.gemm.libraries.COMPUTES`."""

import functools

import torch

from primus_turbo.common.device import build_ck
from primus_turbo.common.low_precision import ScalingGranularity
from primus_turbo.kernels._library import KernelBackend
from primus_turbo.kernels.gemm.contracts._fp8 import _CONTRACT
from primus_turbo.kernels.gemm.contracts._fp8 import request_meta as fp8_request_meta
from primus_turbo.kernels.gemm.libraries import FP8_DTYPES, computes

__all__ = ["GEMMFP8CKBackend"]


@functools.lru_cache(maxsize=4096)
def _fp8_takes(meta: tuple) -> bool:
    """Whether CK runs an FP8 call, from its request metadata alone (``contracts._fp8.request_meta``; whether it is
    built, and where it computes the contract, are asked apart)."""
    _, a, _, trans_a, b, _, trans_b, out_dtype, trans_c, granularity, add, _, _ = meta
    # This backend has no beta=1 accumulate epilogue.
    if add or len(a[0]) != 2 or len(b[0]) != 2:
        return False
    supported = granularity in ("TENSORWISE", "ROWWISE", "BLOCKWISE")
    supported &= (a[1], b[1], out_dtype) in FP8_DTYPES
    if trans_c:
        lhs, rhs = b[0], a[0]
        trans_lhs, trans_rhs = (not trans_b), (not trans_a)
    else:
        lhs, rhs = a[0], b[0]
        trans_lhs, trans_rhs = trans_a, trans_b
    k = lhs[0] if trans_lhs else lhs[1]
    n = rhs[0] if trans_rhs else rhs[1]
    # Measured on gfx950: outside these limits the kernel writes wrong or no values for part of
    # the output, and other ones from run to run.
    supported &= n % 8 == 0
    if trans_lhs:
        supported &= lhs[1] % 4 == 0
    # Both operands transposed: no instance, it raises at run time.
    supported &= not (trans_lhs and trans_rhs)
    # NT / NN layout (transA == False): the contraction dim k must be a multiple of 32.
    if not trans_lhs:
        supported &= k % 32 == 0
    if granularity == "BLOCKWISE":
        # n in whole blocks of 128 in every layout: TN with any other n is wrong on gfx942 and gfx950 (about 8 to
        # 18 dB), NT and NN refuse it. k too, for NT and NN.
        supported &= n % 128 == 0
        if not trans_lhs:
            supported &= k % 128 == 0
        # BLOCKWISE runs CK's ABQuant CompV3 pipeline built with its default
        # HasHotLoop = true, TailNum = Full variant, which computes at least two
        # K tiles (K_Tile = 128 in every BLOCKWISE tile config). With a single
        # K tile (k <= 128) it adds a second, out-of-range tile: wrong results
        # in the NT layout. Leave those shapes to another backend.
        supported &= k > 128
    return supported


class GEMMFP8CKBackend(KernelBackend):
    TAKES = {
        "gemm_fp8_tensorwise": {"out": ["bf16", "fp16"]},
        "gemm_fp8_rowwise": {"out": ["bf16", "fp16"]},
        "gemm_fp8_blockwise": {"out": ["bf16", "fp16"], "trans_c": [False, True]},
    }

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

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
        # the CK backend compiled into this build, and computing the contract right here
        if not arch or not build_ck() or not computes(arch, "ck", _CONTRACT[_meta[9]]):
            return False
        return _fp8_takes(_meta)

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
        **kwargs,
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
