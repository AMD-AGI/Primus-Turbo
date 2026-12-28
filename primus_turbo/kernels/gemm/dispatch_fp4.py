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

from primus_turbo.common.backend import BackendType
from primus_turbo.kernels._dispatch import (
    AutoKernelDispatcher,
    BackendEntry,
    TuneCache,
    written_buffer_key,
)
from primus_turbo.kernels.gemm.contracts._fp4 import contract_of
from primus_turbo.kernels.gemm.dispatch_request import get_gemm_logical_shape
from primus_turbo.kernels.gemm.libraries import FP4_GEMM_MAX_OUT_BYTES, fp4_gemm_out_fits
from primus_turbo.kernels.gemm.libraries.aiter import GEMMFP4AITERBackend
from primus_turbo.kernels.gemm.libraries.hipblaslt import GEMMFP4HipBLASLtBackend

__all__ = ["FP4_GEMM_MAX_OUT_BYTES", "GEMMFP4KernelDispatcher", "contract_of", "fp4_gemm_out_fits"]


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
