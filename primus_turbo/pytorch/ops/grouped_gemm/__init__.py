###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The grouped GEMM of PyTorch: :func:`grouped_gemm` (bf16 / fp16, ``bf16.py``) and :func:`grouped_gemm_fp8` (FP8 and
MXFP8, with their quantization, ``fp8.py``); ``wgrad_merge.py`` makes the operands of several micro-batches' weight
gradients those of one. What a Kernel Cell of the operator implements is in ``contracts/``, and which kernel runs a
call in ``dispatch/`` (``dispatch/api.py`` is what the files here call).

As for ``gemm``, ``primus_turbo.pytorch.ops.grouped_gemm`` is this package to an import statement and the function to
attribute access (``turbo.ops.grouped_gemm(...)``), because ``ops/__init__.py`` exports the function under the
package's name. So take a module of it with ``from primus_turbo.pytorch.ops.grouped_gemm import fp8``, not
``import primus_turbo.pytorch.ops.grouped_gemm.fp8 as fp8``, which goes through the attribute.
"""

from primus_turbo.pytorch.ops.grouped_gemm.bf16 import (
    GroupedGemmFunc,
    grouped_gemm,
    grouped_gemm_impl,
    grouped_gemm_impl_meta,
    grouped_gemm_variable_k_accum_impl,
    grouped_gemm_variable_k_accum_impl_meta,
    grouped_gemm_variable_k_impl,
    grouped_gemm_variable_k_impl_meta,
)
from primus_turbo.pytorch.ops.grouped_gemm.fp8 import grouped_gemm_fp8

__all__ = ["grouped_gemm", "grouped_gemm_fp8"]
