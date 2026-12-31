###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dense GEMM of PyTorch: :func:`gemm` (bf16 / fp16 / fp32, ``bf16.py``) and :func:`gemm_fp8` (FP8 and MXFP8, with
their quantization, ``fp8.py``). Which kernel runs a call is the operator's dispatch,
``primus_turbo/pytorch/ops/gemm/dispatch/api.py``.

``primus_turbo.pytorch.ops.gemm`` is this package to an import statement and the function to attribute access
(``turbo.ops.gemm(...)``), because ``ops/__init__.py`` exports the function under the package's name. So take a module
of it with ``from primus_turbo.pytorch.ops.gemm import fp8``, not ``import primus_turbo.pytorch.ops.gemm.fp8 as fp8``,
which goes through the attribute.
"""

from primus_turbo.pytorch.ops.gemm.bf16 import (
    GemmFunction,
    gemm,
    gemm_accum_impl,
    gemm_accum_impl_meta,
    gemm_impl,
    gemm_impl_meta,
)
from primus_turbo.pytorch.ops.gemm.fp8 import GEMM_FP8_KEPT_OPS, gemm_fp8

__all__ = ["gemm", "gemm_fp8", "GEMM_FP8_KEPT_OPS"]
