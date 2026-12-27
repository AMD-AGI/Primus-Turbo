###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dense GEMM of PyTorch: :func:`gemm`.

``autograd.py`` has the bf16 / fp16 / fp32 operator. The FP8, FP6 and FP4 operators, with their quantization, are
``ops/gemm_fp8.py``, ``gemm_fp6.py`` and ``gemm_fp4.py``. Which kernel runs a call, of any precision, is the operator's
dispatch, ``primus_turbo/kernels/gemm/dispatch.py``.

``primus_turbo.pytorch.ops.gemm`` is this package to an import statement and the function to attribute access
(``turbo.ops.gemm(...)``), because ``ops/__init__.py`` exports the function under the package's name. So take a module
of it with ``from primus_turbo.pytorch.ops.gemm import autograd``, not ``import primus_turbo.pytorch.ops.gemm.autograd
as autograd``, which goes through the attribute.
"""

from primus_turbo.pytorch.ops.gemm.autograd import (
    GemmFunction,
    gemm,
    gemm_accum_impl,
    gemm_accum_impl_meta,
    gemm_impl,
    gemm_impl_meta,
)

__all__ = ["gemm"]
