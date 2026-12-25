###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dense GEMM of PyTorch: :func:`gemm`, and how every dense GEMM call, of any precision, finds its kernel.

``autograd.py`` has the bf16 / fp16 / fp32 operator. ``dispatch.py`` chooses the kernel of a call; read it first.
``bf16.py``, ``fp8.py``, ``fp6.py`` and ``fp4.py`` say what the implementations of a precision are. The FP8, FP6 and FP4
operators, with their quantization, are ``ops/gemm_fp8.py``, ``gemm_fp6.py`` and ``gemm_fp4.py``.

``primus_turbo.pytorch.ops.gemm`` is this package to an import statement and the function to attribute access
(``turbo.ops.gemm(...)``), because ``ops/__init__.py`` exports the function under the package's name. So take a module
of it with ``from primus_turbo.pytorch.ops.gemm import dispatch``, not ``import primus_turbo.pytorch.ops.gemm.dispatch
as dispatch``, which goes through the attribute.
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
