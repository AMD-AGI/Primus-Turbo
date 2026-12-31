###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The quantization of GEMM operands in PyTorch: FP8 and FP4, their MX formats included (``fp8_fp4.py``, whose public
functions are this package's), and MXFP6 (``fp6.py``). Which kernel quantizes a tensor is in ``dispatch/``
(``dispatch/api.py`` is what ``fp8_fp4.py`` calls)."""

from primus_turbo.pytorch.ops.quantization import fp8_fp4
from primus_turbo.pytorch.ops.quantization.fp8_fp4 import *

__all__ = list(fp8_fp4.__all__)
