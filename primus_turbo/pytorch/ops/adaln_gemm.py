###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""AdaLN modulation GEMMs for a skinny micro-batch (M <= 64; FlyDSL, gfx950): kernel-level ops, no autograd.

Public API (see ``primus_turbo.pytorch.kernels.gemm.adaln_gemm_impl`` for the contract):
    - ``adaln_gemm_fwd(x, w, bias)``: ``x[M, K] @ w[N, K]^T + bias``
    - ``adaln_gemm_dgrad(dy, w)``: ``dy[M, N] @ w``
    - ``adaln_gemm_wgrad(dy, x)``: ``dy^T @ x``
    - ``adaln_gemm_wgrad_out(dy, x, out, record_ownership=False)``: ``dy^T @ x`` overwriting ``out``
    - ``adaln_gemm_supported(m, n, k)`` / ``adaln_gemm_available(device=None)``
"""

from primus_turbo.pytorch.kernels.gemm.adaln_gemm_impl import (
    adaln_gemm_available,
    adaln_gemm_dgrad,
    adaln_gemm_fwd,
    adaln_gemm_supported,
    adaln_gemm_wgrad,
    adaln_gemm_wgrad_out,
)

__all__ = [
    "adaln_gemm_available",
    "adaln_gemm_dgrad",
    "adaln_gemm_fwd",
    "adaln_gemm_supported",
    "adaln_gemm_wgrad",
    "adaln_gemm_wgrad_out",
]
