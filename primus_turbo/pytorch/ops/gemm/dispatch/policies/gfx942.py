###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the dense GEMM on gfx942."""

from primus_turbo.pytorch.ops.gemm.dispatch.policies import BACKEND, Defaults, library_cells, triton_cells

DEFAULTS = Defaults(
    backend=BACKEND,
    cells={**library_cells(ck=True), **triton_cells(any_shape=frozenset({"gemm_fp8_blockwise"}))},
    gradients_as_nt=False,  # it has kernels tuned for the other layouts
)
