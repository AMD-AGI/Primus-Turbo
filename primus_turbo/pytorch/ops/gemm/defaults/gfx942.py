###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the dense GEMM on gfx942."""

from primus_turbo.pytorch.ops.gemm.defaults import BACKEND, LIBRARIES, Defaults, triton_cells

DEFAULTS = Defaults(
    backend=BACKEND,
    cells=triton_cells(any_shape=frozenset({"gemm_fp8_blockwise"})),
    libraries=LIBRARIES,  # no MXFP8, MXFP6 or MXFP4 GEMM
    gradients_as_nt=False,  # it has kernels tuned for the other layouts
)
