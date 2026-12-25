###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the dense GEMM on gfx950."""

from primus_turbo.pytorch.ops.gemm.defaults import BACKEND, LIBRARIES, Defaults, triton_cells

DEFAULTS = Defaults(
    backend=BACKEND,
    cells=triton_cells(any_shape=frozenset({"gemm_fp8_blockwise"})),
    libraries={
        **LIBRARIES,
        "gemm_mxfp8": frozenset({"hipblaslt"}),
        "gemm_mxfp6": frozenset({"aiter"}),
        "gemm_mxfp4": frozenset({"hipblaslt", "aiter"}),
    },
    compiled={"gemm_mxfp8": "mxfp8_nt_4wave_hip"},
)
