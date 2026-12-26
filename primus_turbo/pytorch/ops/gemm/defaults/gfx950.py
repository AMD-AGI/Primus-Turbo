###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the dense GEMM on gfx950."""

from primus_turbo.pytorch.ops.gemm.defaults import (
    BACKEND,
    LIBRARIES,
    DefaultCell,
    Defaults,
    triton_cells,
)

DEFAULTS = Defaults(
    backend=BACKEND,
    cells={
        **triton_cells(any_shape=frozenset({"gemm_fp8_blockwise"})),
        # TURBO; its tests go up to 16384 in m, n and k, and it runs larger ones, an output of 4 GiB or more included
        ("hip", "gemm_mxfp8"): DefaultCell("mxfp8_nt_4wave_hip", any_shape=True),
    },
    libraries={
        **LIBRARIES,
        "gemm_mxfp8": frozenset({"hipblaslt"}),
        "gemm_mxfp6": frozenset({"aiter"}),
        "gemm_mxfp4": frozenset({"hipblaslt", "aiter"}),
        "gemm_mxfp4_preshuffled": frozenset({"aiter"}),
    },
)
