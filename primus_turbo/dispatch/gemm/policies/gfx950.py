###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the dense GEMM on gfx950."""

from primus_turbo.dispatch.gemm.policies import (
    BACKEND,
    DefaultCell,
    Defaults,
    library_cells,
    triton_cells,
)

DEFAULTS = Defaults(
    backend=BACKEND,
    cells={
        **library_cells(ck=True),
        **triton_cells(any_shape=frozenset({"gemm_fp8_blockwise"})),
        # TURBO; its tests go up to 16384 in m, n and k, and it runs larger ones, an output of 4 GiB or more included
        ("hip", "gemm_mxfp8"): DefaultCell("mxfp8_nt_4wave_hip", any_shape=True),
        # hipBLASLt's MXFP8 GEMM, the default of MX scales here
        ("hipblaslt", "gemm_mxfp8"): DefaultCell("mxfp8_hipblaslt"),
    },
)
