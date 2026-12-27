###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the grouped GEMM on gfx950."""

from primus_turbo.common.backend import BackendType
from primus_turbo.kernels.grouped_gemm.defaults import LIBRARIES, DefaultCell, Defaults

DEFAULTS = Defaults(
    backend={
        "grouped_gemm": BackendType.FLYDSL,
        "grouped_gemm_variable_k": BackendType.FLYDSL,
        "grouped_gemm_mxfp8": BackendType.FLYDSL,
        "grouped_gemm_mxfp8_variable_k": BackendType.FLYDSL,
    },
    cells={
        # their supports function holds the 32-bit offsets, which is all that bounds them from above
        ("flydsl", "grouped_gemm", "NT"): DefaultCell("bf16_nt_grouped_m_flydsl", any_shape=True),
        ("flydsl", "grouped_gemm", "NN"): DefaultCell("bf16_nn_grouped_m_flydsl", any_shape=True),
        ("flydsl", "grouped_gemm_variable_k", "TN"): DefaultCell("bf16_tn_variable_k_flydsl"),
        ("flydsl", "grouped_gemm_mxfp8", "NT"): DefaultCell("mxfp8_nt_grouped_m_flydsl", any_shape=True),
        ("flydsl", "grouped_gemm_mxfp8_variable_k", "NT"): DefaultCell(
            "mxfp8_nt_variable_k_flydsl", any_shape=True
        ),
    },
    libraries={
        **LIBRARIES,
        # The work-stealing kernels need 4 more bytes of LDS, for the atomicAdd broadcast slot: they fit on gfx950, not
        # in gfx942's 64 KB, where CK stubs them out.
        "grouped_gemm_work_steal": frozenset({"ck"}),
        "grouped_gemm_variable_k_work_steal": frozenset({"ck"}),
    },
)
