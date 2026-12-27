###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the grouped GEMM on gfx1250."""

from primus_turbo.common.backend import BackendType
from primus_turbo.kernels.grouped_gemm.defaults import DefaultCell, Defaults

DEFAULTS = Defaults(
    backend={
        "grouped_gemm": BackendType.FLYDSL,
        "grouped_gemm_variable_k": BackendType.FLYDSL,
        "grouped_gemm_mxfp8": BackendType.FLYDSL,
        "grouped_gemm_mxfp8_variable_k": BackendType.FLYDSL,
    },
    cells={
        ("flydsl", "grouped_gemm", "NT"): DefaultCell("bf16_nt_grouped_m_tdm_flydsl"),
        ("flydsl", "grouped_gemm", "NN"): DefaultCell("bf16_nn_grouped_m_tdm_flydsl"),
        ("flydsl", "grouped_gemm_variable_k", "TN"): DefaultCell("bf16_variable_k_tdm_flydsl"),
        ("flydsl", "grouped_gemm_mxfp8", "NT"): DefaultCell("mxfp8_nt_grouped_m_tdm_flydsl"),
        ("flydsl", "grouped_gemm_mxfp8_variable_k", "NT"): DefaultCell("mxfp8_variable_k_tdm_flydsl"),
    },
    # CK has no gfx1250 kernels
    libraries={
        "grouped_gemm": frozenset({"hipblaslt"}),
        "grouped_gemm_variable_k": frozenset({"hipblaslt"}),
        "grouped_gemm_fp8": frozenset({"hipblaslt"}),
        "grouped_gemm_fp8_variable_k": frozenset({"hipblaslt"}),
    },
)
