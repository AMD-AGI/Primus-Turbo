###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the dense GEMM on gfx1250. CK does not run there, and hipBLASLt's MXFP8 GEMM is not correct."""

from primus_turbo.common.backend import BackendType
from primus_turbo.pytorch.ops.gemm.defaults import BACKEND, DefaultCell, Defaults, triton_cells

DEFAULTS = Defaults(
    backend={**BACKEND, "gemm_mxfp8": BackendType.FLYDSL},
    cells={
        # the FP8 Cells claim k up to 262144, where their bf16 bound holds, and run above it
        **triton_cells(
            any_shape=frozenset({"gemm_fp8_tensorwise", "gemm_fp8_rowwise", "gemm_fp8_blockwise"})
        ),
        ("flydsl", "gemm"): DefaultCell("bf16_nt_tdm_flydsl"),
        ("flydsl", "gemm_mxfp8"): DefaultCell("mxfp8_nt_tdm_flydsl"),
    },
    libraries={
        "gemm": frozenset({"hipblaslt"}),
        "gemm_fp8_tensorwise": frozenset({"hipblaslt"}),
        "gemm_mxfp4": frozenset({"hipblaslt"}),
    },
    single=frozenset({"gemm_mxfp8"}),
)
