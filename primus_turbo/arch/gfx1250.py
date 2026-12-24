###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Manifest of gfx1250 (MI455X): the code Primus-Turbo has for it and the features built on it.

Data only; importing it imports nothing else. ``tools/check_arch_layout.py`` (pre-commit) checks
that everything listed exists and that every path under ``primus_turbo/`` whose name
carries the ``gfx1250`` tag is listed here, so this file stays the complete answer to "where is the
gfx1250 code". A new gfx1250 kernel is a Kernel Cell, ``primus_turbo/kernels/<operator>/gfx1250/<cell>/``;
register what other code asks for by name here, in the pull request that adds it.
"""

ARCH = "gfx1250"
PRODUCTS = ("MI455X",)

# FlyDSL kernel packages and modules, by kernel family.
KERNELS = {
    # bf16 grouped GEMM: forward (NT), dgrad (NN) and the variable-K weight gradient, a Kernel Cell each
    "grouped_gemm.bf16.nt": "primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nt_grouped_m_tdm_flydsl.src.entry",
    "grouped_gemm.bf16.nn": "primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nn_grouped_m_tdm_flydsl.src.entry",
    "grouped_gemm.bf16.variable_k": "primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_tdm_flydsl.src.entry",
    # bf16 dense GEMM, NT (gemm's FLYDSL backend): a Kernel Cell
    "gemm.bf16": "primus_turbo.kernels.gemm.gfx1250.bf16_nt_tdm_flydsl.src.entry",
    # dense MXFP8 GEMM (gemm_fp8): a Kernel Cell
    "gemm.mxfp8.dense": "primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.entry",
    # MXFP8 GEMMs of the routed experts: forward and dgrad (grouped-M), weight gradient (variable-K), a Kernel Cell each
    "grouped_gemm.mxfp8.nt": "primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.entry",
    "grouped_gemm.mxfp8.variable_k": "primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src.entry",
    # MXFP8 quantizers: the operands of the MX GEMMs
    "quantization.mxfp8": "primus_turbo.common.flydsl.quantization.gfx1250.mxfp8_quant_kernel",
}

# Implementation-layer modules (primus_turbo/pytorch/kernels) that carry the tag: none, the ops dispatch to the Cells.
IMPLS = {}

# Tagged paths that are not Python modules of the package: none.
SOURCES = ()

# Tagged names outside a gfx1250/ directory: none, and none are added.
LEGACY_TAGGED = ()

# Features other code may ask for (primus_turbo.capabilities): the kernel families and
# implementation modules each one needs, by their names above; "<name>:<symbol>" also names a
# symbol the module must define, and "files:<glob relative to primus_turbo/>" build products
# of which at least one must be installed.
FEATURES = {
    "gemm.flydsl.bf16": ("gemm.bf16:gemm_nt",),
    # gemm_fp8 / grouped_gemm_fp8 in MXFP8: the GEMMs and the quantizers
    "gemm.flydsl.mxfp8": (
        "gemm.mxfp8.dense",
        "grouped_gemm.mxfp8.nt",
        "grouped_gemm.mxfp8.variable_k",
        "quantization.mxfp8",
    ),
    "grouped_gemm.flydsl.bf16.wgrad_accum": ("grouped_gemm.bf16.variable_k:grouped_gemm_variable_k_into",),
}
