###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Manifest of gfx950 (MI350X / MI355X): the code Primus-Turbo has for it and the features built on it.

Data only; read by ``primus_turbo.arch`` (and so by ``primus_turbo.capabilities``) and by
``tools/check_arch_layout.py``. Most gfx950 code predates the manifests and runs on the
untagged modules every architecture shares; those appear here only where a feature names them.
A new gfx950 FlyDSL kernel goes in ``primus_turbo/flydsl/<op>/gfx950/``; register it below.
"""

ARCH = "gfx950"
PRODUCTS = ("MI350X", "MI355X")

# FlyDSL and Gluon kernel packages and modules, by kernel family.
KERNELS = {
    # bf16 grouped GEMM: NT, NN and the variable-K weight gradient (shared with gfx942, untagged)
    "grouped_gemm.bf16": "primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel",
    # dense / varlen flash attention (flex_attention: one forward for every architecture, a backward per architecture)
    "attention.flex": "primus_turbo.flydsl.flex_attention.flash_fwd",
    "attention.flex.bwd": "primus_turbo.flydsl.flex_attention.flash_bwd_gfx950",
    # multi-head latent attention at the DeepSeek-V3 head dims
    "attention.mla": "primus_turbo.flydsl.attention.gfx950_mla",
    # Gluon flash attention
    "attention.gluon.common": "primus_turbo.gluon.attention.f16_fa_gfx950_common",
    "attention.gluon.fwd": "primus_turbo.gluon.attention.f16_fa_gfx950_rotated_4cluster",
    "attention.gluon.bwd": "primus_turbo.gluon.attention.flash_attn_bwd_gfx950",
    "attention.gluon.bwd_qk192_v128": "primus_turbo.gluon.attention.flash_attn_bwd_gfx950_qk192_v128",
    # Muse Spark's norm-region and expert SwiGLU backwards (shared with gfx1250, untagged)
    "normalization.muse_norm_bwd": "primus_turbo.flydsl.normalization.muse_norm_bwd_kernel",
    "activation.muse_swiglu_bwd": "primus_turbo.flydsl.activation.muse_swiglu_bwd_kernel",
}

# Implementation-layer modules (primus_turbo/pytorch/kernels): what the ops call on gfx950.
IMPLS = {
    "attention.flydsl": "primus_turbo.pytorch.kernels.attention.attention_flydsl_impl",
    "attention.mla.flydsl": "primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx950_mla_impl",
    # full (non-causal) varlen attention, the Muse Spark vision tower's
    "attention.varlen.flydsl": "primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx950_varlen_impl",
}

# Tagged paths that are not Python modules of the package: sources (a file, or a directory with what is under it).
SOURCES = (
    # HipKittens flash attention
    "csrc/kernels/attention/hipkittens/hk_attn_bwd_d128_gfx950.cu",
    "csrc/kernels/attention/hipkittens/hk_attn_bwd_d64_gfx950.cu",
    "csrc/kernels/attention/hipkittens/hk_attn_fwd_d128_gfx950.cu",
    "csrc/kernels/attention/hipkittens/hk_attn_fwd_d64_gfx950.cu",
    # CK FP8 GEMM and grouped GEMM instantiations
    "csrc/kernels/gemm/ck/instantiations/ck_gemm_kernel_fp8_e4m3_bf16_gfx950.cu",
    "csrc/kernels/gemm/ck/instantiations/ck_gemm_kernel_fp8_e4m3_fp16_gfx950.cu",
    "csrc/kernels/gemm/ck/instantiations/ck_gemm_kernel_fp8_e4m3xe5m2_bf16_gfx950.cu",
    "csrc/kernels/gemm/ck/instantiations/ck_gemm_kernel_fp8_e4m3xe5m2_fp16_gfx950.cu",
    "csrc/kernels/gemm/ck/instantiations/ck_gemm_kernel_fp8_e5m2_bf16_gfx950.cu",
    "csrc/kernels/gemm/ck/instantiations/ck_gemm_kernel_fp8_e5m2_fp16_gfx950.cu",
    "csrc/kernels/gemm/ck/instantiations/ck_gemm_kernel_fp8_e5m2xe4m3_bf16_gfx950.cu",
    "csrc/kernels/gemm/ck/instantiations/ck_gemm_kernel_fp8_e5m2xe4m3_fp16_gfx950.cu",
    "csrc/kernels/grouped_gemm/ck/instantiations/ck_grouped_gemm_kernel_fp8_e4m3_bf16_gfx950.cu",
    "csrc/kernels/grouped_gemm/ck/instantiations/ck_grouped_gemm_kernel_fp8_e4m3_fp16_gfx950.cu",
    "csrc/kernels/grouped_gemm/ck/instantiations/ck_grouped_gemm_kernel_fp8_e4m3xe5m2_bf16_gfx950.cu",
    "csrc/kernels/grouped_gemm/ck/instantiations/ck_grouped_gemm_kernel_fp8_e4m3xe5m2_fp16_gfx950.cu",
    "csrc/kernels/grouped_gemm/ck/instantiations/ck_grouped_gemm_kernel_fp8_e5m2_bf16_gfx950.cu",
    "csrc/kernels/grouped_gemm/ck/instantiations/ck_grouped_gemm_kernel_fp8_e5m2_fp16_gfx950.cu",
    "csrc/kernels/grouped_gemm/ck/instantiations/ck_grouped_gemm_kernel_fp8_e5m2xe4m3_bf16_gfx950.cu",
    "csrc/kernels/grouped_gemm/ck/instantiations/ck_grouped_gemm_kernel_fp8_e5m2xe4m3_fp16_gfx950.cu",
    # MXFP6 quantization
    "csrc/kernels/quantization/quantization_mxfp6_gfx950.cu",
    # Zero (csrc/kernels/zero): the arch layer and SDMA packet encodings, ZeroEP, the GEMM tile and the collective GEMMs
    "csrc/kernels/zero/common/arch/gfx950",
    "csrc/kernels/zero/common/sdma/gfx950",
    "csrc/kernels/zero/ep/gfx950",
    "csrc/kernels/zero/gemm/gfx950",
    "csrc/kernels/zero/collective_gemm/gfx950",
)

# Names that still carry the tag where the layout wants a gfx950/ directory (see gfx1250.py). Nothing is
# added here: new gfx950 kernels go in <op>/gfx950/.
LEGACY_TAGGED = (
    "primus_turbo/flydsl/attention/gfx950_mla/",
    "primus_turbo/flydsl/flex_attention/flash_bwd_gfx950.py",
)

# Features other code may ask for (primus_turbo.capabilities), as in gfx1250.py. A Primus-Turbo from before
# this manifest has none of them for gfx950, whatever its modules.
FEATURES = {
    # the NT / NN kernels compiled once per shape, the routed row count a launch argument (before, a kernel
    # was compiled for almost every routed row count)
    "grouped_gemm.flydsl.bf16": ("grouped_gemm.bf16:m_tile_count",),
    # the variable-K weight gradient added into (accumulate=1) or stored over (2) a main_grad, fp32 or bf16
    "grouped_gemm.flydsl.bf16.wgrad_accum": ("grouped_gemm.bf16:grouped_gemm_bf16_variable_k_flydsl_kernel",),
    # causal / sliding-window dense attention with any softmax scale
    "attention.flydsl.mha": ("attention.flex", "attention.flex.bwd", "attention.flydsl:flydsl_scale_ok"),
    "attention.flydsl.mla": ("attention.mla", "attention.mla.flydsl"),
    "attention.flydsl.varlen": ("attention.flex", "attention.flex.bwd", "attention.varlen.flydsl"),
    # Muse Spark's norm-region and expert SwiGLU backwards at gfx950's launch shapes
    "normalization.flydsl.muse_norm_bwd": ("normalization.muse_norm_bwd",),
    "activation.flydsl.muse_swiglu_bwd": ("activation.muse_swiglu_bwd",),
}
