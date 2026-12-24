###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Manifest of gfx1250 (MI455X): the code Primus-Turbo has for it and the features built on it.

Data only; importing it imports nothing else. ``tools/check_arch_layout.py`` (pre-commit) checks
that everything listed exists and that every path under ``primus_turbo/`` and ``csrc/`` whose name
carries the ``gfx1250`` tag is listed here, so this file stays the complete answer to "where is the
gfx1250 code". A new gfx1250 FlyDSL kernel goes in ``primus_turbo/flydsl/<op>/gfx1250/``; register
it here in the pull request that adds it.
"""

ARCH = "gfx1250"
PRODUCTS = ("MI455X",)

# FlyDSL kernel packages and modules, by kernel family.
KERNELS = {
    # dense multi-head / grouped-query attention, bf16, head dim 128 or 64, causal sliding window
    "attention.mha": "primus_turbo.flydsl.attention.gfx1250.mha",
    # multi-head latent attention at the DeepSeek-V3 head dims (qk 192, v 128)
    "attention.mla": "primus_turbo.flydsl.attention.gfx1250.mla",
    # DeepSeek-V4 sparse MLA
    "attention.sparse_mla": "primus_turbo.flydsl.attention.gfx1250_sparse_mla",
    # bf16 grouped GEMM: forward (NT), dgrad (NN) and the variable-K weight gradient, a Kernel Cell each
    "grouped_gemm.bf16.nt": "primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nt_grouped_m_tdm_flydsl.src.entry",
    "grouped_gemm.bf16.nn": "primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nn_grouped_m_tdm_flydsl.src.entry",
    "grouped_gemm.bf16.variable_k": "primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_tdm_flydsl.src.entry",
    # no kernel: the function that older Primus releases look for at this path
    "grouped_gemm.bf16.probe": "primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250",
    # bf16 dense GEMM, NT (gemm's FLYDSL backend): a Kernel Cell
    "gemm.bf16": "primus_turbo.kernels.gemm.gfx1250.bf16_nt_tdm_flydsl.src.entry",
    # dense MXFP8 GEMM (gemm_fp8): a Kernel Cell
    "gemm.mxfp8.dense": "primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.entry",
    # MXFP8 GEMMs of the routed experts: forward and dgrad (grouped-M), weight gradient (variable-K), a Kernel Cell each
    "grouped_gemm.mxfp8.nt": "primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.entry",
    "grouped_gemm.mxfp8.variable_k": "primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src.entry",
    # MXFP8 quantizers: the operands of the MX GEMMs, and MegaMoE's wire format
    "quantization.mxfp8": "primus_turbo.flydsl.quantization.gfx1250.mxfp8_quant_kernel",
    # MegaMoE: dispatch + GEMM + combine in fused kernels (shared infrastructure and bf16/)
    "mega_moe": "primus_turbo.flydsl.mega.gfx1250",
    # FlyDSL intranode DeepEP (V2). One source for every architecture, parameterized by
    # flydsl/deep_ep/arch.py; gfx1250 is the architecture that runs it, so it carries no tag.
    "deep_ep.intranode": "primus_turbo.flydsl.deep_ep.intranode_v2_kernel",
    # The FlyDSL backend of the Zero AG / RS GEMMs: FlyDSL GEMM tiles over the Zero workspace and SDMA pushes
    "fused_collective_gemm.zero": "primus_turbo.flydsl.fused_collective_gemm.gfx1250",
}

# Implementation-layer modules (primus_turbo/pytorch/kernels): what the ops call on gfx1250.
IMPLS = {
    "attention.mha.flydsl": "primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx1250_mha_impl",
    "attention.mla.flydsl": "primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx1250_mla_impl",
    "attention.mla.hipkittens": "primus_turbo.pytorch.kernels.attention.attention_hipkittens_gfx1250_mla_impl",
    "mega_moe.bf16": "primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_impl",
    # the MegaMoE stages in MXFP8: the bf16 protocol with the MX quantizers and GEMMs in between
    "mega_moe.mxfp8": "primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_fp8_impl",
}

# Tagged paths that are not Python modules of the package: sources and build products (a file, or a
# directory with what is under it).
SOURCES = (
    "csrc/kernels/attention/hipkittens/gfx1250/mla",  # HipKittens kernels of the MLA backward
    "primus_turbo/lib/hk_gfx1250_mla",  # their code objects (built, not tracked)
    # Zero: the SDMA engines driven by packets the GPU writes (csrc/kernels/zero). Its arch layer and
    # SDMA packet encodings, and ZeroEP (MoE dispatch and combine, primus_turbo.pytorch.ops.moe.zero_ep_dispatch)
    "csrc/kernels/zero/common/arch/gfx1250",
    "csrc/kernels/zero/common/sdma/gfx1250",
    "csrc/kernels/zero/ep/gfx1250",
    # The reduce of the Zero standalone reduce-scatter / all-reduce (primus_turbo.pytorch.ops.zero_collective)
    "csrc/kernels/zero/collective/gfx1250",
    # The Zero GEMM tile on HipKittens CDNA5 (primus_turbo.pytorch.ops.zero_gemm)
    "csrc/kernels/zero/gemm/gfx1250",
    # The Zero collective GEMMs: AG / RS / A2A fused with the GEMM tile (primus_turbo.pytorch.ops.zero_collective_gemm)
    "csrc/kernels/zero/collective_gemm/gfx1250",
)

# Names that still carry the tag where the layout wants a gfx1250/ directory: a file or directory name
# under primus_turbo/flydsl/, a directory name elsewhere under primus_turbo/ and csrc/. One entry per
# name, as its path (a directory ends with "/"); a tagged name below a listed directory needs its own
# entry. Other code imports these two by their names (of the second, only older Primus releases do); an
# entry goes when its code moves, and nothing is added here (tests/pytorch/core/test_arch.py holds the
# list): new gfx1250 kernels go in <op>/gfx1250/.
LEGACY_TAGGED = (
    "primus_turbo/flydsl/attention/gfx1250_sparse_mla/",
    "primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel_gfx1250.py",
)

# Features other code may ask for (primus_turbo.capabilities): the kernel families and
# implementation modules each one needs, by their names above; "<name>:<symbol>" also names a
# symbol the module must define, and "files:<glob relative to primus_turbo/>" build products
# of which at least one must be installed.
FEATURES = {
    "attention.flydsl.mha": ("attention.mha", "attention.mha.flydsl"),
    "attention.flydsl.mla": ("attention.mla", "attention.mla.flydsl"),
    "attention.flydsl.sparse_mla": ("attention.sparse_mla",),
    # the implementation and its code objects, which only a gfx1250 build produces (the
    # implementation still checks each one's pin when it loads it)
    "attention.hipkittens.mla": ("attention.mla.hipkittens", "files:lib/hk_gfx1250_mla/*.hsaco"),
    "mega_moe.bf16": ("mega_moe", "mega_moe.bf16"),
    "gemm.flydsl.bf16": ("gemm.bf16:gemm_nt",),
    # gemm_fp8 / grouped_gemm_fp8 / grouped_mlp_fp8 in MXFP8: the GEMMs and the quantizers
    "gemm.flydsl.mxfp8": (
        "gemm.mxfp8.dense",
        "grouped_gemm.mxfp8.nt",
        "grouped_gemm.mxfp8.variable_k",
        "quantization.mxfp8",
    ),
    "mega_moe.mxfp8": (
        "mega_moe",
        "grouped_gemm.mxfp8.nt",
        "grouped_gemm.mxfp8.variable_k",
        "quantization.mxfp8",
        "mega_moe.mxfp8",
    ),
    # the MXFP8 stages with an alpha in the gate's sigmoid and an offset on up: Megatron's quick_geglu
    # (``GLUActivation.swigluoai``, MiniMax-M3's activation)
    "mega_moe.mxfp8.glu_alpha_offset": (
        "mega_moe",
        "grouped_gemm.mxfp8.nt",
        "grouped_gemm.mxfp8.variable_k",
        "quantization.mxfp8:grouped_dglu_quant_mxfp8",
        "mega_moe.mxfp8:glu_form",
    ),
    "grouped_gemm.flydsl.bf16.wgrad_accum": ("grouped_gemm.bf16.variable_k:grouped_gemm_variable_k_into",),
    "deep_ep.flydsl": ("deep_ep.intranode",),
}
