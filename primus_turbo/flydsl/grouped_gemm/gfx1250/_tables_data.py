###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Keyed-kwargs tuning data for the gfx1250 bf16 grouped GEMM: the Muse Spark / MiniMax-M3 /
Kimi K3.1 key sets, DeepSeek-V3's accumulating-wgrad sets and the ``_KWARGS_KEYS`` whole-argument
table, plus ``_KWARGS_PASSTHROUGH``, ``_VK_ACCUM_WALK``, ``_VK_ACCUM_WALK_ONLY`` and
``_AVG_M_REACH``. Pure host data, read only by the nearest-matching group in the kernel module and
never by a ``@flyc.jit``, so it is in no kernel's FlyDSL cache key."""

# Shapes tuned as a whole set of entry-point arguments rather than through `_STACK_KEYS`: per (N, K, avg_m),
# keyed like `_STACK_KEYS` (avg_m = TOTAL_M // G; NN by its output N and reduction K, variable-K by
# (OUT_M, OUT_N)), the one combination measured at that shape. A call that passes no tuning argument -- only
# what `_KWARGS_PASSTHROUGH` names -- gets the key's set exactly as if it had passed it itself, so every gate
# and refusal of the explicit path still applies; a call that passes any tuning argument gets none of it, and
# every other shape reaches the entry points unchanged. A key also declines a call whose expert count the
# launchers would refuse it for (see `_keyed_kwargs`). These shapes cannot go through `_STACK_KEYS`: its
# group also needs `lds_cosched`, `issue_first`, the tile order and the TDM dealing from tables keyed for
# DeepSeek-V3 at avg_m = 2048 only (the forward `tdm_balance` / `tdm_assign` pair is tied to avg_m == 2048
# in code), and off those keys `head_pipe` is dropped and `nt_ovl` then refuses. Every value moves a
# schedule, a dealing or a store granularity -- none moves an address, an extent or an accumulation order --
# so a key changes the speed and never the result.
#
# MiniMax-M3 MoE: hidden 6144, gated expert FFN 3072 (fc1 N = 6144), 128 experts, top-4. At EP4 and
# sequence 4096 each GPU holds G = 32 experts and receives M = 16384 rows, avg_m = 512.
# MiniMax-M3.1-Flash has the same expert shapes with top-16 routing: at EP4 (G = 32) and sequence 4096,
# micro-batch 1 / 2 / 4 gives avg_m = 512 / 1024 / 2048. Its 512 sets are the MiniMax-M3 ones. At 1024 and
# 2048 rows the forward and dgrad sets widen the multicast cluster to 4 rows (mc_m 4, +0.75% to +1.9% on the
# op over the 512 set), the forward at 2048 also takes GROUP_M 8, and the wgrad sets stay as at 512. Against
# the untuned path: +14% to +18% on forward and dgrad, +28% to +39% on wgrad.
# Muse Spark key sets, shared by several (N, K, avg_m) rows below.
_MUSE_NT = {
    "GROUP_M": 4,
    "head_pipe": 32,
    "hp_epi": 0,
    "issue_first": 1,
    "lds_cosched": 3,
    "mc_m": 2,
    "mc_n": 4,
    "mc_tile_sync": 1,
    "nt_c1": 4,
    "nt_deal": 1,
    "nt_ovl": 1,
    "nt_seam": 13,
    "ntp_flags": 3,
    "num_xcd": 8,
    "persist": 256,
    "tdm_assign": 1,
    "tdm_balance": 1,
    "tt_dec": 1,
    "xcd_band": 32,
}
_MUSE_NN = {
    "GROUP_M": 8,
    "head_pipe": 32,
    "issue_first": 1,
    "lds_cosched": 3,
    "mc_m": 2,
    "mc_n": 4,
    "mc_tile_sync": 1,
    "nt_c1": 3,
    "nt_deal": 1,
    "nt_ovl": 1,
    "nt_seam": 13,
    "ntp_flags": 3,
    "num_xcd": 8,
    "persist": 256,
    "tdm_assign": 1,
    "tdm_nn": 1,
    "tt_dec": 1,
    "xcd_band": 32,
}

_MUSE_COSCHED = {"lds_cosched": 3, "issue_first": 1}
_MUSE_NN_MC44 = dict(_MUSE_NN, mc_m=4, mc_n=4)

# Kimi K3.1 Pro MoE: the routed experts run in the latent dim 3584 (hidden 7168 / 2), gated expert FFN 3072,
# so fc1 is (N, K) = (6144, 3584) and fc2 (3584, 3072); 896 experts, top-16. At EP4 each GPU holds G = 224
# experts and receives 65536 rows per sequence of the micro-batch: avg_m = 292 / 585 / 1170 at MBS 1 / 2 / 4
# (measured at 293 / 585 / 1170 with M = 224 x avg_m, even routing; at EP8, G = 112, MBS 1 / 2 land on the
# 585 / 1170 keys). One fwd / dgrad set per operator at 585 and 1170, with the half-height grid at 585 only:
# an expert's last m-tile holds 73 rows there and 146 at 1170. At 293 the 160-row tile puts an expert in two
# m-tiles of 160 + 133 rows instead of 256 + 37, with the multi-slot decode (tt_dec is not built for a tile
# with tile_m != tile_n). wgrad is the MiniMax-M3 seam plus vk_seam bits 20 and 21, and bits 22-23 with no
# stagger at 293. Gain over the untuned path on the op (10 s, G = 224): fwd fc1 / fc2, dgrad fc1 / fc2, wgrad
# fc1 / fc2 +43.6 / +29.8 / +28.0 / +28.9 / +55.1 / +56.2% at 293, +20.9 / +17.8 / +20.0 / +21.5 / +37.9 /
# +39.3% at 585, +18.1 / +16.6 / +17.7 / +17.6 / +40.9 / +41.9% at 1170.
_KIMI_NT_FC1 = {
    "GROUP_M": 4,
    "head_pipe": 32,
    "hp_epi": 0,
    "issue_first": 1,
    "lds_cosched": 3,
    "mc_m": 2,
    "mc_n": 4,
    "mc_tile_sync": 1,
    "nt_c1": 4,
    "nt_deal": 1,
    "nt_ovl": 1,
    "nt_seam": 13,
    "ntp_flags": 3,
    "num_xcd": 8,
    "persist": 256,
    "tdm_assign": 1,
    "tdm_balance": 1,
    "tt_dec": 1,
    "xcd_band": 32,
}
_KIMI_NT_FC2 = {
    "GROUP_M": 4,
    "epi_chunk": 1,
    "head_pipe": 32,
    "issue_first": 1,
    "lds_cosched": 3,
    "mc_m": 2,
    "mc_n": 2,
    "nt_c1": 4,
    "nt_deal": 1,
    "nt_ovl": 1,
    "nt_seam": 13,
    "ntp_flags": 3,
    "num_xcd": 8,
    "persist": 256,
    "tdm_balance": 1,
    "tt_dec": 1,
    "xcd_band": 32,
}
_KIMI_NN_FC1 = {
    "GROUP_M": 8,
    "head_pipe": 32,
    "issue_first": 1,
    "lds_cosched": 3,
    "mc_m": 2,
    "mc_n": 2,
    "mc_tile_sync": 1,
    "nt_c1": 3,
    "nt_deal": 1,
    "nt_ovl": 1,
    "nt_seam": 13,
    "ntp_flags": 3,
    "num_xcd": 8,
    "persist": 256,
    "tdm_assign": 1,
    "tdm_nn": 1,
    "tt_dec": 1,
    "xcd_band": 32,
}
_KIMI_NN_FC2 = {
    "GROUP_M": 8,
    "head_pipe": 32,
    "issue_first": 1,
    "lds_cosched": 3,
    "mc_m": 2,
    "mc_n": 4,
    "mc_tile_sync": 1,
    "nt_c1": 2,
    "nt_deal": 1,
    "nt_ovl": 1,
    "nt_seam": 13,
    "ntp_flags": 3,
    "num_xcd": 8,
    "persist": 256,
    "tdm_nn": 1,
    "tt_dec": 1,
    "wmma_b2b": 1,
    "xcd_band": 32,
}
_KIMI_VK_FC1 = {
    "BLOCK_K": 64,
    "epi_chunk": 4,
    "head_pipe": 8,
    "lds_cosched": 2,
    "mc_early": 0,
    "mc_m": 4,
    "mc_n": 2,
    "mc_tile_sync": 1,
    "num_buffers": 4,
    "num_xcd": 8,
    "persist": 256,
    "split_bar": 1,
    "tdm_deal": 3,
    "vk_ovl": 7,
    "vk_seam": 3684511,
    "vk_stagger": 127,
    "wmma_b2b": 1,
    "xcd_band": 256,
}
_KIMI_VK_FC2 = dict(_KIMI_VK_FC1, mc_m=2, mc_n=4, xcd_band=128)
# vk_seam bits 22-23 at f = 3 (staging-write lag 6) and no stagger.
_KIMI_VK_293 = {"vk_seam": 16267423, "vk_stagger": 0}
# Kimi K3.1 Pro's wgrad with accumulate=1 into its bf16 main_grad: the k-loop knobs of its overwrite sets -- the deep
# ring with the split barrier and co-scheduled fragment reads, head_pipe, the branch-free TDM issue, and the cluster --
# and the persistent walk with the seam's prefetch (vk_ovl 7), not the rest of their seam. G 224 (EP4), per call,
# against Triton's fused wgrad (Primus-Turbo's default) and against the tuned overwrite + main_grad.add_ (fusion off):
# 293 rows fc1 / fc2 2.33 / 1.15 ms (Triton 6.25 / 3.11, overwrite + add 3.52 / 1.76), 585 rows 3.40 / 1.68 ms
# (8.59 / 4.15, 4.60 / 2.29), 1170 rows with vk_seam 14 5.46 / 2.74 ms (13.24 / 6.29, 6.57 / 3.31).
_KIMI_VK_ACCUM = {
    "BLOCK_K": 64,
    "head_pipe": 8,
    "lds_cosched": 2,
    "mc_early": 0,
    "mc_tile_sync": 1,
    "num_buffers": 4,
    "num_xcd": 8,
    "split_bar": 1,
    "tdm_deal": 3,
    "wmma_b2b": 1,
}
_KIMI_VK_ACCUM_FC1 = dict(_KIMI_VK_ACCUM, mc_m=4, mc_n=2, persist=256, vk_ovl=7, xcd_band=256)
_KIMI_VK_ACCUM_FC2 = dict(_KIMI_VK_ACCUM, mc_m=2, mc_n=4, persist=256, vk_ovl=7, xcd_band=128)
# DeepSeek-V3's wgrad with accumulate=1 into its bf16 main_grad (G 32 at EP4; 1024 / 2048 / 4096 rows at MBS 1 / 2 / 4).
# Accumulating sets persist=0, a member of the `_STACK_KEYS` group, so the overwrite keys of these shapes never reach
# it: these are those keys' sets, tile included, without the chunked epilogue the accumulate path does not build.
_DSV3_VK_ACCUM = {
    "BLOCK_K": 64,
    "lds_cosched": 2,
    "mc_early": 0,
    "mc_m": 4,
    "mc_n": 4,
    "mc_tile_sync": 1,
    "num_buffers": 4,
    "num_xcd": 8,
    "persist": 256,
    "split_bar": 1,
    "tdm_deal": 3,
    "vk_ovl": 7,
    "wmma_b2b": 1,
}
_DSV3_VK_ACCUM_FC1 = dict(_DSV3_VK_ACCUM, head_pipe=16, xcd_band=32)
_DSV3_VK_ACCUM_FC2 = dict(_DSV3_VK_ACCUM, head_pipe=8, xcd_band=64, xcd_band_skew=32)
# The persistent walk's members of a `vk_accum` set: dropped where the walk cannot run (`_keyed_kwargs`).
_VK_ACCUM_WALK = frozenset({"persist", "vk_ovl", "vk_seam", "vk_stagger"})
# (OUT_M, OUT_N) whose `vk_accum` keys apply only where their walk runs, as the `_STACK_KEYS` group they come from
# does (`_vk_stack_cluster_ok`); elsewhere the call keeps the untuned accumulate.
_VK_ACCUM_WALK_ONLY = frozenset({(4096, 7168), (7168, 2048)})
# DeepSeek-V3 dgrad fc1 / fc2: on top of their `_STACK_KEYS` set, the knobs outside the group that the MiniMax-M3
# dgrad sets run (k-tile deal, persistent tile seam, C staging in the k-tile 1 job regions, issue_first and the TDM
# assignment), and the half-height wave grid. These rows share the group's keys but hold none of its members, so
# the group still resolves its own. On this set the half-height grid writes correct output only with `nt_c1`.
_DSV3_NN = {
    "issue_first": 1,
    "lds_cosched": 3,
    "nt_c1": 3,
    "nt_deal": 1,
    "nt_half": 1,
    "nt_seam": 13,
    "tdm_assign": 1,
    "tdm_nn": 1,
}

_KWARGS_KEYS = {
    "nt": {
        # Muse Spark EP4 (G = 64) fwd fc1 / fc2 at 512 and 1024 rows (MBS 1 / 2): the persistent multicast set,
        # 11-12% faster than the co-scheduled one below at 512 and 8-12% at 1024 (forced balance, paired).
        (8192, 4096, 512): _MUSE_NT,
        (8192, 4096, 1024): _MUSE_NT,
        (4096, 4096, 512): _MUSE_NT,
        (4096, 4096, 1024): _MUSE_NT,
        # fwd fc1 at 1536 rows (EP4 MBS 3): the persistent set with GROUP_M 8. It serves 1255-1773 rows, which took
        # the 1024 set below 1449 and the co-scheduled 2048 one above: 12% faster than the latter inside the
        # training step, 4.7% / 11.5% faster than the set it replaces at 1300 / 1750 rows on the op.
        (8192, 4096, 1536): dict(_MUSE_NT, GROUP_M=8),
        # fwd fc1 at 2048 / 4096 rows (EP8 MBS 2, EP16): the non-persistent path with the LDS co-scheduled fragment
        # reads and the next stage issued first.
        (8192, 4096, 2048): _MUSE_COSCHED,
        (8192, 4096, 4096): _MUSE_COSCHED,
        # EP16 / EP32 (G = 16 / 8): fwd fc2 at 4096 / 8192 rows (+5.8% to +6.2%), fwd fc1 at 8192 the persistent set
        # (+5.1%; at 4096 the co-scheduled one above wins at both G).
        (4096, 4096, 4096): _MUSE_COSCHED,
        (4096, 4096, 8192): _MUSE_COSCHED,
        (8192, 4096, 8192): _MUSE_NT,
        # fwd fc2 at 2048: the MiniMax-M3 fc1 set without the half-height grid and with the table decode (tt_dec) in
        # place of vec_dec, which the launcher drops above 32 experts.
        (4096, 4096, 2048): _MUSE_NT,
        # MiniMax-M3 fwd fc2, avg_m = 512
        (6144, 3072, 512): {
            "GROUP_M": 4,
            "epi_chunk": 1,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 2,
            "mc_n": 4,
            "nt_c1": 4,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_balance": 1,
            "vec_dec": 1,
            "xcd_band": 32,
        },
        # MiniMax-M3.1 fwd fc2, avg_m = 1024: the 512 set with mc_m 4
        (6144, 3072, 1024): {
            "GROUP_M": 4,
            "epi_chunk": 1,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 4,
            "mc_n": 4,
            "nt_c1": 4,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_balance": 1,
            "vec_dec": 1,
            "xcd_band": 32,
        },
        # MiniMax-M3.1 fwd fc2, avg_m = 2048: the 512 set with mc_m 4 and GROUP_M 8, on the full-height grid (the
        # half-height one is slower here under heavily skewed routing)
        (6144, 3072, 2048): {
            "GROUP_M": 8,
            "epi_chunk": 1,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 4,
            "mc_n": 4,
            "nt_c1": 4,
            "nt_deal": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_balance": 1,
            "vec_dec": 1,
            "xcd_band": 32,
        },
        # MiniMax-M3 fwd fc1, avg_m = 512
        (6144, 6144, 512): {
            "GROUP_M": 4,
            "head_pipe": 32,
            "hp_epi": 0,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 2,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 4,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_assign": 1,
            "tdm_balance": 1,
            "vec_dec": 1,
            "xcd_band": 32,
        },
        # MiniMax-M3.1 fwd fc1, avg_m = 1024: the 512 set with mc_m 4
        (6144, 6144, 1024): {
            "GROUP_M": 4,
            "head_pipe": 32,
            "hp_epi": 0,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 4,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_assign": 1,
            "tdm_balance": 1,
            "vec_dec": 1,
            "xcd_band": 32,
        },
        # MiniMax-M3.1 fwd fc1, avg_m = 2048: the 512 set with mc_m 4 and GROUP_M 8
        (6144, 6144, 2048): {
            "GROUP_M": 8,
            "head_pipe": 32,
            "hp_epi": 0,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 4,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_assign": 1,
            "tdm_balance": 1,
            "vec_dec": 1,
            "xcd_band": 32,
        },
        # Kimi K3.1 fwd fc1 and fc2 at 585 / 1170 rows per expert. The 293 (160-row-tile) forward sets are
        # dropped, so _nearest_avg_m serves MBS 1's avg_m 293 (65536 // 224) from the 585 set below (the 1170
        # set plus nt_half, a 256-row tile): the E2E then measured +11.45% over the Triton grouped GEMM where
        # the 293 set was -5.93% (runs/kimi_mbs1_b585). The wgrad 293 keys further down are kept.
        (6144, 3584, 585): dict(_KIMI_NT_FC1, nt_half=1),
        (6144, 3584, 1170): _KIMI_NT_FC1,
        (3584, 3072, 585): dict(_KIMI_NT_FC2, nt_half=1),
        (3584, 3072, 1170): _KIMI_NT_FC2,
    },
    "nn": {
        # DeepSeek-V3 dgrad fc1 (output 7168, reduction 4096) and fc2 (2048, 7168) at the group's three tiers.
        (7168, 4096, 1024): _DSV3_NN,
        (7168, 4096, 2048): _DSV3_NN,
        (7168, 4096, 4096): _DSV3_NN,
        (2048, 7168, 1024): _DSV3_NN,
        (2048, 7168, 2048): _DSV3_NN,
        (2048, 7168, 4096): _DSV3_NN,
        # Muse Spark: the MiniMax-M3 dgrad fc1 set. dgrad fc1 and fc2 at 1024 / 2048 rows per expert.
        (4096, 8192, 1024): _MUSE_NN,
        (4096, 8192, 2048): _MUSE_NN,
        (4096, 4096, 1024): _MUSE_NN,
        (4096, 4096, 2048): _MUSE_NN,
        # dgrad fc2 at 1536 rows (EP4 MBS 3): the set with GROUP_M 4, 1% faster inside the training step.
        (4096, 4096, 1536): dict(_MUSE_NN, GROUP_M=4),
        # Muse dgrad fc1 / fc2 at 512 rows (EP4 MBS 1): the same set, 10-13% faster than the co-scheduled one.
        (4096, 8192, 512): _MUSE_NN,
        (4096, 4096, 512): _MUSE_NN,
        # EP16 / EP32 (G = 16 / 8) at 4096 / 8192 rows: dgrad fc1 the dgrad set with a 4 x 4 cluster (+6.5% to
        # +12.7%), dgrad fc2 the co-scheduled set (+3.7% to +6.3%; the MiniMax-M3 fc2 set loses 10% at G = 8).
        (4096, 8192, 4096): _MUSE_NN_MC44,
        (4096, 8192, 8192): _MUSE_NN_MC44,
        (4096, 4096, 4096): _MUSE_COSCHED,
        (4096, 4096, 8192): _MUSE_COSCHED,
        # MiniMax-M3 dgrad fc2, avg_m = 512
        (3072, 6144, 512): {
            "GROUP_M": 8,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 2,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 2,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_nn": 1,
            "tt_dec": 1,
            "wmma_b2b": 1,
            "xcd_band": 32,
        },
        # MiniMax-M3.1 dgrad fc2, avg_m = 1024 and 2048: the 512 set with mc_m 4
        (3072, 6144, 1024): {
            "GROUP_M": 8,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 2,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_nn": 1,
            "tt_dec": 1,
            "wmma_b2b": 1,
            "xcd_band": 32,
        },
        (3072, 6144, 2048): {
            "GROUP_M": 8,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 2,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_nn": 1,
            "tt_dec": 1,
            "wmma_b2b": 1,
            "xcd_band": 32,
        },
        # MiniMax-M3 dgrad fc1, avg_m = 512
        (6144, 6144, 512): {
            "GROUP_M": 8,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 2,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 3,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_assign": 1,
            "tdm_nn": 1,
            "tt_dec": 1,
            "xcd_band": 32,
        },
        # MiniMax-M3.1 dgrad fc1, avg_m = 1024 and 2048: the 512 set with mc_m 4
        (6144, 6144, 1024): {
            "GROUP_M": 8,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 3,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_assign": 1,
            "tdm_nn": 1,
            "tt_dec": 1,
            "xcd_band": 32,
        },
        (6144, 6144, 2048): {
            "GROUP_M": 8,
            "head_pipe": 32,
            "issue_first": 1,
            "lds_cosched": 3,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "nt_c1": 3,
            "nt_deal": 1,
            "nt_half": 1,
            "nt_ovl": 1,
            "nt_seam": 13,
            "ntp_flags": 3,
            "num_xcd": 8,
            "persist": 256,
            "tdm_assign": 1,
            "tdm_nn": 1,
            "tt_dec": 1,
            "xcd_band": 32,
        },
        # Kimi K3.1 dgrad fc1 (output 3584, reduction 6144) and fc2 (3072, 3584) at 585 / 1170 rows. The 293
        # (160-row-tile) dgrad sets are dropped so _nearest_avg_m serves avg_m 293 from the 585 set, as for the
        # forward above; the wgrad 293 keys are kept.
        (3584, 6144, 585): dict(_KIMI_NN_FC1, nt_half=1),
        (3584, 6144, 1170): _KIMI_NN_FC1,
        (3072, 3584, 585): dict(_KIMI_NN_FC2, nt_half=1),
        (3072, 3584, 1170): _KIMI_NN_FC2,
    },
    "vk": {
        # MiniMax-M3 wgrad fc2, avg_m = 512
        (6144, 3072, 512): {
            "BLOCK_K": 64,
            "epi_chunk": 4,
            "head_pipe": 8,
            "lds_cosched": 2,
            "mc_early": 0,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "num_buffers": 4,
            "num_xcd": 8,
            "persist": 256,
            "split_bar": 1,
            "tdm_deal": 3,
            "vk_ovl": 7,
            "vk_seam": 538783,
            "vk_stagger": 127,
            "wmma_b2b": 1,
            "xcd_band": 128,
            "xcd_band_skew": 32,
        },
        # MiniMax-M3.1 wgrad fc2, avg_m = 1024 and 2048: the 512 set
        (6144, 3072, 1024): {
            "BLOCK_K": 64,
            "epi_chunk": 4,
            "head_pipe": 8,
            "lds_cosched": 2,
            "mc_early": 0,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "num_buffers": 4,
            "num_xcd": 8,
            "persist": 256,
            "split_bar": 1,
            "tdm_deal": 3,
            "vk_ovl": 7,
            "vk_seam": 538783,
            "vk_stagger": 127,
            "wmma_b2b": 1,
            "xcd_band": 128,
            "xcd_band_skew": 32,
        },
        (6144, 3072, 2048): {
            "BLOCK_K": 64,
            "epi_chunk": 4,
            "head_pipe": 8,
            "lds_cosched": 2,
            "mc_early": 0,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "num_buffers": 4,
            "num_xcd": 8,
            "persist": 256,
            "split_bar": 1,
            "tdm_deal": 3,
            "vk_ovl": 7,
            "vk_seam": 538783,
            "vk_stagger": 127,
            "wmma_b2b": 1,
            "xcd_band": 128,
            "xcd_band_skew": 32,
            "skew_lpt": 1,
        },
        # MiniMax-M3 wgrad fc1, avg_m = 512
        (6144, 6144, 512): {
            "BLOCK_K": 64,
            "epi_chunk": 4,
            "head_pipe": 8,
            "lds_cosched": 2,
            "mc_early": 0,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "num_buffers": 4,
            "num_xcd": 8,
            "persist": 256,
            "split_bar": 1,
            "tdm_deal": 3,
            "vk_ovl": 7,
            "vk_seam": 538783,
            "vk_stagger": 127,
            "wmma_b2b": 1,
            "xcd_band": 256,
            "xcd_band_skew": 32,
        },
        # MiniMax-M3.1 wgrad fc1, avg_m = 1024 and 2048: the 512 set
        (6144, 6144, 1024): {
            "BLOCK_K": 64,
            "epi_chunk": 4,
            "head_pipe": 8,
            "lds_cosched": 2,
            "mc_early": 0,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "num_buffers": 4,
            "num_xcd": 8,
            "persist": 256,
            "split_bar": 1,
            "tdm_deal": 3,
            "vk_ovl": 7,
            "vk_seam": 538783,
            "vk_stagger": 127,
            "wmma_b2b": 1,
            "xcd_band": 256,
            "xcd_band_skew": 32,
        },
        (6144, 6144, 2048): {
            "BLOCK_K": 64,
            "epi_chunk": 4,
            "head_pipe": 8,
            "lds_cosched": 2,
            "mc_early": 0,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "num_buffers": 4,
            "num_xcd": 8,
            "persist": 256,
            "split_bar": 1,
            "tdm_deal": 3,
            "vk_ovl": 7,
            "vk_seam": 538783,
            "vk_stagger": 127,
            "wmma_b2b": 1,
            "xcd_band": 256,
            "xcd_band_skew": 32,
        },
        # Kimi K3.1 wgrad fc1 (OUT 6144 x 3584) and fc2 (OUT 3584 x 3072) at 293 / 585 / 1170 rows per expert
        (6144, 3584, 293): dict(_KIMI_VK_FC1, **_KIMI_VK_293),
        (6144, 3584, 585): _KIMI_VK_FC1,
        (6144, 3584, 1170): _KIMI_VK_FC1,
        (3584, 3072, 293): dict(_KIMI_VK_FC2, **_KIMI_VK_293),
        (3584, 3072, 585): _KIMI_VK_FC2,
        (3584, 3072, 1170): _KIMI_VK_FC2,
    },
    # The variable-K wgrad with accumulate=1 (an fp32 or bf16 main_grad): the k-loop knobs it takes, and for a
    # 16-bit out the persistent walk, which `_keyed_kwargs` drops where it cannot run. Bit-identical.
    "vk_accum": {
        # Muse Spark wgrad fc1 (OUT 8192 x 4096) and fc2 (OUT 4096 x 4096) at 512 / 1024 / 2048 rows per expert
        # (EP4 / EP8, MBS 1 / 2): the fragment reads co-scheduled with the matrix ops (+4% to +15% on the op).
        (8192, 4096, 512): {"lds_cosched": 2},
        (8192, 4096, 1024): {"lds_cosched": 2},
        (8192, 4096, 2048): {"lds_cosched": 2},
        (8192, 4096, 4096): {"lds_cosched": 2},
        (8192, 4096, 8192): {"lds_cosched": 2},
        (4096, 4096, 512): {"lds_cosched": 2},
        (4096, 4096, 1024): {"lds_cosched": 2},
        (4096, 4096, 2048): {"lds_cosched": 2},
        (4096, 4096, 4096): {"lds_cosched": 2},
        (4096, 4096, 8192): {"lds_cosched": 2},
        # wgrad fc2 merged over two micro-batches at EP4 MBS 3 (3072 rows): with the XCD band remap, 2% faster inside
        # the training step. fc1 measured no gain from it.
        (4096, 4096, 3072): {"lds_cosched": 2, "num_xcd": 8, "xcd_band": 128},
        # Kimi K3.1 Pro wgrad fc1 (OUT 6144 x 3584) and fc2 (OUT 3584 x 3072), into its bf16 main_grad, at the row
        # counts its overwrite sets were tuned at.
        (6144, 3584, 293): _KIMI_VK_ACCUM_FC1,
        (6144, 3584, 585): _KIMI_VK_ACCUM_FC1,
        (6144, 3584, 1170): dict(_KIMI_VK_ACCUM_FC1, vk_seam=14),
        (3584, 3072, 293): _KIMI_VK_ACCUM_FC2,
        (3584, 3072, 585): _KIMI_VK_ACCUM_FC2,
        (3584, 3072, 1170): dict(_KIMI_VK_ACCUM_FC2, vk_seam=14),
        # DeepSeek-V3 wgrad fc1 (OUT 4096 x 7168) and fc2 (OUT 7168 x 2048), into its bf16 main_grad
        (4096, 7168, 1024): _DSV3_VK_ACCUM_FC1,
        (4096, 7168, 2048): _DSV3_VK_ACCUM_FC1,
        (4096, 7168, 4096): _DSV3_VK_ACCUM_FC1,
        (7168, 2048, 1024): _DSV3_VK_ACCUM_FC2,
        (7168, 2048, 2048): _DSV3_VK_ACCUM_FC2,
        (7168, 2048, 4096): _DSV3_VK_ACCUM_FC2,
    },
}
_KWARGS_PASSTHROUGH = {
    "nt": frozenset({"out", "out_dtype", "m_tiles"}),
    "nn": frozenset({"out", "out_dtype", "m_tiles"}),
    "vk": frozenset({"out", "out_dtype", "masked_k", "expert_table"}),
    "vk_accum": frozenset(
        {"out", "out_dtype", "masked_k", "expert_table", "accumulate", "accum_impl", "_round_first"}
    ),
}


# Keys serve every avg_m near them, not only the keyed one. Under expert parallelism the rows a GPU receives
# vary from step to step (dropless routing), so avg_m lands near, not on, a keyed value. Such an avg_m takes
# the keyed avg_m of its (N, K) nearest to it on a log scale, within a factor _AVG_M_REACH, so a set is never
# used far from the row counts it was measured at: keys a factor 2 apart serve every avg_m between them, and a
# lone key serves a factor 4 either side (512 serves 128-2048). The MiniMax-M3 sets measured 7% to 43% faster
# than the untuned path a factor 2 from their key and 15% to 28% a factor 4 away; Muse Spark's outer sets
# measured about even at 256 rows and 4% to 14% faster at 16384, a factor 2 past their keys.
_AVG_M_REACH = 4


__all__ = [
    "_MUSE_NT",
    "_MUSE_NN",
    "_MUSE_COSCHED",
    "_MUSE_NN_MC44",
    "_KIMI_NT_FC1",
    "_KIMI_NT_FC2",
    "_KIMI_NN_FC1",
    "_KIMI_NN_FC2",
    "_KIMI_VK_FC1",
    "_KIMI_VK_FC2",
    "_KIMI_VK_293",
    "_KIMI_VK_ACCUM",
    "_KIMI_VK_ACCUM_FC1",
    "_KIMI_VK_ACCUM_FC2",
    "_DSV3_VK_ACCUM",
    "_DSV3_VK_ACCUM_FC1",
    "_DSV3_VK_ACCUM_FC2",
    "_VK_ACCUM_WALK",
    "_VK_ACCUM_WALK_ONLY",
    "_KWARGS_KEYS",
    "_KWARGS_PASSTHROUGH",
    "_AVG_M_REACH",
]
