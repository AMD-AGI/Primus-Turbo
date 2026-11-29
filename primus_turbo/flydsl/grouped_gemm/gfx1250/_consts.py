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

"""gfx1250 grouped-GEMM constants: the scalars and read-only MappingProxy tables the kernels read
(and the host layer shares). Split out of grouped_gemm_bf16_kernel_gfx1250.py (W3 Phase 2, Stage 2).
The TDM policy tables stay MappingProxyType -- a launch must not read a mutable global."""

from __future__ import annotations

from types import MappingProxyType

import torch


_F16 = (torch.bfloat16, torch.float16)


_GFX1250_LDS_BYTES = 320 * 1024


WMMA_K_ENTRY = 32


# Row pad of the epilogue's C staging in LDS, in 16-bit elements. With dense rows (256 columns = 512 B) the 16
# rows one ds_store_b128 touches all start on the same bank. A TDM store cannot de-pad, so the store reads the
# padded rows whole and the pad columns fall outside its dim-1 extent, which bounds a store's addressing.
C_PAD_E = 8


_WG_BARRIER = -1


_TBL_BLOCK = 256


# The kernel unrolls its loops over the experts, (2 G + 1) / 256 iterations at the most.
_TBL_MAX_G = 8192


# TDM cache policy (SCOPE / TH). Read-only views rather than dicts: the launches check their
# tdm_*_cache arguments against these, flydsl snapshots every global a launch reads and folds it
# into the disk-cache key, and a launch must not read a mutable one (see
# test_no_launch_reads_a_mutable_global in tests/pytorch/ops/test_flydsl_autotune.py).
_TDM_TH_LOAD = MappingProxyType({0: "RT", 1: "NT", 2: "HT", 3: "LU", 4: "NT_RT", 5: "RT_NT", 6: "NT_HT"})


_TDM_TH_STORE = MappingProxyType(
    {0: "RT", 1: "NT", 2: "HT", 3: "WB", 4: "NT_RT", 5: "RT_NT", 6: "NT_HT", 7: "NT_WB"}
)


_TDM_SCOPE = MappingProxyType({0: "WGP", 1: "SE", 2: "DEV", 3: "SYS"})


_C_STRIDE_TARGET_BYTES = 256


_VK_SPLIT_BAR_MIN_WINDOWS = 11


_RAGGED_K_TILE = 128


_MIN_NUM_BUFFERS = 2


__all__ = [
    "_F16",
    "_GFX1250_LDS_BYTES",
    "WMMA_K_ENTRY",
    "C_PAD_E",
    "_WG_BARRIER",
    "_TBL_BLOCK",
    "_TBL_MAX_G",
    "_TDM_TH_LOAD",
    "_TDM_TH_STORE",
    "_TDM_SCOPE",
    "_C_STRIDE_TARGET_BYTES",
    "_VK_SPLIT_BAR_MIN_WINDOWS",
    "_RAGGED_K_TILE",
    "_MIN_NUM_BUFFERS",
]
