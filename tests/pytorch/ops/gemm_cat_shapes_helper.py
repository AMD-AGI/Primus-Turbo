###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The shapes of the two-segment (cat) MXFP6 GEMM that its tests walk, in one place.

``(M, N, K, K2, gate rows)``, by name. M is compiled into the kernel (segment 1's A offset is an immediate,
the tile order is built from the tile count), and so are N, K, K2 and the gate rows: every entry here is its
own kernel (the generated text of a few is the same, see the digest test, but each is compiled and run on its
own). Three tests walk the whole table: the gfx950 bitwise test of ``test_gemm_tilescale_cat.py``, the hazard
test (``test_gemm_mxfp6_hazards.py``) and the asm digest test (``test_mxfp6_asm_digest.py``); the block test
of the first file takes a few of them by name.

The first group is inside ``TILESCALE_CAT_ENVELOPE``: the model shapes the envelope was chosen from (the
single blocks listed at ``TILESCALE_CAT_ENVELOPE``) at the M they are served at, and Flux.1 with one gate row
at M 16384. They are kernels a caller of ``mxfp6_cat_supported`` gets, and a smaller M is another kernel, so
it does not stand in for them; the group reaches the envelope's lowest and highest M and its most gate rows.
The rest are the same model widths at a smaller M, and the edge cases of the shape rule: gate tables of 256
rows, K2 below K, a K too short for a K loop. A shape added here is walked by all three tests; the digest test
needs its digest added (``pytest -s --print-digests tests/pytorch/ops/test_mxfp6_asm_digest.py``) and fails
without it.
"""

N_, K_, K2_ = 3072, 3072, 12288  # Flux.1's single block: hidden 3072, MLP 12288 (K2 = 4 x hidden)

# Inside ``TILESCALE_CAT_ENVELOPE``.
CAT_ENVELOPE_SHAPES = {
    # Flux.1 single block, 32 sequences (a gate table of <= 32 rows is preloaded)
    "flux1_g32": (16384, N_, K_, K2_, 32),
    "flux1_g64": (16384, N_, K_, K2_, 64),  # 64 sequences (a gate row per store unit)
    "flux1_g1": (16384, N_, K_, K2_, 1),  # one gate row
    "flux2_dev": (16384, 6144, 6144, 18432, 8),  # Flux.2 dev (hidden 6144, MLP 18432)
    "flux2_klein4b": (16384, 3072, 3072, 9216, 32),  # Flux.2 klein 4B (MLP 9216)
    "hunyuanimage": (16384, 3584, 3584, 14336, 16),  # HunyuanImage 2.1 (hidden 3584)
    "flux1_g64_top": (32768, N_, K_, K2_, 64),  # the envelope's highest M with its most gate rows
    "flux1_g32_m8192": (8192, N_, K_, K2_, 32),  # Flux.1, image rows only
    "flux1_g8_m4096": (4096, N_, K_, K2_, 8),  # the envelope's lowest M
    "hunyuanvideo_g1": (32768, N_, K_, K2_, 1),  # HunyuanVideo, one sequence
}

# The same model widths at a smaller M (a quicker run of the same block structure), and the shape rule's edge
# cases.
CAT_OTHER_SHAPES = {
    "flux1_g64_m2048": (2048, N_, K_, K2_, 64),
    "flux1_g1_m2048": (2048, N_, K_, K2_, 1),
    "flux1_g4_m2048": (2048, N_, K_, K2_, 4),
    "flux1_g256_m2048": (2048, N_, K_, K2_, 256),  # a tile's worth of gate rows
    "flux2_dev_m1024": (1024, 6144, 6144, 18432, 8),
    "flux2_klein4b_m1024": (1024, 3072, 3072, 9216, 32),
    "hunyuanimage_m1024": (1024, 3584, 3584, 14336, 16),
    "k2_below_k": (1024, 512, 4096, 1024, 32),  # K2 < K
    "k2_below_k_g128": (1024, 512, 4096, 1024, 128),
    "no_kloop_g256": (512, 256, 2048, 2048, 256),  # a K too short for a K loop
    "no_kloop_g64": (512, 256, 2048, 2048, 64),
}

CAT_SHAPES = {**CAT_ENVELOPE_SHAPES, **CAT_OTHER_SHAPES}
