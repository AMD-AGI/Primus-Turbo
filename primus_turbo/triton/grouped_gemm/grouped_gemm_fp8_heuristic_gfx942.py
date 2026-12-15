###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx942 tiles for the forward of the Triton FP8 tensorwise grouped GEMM at measured shapes.

On gfx942 (MI300X / MI325X), ``offline_select_gg_fp8`` gives every tensorwise forward (NT,
``trans_b=True``) a 256x256x128 tile. At the GPT-OSS-20B expert shapes other tiles are faster
(one MI325X, four local experts of 32768 rows each):

- fc1, N 5760, K 2944 (hidden 2880 padded to 128): 256x256x64.
- fc2, N 2880, K 2944: 256x128x128.

The outputs are bitwise equal to the 256x256x128 tile's: each output element still adds the same
K products in the same order into an FP32 accumulator. Only BLOCK_M, BLOCK_N and BLOCK_K change;
the group size, cache modifiers, stages, chunk and grid stay those of the default selection (the
grid is at most one program per CU and a persistent program loops over the tiles, so it stays
valid). The dgrad calls (NN) and the variable-K wgrad keep their tiles.
"""

from __future__ import annotations

import torch

# (N, K) of a forward call -> (BLOCK_M, BLOCK_N, BLOCK_K)
GFX942_GG_FP8_TW_FWD_TILES: dict[tuple[int, int], tuple[int, int, int]] = {
    (5760, 2944): (256, 256, 64),
    (2880, 2944): (256, 128, 128),
}


def gfx942_gg_fp8_tw_fwd_tile(
    N: int,
    K: int,
    a_dtype: torch.dtype,
    b_dtype: torch.dtype,
    trans_b: bool,
    stride_bk: int,
) -> tuple[int, int, int] | None:
    """The tile of a gfx942 tensorwise forward call at a measured shape, or None to keep the default.

    A forward call is NT (``trans_b`` with a unit K stride in B). Operands of two different FP8
    formats are left alone, since they need BLOCK_K 128 (a HYBRID forward has E4M3 on both sides).
    """
    if not trans_b or stride_bk != 1 or a_dtype != b_dtype:
        return None
    return GFX942_GG_FP8_TW_FWD_TILES.get((N, K))
