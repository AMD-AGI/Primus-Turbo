###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx942 tiles for the forward of the Triton FP8 tensorwise grouped GEMM at measured shapes.

On gfx942 (MI300X / MI325X), ``offline_select_gg_fp8`` gives every tensorwise NT call (``trans_b=True``, the
forward of a ``trans_b=True`` layer) a 256x256x128 tile. At the GPT-OSS-20B expert shapes other tiles are
faster (one MI325X, 304 CUs, four local experts of 32768 rows each):

- fc1, N 5760, K 2944 (hidden 2880 padded to 128): 256x256x64, 4.04 -> 3.56 ms (0.881).
- fc2, N 2880, K 2944: 256x128x128, 2.17 -> 1.88 ms (0.867).

The outputs are bitwise equal to the 256x256x128 tile's: each output element still adds the same K products
in the same order into an FP32 accumulator (the K loop chains its MFMAs on one accumulator; 256x256x64 is
also the default tile of the NN calls on gfx942). ``_get_gg_fp8_tw_fwd_config`` takes BLOCK_M, BLOCK_N and
BLOCK_K from here and sizes the persistent grid for them; the group size and cache hints stay those of the
default selection. Other calls keep their tiles: the NN calls (the forward's dgrad), the variable-K wgrad,
calls with two FP8 formats, groups smaller than ``MIN_ROWS_PER_GROUP`` (not measured), other shapes and
other architectures. An NT call at a listed (N, K) that is not a forward (the dgrad of a ``trans_b=False``
layer) takes the tile too, with the same bits.

``_get_gg_fp8_tw_fwd_config`` caches its result per shape: after changing the table at run time, call its
``cache_clear()``.
"""

from __future__ import annotations

import torch

# (N, K) of an NT call -> (BLOCK_M, BLOCK_N, BLOCK_K)
GFX942_GG_FP8_TW_FWD_TILES: dict[tuple[int, int], tuple[int, int, int]] = {
    (5760, 2944): (256, 256, 64),
    (2880, 2944): (256, 128, 128),
}
# Average rows per group below which the default tile stays: the table was measured at 32768-41000.
MIN_ROWS_PER_GROUP = 16384


def gfx942_gg_fp8_tw_fwd_tile(
    N: int,
    K: int,
    avg_m: int,
    a_dtype: torch.dtype,
    b_dtype: torch.dtype,
    trans_b: bool,
    stride_bk: int,
) -> tuple[int, int, int] | None:
    """The tile of a gfx942 tensorwise NT call at a measured shape, or None to keep the default.

    An NT call has ``trans_b`` and a unit K stride in B. The table holds tiles measured with one FP8 format on
    both operands (a HYBRID forward is E4M3 on both sides); a call with two formats keeps the default, which
    pins BLOCK_K at 128 for them (see ``_get_gg_fp8_tw_vk_config``).
    """
    if not trans_b or stride_bk != 1 or a_dtype != b_dtype or avg_m < MIN_ROWS_PER_GROUP:
        return None
    return GFX942_GG_FP8_TW_FWD_TILES.get((N, K))
