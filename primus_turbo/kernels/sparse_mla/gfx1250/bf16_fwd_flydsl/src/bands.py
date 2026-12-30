###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Whether a call may take the closed-form band kernels, which do not read ``topk_indices``.

Main's host functions (``sparse_mla_fwd_gfx1250`` / ``sparse_mla_bwd_gfx1250``) choose those kernels from the
shapes alone: kv_rows == tokens with topk == 128 (cr 0: token t attends kv rows t - 127 .. t) or kv_rows = tokens
+ P with tokens % P == 0, tokens // P >= 64 and topk >= 128 + P (cr 128: the window plus pool row tokens + p, visible
iff p < (t + 1) // (tokens // P)). Any other indices of those shapes (packed sequences, whose windows stop at a
sequence start) got a wrong result there. Here the indices are checked first, on the device with one
synchronization; rows that are not that band send the call to the index-driven kernels (``use_swa=False``).

A row is a set: the band kernels give the same attention for the band in any slot order, so the check is on the
set of valid slots (every valid slot inside the band, no row named twice, as many as the band has).
"""

import torch

W = 128  # the window of cr 0 / cr 128


def band_pool(tokens, kv_rows, topk):
    """P (0 for cr 0) when main's shape test takes the band kernels, else None."""
    pool = kv_rows - tokens
    if pool == 0:
        return 0 if topk == W else None
    if pool > 0 and tokens % pool == 0 and tokens // pool >= 64 and topk >= W + pool:
        return pool
    return None


def rows_are_bands(topk_indices, tokens, pool):
    """Whether every row of ``topk_indices`` [tokens, topk] is the set of its token's band. Synchronizes once."""
    idx = topk_indices.long()
    t = torch.arange(tokens, device=idx.device).view(tokens, 1)
    valid = idx >= 0
    band = valid & (idx <= t) & (idx >= t - (W - 1))
    expected = torch.clamp(t + 1, max=W)
    if pool > 0:
        cr = tokens // pool
        p = idx - tokens
        visible = torch.div(t + 1, cr, rounding_mode="floor")
        band = band | (valid & (p >= 0) & (p < pool) & (p < visible))
        expected = expected + torch.clamp(visible, max=pool)
    ordered = idx.sort(dim=1).values
    repeated = ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
    ok = (band == valid).all() & (band.sum(dim=1, keepdim=True) == expected).all() & ~repeated
    return bool(ok.item())
