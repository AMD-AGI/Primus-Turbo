###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which calls this Cell computes, from the shape alone. Pure: no framework, no GPU."""

# what the tests cover (manifest ``shapes``)
RANKS = (2, 4)
MAX_M, MAX_N, MAX_K = 16384, 8192, 8192
# rows of the largest tile a2a_gemm picks, and the sub-tiles an m-tile is pushed in (its defaults)
BM_MAX, BM_MIN, PUSH_SPLIT = 256, 128, 8
# one flag region of the workspace holds an m-tile's flags per source and sub-tile, below the own-row counters
FLAG_SLOTS = (1 << 15) // 2


def refusal(m, n, k, ranks):
    """Why ``all_to_all_gemm`` of this shape is outside the Cell, or None."""
    if not RANKS[0] <= ranks <= RANKS[1]:
        return f"ranks={ranks}: {RANKS[0]} to {RANKS[1]} ranks"
    if not (1 <= m <= MAX_M and 8 <= n <= MAX_N and 64 <= k <= MAX_K):
        return f"m={m}, n={n}, k={k}: m in [1, {MAX_M}], n in [264, {MAX_N}], k in [64, {MAX_K}]"
    if n <= 256:
        # a2a_gemm's per-XCD tile claims pick their groups of XCDs from the tile columns and find none for a
        # single one (ValueError of max() on an empty sequence in _make_kernel, main cacd0a7a)
        return f"n={n}: one column of 256-wide tiles"
    if n % 8:
        return f"n={n} is not a multiple of 8 (16-byte rows)"
    if k % 64:
        return f"k={k} is not a multiple of 64 (whole K chunks per source)"
    m_pad = -(-m // BM_MAX) * BM_MAX
    if m_pad * ranks * k >= 1 << 31 or m * n >= 1 << 31 or ranks * k * n >= 1 << 31:
        return "an operand of 2^31 elements or more (i32 offsets)"
    if -(-m // BM_MIN) * PUSH_SPLIT * ranks > FLAG_SLOTS:
        return f"m={m}: too many row tiles for one flag region"
    return None


def supports(request) -> bool:
    return request.get("contiguous", True) and refusal(request["m"], request["n"], request["k"], request["ranks"]) is None
