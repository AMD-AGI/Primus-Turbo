###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which calls this Cell computes, from the shape alone. Pure: no framework, no GPU."""

# what the tests cover (manifest ``shapes``)
RANKS = (2, 4)
MAX_M, MAX_N, MAX_K = 16384, 8192, 8192
# the tile of gemm_a2a's defaults: BM 128, BN 256; one flag per GEMM tile in a flag region of 2^15
BM, BN, FLAGS = 128, 256, 1 << 15


def head_dim(n):
    """The width of the pieces the pulls move (any that divides n gives the same result): 128 or 64."""
    return 128 if n % 128 == 0 else 64


def refusal(m, n, k, ranks):
    """Why ``gemm_all_to_all`` of this shape is outside the Cell, or None."""
    if not RANKS[0] <= ranks <= RANKS[1]:
        return f"ranks={ranks}: {RANKS[0]} to {RANKS[1]} ranks"
    if not (1 <= m <= MAX_M and 64 <= n <= MAX_N and 128 <= k <= MAX_K):
        return f"m={m}, n={n}, k={k}: m in [1, {MAX_M}], n in [64, {MAX_N}], k in [128, {MAX_K}] (two K steps)"
    if n % 64:
        return f"n={n} is not a multiple of 64 (whole pieces of 64 or 128 columns)"
    if k % 64:
        return f"k={k} is not a multiple of 64 (whole K steps)"
    m_pad, N = -(-m // BM) * BM, ranks * n
    if N % BN == 64:
        # the GEMM tile's path for a last column tile of 64 columns writes them wrong here (main cacd0a7a: rank 2
        # of 3 with n = 192 gets errors of about 3 against values of about 1)
        return f"ranks * n = {N}: a last column tile of 64 columns"
    if m_pad * N >= 1 << 31 or m * k >= 1 << 31 or k * N >= 1 << 31:
        return "an operand of 2^31 elements or more (i32 offsets)"
    if (m_pad // BM) * -(-N // BN) > FLAGS:
        return "more GEMM tiles than one flag region holds"
    return None


def supports(request) -> bool:
    return request.get("contiguous", True) and refusal(request["m"], request["n"], request["k"], request["ranks"]) is None
