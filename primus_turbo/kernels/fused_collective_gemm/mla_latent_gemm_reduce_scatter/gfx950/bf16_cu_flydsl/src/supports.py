###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which calls this Cell computes, from the shape alone. Pure: no framework, no GPU."""

FIELDS = ("t", "cq", "ckv", "heads", "dn", "dr", "dv", "ranks")
# the widths the tests cover (manifest ``shapes``): DeepSeek-V3 / Kimi-K2 latents and heads, and main's small
# test widths with 128- and 32-wide heads; t from 1 to the bound, 2 to 4 ranks
FAMILIES = (
    dict(t=(1, 16384), cq=1536, ckv=512, heads=(16, 64), dn=128, dr=64, dv=128),
    dict(t=(1, 2048), cq=256, ckv=256, heads=4, dn=128, dr=64, dv=128),
    dict(t=(1, 2048), cq=256, ckv=256, heads=8, dn=32, dr=32, dv=32),
)
RANKS = (2, 4)
# rows of the smallest m-tile gemm_rs picks, the largest, and the flags of one region
BM_MIN, BM_MAX, FLAGS, BLOCK_THREADS = 128, 256, 1 << 15, 512


def _in(value, want):
    return want[0] <= value <= want[1] if isinstance(want, tuple) else value == want


def refusal(t, cq, ckv, heads, dn, dr, dv, ranks):
    """Why ``mla_latent_gemm_reduce_scatter`` of this shape is outside the Cell, or None."""
    shape = dict(t=t, cq=cq, ckv=ckv, heads=heads, dn=dn, dr=dr, dv=dv)
    if not RANKS[0] <= ranks <= RANKS[1]:
        return f"ranks={ranks}: {RANKS[0]} to {RANKS[1]} ranks"
    if not any(all(_in(shape[f], want) for f, want in family.items()) for family in FAMILIES):
        return f"{shape}: not a width family the tests cover"
    if (heads * (dn + dr)) % 64 or (heads * dv) % 64:
        return f"heads={heads}: the head gradients are whole K steps of 64"
    per_m, R = cq // 256 + ckv // 256 + 1, ranks * t
    if ranks * 2 * per_m > BLOCK_THREADS or -(-R // BM_MIN) * per_m > FLAGS:
        return "too many GEMM units for one flag region, or for the reduce's poll"
    if -(-R // BM_MAX) * BM_MAX * (cq + ckv + dr) >= 1 << 31 or R * heads * (dn + dr) >= 1 << 31:
        return "an operand of 2^31 elements or more (i32 offsets)"
    return None


def supports(request) -> bool:
    return request.get("contiguous", True) and refusal(*(request[f] for f in FIELDS)) is None
