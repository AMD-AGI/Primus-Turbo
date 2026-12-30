###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which calls this Cell computes, from the shape alone. Pure: no framework, no GPU."""

FIELDS = ("t", "cq", "ckv", "heads", "dn", "dr", "dv", "ranks")
# the widths the tests cover (manifest ``shapes``): DeepSeek-V3 / Kimi-K2 latents and heads, and main's small
# test widths with 128- and 64-wide heads; t from 1 to the bound, 2 to 4 ranks
FAMILIES = (
    dict(t=(1, 16384), cq=1536, ckv=512, heads=(16, 64), dn=128, dr=64, dv=128),
    dict(t=(1, 2048), cq=256, ckv=128, heads=2, dn=128, dr=64, dv=128),
    dict(t=(1, 2048), cq=256, ckv=128, heads=4, dn=64, dr=32, dv=64),
)
RANKS = (2, 4)
# rows of the push sub-tiles (ag_gemm's SUB) and of the largest m-tile; one flag region of 2^15 flags
SUB, BM_MAX, FLAGS = 64, 256, 1 << 15


def _in(value, want):
    return want[0] <= value <= want[1] if isinstance(want, tuple) else value == want


def refusal(t, cq, ckv, heads, dn, dr, dv, ranks):
    """Why ``mla_latent_all_gather_gemm`` of this shape is outside the Cell, or None."""
    shape = dict(t=t, cq=cq, ckv=ckv, heads=heads, dn=dn, dr=dr, dv=dv)
    if not RANKS[0] <= ranks <= RANKS[1]:
        return f"ranks={ranks}: {RANKS[0]} to {RANKS[1]} ranks"
    if not any(all(_in(shape[f], want) for f, want in family.items()) for family in FAMILIES):
        return f"{shape}: not a width family the tests cover"
    if (heads * dn) % 256 or (heads * dv) % 256:
        return f"heads={heads}: k_nope and v columns fill whole 256-wide tiles"
    R = ranks * t
    if ranks * -(-t // SUB) > FLAGS or -(-R // BM_MAX) * BM_MAX * (cq + ckv + dr) >= 1 << 31:
        return f"t={t}: too many rows for one flag region or i32 offsets"
    if R * heads * (dn + dr) >= 1 << 31:
        return "an output of 2^31 elements or more (i32 offsets)"
    return None


def supports(request) -> bool:
    return request.get("contiguous", True) and refusal(*(request[f] for f in FIELDS)) is None
