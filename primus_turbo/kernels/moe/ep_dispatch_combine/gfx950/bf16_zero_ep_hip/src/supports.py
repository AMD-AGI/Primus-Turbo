###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU. The context entry
(src/bind.py) refuses the same configurations with ValueError, from the limits below."""

# The tested ranges, as the manifest's shapes: tokens per rank (max_tokens of a context and the rows of a
# dispatch), hidden (bf16 elements of a row), experts (global), topk, ranks.
LIMITS = {
    "tokens": (1, 4096),
    "hidden": (8, 7168),
    "experts": (1, 1024),
    "topk": (1, 16),
    "ranks": (1, 4),
}
# A row is a multiple of 16 bytes (8 bf16 elements): the engines copy and the CUs expand rows of uint4.
HIDDEN_MULTIPLE = 8


def refusal(tokens, hidden, experts, topk, ranks):
    """Why the Cell does not take a call of this shape, or None."""
    shape = {"tokens": tokens, "hidden": hidden, "experts": experts, "topk": topk, "ranks": ranks}
    for field, (lo, hi) in LIMITS.items():
        value = shape[field]
        if field == "tokens" and value == 0:
            continue  # a rank may dispatch no token
        if not (isinstance(value, int) and lo <= value <= hi):
            return f"{field} {value} is outside [{lo}, {hi}]"
    if experts % ranks:
        return f"experts {experts} is not a multiple of ranks {ranks}"
    if hidden % HIDDEN_MULTIPLE:
        return f"hidden {hidden} is not a multiple of {HIDDEN_MULTIPLE} (rows of 16 bytes)"
    return None


def supports(request) -> bool:
    return (
        request.get("precision", "bf16") == "bf16"
        and refusal(*(request[f] for f in ("tokens", "hidden", "experts", "topk", "ranks"))) is None
    )
