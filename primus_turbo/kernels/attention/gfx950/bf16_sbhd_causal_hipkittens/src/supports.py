###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which shapes inside the declared ones this Cell computes, by the rules the entries apply to the shape. Pure: no
framework, no GPU. What the shape fields cannot say (causal only, no window to the right, no sink, sbhd storage) the
entries refuse by themselves."""

# The sequences are zero-padded to these multiples (the lcm of the kernels' tile sizes, which hk_attn.cu reports as
# the plan; the tests check that the two agree), and a buffer descriptor holds at most 4 GiB - 1.
Q_ALIGN, KV_ALIGN = 32, 128
BUFFER_LIMIT = 1 << 32


def _round_up(x, m):
    return -(-x // m) * m


def supports(request) -> bool:
    b, sq, sk, hq, hk, d = (request[f] for f in ("b", "sq", "sk", "hq", "hk", "dqk"))
    return (
        request.get("precision", "bf16") == "bf16"
        and d in (64, 128)
        and request["dv"] == d
        and hq % hk == 0
        and sq <= sk  # a causal query row before the first key would see none
        and _round_up(sq, Q_ALIGN) * b * hq * d * 2 < BUFFER_LIMIT
        and _round_up(sk, KV_ALIGN) * b * hk * d * 2 < BUFFER_LIMIT
    )
