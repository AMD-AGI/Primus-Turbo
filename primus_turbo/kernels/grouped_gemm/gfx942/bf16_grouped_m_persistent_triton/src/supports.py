###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which calls of its contract the Cell takes: a pure function of the request, no GPU and no framework."""

# The upper end of each field in the manifest's shapes, and the bound of the 32-bit offsets the kernel computes
# within a group: m * k (a), m * n (out) and n * k (one group's b) elements.
MAX_FIELD = {"g": 1024, "m": 4194304, "n": 65536, "k": 65536}
MAX_ELEMENTS = 2**31 - 1
# NN reads b along n in 16-byte vectors over a last tile whose columns wrap around to the first ones: where n is not a
# multiple of 8, a vector straddles the wrap and reads past the row instead, and the first columns of out come out
# wrong (measured, the same in main's kernel). Refused.
NN_N_MULTIPLE = 8


def supports(request):
    """Whether the Cell computes the call ``request`` (see ``primus_turbo.kernels._build.request``)."""
    if request["layout"] not in ("NT", "NN") or request["precision"] not in ("bf16", "fp16"):
        return False
    m, n, k = request["m"], request["n"], request["k"]
    if not all(1 <= request[f] <= top for f, top in MAX_FIELD.items()):
        return False
    if request["layout"] == "NN" and n % NN_N_MULTIPLE:
        return False
    return max(m * k, m * n, n * k) <= MAX_ELEMENTS
