###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which calls of its contract the Cell takes: a pure function of the request, no GPU and no framework."""

# The upper end of each field in the manifest's shapes, and the bound of the 32-bit offsets the kernel computes in
# a group's out: m * n elements.
MAX_FIELD = {"g": 1024, "m": 65536, "n": 65536, "k": 4194304}
MAX_ELEMENTS = 2**31 - 1
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
# write="add" reads out in the epilogue; where n is not a multiple of 16 that read is not vectorized, goes through the
# LDS, and the 256 x 256 tile needs 128 KB of it: Triton refuses to launch (OutOfResources, measured on gfx942, whose configuration
# gfx1250 runs, not run on gfx1250, for every n not a multiple of 16, the same in main's kernel). Refused.
ADD_N_MULTIPLE = 16


def supports(request):
    """Whether the Cell computes the call ``request`` (see ``primus_turbo.kernels._build.request``)."""
    if request["layout"] != "TN" or request["precision"] not in PRECISIONS:
        return False
    if request["trans_c"] or request["cap_cu"]:
        return False
    if not all(1 <= request[f] <= top for f, top in MAX_FIELD.items()):
        return False
    if ADD_N_MULTIPLE and request["write"] == "add" and request["n"] % ADD_N_MULTIPLE:
        return False
    return request["m"] * request["n"] <= MAX_ELEMENTS
