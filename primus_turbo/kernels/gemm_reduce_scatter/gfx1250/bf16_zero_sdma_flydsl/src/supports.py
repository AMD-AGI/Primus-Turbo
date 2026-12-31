###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which calls this Cell computes, from the shape alone. Pure: no framework, no GPU."""

# the shapes of main's tests of gemm_rs_sdma (tests/pytorch/ops/test_gemm_rs_gfx1250.py), m rows per rank
RANKS = (2, 4)
M_RANGE, M_MULTIPLE = (512, 8192), 256
N_RANGE, N_MULTIPLE = (512, 4096), 2
K_RANGE, K_MULTIPLE = (576, 4096), 64


def refusal(m, n, k, ranks):
    """Why ``gemm_reduce_scatter`` of this shape is outside the Cell, or None."""
    if not RANKS[0] <= ranks <= RANKS[1]:
        return f"ranks={ranks}: {RANKS[0]} to {RANKS[1]} ranks"
    for name, value, (low, high), multiple in (
        ("m", m, M_RANGE, M_MULTIPLE),
        ("n", n, N_RANGE, N_MULTIPLE),
        ("k", k, K_RANGE, K_MULTIPLE),
    ):
        if not low <= value <= high or value % multiple:
            return f"{name}={value}: a multiple of {multiple} in [{low}, {high}]"
    return None


def supports(request) -> bool:
    return (
        request.get("contiguous", True)
        and refusal(request["m"], request["n"], request["k"], request["ranks"]) is None
    )
