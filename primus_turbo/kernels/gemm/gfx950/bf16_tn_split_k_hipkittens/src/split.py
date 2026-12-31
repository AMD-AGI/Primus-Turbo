###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How many K slices a call runs on: production's rule (``default_wgrad_split`` of
primus_turbo/pytorch/ops/zero_gemm.py at cacd0a7a), unchanged. Pure: no framework, no GPU."""

TILE, K_STEP, MAX_SPLIT = 256, 64, 16
# the gfx950 GPUs this Cell is validated on (MI355X) have 256 compute units; ``explain`` assumes it
GFX950_CUS = 256


def default_split(m: int, n: int, k: int, cus: int) -> int:
    """K slices for ``out [m, n]`` over ``k`` rows: the waves of (tile, slice) workgroups times the K steps (64 rows)
    of a slice, plus the fp32 partials every slice writes and the last one reads back, ~0.12 K steps per tile and
    slice (fitted on MI355X, k 8192 and 32768); ties go to fewer slices."""
    tiles, steps = (m // TILE) * (n // TILE), k // K_STEP
    best, best_cost = 1, None
    for s in range(1, min(steps, MAX_SPLIT) + 1):
        cost = -(-tiles * s // cus) * -(-steps // s) + (0 if s == 1 else 0.12 * tiles * s)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


def workspace_values(m: int, n: int, split: int) -> int:
    """The fp32 values of the workspace of a call of ``split`` slices: a 256 x 256 partial per tile and slice."""
    return split * (m // TILE) * (n // TILE) * TILE * TILE if split > 1 else 0


def explain(shape: dict, precision: str) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the K slices of a shape on a 256-CU gfx950 (MI355X)."""
    split = default_split(shape["m"], shape["n"], shape["k"], GFX950_CUS)
    return {"source": "rule", "config": {"split": split, "cus": GFX950_CUS}}
