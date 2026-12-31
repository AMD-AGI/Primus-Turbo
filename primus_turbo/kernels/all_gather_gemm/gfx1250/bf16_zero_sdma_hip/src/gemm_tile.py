###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The GEMM tile helpers of production's ``primus_turbo/pytorch/ops/zero_gemm.py`` (cacd0a7a) that the collective
GEMMs use: the compiled tile, its argument list and the operand check; ``assert`` turned into ``ValueError``."""

import functools
from typing import Optional, Sequence

import torch

from .runtime import require as _require_module


def gemm_tiles() -> list:
    """``(tile_m, tile_n, tile_k, warps_m, warps_n)`` of each compiled tile, the default first."""
    return [tuple(t) for t in _require_module("gemm").gemm_tiles()]


def _tile(tile: Optional[Sequence[int]], group_m: int) -> list:
    tile = tuple(tile) if tile is not None else gemm_tiles()[0]
    if len(tile) != 5:
        raise ValueError(f"tile is (tile_m, tile_n, tile_k, warps_m, warps_n), got {tile}")
    return [*tile, group_m]


@functools.lru_cache(maxsize=None)
def _device_cus(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _num_cus() -> int:
    return _device_cus(torch.cuda.current_device())


def _check_operands(a: torch.Tensor, b: torch.Tensor):
    if not (a.dtype == b.dtype == torch.bfloat16):
        raise ValueError(f"bf16 operands expected, got {a.dtype} and {b.dtype}")
    if not (a.dim() == b.dim() == 2 and a.shape[1] == b.shape[1]):
        raise ValueError(f"a {tuple(a.shape)}, b {tuple(b.shape)}")
    return a.contiguous(), b.contiguous()
