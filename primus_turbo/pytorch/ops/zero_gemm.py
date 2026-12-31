###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The plain GEMMs of Zero on the HipKittens-derived tile of ``csrc/kernels/zero/gemm``: ``zero_gemm`` (bf16
``a @ b.T``) and ``zero_gemm_wgrad`` (the weight gradient ``a.T @ b``, gfx950)."""

import functools
from typing import Optional, Sequence

import torch

from primus_turbo.pytorch.kernels.zero.runtime import require as _require_module

__all__ = ["default_wgrad_split", "gemm_tiles", "zero_gemm", "zero_gemm_wgrad"]


def gemm_tiles() -> list:
    """``(tile_m, tile_n, tile_k, warps_m, warps_n)`` of each compiled tile, the default first."""
    return [tuple(t) for t in _require_module("gemm").gemm_tiles()]


def _tile(tile: Optional[Sequence[int]], group_m: int) -> list:
    tile = tuple(tile) if tile is not None else gemm_tiles()[0]
    assert len(tile) == 5, f"tile is (tile_m, tile_n, tile_k, warps_m, warps_n), got {tile}"
    return [*tile, group_m]


@functools.lru_cache(maxsize=None)
def _device_cus(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _num_cus() -> int:
    return _device_cus(torch.cuda.current_device())


def _check_operands(a: torch.Tensor, b: torch.Tensor):
    assert a.dtype == b.dtype == torch.bfloat16, f"bf16 operands expected, got {a.dtype} and {b.dtype}"
    assert a.dim() == b.dim() == 2 and a.shape[1] == b.shape[1], f"a {tuple(a.shape)}, b {tuple(b.shape)}"
    return a.contiguous(), b.contiguous()


def zero_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
) -> torch.Tensor:
    """``a @ b.T`` on the Zero* GEMM tile alone (tests and the tile benchmark): ``a`` ``[M, K]``, ``b``
    ``[N, K]``, bf16; ``M`` a multiple of ``tile_m``, ``K`` of 8, ``N`` even."""
    a, b = _check_operands(a, b)
    if out is None:
        out = torch.empty(a.shape[0], b.shape[0], dtype=a.dtype, device=a.device)
    _require_module("gemm").gemm(a, b, out, _tile(tile, group_m))
    return out


def default_wgrad_split(M: int, N: int, K: int) -> int:
    """K slices of ``zero_gemm_wgrad`` for ``dw [M, N]`` over ``K`` rows: the waves of (tile, slice)
    workgroups times the K steps (64 rows) of a slice, plus the fp32 partials every slice writes and the last
    one reads back, ~0.12 K steps per tile and slice (fitted on MI355X, K 8192 and 32768); ties go to fewer
    slices."""
    tiles, steps, cus = (M // 256) * (N // 256), K // 64, _num_cus()
    best, best_cost = 1, None
    for s in range(1, min(steps, 16) + 1):
        cost = -(-tiles * s // cus) * -(-steps // s) + (0 if s == 1 else 0.12 * tiles * s)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


_WGRAD_WS: dict = {}


def _wgrad_workspace(split: int, tiles: int, device: torch.device):
    """(fp32 partials of split * tiles tiles, int64 counters of tiles tiles) of ``device``, grown on demand;
    the launches leave the counters zero. One stream at a time per device."""
    ws, counters = _WGRAD_WS.get(device, (None, None))
    if ws is None or ws.numel() < split * tiles * 65536:
        ws = torch.empty(split * tiles * 65536, dtype=torch.float32, device=device)
    if counters is None or counters.numel() < tiles:
        counters = torch.zeros(tiles, dtype=torch.int64, device=device)
    _WGRAD_WS[device] = (ws, counters)
    return ws, counters


def zero_gemm_wgrad(
    a,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    split_k: Optional[int] = None,
) -> torch.Tensor:
    """The weight gradient ``a.T @ b`` on the Zero* HIP GEMM (gfx950): ``a`` ``[K, M]``, ``b`` ``[K, N]``
    bf16 with unit column stride (K the tokens; slices of wider activations are fine), ``M`` and ``N``
    multiples of 256, ``K`` of 64. ``a`` may also be a list of segments of the same shape and strides
    (columns side by side, each a multiple of 256 wide), e.g. an exchanged operand that lives in several
    buffers. ``split_k`` K slices (None: ``default_wgrad_split``), summed in a fixed order
    (deterministic)."""
    segs = list(a) if isinstance(a, (list, tuple)) else None
    if segs is not None:
        a = segs[0]
        assert all(t.shape == a.shape and t.stride() == a.stride() for t in segs), "unequal segments"
    assert a.dim() == 2 and b.dim() == 2 and a.shape[0] == b.shape[0], f"a {a.shape}, b {b.shape}"
    K, M, N = a.shape[0], a.shape[1] * (len(segs) if segs else 1), b.shape[1]
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)
    split = default_wgrad_split(M, N, K) if split_k is None else split_k
    ws = counters = None
    if split > 1:
        ws, counters = _wgrad_workspace(split, (M // 256) * (N // 256), a.device)
    _require_module("gemm").gemm_wgrad(
        a, b, out, split, ws, counters, [t.data_ptr() for t in segs] if segs else []
    )
    return out
