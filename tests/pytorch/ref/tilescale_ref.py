###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Reference values for tilescale operands: E2M1 / E2M3 code values, an RCEIL round-to-nearest MX quantizer
and the fp64 dequantization the GEMM tests compare against."""

import torch

from primus_turbo.pytorch.core.tilescale import FP4

_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M3 = [m / 8 for m in range(8)] + [(1 + m / 8) * 2.0**e for e in range(3) for m in range(8)]


def _grid(fmt: str, device) -> torch.Tensor:
    return torch.tensor(_E2M1 if fmt == FP4 else _E2M3, dtype=torch.float64, device=device)


def code_values(codes: torch.Tensor, fmt: str) -> torch.Tensor:
    """E2M1 (``fmt`` fp4) or E2M3 (fp6) codes -> float64 values."""
    sbit = 3 if fmt == FP4 else 5
    c = codes.to(torch.int64)
    mag = _grid(fmt, codes.device)[c & ((1 << sbit) - 1)]
    return torch.where((c >> sbit) & 1 == 1, -mag, mag)


def quant_mx_ref(x: torch.Tensor, fmt: str):
    """MX quantizer along the last dim: RCEIL scales (ceil(log2(amax / max))), round to nearest, ties to the
    even code. Returns (codes ``[R, K]`` uint8, scales ``[R, K/32]`` uint8)."""
    R, K = x.shape
    grid = _grid(fmt, x.device)
    sbit = 3 if fmt == FP4 else 5
    xb = x.double().view(R, K // 32, 32)
    amax = xb.abs().amax(-1, keepdim=True)
    e = torch.where(amax > 0, torch.ceil(torch.log2(amax / grid[-1])), torch.full_like(amax, -127)).clamp(
        -127, 127
    )
    y = (xb / torch.exp2(e)).abs()
    hi = torch.searchsorted(grid, y.contiguous()).clamp(1, len(grid) - 1)
    lo = hi - 1
    dl, dh = y - grid[lo], grid[hi] - y
    idx = torch.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo)
    codes = idx | ((xb < 0).to(torch.int64) << sbit)
    return codes.view(R, K).to(torch.uint8), (e.view(R, K // 32) + 127).to(torch.uint8)


def dequant_ref(codes: torch.Tensor, scales: torch.Tensor, fmt: str) -> torch.Tensor:
    """``[R, K]`` codes and ``[R, K/32]`` E8M0 scales -> float64 ``[R, K]``."""
    R, K = codes.shape
    v = code_values(codes, fmt).view(R, K // 32, 32)
    return (v * torch.exp2(scales.to(torch.float64) - 127).unsqueeze(-1)).view(R, K)
