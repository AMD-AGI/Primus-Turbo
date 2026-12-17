###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tilescale: an MX operand layout for GEMMs that stage both operands through LDS in 256-row tiles.

GEMM convention ``C[M, N] = A[M, K] @ B[N, K]^T``. Each operand is a pair (codes, scales), packed along
its contraction axis K. "Rows" are M for role A and N for role B. Rows are padded to a multiple of 256
(padded rows hold zero codes and scale byte 127, i.e. 2^0); K must be a multiple of 256.

Codes

* FP4 (E2M1), ``"row"``: plain row-major ``[R, K/2]`` bytes, low nibble = even k. One 32-value group is 16
  bytes. This is also the layout of a ``float4_e2m1fn_x2`` tensor, so MXFP4 operands need no repack.
* FP6 (E2M3): a 32-value group is 24 bytes, value i at bits 6i..6i+5 little-endian. Bytes 0-15 of every
  group form plane C0, bytes 16-23 plane C1; both K128-blocked, in one buffer: C0
  ``[R/16, K/128, 16, 64]`` then C1 ``[R/32, K/128, 32, 32]``, ``R*K*3/4`` bytes in total.

Scales: one E8M0 byte per 1x32 block, ``R*K/32`` bytes, in a slab tiled per 256 rows. The byte position of
(row, k-block) is :func:`ts_scale_byte`. It depends on the operand role, on the parity of K/256 and, for
role B only, on an optional 4-row interleave (``ilv``) that kernels folding the C store into the K loop
read (:func:`ts_b_ilv`). The slab is ``[R/128, K/256, 1 KiB]``.

Not part of the layout: the Hadamard rotation, the scale rule and the rounding of the quantizer. A GEMM
only needs the bytes to be where this module says.

The ``pack_*`` / ``unpack_*`` functions here are host-side references written with torch indexing: exact,
device-agnostic and slow. They define the layout for tests and serve one-off packs (for example of a
checkpointed weight); production packers write the layout from their own kernels.
"""

from typing import Tuple

import torch

__all__ = [
    "FP4",
    "FP6",
    "TILE",
    "TILESCALE_VERSION",
    "fp6_planes",
    "pack_fp4_codes",
    "pack_fp6_codes",
    "pack_scales",
    "ts_b_ilv",
    "ts_code_bytes",
    "ts_padded_rows",
    "ts_scale_byte",
    "ts_scale_bytes",
    "unpack_fp4_codes",
    "unpack_fp6_codes",
    "unpack_scales",
]

TILESCALE_VERSION = 1
TILE = 256

FP4 = "fp4"
FP6 = "fp6"
FP4_CODE_LAYOUTS = ("row",)


def ts_padded_rows(rows: int) -> int:
    """Rows of a packed operand: ``rows`` rounded up to the 256-row tile."""
    return -(-rows // TILE) * TILE


def _check_k(K: int) -> None:
    if K <= 0 or K % TILE:
        raise ValueError(f"tilescale K must be a positive multiple of {TILE}, got {K}")


def ts_b_ilv(K: int) -> int:
    """Role B's scale interleave for kernels that fold the C store into the K loop.

    4 when K spans an even number (at least 4) of 256-blocks, else 0. Kernels that do not fold the store
    read interleave 0.
    """
    kb = -(-K // TILE)
    return 4 if kb >= 4 and kb % 2 == 0 else 0


def ts_code_bytes(rows: int, K: int, fmt: str) -> int:
    """Bytes of a packed code buffer of ``rows`` (padded to 256) by ``K``."""
    if fmt not in (FP4, FP6):
        raise ValueError(f"tilescale format must be {FP4!r} or {FP6!r}, got {fmt!r}")
    rp = ts_padded_rows(rows)
    return rp * K // 2 if fmt == FP4 else rp * K * 3 // 4


def ts_scale_bytes(rows: int, K: int) -> int:
    """Bytes of a scale slab of ``rows`` (padded to 256) by ``K``."""
    return ts_padded_rows(rows) * K // 32


def _check_role(is_b: bool, ilv: int) -> None:
    if ilv not in (0, 4) or (ilv and not is_b):
        raise ValueError(f"ilv must be 0, or 4 for role B (is_b={is_b}, ilv={ilv})")


def ts_scale_byte(row: torch.Tensor, kblk: torch.Tensor, *, is_b: bool, K: int, ilv: int = 0) -> torch.Tensor:
    """Byte offset in the scale slab of (``row``, 32-wide k-block ``kblk``); broadcasting int64 tensors.

    Within a 256-row tile, rows are taken in 64-row groups; role A maps group ``grp`` to slab row
    ``grp >> 1`` and region ``grp & 1``, role B interleaves groups across the two 128-row halves the
    kernel's two wave columns own. A 1 KiB slab unit holds 128 rows x 8 k-blocks (one K256 step), laid
    out as the 64-lane scale read of the kernel wants it: 4 bytes per lane, ``K/256`` parity deciding
    whether two consecutive K256 steps share a unit row.
    """
    _check_role(is_b, ilv)
    _check_k(K)
    row = torch.as_tensor(row, dtype=torch.int64)
    kblk = torch.as_tensor(kblk, dtype=torch.int64)
    kk = K // 256  # K256 steps
    ku_shift = 1 if kk % 2 == 0 else 0
    nw_shift = ku_shift + 1
    kdw, g = kblk >> 2, kblk & 3
    kh, rem = kdw >> nw_shift, kdw & ((1 << nw_shift) - 1)
    u, lo = rem >> 1, rem & 1
    grp, loc = row >> 6, row & 63
    if is_b:
        r_region = (grp & 3) >> 1
        wi = (grp >> 2) * 2 + (grp & 1)
    else:
        wi = grp >> 1
        r_region = grp & 1
    r = (loc >> 2) if ilv else (loc & 15)
    t = (loc & 3) if ilv else (loc >> 4)
    last = r_region * 2 + lo
    base = ((wi * kk + (kh << ku_shift)) * 64 + r) * 4
    return (base + u * 256 + g * 64 + last) * 4 + t


def _scale_map(rows: int, K: int, is_b: bool, ilv: int, device) -> torch.Tensor:
    """``[R_pad, K/32]`` int64: slab byte of every (row, k-block); a permutation of the slab."""
    rp = ts_padded_rows(rows)
    r = torch.arange(rp, device=device).view(-1, 1)
    k = torch.arange(K // 32, device=device).view(1, -1)
    return ts_scale_byte(r, k, is_b=is_b, K=K, ilv=ilv)


def pack_scales(scales: torch.Tensor, *, is_b: bool, ilv: int = 0) -> torch.Tensor:
    """``[R, K/32]`` E8M0 bytes -> the tilescale slab (uint8, ``ts_scale_bytes(R, K)``)."""
    if scales.ndim != 2:
        raise ValueError(f"scales must be [rows, K/32], got {tuple(scales.shape)}")
    R, kb = scales.shape
    K = kb * 32
    _check_k(K)
    rp = ts_padded_rows(R)
    full = torch.full((rp, kb), 127, dtype=torch.uint8, device=scales.device)
    full[:R] = scales.view(torch.uint8)
    out = torch.empty(rp * kb, dtype=torch.uint8, device=scales.device)
    out[_scale_map(R, K, is_b, ilv, scales.device).reshape(-1)] = full.reshape(-1)
    return out


def unpack_scales(slab: torch.Tensor, rows: int, K: int, *, is_b: bool, ilv: int = 0) -> torch.Tensor:
    """The inverse of :func:`pack_scales`: ``[rows, K/32]`` uint8."""
    _check_k(K)
    flat = slab.view(torch.uint8).reshape(-1)
    if flat.numel() != ts_scale_bytes(rows, K):
        raise ValueError(f"scale slab of {flat.numel()} bytes does not match rows={rows} K={K}")
    return flat[_scale_map(rows, K, is_b, ilv, slab.device)][:rows].contiguous()


def _pad_rows(codes: torch.Tensor) -> torch.Tensor:
    R = codes.shape[0]
    rp = ts_padded_rows(R)
    if rp == R:
        return codes
    return torch.cat([codes, codes.new_zeros(rp - R, *codes.shape[1:])])


def _blocked(x: torch.Tensor, rg: int, width: int) -> torch.Tensor:
    """``[R, nb * width]`` -> ``[R/rg, nb, rg, width]``, flattened."""
    R, cols = x.shape
    nb = cols // width
    return x.reshape(R // rg, rg, nb, width).permute(0, 2, 1, 3).reshape(-1)


def _unblocked(x: torch.Tensor, R: int, rg: int, width: int, nb: int) -> torch.Tensor:
    return x.reshape(R // rg, nb, rg, width).permute(0, 2, 1, 3).reshape(R, nb * width)


def pack_fp4_codes(codes: torch.Tensor, layout: str = "row") -> torch.Tensor:
    """``[R, K]`` E2M1 codes (uint8, 0-15) -> tilescale FP4 bytes ``[R_pad, K/2]`` in ``layout``."""
    if layout not in FP4_CODE_LAYOUTS:
        raise ValueError(f"FP4 code layout must be one of {FP4_CODE_LAYOUTS}, got {layout!r}")
    _check_k(codes.shape[1])
    c = _pad_rows(codes.to(torch.uint8))
    b = (c[:, 0::2] & 15) | ((c[:, 1::2] & 15) << 4)
    return b.contiguous()


def unpack_fp4_codes(buf: torch.Tensor, rows: int, K: int, layout: str = "row") -> torch.Tensor:
    """The inverse of :func:`pack_fp4_codes`: ``[rows, K]`` codes."""
    if layout not in FP4_CODE_LAYOUTS:
        raise ValueError(f"FP4 code layout must be one of {FP4_CODE_LAYOUTS}, got {layout!r}")
    _check_k(K)
    rp = ts_padded_rows(rows)
    b = buf.view(torch.uint8).reshape(rp, K // 2)
    return torch.stack((b & 15, b >> 4), -1).reshape(rp, K)[:rows].contiguous()


def pack_fp6_codes(codes: torch.Tensor) -> torch.Tensor:
    """``[R, K]`` E2M3 codes (uint8, 0-63) -> the tilescale FP6 buffer (uint8, ``R_pad*K*3/4``: C0, C1)."""
    _check_k(codes.shape[1])
    c = _pad_rows(codes.to(torch.int32) & 63)
    R, K = c.shape
    v = c.view(R, K // 4, 4)
    w = v[..., 0] | v[..., 1] << 6 | v[..., 2] << 12 | v[..., 3] << 18
    by = torch.stack((w & 255, (w >> 8) & 255, (w >> 16) & 255), -1).to(torch.uint8).view(R, K // 32, 24)
    c0 = by[..., :16].reshape(R, K // 2)
    c1 = by[..., 16:].reshape(R, K // 4)
    return torch.cat((_blocked(c0, 16, 64), _blocked(c1, 32, 32)))


def unpack_fp6_codes(buf: torch.Tensor, rows: int, K: int) -> torch.Tensor:
    """The inverse of :func:`pack_fp6_codes`: ``[rows, K]`` codes."""
    _check_k(K)
    rp = ts_padded_rows(rows)
    flat = buf.view(torch.uint8).reshape(-1)
    if flat.numel() != ts_code_bytes(rows, K, FP6):
        raise ValueError(f"FP6 buffer of {flat.numel()} bytes does not match rows={rows} K={K}")
    n0 = rp * K // 2
    c0 = _unblocked(flat[:n0], rp, 16, 64, K // 128).view(rp, K // 32, 16)
    c1 = _unblocked(flat[n0:], rp, 32, 32, K // 128).view(rp, K // 32, 8)
    by = torch.cat((c0, c1), -1).to(torch.int32).view(rp, K // 4, 3)
    w = by[..., 0] | by[..., 1] << 8 | by[..., 2] << 16
    v = torch.stack([(w >> (6 * i)) & 63 for i in range(4)], -1)
    return v.reshape(rp, K)[:rows].to(torch.uint8).contiguous()


def fp6_planes(buf: torch.Tensor, rows: int, K: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Views of a tilescale FP6 buffer as its (C0, C1) planes: ``[R_pad, K/2]`` and ``[R_pad, K/4]``."""
    _check_k(K)
    rp = ts_padded_rows(rows)
    flat = buf.view(torch.uint8).reshape(-1)
    n0 = rp * K // 2
    return flat[:n0].view(rp, K // 2), flat[n0 : n0 + rp * K // 4].view(rp, K // 4)
