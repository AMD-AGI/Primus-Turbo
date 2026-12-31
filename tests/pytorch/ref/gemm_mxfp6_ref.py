###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Reference MXFP6 (E2M3 + E8M0 per 32) quantisation, packing and GEMM, in plain torch.

The packers write the byte layouts the FlyDSL MXFP6 GEMM reads -- AITER's
``mxfp6_c0c1_256_padk2`` blobs and the row-major C0/C1 planes -- straight from 6-bit codes,
so the tests do not depend on AITER (where AITER is installed they are checked against its
packers byte for byte).
"""

import torch

# E2M3 magnitudes for codes 0..31; bit 5 is the sign.
_E2M3 = [
    ((c & 7) / 8.0) if (c >> 3) == 0 else (2.0 ** ((c >> 3) - 1)) * (1.0 + (c & 7) / 8.0) for c in range(32)
]
_TILE, _K_TILE, _PADK, _UNIT, _SC_UNIT = 256, 128, 2, 24576, 1024


def e2m3_values(device):
    """code (0..63) -> value, fp64."""
    pos = torch.tensor(_E2M3, dtype=torch.float64, device=device)
    return torch.cat([pos, -pos])


def mx_quant_e2m3(x):
    """[R, K] float -> (codes uint8 [R, K], E8M0 scales uint8 [R, K/32]): per 32 values the scale
    is 2^(floor(log2 amax) - 2) (E2M3's largest binade), values rounded to the nearest code."""
    R, K = x.shape
    xg = x.float().reshape(R, K // 32, 32)
    amax = xg.abs().amax(-1)
    _, e = torch.frexp(amax)  # amax = m 2^e, m in [0.5, 1)
    unb = torch.where(amax > 0, e - 1 - 2, torch.full_like(e, -127)).clamp(-127, 127)
    xs = xg / torch.pow(2.0, unb.float()).unsqueeze(-1)
    pos = torch.tensor(_E2M3, dtype=torch.float32, device=x.device)
    mid = (pos[1:] + pos[:-1]) / 2
    mag = torch.bucketize(xs.abs().clamp(max=7.5), mid)
    codes = (mag + 32 * (xs < 0).long()).to(torch.uint8)
    return codes.reshape(R, K), (unb + 127).to(torch.uint8)


def dequant_mxfp6(codes, scales):
    """codes [R, K] + E8M0 [R, K/32] -> fp64 [R, K]."""
    R, K = codes.shape
    v = e2m3_values(codes.device)[codes.long()].reshape(R, K // 32, 32)
    return (v * torch.pow(2.0, scales.double() - 127).unsqueeze(-1)).reshape(R, K)


def pack24(codes):
    """[R, K] 6-bit codes -> [R, K/32, 24] bytes: each 32 values as a little-endian 6-bit stream."""
    R, K = codes.shape
    c = codes.reshape(R, K // 4, 4).to(torch.int32)
    w = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
    b = torch.stack([w & 255, (w >> 8) & 255, (w >> 16) & 255], -1).to(torch.uint8)
    return b.reshape(R, K // 32, 24)


def row_planes(codes):
    """Row-major C0 [R, K/2] (bytes 0-15 of each 32-value group) and C1 [R, K/4] (bytes 16-23)."""
    p = pack24(codes)
    R, G, _ = p.shape
    return p[..., :16].reshape(R, G * 16).contiguous(), p[..., 16:].reshape(R, G * 8).contiguous()


def pack_mxfp6_c0c1_256_padk2(codes, scales):
    """codes [R, K] (K % 128 == 0) + scales [R, K/32] -> (operand blob, scale blob), uint8, in
    AITER's mxfp6_c0c1_256_padk2 layout. Row padding and the two padding K128 steps are zero
    (operand) / 127 (scale), as AITER's torch packers write them."""
    R, K = codes.shape
    assert K % _K_TILE == 0
    G = K // 32
    nt, nkp = (R + _TILE - 1) // _TILE, K // _K_TILE + _PADK
    dev = codes.device
    p = pack24(codes)
    blob = torch.zeros(nt * nkp * _UNIT, dtype=torch.uint8, device=dev)
    sblob = torch.full((nt * nkp * _SC_UNIT,), 127, dtype=torch.uint8, device=dev)
    r = torch.arange(R, device=dev).view(R, 1)
    g = torch.arange(G, device=dev).view(1, G)
    tile_row, rem = r // _TILE, r % _TILE
    step, kg = g // 4, g % 4
    lane = (rem // 16) * 64 + kg * 16 + rem % 16  # 16-row group, then MFMA lane order
    unit = (tile_row * nkp + step) * _UNIT
    c0 = (unit + lane * 16).unsqueeze(-1) + torch.arange(16, device=dev)
    c1 = (unit + 16384 + lane * 8).unsqueeze(-1) + torch.arange(8, device=dev)
    blob[c0.reshape(-1)] = p[..., :16].reshape(-1)
    blob[c1.reshape(-1)] = p[..., 16:].reshape(-1)
    so = (
        (tile_row * nkp + step) * _SC_UNIT
        + (rem // 128) * 512
        + kg * 128
        + (rem % 16) * 8
        + (rem % 128) // 16
    )
    sblob[so.reshape(-1)] = scales.reshape(-1)
    return blob, sblob


def gemm_mxfp6_ref_k128(a_codes, a_scales, b_codes, b_scales, bias=None):
    """The kernel's arithmetic, exactly: an fp32 accumulator to which each K128 block's dot
    product is added with one rounding, plus fp32(bias), rounded once to bf16. The block sums
    are formed in fp64, which is exact while the four E8M0 scale groups of a K128 block lie
    within about 45 binades of each other (true for the test data, not for every input)."""
    a, b = dequant_mxfp6(a_codes, a_scales), dequant_mxfp6(b_codes, b_scales)
    acc = torch.zeros(a.shape[0], b.shape[0], dtype=torch.float32, device=a.device)
    for k0 in range(0, a.shape[1], _K_TILE):
        acc = (acc.double() + a[:, k0 : k0 + _K_TILE] @ b[:, k0 : k0 + _K_TILE].t()).float()
    if bias is not None:
        acc = acc + bias.float()
    return acc.to(torch.bfloat16)


def gemm_mxfp6_ref_fp64(a_codes, a_scales, b_codes, b_scales, bias=None):
    """fp64 product of the dequantised operands (+ bias)."""
    c = dequant_mxfp6(a_codes, a_scales) @ dequant_mxfp6(b_codes, b_scales).t()
    return c if bias is None else c + bias.double()
