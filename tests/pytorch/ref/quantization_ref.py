###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional

import torch

from primus_turbo.pytorch.core.low_precision import ScalingGranularity


def quantize_fp8_ref(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    axis: Optional[int] = None,
):
    EPS = 1e-12
    if granularity == ScalingGranularity.TENSORWISE:
        return _quantize_fp8_tensorwise_ref(x, out_dtype, EPS)
    elif granularity == ScalingGranularity.ROWWISE:
        if axis is None:
            raise ValueError("axis must be specified for rowwise FP8 quantization")
        return _quantize_fp8_rowwise_ref(x, out_dtype, axis, EPS)
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def _quantize_fp8_tensorwise_ref(x, dtype, EPS=1e-12):
    fp8_max = torch.finfo(dtype).max
    # Compute Scale & Scale-Inv
    x_amax = x.abs().amax().to(torch.float32)
    scale = fp8_max / torch.clamp(x_amax, min=EPS)
    scale_inv = 1.0 / scale
    # Quantize
    x_scaled = x * scale
    x_clamped = torch.clamp(x_scaled, -fp8_max, fp8_max)
    return x_clamped.to(dtype), scale.to(torch.float32), scale_inv.to(torch.float32)


def _quantize_fp8_rowwise_ref(x, dtype, axis, EPS=1e-12):
    axis = axis if axis >= 0 else x.dim() + axis
    if axis < 0 or axis >= x.dim():
        raise ValueError(f"axis={axis} is out of bounds for tensor of dimension {x.dim()}")
    fp8_max = torch.finfo(dtype).max
    # Compute Scale
    x_max = torch.amax(x.abs(), dim=axis, keepdim=True).to(torch.float32)

    scale = fp8_max / torch.clamp(x_max, min=EPS)
    scale_inv = 1.0 / scale
    # Quantize
    x_scaled = x * scale
    x_clamped = torch.clamp(x_scaled, -fp8_max, fp8_max)
    return x_clamped.to(dtype), scale.to(torch.float32), scale_inv.to(torch.float32)


def dequantize_fp8_ref(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    axis: Optional[int] = None,
    scale_inv: torch.Tensor,
):
    y = x.to(torch.float32) * scale_inv.to(torch.float32)
    return y.to(out_dtype)


# ---------------------------------------------------------------------------
# MXFP6 (E2M3) reference packer for AITER's A6W6 operand layout.
#
# Written from the format and the layout, not from the kernel: per 32-value group along the
# contraction axis, the +-1 Walsh-Hadamard butterfly (stages h = 1, 2, 4, 8, 16) in fp32, one
# fp32 multiply by the normalisation, an E8M0 scale of floor(log2(amax)) - 2, round-to-nearest-
# even onto the E2M3 level set (saturating at 7.5), and the codes scattered into 256-row by
# 128-K tiles as a little-endian 6-bit stream whose first 16 bytes go to the C0 plane and last
# 8 to the C1 plane. fp32 additions round identically on CPU and GPU, so this is bit-exact
# with a packer that performs the same operations in the same order.
# ---------------------------------------------------------------------------

MXFP6_HADAMARD32_NORM_FP32 = float(torch.tensor(1.0 / 32**0.5, dtype=torch.float32))
# 1/sqrt(32) rounded to bf16, which AITER's packers used before they switched to fp32.
MXFP6_HADAMARD32_NORM_BF16 = 0.1767578125

_MXFP6_TILE_ROWS = 256
_MXFP6_K_TILE = 128
_MXFP6_GUARD_K_TILES = 2
_MXFP6_PACKED_TILE_BYTES = 24576
_MXFP6_SCALE_TILE_BYTES = 1024
_MXFP6_HADAMARD_SAFETY_SHIFT = 3


def _hadamard32_butterfly(groups: torch.Tensor) -> torch.Tensor:
    """Unnormalised +-1 butterfly over the last axis (32), stages h = 1, 2, 4, 8, 16, in fp32."""
    v = groups
    lead = v.shape[:-1]
    for h in (1, 2, 4, 8, 16):
        v = v.reshape(*lead, 32 // (2 * h), 2, h)
        lo, hi = v[..., 0, :], v[..., 1, :]
        v = torch.stack((lo + hi, lo - hi), dim=-2).reshape(*lead, 32)
    return v


def _e8m0_unbiased(amax: torch.Tensor) -> torch.Tensor:
    """floor(log2(amax)) - 2 from the fp32 exponent field, clamped to [-127, 127]."""
    exponent = (amax.view(torch.int32) >> 23) & 0xFF
    scale = torch.where(exponent == 0, torch.full_like(exponent, -127), exponent - 129)
    scale = torch.where(exponent == 0xFF, torch.full_like(exponent, 127), scale)
    return scale.clamp(-127, 127)


def _round_to_e2m3_codes(ratio: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even onto E2M3 (1 sign, 2 exponent bits with bias 1, 3 mantissa bits),
    saturating at 7.5. ``ratio`` is float64 and exact. Returns int64 codes."""
    a = ratio.abs()
    step = torch.where(a < 2.0, 0.125, torch.where(a < 4.0, 0.25, 0.5)).to(torch.float64)
    q = torch.minimum(torch.round(a / step) * step, torch.full_like(a, 7.5))
    exp_field = torch.where(q < 1.0, 0, torch.where(q < 2.0, 1, torch.where(q < 4.0, 2, 3)))
    binade = torch.where(exp_field == 0, 1.0, 2.0 ** (exp_field - 1).to(torch.float64))
    mantissa = torch.where(exp_field == 0, q * 8.0, (q / binade - 1.0) * 8.0).round().to(torch.int64)
    sign = torch.signbit(ratio).to(torch.int64)
    return (sign << 5) | (exp_field.to(torch.int64) << 3) | mantissa


def quantize_mxfp6_ref(
    x: torch.Tensor, hadamard_norm: float = MXFP6_HADAMARD32_NORM_FP32
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Reference MXFP6 pack of ``x[R, K]`` contracting K, as AITER's ``quant_mxfp6_gemm`` lays it out.

    Returns ``(packed, scale)`` uint8 blobs on ``x.device`` with the full blob size, guard
    tiles zeroed. fp16 inputs are rounded through bf16 first, as the packers do. Groups whose
    rotated amax is not finite take the overflow-safe path of the packer that uses
    ``hadamard_norm`` (prescale 2^-8 then 32 * norm for fp32, prescale norm / 8 for bf16).
    """
    assert x.ndim == 2 and x.shape[0] % 32 == 0 and x.shape[1] % 32 == 0
    rows, k = x.shape
    pad_rows = -(-rows // _MXFP6_TILE_ROWS) * _MXFP6_TILE_ROWS
    pad_k = -(-k // _MXFP6_K_TILE) * _MXFP6_K_TILE
    xf = torch.zeros((pad_rows, pad_k), dtype=torch.float32, device=x.device)
    xf[:rows, :k] = x.to(torch.bfloat16).float()
    groups = xf.reshape(pad_rows, pad_k // 32, 32)

    norm = torch.tensor(hadamard_norm, dtype=torch.float32)
    rotated = _hadamard32_butterfly(groups) * norm
    amax = rotated.abs().amax(dim=-1)
    scale = torch.where(amax == 0, torch.zeros_like(amax, dtype=torch.int32), _e8m0_unbiased(amax))
    conversion = scale.clone()

    extreme = ~torch.isfinite(amax)
    if extreme.any():
        if hadamard_norm == MXFP6_HADAMARD32_NORM_BF16:
            pre, post = norm * 0.125, torch.tensor(1.0, dtype=torch.float32)
        else:
            pre = torch.tensor(1.0 / (32 << _MXFP6_HADAMARD_SAFETY_SHIFT), dtype=torch.float32)
            post = norm * 32.0
        safe = _hadamard32_butterfly(groups[extreme] * pre) * post
        safe_scale = (_e8m0_unbiased(safe.abs().amax(dim=-1)) + _MXFP6_HADAMARD_SAFETY_SHIFT).clamp(-127, 127)
        rotated[extreme] = safe
        scale[extreme] = safe_scale
        conversion[extreme] = safe_scale - _MXFP6_HADAMARD_SAFETY_SHIFT

    # The conversion divides by 2^conversion; every factor is a power of two, so float64 is exact.
    ratio = rotated.double() / torch.exp2(conversion.double()).unsqueeze(-1)
    codes = torch.where(
        (amax == 0).unsqueeze(-1), torch.zeros_like(ratio, dtype=torch.int64), _round_to_e2m3_codes(ratio)
    )

    # 32 six-bit codes -> 24 bytes, little-endian bit stream.
    c = codes.reshape(pad_rows, pad_k // 32, 8, 4)
    stream = torch.stack(
        (
            (c[..., 0] | (c[..., 1] << 6)) & 0xFF,
            ((c[..., 1] >> 2) | (c[..., 2] << 4)) & 0xFF,
            ((c[..., 2] >> 4) | (c[..., 3] << 2)) & 0xFF,
        ),
        dim=-1,
    ).reshape(pad_rows, pad_k // 32, 24)

    nk_pad = pad_k // _MXFP6_K_TILE + _MXFP6_GUARD_K_TILES
    n_row_tiles = pad_rows // _MXFP6_TILE_ROWS
    packed = torch.zeros(n_row_tiles * nk_pad * _MXFP6_PACKED_TILE_BYTES, dtype=torch.int64, device=x.device)
    scale_blob = torch.zeros(
        n_row_tiles * nk_pad * _MXFP6_SCALE_TILE_BYTES, dtype=torch.int64, device=x.device
    )

    r = torch.arange(pad_rows, device=x.device).view(-1, 1)
    g = torch.arange(pad_k // 32, device=x.device).view(1, -1)
    tile_row, rem = r // _MXFP6_TILE_ROWS, r % _MXFP6_TILE_ROWS
    step, k_group = g // 4, g % 4
    block = (rem // 16) * 64 + k_group * 16 + rem % 16
    tile_base = (tile_row * nk_pad + step) * _MXFP6_PACKED_TILE_BYTES
    c0 = (tile_base + block * 16).unsqueeze(-1) + torch.arange(16, device=x.device)
    c1 = (tile_base + 16384 + block * 8).unsqueeze(-1) + torch.arange(8, device=x.device)
    packed[c0.reshape(-1)] = stream[..., :16].reshape(-1)
    packed[c1.reshape(-1)] = stream[..., 16:].reshape(-1)
    scale_addr = (
        (tile_row * nk_pad + step) * _MXFP6_SCALE_TILE_BYTES
        + (rem // 128) * 512
        + k_group * 128
        + (rem % 16) * 8
        + (rem % 128) // 16
    )
    scale_blob[scale_addr.reshape(-1)] = (scale + 127).to(torch.int64).reshape(-1)
    return packed.to(torch.uint8), scale_blob.to(torch.uint8)


def dequantize_mxfp6_ref(packed: torch.Tensor, scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Decode a packed MXFP6 operand back to the *rotated* fp32 values ``[rows, k]``.

    The values stay in the Hadamard domain: a GEMM of two such operands equals the GEMM of
    the un-rotated ones because the rotation is orthonormal. So ``dequant(a) @ dequant(b).T``
    is what an exact A6W6 GEMM would return for those blobs.
    """
    pad_rows = -(-rows // _MXFP6_TILE_ROWS) * _MXFP6_TILE_ROWS
    pad_k = -(-k // _MXFP6_K_TILE) * _MXFP6_K_TILE
    nk_pad = pad_k // _MXFP6_K_TILE + _MXFP6_GUARD_K_TILES
    device = packed.device
    p = packed.to(torch.int64)
    s = scale.to(torch.int64)

    r = torch.arange(pad_rows, device=device).view(-1, 1)
    g = torch.arange(pad_k // 32, device=device).view(1, -1)
    tile_row, rem = r // _MXFP6_TILE_ROWS, r % _MXFP6_TILE_ROWS
    step, k_group = g // 4, g % 4
    block = (rem // 16) * 64 + k_group * 16 + rem % 16
    tile_base = (tile_row * nk_pad + step) * _MXFP6_PACKED_TILE_BYTES
    c0 = (tile_base + block * 16).unsqueeze(-1) + torch.arange(16, device=device)
    c1 = (tile_base + 16384 + block * 8).unsqueeze(-1) + torch.arange(8, device=device)
    stream = torch.cat((p[c0], p[c1]), dim=-1).reshape(pad_rows, pad_k // 32, 8, 3)
    b0, b1, b2 = stream[..., 0], stream[..., 1], stream[..., 2]
    codes = torch.stack(
        (b0 & 0x3F, ((b0 >> 6) | (b1 << 2)) & 0x3F, ((b1 >> 4) | (b2 << 4)) & 0x3F, (b2 >> 2) & 0x3F),
        dim=-1,
    ).reshape(pad_rows, pad_k // 32, 32)

    sign = torch.where((codes >> 5) & 1 == 1, -1.0, 1.0).double()
    exp_field = (codes >> 3) & 3
    mantissa = (codes & 7).double()
    magnitude = torch.where(
        exp_field == 0, mantissa / 8.0, (1.0 + mantissa / 8.0) * torch.exp2((exp_field - 1).double())
    )
    scale_addr = (
        (tile_row * nk_pad + step) * _MXFP6_SCALE_TILE_BYTES
        + (rem // 128) * 512
        + k_group * 128
        + (rem % 16) * 8
        + (rem % 128) // 16
    )
    group_scale = torch.exp2((s[scale_addr] - 127).double()).unsqueeze(-1)
    values = (sign * magnitude * group_scale).reshape(pad_rows, pad_k)
    return values[:rows, :k].float()


def mxfp6_apply_prologue_ref(
    x: torch.Tensor, aux: Optional[torch.Tensor], bias: Optional[torch.Tensor], prologue: int
) -> torch.Tensor:
    """What the fused MXFP6 packer's prologue stands in for, as eager ATen ops in x's dtype.

    0: x; 1: gelu_tanh(x + bias); 2: gelu_tanh'(x + bias) * aux. ATen's own GELU, written
    independently of the kernel's closed form.
    """
    if prologue == 0:
        return x
    pre = x if bias is None else x + bias
    if prologue == 1:
        return torch.nn.functional.gelu(pre, approximate="tanh")
    if prologue == 2:
        return torch.ops.aten.gelu_backward(aux, pre, approximate="tanh")
    raise ValueError(f"unknown MXFP6 prologue {prologue}")


def mxfp6_qk_norm_rope_backward_ref(x, dq, dk, dv, cos, sin, wq, wk, rstd_q, rstd_k, rotary_interleaved=True):
    """Eager fp32 ``(d(mixed_qkv), dwq, dwk)``, the tensor ``quantize_mxfp6_qk_norm_rope_bwd`` packs
    (rounded to ``x.dtype``) and its norm weights' gradients; same operand contract. ``rotary_interleaved``:
    the RoPE pairs (2i, 2i + 1), else (i, i + head_dim / 2) (half-split). Checked against ``torch.autograd``
    through an eager RMSNorm + RoPE of either kind in ``test_quantization_fp6_qk_norm_rope``."""
    m, n = x.shape
    d = wq.shape[0]
    heads = n // (3 * d)
    xf = x.float().view(m, heads, 3, d)
    # The two members of every rotated pair on a last axis of 2: (2i, 2i + 1) or (i, i + d / 2).
    if rotary_interleaved:
        c = cos.float().view(m, 1, d // 2, 2)
        s = sin.float().view(m, 1, d // 2, 2)
    else:
        c = cos.float().view(m, 1, 2, d // 2).transpose(-1, -2)
        s = sin.float().view(m, 1, 2, d // 2).transpose(-1, -2)
    out = torch.empty(m, heads, 3, d, dtype=torch.float32, device=x.device)
    dws = []
    for slot, (g, w, rstd) in enumerate(((dq, wq, rstd_q), (dk, wk, rstd_k))):
        if rotary_interleaved:
            gp = g.float().view(m, heads, d // 2, 2)
        else:
            gp = g.float().view(m, heads, 2, d // 2).transpose(-1, -2)
        dn_lo = gp[..., 0] * c[..., 0] + gp[..., 1] * s[..., 1]
        dn_hi = gp[..., 1] * c[..., 1] - gp[..., 0] * s[..., 0]
        if rotary_interleaved:
            dn = torch.stack((dn_lo, dn_hi), dim=-1).view(m, heads, d)
        else:
            dn = torch.cat((dn_lo, dn_hi), dim=-1)
        r = rstd.view(m, heads, 1)
        u = xf[:, :, slot] * r
        wf = w.float().view(1, 1, d)
        mean = (dn * wf * u).sum(-1, keepdim=True) / d
        out[:, :, slot] = r * (dn * wf - u * mean)
        dws.append((dn * u).sum((0, 1)))
    out[:, :, 2] = dv.float().view(m, heads, d)
    return out.view(m, n).to(x.dtype), dws[0], dws[1]


def mxfp6_gate_mul_ref(x: torch.Tensor, gate: torch.Tensor, rows: str = "sbhd") -> torch.Tensor:
    """``x * gate[m % B]`` (sbhd rows) or ``x * gate[m // S]`` (bshd rows, S = M / B) as
    ``quantize_mxfp6_gate_mul`` forms it (fp32 product, one rounding)."""
    b = gate.shape[0]
    if rows == "bshd":
        return (x.float().view(b, -1, x.shape[1]) * gate.float().unsqueeze(1)).view_as(x).to(x.dtype)
    return (x.float().view(-1, b, x.shape[1]) * gate.float().unsqueeze(0)).view_as(x).to(x.dtype)


def quantize_fp8_with_fp4_trans_ref(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    row_recipe=None,
    col_recipe=None,
    scale_rounding_mode: int = 0,
):
    """Oracle of ``quantize_fp8_with_fp4_trans``: the two public calls it replaces.

    Rows: the HIP single-direction MXFP8 quantizer. Columns: the col-wise half of ``quantize_fp4_with_trans``
    (its row half, quantized with a default recipe, is discarded).
    """
    from primus_turbo.pytorch.core.low_precision import ScalingRecipe, float4_e2m1fn_x2
    from primus_turbo.pytorch.ops.quantization import quantize_fp4_with_trans, quantize_fp8

    row_recipe = ScalingRecipe() if row_recipe is None else row_recipe
    col_recipe = ScalingRecipe() if col_recipe is None else col_recipe
    x_fp8, s_row = quantize_fp8(
        x,
        out_dtype,
        ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        axis=1,
        scaling_recipe=row_recipe,
    )
    _, _, x_fp4_col, s_col = quantize_fp4_with_trans(
        x,
        float4_e2m1fn_x2,
        ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scaling_recipe=ScalingRecipe(),
        scaling_recipe_for_trans=col_recipe,
        scale_rounding_mode=scale_rounding_mode,
    )
    return x_fp8, s_row, x_fp4_col, s_col
