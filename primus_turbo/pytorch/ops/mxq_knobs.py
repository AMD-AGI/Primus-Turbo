###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Opt-in MXFP8 experiment knobs of the gfx1250 dense MX path (ops/gemm_mxfp8_gfx1250.py). All off by default; with
every knob unset nothing here runs and the MX path is bit-identical to the knob-free code.

PRIMUS_TURBO_MXQ_SHRINK_FIX=1  per-tensor rescale of every MX copy. Round-to-nearest MX quantization leaves each copy
    q of x slightly short along x: sum(q * x) / sum(x * x) - 1 ~ -rel_rms^2 (about -7.4e-4 for E4M3 with 1x32 E8M0
    blocks). For each quantized copy (row copy and transposed copy separately) c = sum(x^2) / sum(q * x) (q
    dequantized, sums over the whole tensor, D = sum(x * (x - q)) accumulated directly so that the small difference
    is not a cancellation); c_A * c_B multiplies the GEMM output (fwd, dgrad, wgrad). The sums: one Triton pass per copy
    (ops/mxq_shrink_kernel.py; PRIMUS_TURBO_MXQ_SHRINK_IMPL=torch: the eager torch expression below, the reference);
    c falls back to 1 for an all-zero / non-finite tensor. The GEMMs of a rescaled pass write fp32
    and are rounded once after the multiply (scale_to): applied to the bf16 output, c would round away.
PRIMUS_TURBO_MXQ_SR=1  stochastic rounding of the E4M3 cast in the MX dual quant kernel: E[q | x] = x. Per element:
    the 20 fp32 mantissa bits below the E4M3 mantissa get a uniform 20-bit dither and are truncated (normal range);
    below 2^-6 (E4M3 subnormals, spacing 2^-9) floor(x * 2^9 + u) * 2^-9. Exact zeros stay zero. The dither is a
    counter hash of (element row, element column, key); the key is a hash of (NUMBUG_SEED, the sign-scheme step
    scheme2._state["it"] -- set by scheme2.set_iteration(step), the per-step counter Scheme 4's coin uses --, a
    per-step counter of SR quant launches, DP rank, operand role, row / column copy). No torch RNG; a rerun is
    bit-identical.
PRIMUS_TURBO_MXFP8_BWD_BF16=1  FP8 forward, BF16 backward: dgrad = dY . W and wgrad = dY^T . X as BF16 torch.mm on
    the saved BF16 X and W (the same calls as torch's linear backward); only the row MX copies are made in forward.

sr_round_ref / mx_quant_ref / sr_bits_ref are the bit-exact torch references of the kernel (tests).
"""

import os
import zlib

import torch

M32 = 0xFFFFFFFF


def _flag(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if v not in ("", "0", "1", "true", "false"):
        raise ValueError(f"{name}={v!r}: expected 0 or 1")
    return v in ("1", "true")


SHRINK_FIX = _flag("PRIMUS_TURBO_MXQ_SHRINK_FIX")
# PRIMUS_TURBO_MXQ_SHRINK_IMPL: triton (default; one pass over x, the fp8 bytes and the scales, ops/mxq_shrink_kernel.py)
# or torch (the eager expression of shrink_c, ~20x the memory traffic; the reference).
SHRINK_IMPL = os.environ.get("PRIMUS_TURBO_MXQ_SHRINK_IMPL", "triton").strip().lower()
if SHRINK_IMPL not in ("triton", "torch"):
    raise ValueError(f"PRIMUS_TURBO_MXQ_SHRINK_IMPL={SHRINK_IMPL!r}: expected triton or torch")
SR = _flag("PRIMUS_TURBO_MXQ_SR")
BWD_BF16 = _flag("PRIMUS_TURBO_MXFP8_BWD_BF16")


def any_on() -> bool:
    return SHRINK_FIX or SR or BWD_BF16


# ------------------------------------------------------------------ SR keys
_SRC = {"it": None, "n": 0}


def _i32(k: int) -> int:
    k &= M32
    return k - (1 << 32) if k >= (1 << 31) else k


def sr_keys(role: str):
    """(row-copy key, column-copy key) int32 of the next SR quant launch of operand `role` ("a", "w", "g").
    Step = scheme2._state["it"] (scheme2.set_iteration(step)); the launch counter restarts at every new step. Without
    set_iteration calls (no sign scheme wiring) the step stays 0 and the counter runs over the whole run: still one
    fresh key per launch and the same keys on a rerun."""
    from primus_turbo.pytorch.ops import scheme2 as s2

    it = s2._state.get("it", 0)
    if _SRC["it"] != it:
        _SRC["it"], _SRC["n"] = it, 0
    n = _SRC["n"]
    _SRC["n"] = n + 1
    base = f"{s2.SEED}/{it}/{n}/{role}/dp{s2.DP_RANK[0]}/mxq-sr"
    kr = (zlib.crc32((base + "/row").encode()) * 0x9E3779B1) & M32
    kt = (zlib.crc32((base + "/col").encode()) * 0x9E3779B1) & M32
    return _i32(kr), _i32(kt)


def sr_reset():
    """Forget the launch counter (tests: two runs from the same step draw the same keys)."""
    _SRC["it"], _SRC["n"] = None, 0


# ------------------------------------------------------------------ torch references of the kernel
def _fmix(x):
    x = x & M32
    x = x ^ (x >> 16)
    x = (x * 0x85EBCA6B) & M32
    x = x ^ (x >> 13)
    x = (x * 0xC2B2AE35) & M32
    return x ^ (x >> 16)


def sr_bits_ref(m, n, k):
    """Reference of the kernel's _sr_bits: uint32 (int64 tensor) dither bits of element (m, n) under key k (int32
    bits). m [R, 1], n [1, C] int64 tensors."""
    rh = _fmix(m ^ (k & M32))
    return _fmix(rh ^ n)


def sr_round_ref(q, h):
    """Reference of the kernel's _sr_e4m3: fp32 q (|q| <= 448, already scaled by the block scale), h uint32 bits
    (int64 tensor) -> q stochastically rounded onto the E4M3 grid (fp32, exactly representable in E4M3)."""
    a = q.abs()
    r = (h >> 12).to(torch.int32)  # 20 uniform bits
    nrm = ((a.view(torch.int32) + r) & 0x7FF00000).view(torch.float32)
    sub = (a * 512.0 + r.to(torch.float32) * (2.0 ** -20)).to(torch.int32).to(torch.float32) * (2.0 ** -9)
    ar = torch.where(a < 2.0 ** -6, sub, nrm)
    return torch.where(q < 0, -ar, ar)


def e_mx_ref(amax, fp8_max=448.0):
    """OCP MX exponent rule without the amax floor (quant_mxfp8_dual_kernel._e_mx, FLOOR=0): int32 e of each block."""
    max_exp = int(torch.tensor(fp8_max).log2().floor().item())
    bits = amax.to(torch.float32).view(torch.int32)
    fld = (bits >> 23) & 0xFF
    e = fld - (127 + max_exp) + ((bits & 0x7FFFFF) > 0x600000).to(torch.int32)
    e = torch.where(amax == 0, torch.zeros_like(e), torch.clamp(e, min=-127))
    return torch.where(fld == 0xFF, torch.full_like(e, 128), e)


def mx_quant_ref(x, key=None, col_copy=False):
    """Reference of one MX copy of x [R, K] (1x32 blocks along K), RNE (key None) or SR under `key`. Returns
    (q8 [R, K] float8_e4m3fn, e int32 [R, K/32]). The kernel hashes element (m, n) of its input x[M, N] in both
    copies; the column copy is mx_quant_ref(x.t(), key, col_copy=True) (element (i, j) of x.t() is x[j, i])."""
    R, K = x.shape
    xf = x.to(torch.float32).view(R, K // 32, 32)
    e = e_mx_ref(xf.abs().amax(-1))
    sc = torch.where(e > 127, torch.zeros_like(e), (127 - e) << 23).view(torch.float32)
    q = (xf * sc.unsqueeze(-1)).view(R, K)
    if key is not None:
        i = torch.arange(R, dtype=torch.int64).view(R, 1)
        j = torch.arange(K, dtype=torch.int64).view(1, K)
        q = sr_round_ref(q, sr_bits_ref(j, i, key) if col_copy else sr_bits_ref(i, j, key))
    return q.to(torch.float8_e4m3fn), e


def dequant(q8, e):
    """fp32 dequantized MX copy: q8 [R, K] fp8, e [R, K/32] int32 exponents (or E8M0 bytes as uint8)."""
    R, K = q8.shape
    if e.dtype == torch.uint8:
        e = e.to(torch.int32) - 127
    p = torch.exp2(e.to(torch.float32))
    return (q8.to(torch.float32).view(R, K // 32, 32) * p.unsqueeze(-1)).view(R, K)


def unpack_scales(packed, R, K):
    """dsv4up packed MX scale plane [R/128, K*4] -> E8M0 bytes [R, K/32] (as quant_mxfp8_dual_kernel.unpack_scales)."""
    x = packed.view(R // 128, K // 128, 32, 4, 4)  # (cm, ck, j, i, s)
    return x.permute(0, 3, 2, 1, 4).reshape(R, K // 32)


# ------------------------------------------------------------------ shrink fix
def shrink_c(x, q8, e):
    """c = sum(x^2) / sum(q * x) of one MX copy (fp32 0-dim tensor on x's device, 1 for an all-zero / non-finite x).
    x: the operand as an [R, K] tensor or view matching q8 [R, K] (e.g. a.t() for the transposed copy), any dtype;
    e: exponents [R, K/32] (int32) or E8M0 bytes (uint8)."""
    assert tuple(x.shape) == tuple(q8.shape), (x.shape, q8.shape)
    xf = x.to(torch.float32)
    s = (xf * xf).sum()
    d = (xf * (xf - dequant(q8, e))).sum()  # sum x (x - q): the small difference, no cancellation
    return c_from_sums(s, d)


def c_from_sums(s, d):
    """c = S / (S - D) as fp32, 1 for an all-zero / non-finite tensor (S = sum x^2, D = sum x (x - q))."""
    den = s - d
    c = s / den
    ok = torch.isfinite(c) & (s > 0) & (den > 0) & (c > 0.5) & (c < 2.0)
    return torch.where(ok, c, torch.ones_like(c)).to(torch.float32)


def scale_to(y32, c, dtype):
    """(y32 * c) in fp32, one rounding into dtype. The GEMM must produce fp32 for this: c - 1 ~ 7e-4 is below half a
    bf16 ulp (2^-9..2^-8 relative), so scaling an already rounded bf16 output by c returns it unchanged."""
    return y32.mul_(c).to(dtype)


def shrink_c_packed(x, q8, packed):
    """shrink_c for a kernel MX copy with its dsv4up packed scale plane (device tensors: the one-pass Triton sums unless
    PRIMUS_TURBO_MXQ_SHRINK_IMPL=torch)."""
    if SHRINK_IMPL == "triton" and q8.is_cuda:
        from primus_turbo.pytorch.ops.mxq_shrink_kernel import shrink_sums

        return c_from_sums(*shrink_sums(x, q8, packed))
    R, K = q8.shape
    return shrink_c(x, q8, unpack_scales(packed, R, K))


# ------------------------------------------------------------------ BF16 backward (knob C)
def bf16_backward(grad_out, a, w):
    """(dX, dW) of Y = a . w^T as torch's linear backward computes them: dX = dY.mm(W), dW = dY^T.mm(X)."""
    return grad_out.mm(w), grad_out.t().mm(a)
