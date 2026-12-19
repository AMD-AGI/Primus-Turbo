###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""gfx1250 check of the HIP MXFP8 quantizer scale rule (csrc/kernels/quantization/quantization_mxfp8.cu,
compute_tile_scale) against a TransformerEngine-style reference; one GPU, a few minutes. Not a pytest file.

  python3 gpu_check_mxfp8_scale_rule.py [--quick] [--no-gemm]

Reference (TE MXFP8, cast_mxfp8 + ptx::float_to_e8m0 / exp2f_rcp): per block, val = amax * fl32(1 / FP8_MAX) in fp32,
scale byte = val rounded UP to a power of two (UE8M0), data = RNE(x * 2^-e) (exact power of two from the bits). The
block max never clips. The scale bytes are computed on the CPU (fp32 subnormals kept, as TE).

  1 exhaustive amax: every finite BF16 and FP16 magnitude (and 0) is the max of one block -- dense dual (1x32 row +
    col), dense 3-D dual with 32 x 32 tiles, grouped dual; E4M3 and E5M2. Also: TE rule == exact ceil(log2(amax/max)).
  2 grouped dual (MoE A / grad_out operand): random, real-like (heavy tails, outlier columns), grad-like (2^-30),
    targeted blocks whose max mantissa is in [1.75, 1.9375) at exponents 2^-40 .. 2^20, both block directions;
    group lengths incl. 0, 1, 31, 33, 127, 129
  3 MoE weights: dense 3-D dual with 32 x 32 tiles (targeted tiles) and the single-direction calls (GA > 1 cache)
  4 non-finite amax (inf / NaN): reported, not gated
  5 grouped MXFP8 GEMM fwd / dgrad / wgrad (grouped_gemm_fp8) vs ideal emulation (FP32 GEMMs of exact dequantized operands), and the dense MX path:
    beta = sum(d r) / sum(r r), d = out - r, r = FP64 exact GEMM; out vs emulation rel error
Every comparison prints the counts; scale and data bytes must match exactly (all-zero blocks: the grouped kernels keep
their documented scale byte 127 = 2^0, TE writes 0; the data is 0 in both). Prints PASS / FAIL, exits 1 on any FAIL.
"""
import argparse
import math
import os
import sys
import time

import torch

from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingRecipe,
)
from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
    grouped_quantize_mxfp8_impl,
    quantize_mxfp8_impl,
)

E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2
FMAX = {E4: 448.0, E5: 57344.0}
PMAX = {E4: 8, E5: 15}
dev = torch.device("cuda")
FAILS = []
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def verdict(name, ok, detail=""):
    log(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------------------------------------- reference rules
def te_e8(amax, fp8):
    """TE: val = amax * fl32(1/FP8_MAX) (fp32, CPU, subnormals kept), UE8M0 round-up (float_to_e8m0 fallback)."""
    a = amax.detach().float().cpu().contiguous()
    rcp = torch.tensor(1.0 / FMAX[fp8], dtype=torch.float32)
    val = a * rcp
    b = val.view(torch.int32)
    ex = (b >> 23) & 0xFF
    man = b & 0x7FFFFF
    up = (man > 0) & (ex != 0xFE) & ~((ex == 0) & (man <= 0x400000))
    e8 = ex + up.to(torch.int32)
    e8 = torch.where(torch.isinf(val), torch.full_like(e8, 254), e8)
    e8 = torch.where(torch.isnan(val), torch.full_like(e8, 255), e8)
    return e8.to(amax.device)


def exact_e8(amax, fp8):
    """ceil(log2(amax / FP8_MAX)) + 127 in FP64 (independent of TE's fp32 product), clamped at 0; 0 for amax == 0."""
    q = amax.detach().double().cpu() / FMAX[fp8]
    m, ex = torch.frexp(q)  # q = m 2^ex, m in [0.5, 1)
    e = torch.where(m == 0.5, ex - 1, ex)
    e8 = torch.clamp(e + 127, min=0)
    return torch.where(q > 0, e8, torch.zeros_like(e8)).to(torch.int32).to(amax.device)


def old_e8(amax, fp8):
    """the rule before the fix: exponent of amax rounded to the FP8 mantissa width, minus P, clamped to [-127, 128]."""
    b = amax.detach().float().contiguous().view(torch.int32)
    add = (1 << 19) if fp8 == E4 else (1 << 20)
    e = (((b + add) >> 23) & 0x1FF) - 127 - PMAX[fp8]
    return torch.clamp(e, -127, 128) + 127


def te_mult(e8):
    """TE exp2f_rcp: 2^(127 - e8) from the bits; 1 for e8 == 0."""
    m = ((254 - e8.to(torch.int32)) << 23).view(torch.float32)
    return torch.where(e8 == 0, torch.ones_like(m), m)


def ref_blocks(xb, fp8, reduce_dims):
    """xb: blocks with the block elements on `reduce_dims`; returns (q bytes like xb, e8 with keepdim)."""
    xf = xb.float()
    amax = xf.abs().amax(dim=reduce_dims, keepdim=True)
    e8 = te_e8(amax, fp8)
    q = (xf * te_mult(e8)).to(fp8).view(torch.uint8)
    return q, e8, amax


def mant_in_clip_window(amax):
    """block max mantissa in [1.75, 1.9375) (the old rule clipped those blocks)."""
    b = amax.float().contiguous().view(torch.int32) & 0x7FFFFF
    return (b >= 0x600000) & (b < 0x780000) & (amax > 0)


class Tally:
    def __init__(self, name):
        self.name, self.n = name, {}

    def add(self, k, v):
        self.n[k] = self.n.get(k, 0) + int(v)

    def cmp(self, q_k, s_k, q_r, s_r, amax, fp8, zero_byte):
        """q_k / q_r: data bytes (same shape); s_k / s_r: scale bytes per block (same shape); amax per block."""
        s_k, s_r, amax = s_k.reshape(-1).to(torch.int32), s_r.reshape(-1).to(torch.int32), amax.reshape(-1)
        zero = amax == 0
        self.add("blocks", s_r.numel())
        self.add("zero_blocks", zero.sum())
        self.add("clip_window_blocks", mant_in_clip_window(amax).sum())
        self.add("old_rule_differs", (old_e8(amax, fp8) != s_r)[~zero].sum())
        self.add("scale_mismatch", ((s_k != s_r) & ~zero).sum())
        self.add("zero_scale_not_convention", (zero & (s_k != zero_byte)).sum())
        self.add("kernel_eq_old_rule", ((s_k == old_e8(amax, fp8)) & ~zero).sum())
        d = q_k != q_r
        self.add("elems", q_r.numel())
        both_zero = ((q_k & 0x7F) == 0) & ((q_r & 0x7F) == 0)
        self.add("data_mismatch", (d & ~both_zero).sum())
        self.add("signed_zero_only", (d & both_zero).sum())

    def report(self, gate=True):
        n = self.n
        ok = n.get("scale_mismatch", 0) == 0 and n.get("data_mismatch", 0) == 0 and \
            n.get("zero_scale_not_convention", 0) == 0
        det = " ".join(f"{k}={v}" for k, v in n.items())
        if gate:
            verdict(self.name, ok, det)
        else:
            log(f"INFO {self.name} {det}")
        return ok


# ---------------------------------------------------------------------------------------------- inputs
BF_MANT_WINDOW = torch.arange(96, 120)  # bf16 mantissas j/128 with 1 + j/128 in [1.75, 1.9375)
BF_MANT_EDGE = torch.tensor([0, 1, 64, 95, 96, 97, 119, 120, 121, 126, 127])


def all_magnitudes(dtype):
    """every finite non-negative magnitude of dtype (incl. 0 and subnormals), as dtype."""
    bits = torch.arange(0, 0x7C00 if dtype == torch.float16 else 0x7F80, dtype=torch.int32)
    return bits.to(torch.int16).view(dtype)


def blocks_with_max(vmax, g, shape_tail=(32,)):
    """one block per vmax value: the max |element| is vmax (random sign, random position), the others vmax * u."""
    nb = vmax.numel()
    n = math.prod(shape_tail)
    v = vmax.to(dev).float().reshape(nb, 1)
    u = torch.rand(nb, n, device=dev, generator=g) * 0.999
    x = (v * u).to(vmax.dtype).float()  # |x| <= vmax (vmax is on the grid)
    pos = torch.randint(0, n, (nb, 1), device=dev, generator=g)
    x.scatter_(1, pos, v)
    sgn = torch.where(torch.rand(nb, n, device=dev, generator=g) < 0.5, -1.0, 1.0)
    return (x * sgn).to(vmax.dtype).reshape(nb, *shape_tail)


def targeted(rows, cols, g, kmin=-40, kmax=20, dtype=torch.bfloat16, frac=1.0):
    """[rows, cols] with 1x32 blocks along cols: block max = +-m 2^k, m a bf16 mantissa in [1.75, 1.9375) (or an edge
    mantissa), k uniform in [kmin, kmax]; the other elements are below 2^k."""
    nb = rows * cols // 32
    j = torch.where(torch.rand(nb, generator=g, device=dev) < 0.85,
                    BF_MANT_WINDOW.to(dev)[torch.randint(0, BF_MANT_WINDOW.numel(), (nb,), device=dev, generator=g)],
                    BF_MANT_EDGE.to(dev)[torch.randint(0, BF_MANT_EDGE.numel(), (nb,), device=dev, generator=g)])
    k = torch.randint(kmin, kmax + 1, (nb,), device=dev, generator=g)
    m = 1.0 + j.float() / 128.0
    vmax = (m * p2(k)).to(dtype)  # exact (power of two from the bits times a bf16 mantissa)
    x = blocks_with_max(vmax, g).reshape(rows, cols)
    if frac < 1.0:
        keep = torch.rand(rows, cols // 32, 1, device=dev, generator=g) < frac
        base = torch.randn(rows, cols, device=dev, generator=g).to(dtype).reshape(rows, cols // 32, 32)
        x = torch.where(keep, x.reshape(rows, cols // 32, 32), base).reshape(rows, cols)
    return x.contiguous()


def p2(k):
    """2^k (k in [-126, 127], int tensor) built from the exponent bits (exact; torch.ldexp / exp2 on the GPU go through
    pow and are inexact for large |k|)."""
    return ((k.to(torch.int32) + 127) << 23).view(torch.float32)


def real_like(rows, cols, g, dtype=torch.bfloat16, base_log2=0.0):
    """heavy-tailed: t(3) elements, lognormal row and column scales, 0.5% outlier columns x 50."""
    z = torch.randn(4, rows, cols, device=dev, generator=g)
    e = z[0] / ((z[1] ** 2 + z[2] ** 2 + z[3] ** 2) / 3.0).sqrt()
    del z
    rs = torch.exp2(torch.randn(rows, 1, device=dev, generator=g) * 3.0 + base_log2)
    cs = torch.exp2(torch.randn(1, cols, device=dev, generator=g))
    out = (torch.rand(1, cols, device=dev, generator=g) < 0.005).float() * 49.0 + 1.0
    return (e * rs * cs * out).clamp(-3e38, 3e38).to(dtype).contiguous()


# ---------------------------------------------------------------------------------------------- quantizer checks
def check_dense_dual(x, fp8, tal_r, tal_c):
    """2-D x [M, N], 1x32 blocks: rowwise along N, colwise along M (zero-padded)."""
    M, N = x.shape
    rq, rs, cq, cs = quantize_mxfp8_impl(x, fp8, None, 32, True, ScalingRecipe(), ScalingRecipe())
    rq8, rs8, cq8, cs8 = (t.view(torch.uint8) for t in (rq, rs, cq, cs))
    q, e8, am = ref_blocks(x.reshape(M, N // 32, 32), fp8, (2,))
    tal_r.cmp(rq8.reshape(-1, rq8.shape[-1])[:M, :N].reshape(M, N // 32, 32), rs8.reshape(-1, rs8.shape[-1])[:M, :N // 32],
              q, e8, am, fp8, 0)
    Mp = (M + 31) // 32 * 32
    xt = torch.nn.functional.pad(x.t().contiguous(), (0, Mp - M))  # [N, Mp]
    q, e8, am = ref_blocks(xt.reshape(N, Mp // 32, 32), fp8, (2,))
    cq8 = cq8.reshape(-1, cq8.shape[-1])
    tal_c.cmp(cq8[:N, :Mp].reshape(N, Mp // 32, 32), cs8.reshape(-1, cs8.shape[-1])[:N, :Mp // 32], q, e8, am, fp8, 0)


def tile_ref(w, fp8):
    """w [G, R, C] (R, C % 32 == 0): 32 x 32 tiles; returns q bytes [G, R, C], e8 [G, R/32, C/32], amax."""
    G, R, C = w.shape
    wb = w.reshape(G, R // 32, 32, C // 32, 32)
    q, e8, am = ref_blocks(wb, fp8, (2, 4))
    return q.reshape(G, R, C), e8.reshape(G, R // 32, C // 32), am.reshape(G, R // 32, C // 32)


def check_weight_tiles(w, fp8, tal_r, tal_c, tal_single):
    """MoE weight [G, R, C]: dense 3-D dual with 32 x 32 tiles (both directions) + single-direction calls."""
    G, R, C = w.shape
    rec = ScalingRecipe(use_2d_block=True)
    rq, rs, cq, cs = quantize_mxfp8_impl(w, fp8, None, 32, True, rec, rec)
    q, e8, am = tile_ref(w, fp8)
    rq8 = rq.view(torch.uint8).reshape(G, R, -1)[:, :, :C]
    rs8 = rs.view(torch.uint8).reshape(G, R, -1)[:, :, :C // 32]
    cq8 = cq.view(torch.uint8).reshape(G, C, -1)[:, :, :R]
    cs8 = cs.view(torch.uint8).reshape(G, C, -1)[:, :, :R // 32]
    # the tile scale is stored once per row (rowwise) / per column (colwise): compare every stored copy
    e8r = e8.repeat_interleave(32, dim=1)  # [G, R, C/32]
    amr = am.repeat_interleave(32, dim=1)
    tal_r.cmp(rq8, rs8, q, e8r, amr, fp8, 0)
    e8c = e8.transpose(1, 2).repeat_interleave(32, dim=1)  # [G, C, R/32]
    amc = am.transpose(1, 2).repeat_interleave(32, dim=1)
    tal_c.cmp(cq8, cs8, q.transpose(1, 2), e8c, amc, fp8, 0)
    for axis, (qk, sk) in ((2, (rq8, rs8)), (1, (cq8, cs8))):
        try:
            oq, os_ = quantize_mxfp8_impl(w, fp8, axis, 32, False, rec, None)
            oq8 = oq.view(torch.uint8).reshape(G, qk.shape[1], -1)[:, :, :qk.shape[2]]
            os8 = os_.view(torch.uint8).reshape(G, sk.shape[1], -1)[:, :, :sk.shape[2]]
        except Exception as ex:  # noqa: BLE001
            log(f"INFO single-direction axis {axis}: {type(ex).__name__}: {ex}")
            continue
        tal_single.add("calls", 1)
        tal_single.add("data_ne_dual", (oq8 != qk).sum())
        tal_single.add("scale_ne_dual", (os8 != sk).sum())


def make_groups(M, G, g, special=(0, 1, 31, 33, 127, 129), mult32=False):
    lens = torch.zeros(G, dtype=torch.int64)
    sp = list(special)[: G // 2]
    lens[: len(sp)] = torch.tensor(sp)
    rest = M - int(lens.sum())
    p = torch.rand(G - len(sp), generator=torch.Generator().manual_seed(int(rest)))
    r = torch.floor(p / p.sum() * rest).to(torch.int64)
    r[0] += rest - int(r.sum())
    lens[len(sp):] = r
    if mult32:
        lens = (lens // 32) * 32
        lens[-1] += M - int(lens.sum())
    perm = torch.randperm(G, generator=torch.Generator().manual_seed(G))
    return lens[perm].to(dev)


def check_grouped_dual(x, lens, fp8, tal_r, tal_c):
    """grouped dual: rowwise along N into the 32-padded per-group rows; colwise along M, 32-row blocks from each
    group's 128-padded start."""
    M, N = x.shape
    offs = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), torch.cumsum(lens, 0)])
    rq, rs, cq, cs, _, gor, _, goc = grouped_quantize_mxfp8_impl(x, fp8, None, 32, lens, offs, True, ScalingRecipe(),
                                                                ScalingRecipe())
    rq8, rs8, cq8, cs8 = (t.view(torch.uint8) for t in (rq, rs, cq, cs))
    G = lens.numel()
    gid = torch.repeat_interleave(torch.arange(G, device=dev), lens, output_size=M)
    loc = torch.arange(M, device=dev) - offs[gid]
    dr = gor[gid] + loc
    dc = goc[gid] + loc
    q, e8, am = ref_blocks(x.reshape(M, N // 32, 32), fp8, (2,))
    tal_r.cmp(rq8[dr, :N].reshape(M, N // 32, 32), rs8[dr, :N // 32], q, e8, am, fp8, 127)
    # padded rows of each group (rowwise): informational only, not gated. The kernel does not write them
    # (uninitialized memory, same counts before and after the fix); the grouped GEMM skips them via group_lens.
    pad_rows = torch.ones(rq8.shape[0], dtype=torch.bool, device=dev)
    pad_rows[dr] = False
    pad_rows[int(gor[G]):] = False
    tal_r.add("pad_rows", pad_rows.sum())
    tal_r.add("pad_rows_bad", (rq8[pad_rows, :N] != 0).sum() + (rs8[pad_rows, :N // 32] != 127).sum())
    Mc = int(goc[G])
    xp = torch.zeros(Mc, N, device=dev, dtype=x.dtype)
    xp[dc] = x
    q, e8, am = ref_blocks(xp.t().contiguous().reshape(N, Mc // 32, 32), fp8, (2,))
    tal_c.cmp(cq8[:N, :Mc].reshape(N, Mc // 32, 32), cs8[:N, :Mc // 32], q, e8, am, fp8, 127)


# ---------------------------------------------------------------------------------------------- GEMM check
def mx_dq_lastdim(x):
    """ideal MXFP8 E4M3 quantize-dequantize along the last dim (1x32 blocks, zero-padded), FP32 (exact)."""
    n = x.shape[-1]
    pad = (-n) % 32
    xf = torch.nn.functional.pad(x.float(), (0, pad))
    xb = xf.reshape(*xf.shape[:-1], -1, 32)
    q, e8, _ = ref_blocks(xb, E4, (-1,))
    d = q.view(E4).float() * p2(e8 - 127)
    return d.reshape(xf.shape)[..., :n]


def mx_dq_tiles(w):
    G, R, C = w.shape
    q, e8, _ = tile_ref(w, E4)
    return (q.view(E4).float().reshape(G, R // 32, 32, C // 32, 32)
            * p2(e8 - 127).reshape(G, R // 32, 1, C // 32, 1)).reshape(G, R, C)


def stat(o, r):
    o, r = o.double().reshape(-1), r.double().reshape(-1)
    d = o - r
    return float((d * r).sum() / (r * r).sum()), float(d.norm() / r.norm())


def gemm_check(G, M, K, N, g, tag):
    from primus_turbo.pytorch.ops.grouped_gemm_fp8 import grouped_gemm_fp8

    cfg = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.MX_BLOCKWISE,
                            scale_dtype=ScaleDtype.E8M0, block_size=32)
    lens = make_groups(M, G, g, special=(0, 33, 129)[: max(0, G - 1)]) if G > 1 else torch.tensor([M], device=dev)
    offs = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), torch.cumsum(lens, 0)])
    a0 = real_like(M, K, g)
    w0 = (torch.randn(G, N, K, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    dy = real_like(M, N, g, base_log2=-20.0)
    a = a0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    y = grouped_gemm_fp8(a, w, lens, offs, trans_b=True, config=cfg)
    y.backward(dy)
    torch.cuda.synchronize()
    ad, wd, dyd = a0.float(), w0.float(), dy.float()  # FP32 GEMMs (no TF32): ~1e-6 relative, << the BF16 output
    aq = mx_dq_lastdim(a0)  # fwd A along K
    wq = mx_dq_tiles(w0)  # 32 x 32 tiles (direction-free)
    dyq = mx_dq_lastdim(dy)  # dgrad dY along N
    res = {}
    ref_y, emu_y = torch.empty(M, N, device=dev), torch.empty(M, N, device=dev)
    ref_da, emu_da = torch.empty_like(ad), torch.empty_like(ad)
    ref_dw, emu_dw = torch.zeros_like(wd), torch.zeros_like(wd)
    for i in range(G):
        s, e = int(offs[i]), int(offs[i + 1])
        if e == s:
            continue
        ref_y[s:e] = ad[s:e] @ wd[i].t()
        emu_y[s:e] = aq[s:e] @ wq[i].t()
        ref_da[s:e] = dyd[s:e] @ wd[i]
        emu_da[s:e] = dyq[s:e] @ wq[i]
        ref_dw[i] = dyd[s:e].t() @ ad[s:e]
        # wgrad: both operands blocked along M (32-row blocks from the group start, zero-padded)
        emu_dw[i] = mx_dq_lastdim(dy[s:e].t().contiguous()) @ mx_dq_lastdim(a0[s:e].t().contiguous()).t()
    for nm, o, r, em in (("fwd", y, ref_y, emu_y), ("dgrad", a.grad, ref_da, emu_da), ("wgrad", w.grad, ref_dw, emu_dw)):
        b_o, rel_o = stat(o, r)
        b_e, rel_e = stat(em.to(torch.bfloat16), r)
        _, rel_oe = stat(o, em)
        res[nm] = (b_o, b_e, rel_oe)
        log(f"GEMM {tag} {nm:5s}: beta op {b_o:+.3e} emu {b_e:+.3e} (op/emu {b_o / b_e if b_e else float('nan'):.2f}); "
            f"rel op-ref {rel_o:.3e} emu-ref {rel_e:.3e}; rel op-emu {rel_oe:.3e}")
    return res, (a0, w0, dy, lens)


def dense_check(a0, w0, dy, tag):
    """dense MX path (gfx1250 Gluon dual quant + dsv4up) on one group's data; W 1x32 along K."""
    from primus_turbo.pytorch.ops.gemm_fp8 import gemm_fp8

    cfg = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.MX_BLOCKWISE,
                            scale_dtype=ScaleDtype.E8M0, block_size=32)
    a = a0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    y = gemm_fp8(a, w, trans_b=True, config=cfg)
    y.backward(dy)
    ad, wd, dyd = a0.float(), w0.float(), dy.float()
    pairs = (("fwd", y, ad @ wd.t(), mx_dq_lastdim(a0) @ mx_dq_lastdim(w0).t()),
             ("dgrad", a.grad, dyd @ wd, mx_dq_lastdim(dy) @ mx_dq_lastdim(w0.t().contiguous()).t()),
             ("wgrad", w.grad, dyd.t() @ ad,
              mx_dq_lastdim(dy.t().contiguous()) @ mx_dq_lastdim(a0.t().contiguous()).t()))
    res = {}
    for nm, o, r, em in pairs:
        b_o, rel_o = stat(o, r)
        b_e, _ = stat(em.to(torch.bfloat16), r)
        _, rel_oe = stat(o, em)
        res[nm] = (b_o, b_e, rel_oe)
        log(f"GEMM {tag} {nm:5s}: beta op {b_o:+.3e} emu {b_e:+.3e} (op/emu {b_o / b_e if b_e else float('nan'):.2f}); "
            f"rel op-emu {rel_oe:.3e}")
    return res


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-gemm", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device=dev).manual_seed(20261219)
    torch.manual_seed(20261219)
    log(f"device {torch.cuda.get_device_name()} torch {torch.__version__}")

    # 0) TE rule == exact ceil rule over every BF16 / FP16 magnitude
    for dt in (torch.bfloat16, torch.float16):
        mags = all_magnitudes(dt).float()
        for fp8 in (E4, E5):
            ne = (te_e8(mags, fp8) != exact_e8(mags, fp8)).sum().item()
            verdict(f"rule TE==exact {str(dt)[6:]} {str(fp8)[6:]}", ne == 0, f"values={mags.numel()} differ={ne}")

    # 1) exhaustive amax through the kernels
    for dt in (torch.bfloat16, torch.float16):
        mags = all_magnitudes(dt)
        for fp8 in (E4, E5):
            nm = f"{str(dt)[6:]}/{str(fp8)[6:]}"
            x = blocks_with_max(mags, g)  # [nb, 32]
            nb = x.shape[0]
            rows = (nb + 127) // 128 * 128
            x = torch.cat([x, torch.zeros(rows - nb, 32, device=dev, dtype=dt)]).contiguous()
            tr, tc = Tally(f"exhaustive dense row {nm}"), Tally(f"exhaustive dense col {nm}")
            check_dense_dual(x, fp8, tr, Tally("unused"))
            check_dense_dual(x.t().contiguous(), fp8, Tally("unused"), tc)  # colwise blocks = rows of x
            tr.report()
            tc.report()
            tg = Tally(f"exhaustive grouped row {nm}")
            tgc = Tally(f"exhaustive grouped col {nm}")
            lens = make_groups(rows, 8, g, special=(0, 1, 31, 33))
            check_grouped_dual(x, lens, fp8, tg, Tally("unused"))
            # colwise exhaustive: x^T rows -> columns of a [32 * k, ...] input, one group, blocks = rows of x
            xt = x.t().contiguous()  # [32, rows]
            check_grouped_dual(xt, torch.tensor([32], device=dev), fp8, Tally("unused"), tgc)
            tg.report()
            tgc.report()
            if dt == torch.bfloat16:
                nt = mags.numel()
                tiles = blocks_with_max(mags, g, (32, 32)).reshape(1, nt * 32, 32).contiguous()
                tw_r, tw_c, ts = (Tally(f"exhaustive tile32x32 row {nm}"), Tally(f"exhaustive tile32x32 col {nm}"),
                                  Tally(f"exhaustive tile single-direction {nm}"))
                check_weight_tiles(tiles, fp8, tw_r, tw_c, ts)
                tw_r.report()
                tw_c.report()
                ok = ts.n.get("data_ne_dual", 0) == 0 and ts.n.get("scale_ne_dual", 0) == 0 and ts.n.get("calls", 0) == 2
                verdict(ts.name, ok, " ".join(f"{k}={v}" for k, v in ts.n.items()))

    # 2) grouped dual, realistic / targeted
    M, N, G = (4096, 2880, 16) if args.quick else (12288, 2880, 32)
    cases = [
        ("randn", lambda: torch.randn(M, N, device=dev, generator=g).to(torch.bfloat16), False),
        ("real-like", lambda: real_like(M, N, g), False),
        ("grad-like 2^-30", lambda: real_like(M, N, g, base_log2=-30.0), False),
        ("targeted rows", lambda: targeted(M, N, g), False),
        ("targeted mixed 30%", lambda: targeted(M, N, g, frac=0.3), False),
        ("targeted cols", lambda: targeted(N, M, g).t().contiguous(), True),
    ]
    for fp8 in (E4, E5):
        for nm, mk, m32 in cases:
            if fp8 == E5 and nm not in ("real-like", "targeted rows", "targeted cols"):
                continue
            x = mk()
            lens = make_groups(M, G, g, mult32=m32)
            tr, tc = Tally(f"grouped row {nm} {str(fp8)[6:]}"), Tally(f"grouped col {nm} {str(fp8)[6:]}")
            check_grouped_dual(x, lens, fp8, tr, tc)
            tr.report()
            tc.report()
            if nm in ("real-like", "targeted rows") and fp8 == E4:
                td, tdc = Tally(f"dense dual row {nm} E4M3"), Tally(f"dense dual col {nm} E4M3")
                check_dense_dual(x, fp8, td, tdc)
                td.report()
                tdc.report()

    # 3) MoE weights: 32 x 32 tiles, targeted tiles at 2^-40 .. 2^20 and weight-like 0.02 randn
    E_, R_, C_ = (2, 1024, 2880) if args.quick else (4, 5760, 2880)
    for nm, mk in (("weight randn*0.02", lambda: (torch.randn(E_, R_, C_, device=dev, generator=g) * 0.02)),
                   ("weight targeted tiles", None)):
        if mk is None:
            nt = E_ * (R_ // 32) * (C_ // 32)
            j = BF_MANT_WINDOW.to(dev)[torch.randint(0, BF_MANT_WINDOW.numel(), (nt,), device=dev, generator=g)]
            k = torch.randint(-40, 21, (nt,), device=dev, generator=g)
            vmax = ((1.0 + j.float() / 128.0) * p2(k)).to(torch.bfloat16)
            t = blocks_with_max(vmax, g, (32, 32)).reshape(E_, R_ // 32, C_ // 32, 32, 32)
            w = t.permute(0, 1, 3, 2, 4).reshape(E_, R_, C_).contiguous()
        else:
            w = mk().to(torch.bfloat16).contiguous()
        for fp8 in (E4, E5):
            tr, tc, ts = (Tally(f"{nm} row {str(fp8)[6:]}"), Tally(f"{nm} col {str(fp8)[6:]}"),
                          Tally(f"{nm} single-direction {str(fp8)[6:]}"))
            check_weight_tiles(w, fp8, tr, tc, ts)
            tr.report()
            tc.report()
            ok = ts.n.get("data_ne_dual", 0) == 0 and ts.n.get("scale_ne_dual", 0) == 0 and ts.n.get("calls", 0) == 2
            verdict(ts.name, ok, " ".join(f"{k}={v}" for k, v in ts.n.items()))

    # 4) non-finite amax: reported
    for fp8 in (E4, E5):
        x = torch.randn(128, 64, device=dev, generator=g).to(torch.bfloat16)
        x[0, 3] = float("inf")
        x[1, 5] = float("nan")
        x[2, :32] = float("nan")
        x[3, 7] = -float("inf")
        rq, rs, cq, cs = quantize_mxfp8_impl(x, fp8, None, 32, True, ScalingRecipe(), ScalingRecipe())
        rq8, rs8 = rq.view(torch.uint8), rs.view(torch.uint8)
        am = x.float().reshape(128, 2, 32).abs().nan_to_num(nan=0.0, posinf=float("inf")).amax(-1)  # fmaxf drops NaN; keep inf
        am[2, 0] = float("nan")
        te = te_e8(am, fp8)
        for r, desc in ((0, "one +inf"), (1, "one NaN"), (2, "all NaN"), (3, "one -inf")):
            log(f"INFO non-finite {str(fp8)[6:]} block[{r},0] ({desc}): scale byte kernel {int(rs8[r, 0])} TE {int(te[r, 0])}; "
                f"data bytes {[hex(v) for v in rq8[r, :8].tolist()]} (x {x[r, :8].float().tolist()})")

    # 5) GEMMs
    if not args.no_gemm:
        shapes = [(32, 8192, 2880, 5760, "fc1 G32"), (32, 8192, 2880, 2880, "fc2 G32")]
        if args.quick:
            shapes = [(8, 4096, 2880, 5760, "fc1 G8")]
        for G_, M_, K_, N_, tag in shapes:
            gemm_check(G_, M_, K_, N_, g, tag)
        res_g, (a0, w0, dy, _) = gemm_check(1, 4096, 3072, 3072, g, "G1 4096x3072x3072")
        try:
            res_d = dense_check(a0, w0[0].contiguous(), dy, "dense 4096x3072x3072")
        except Exception as ex:  # noqa: BLE001
            log(f"INFO dense MX path not run: {type(ex).__name__}: {ex}")
            res_d = None
        for k in ("fwd", "dgrad", "wgrad") if res_d else ():
            log(f"GEMM grouped vs dense {k}: beta grouped {res_g[k][0]:+.3e} (emu 32x32-tile W {res_g[k][1]:+.3e}) "
                f"dense {res_d[k][0]:+.3e} (emu 1x32 W {res_d[k][1]:+.3e})")

    log(f"done: {len(FAILS)} FAIL" + (f": {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
