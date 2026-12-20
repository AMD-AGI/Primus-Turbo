###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""gfx1250 check of the Scheme 4 content-hash tile sign (PRIMUS_TURBO_S4_SIGN=hash) against the step-seeded sign
(seed, the default). Not a pytest file; each stage runs in its own process.

  python3 gpu_check_s4_hash_signs.py --stage smoke [--quick]     (NUMBUG_SCHEME unset, NUMBUG_CNEG_HOOK=1)
  python3 gpu_check_s4_hash_signs.py --stage gate [--sets gptoss,flux,moe] [--det-only --order rev --warm 3]
  python3 gpu_check_s4_hash_signs.py --stage det                  (NUMBUG_SCHEME=s4, PRIMUS_TURBO_S4_SIGN=seed|hash,
      PRIMUS_TURBO_FP8_BLOCK_KERNEL=dsv4up PRIMUS_TURBO_FP8_PAD=1 PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0 NUMBUG_COUNT=1)
  python3 gpu_check_s4_hash_signs.py --stage pf                   (NUMBUG_SCHEME unset, NUMBUG_CNEG_HOOK=1)
  python3 gpu_check_s4_hash_signs.py --stage split [--split-tile 256x128s3]   (NUMBUG_SCHEME unset, NUMBUG_CNEG_HOOK=1)

  smoke  tiny shapes: dense dsv4up (1x1 and 2x2 cluster), dsv4s, grouped persistent fwd / dgrad and variable-K wgrad
         hash launches == the Scheme 4 definition where(sigma, -S1(-A), S1(A)) with sigma from the host reference
         (content key + tile hash); the FP8 attention content word == its host reference
  gate   kernel level, real GPT-OSS / FLUX GEMM shapes (dense fwd / dgrad / wgrad, grouped expert GEMMs; --sets dsv4s:
         production shapes on the smaller-tile kernel), arms plain,
         Scheme 1, Scheme 4 seed, Scheme 4 hash:
           determinism: repeat, side stream, input copies, digests compared across processes (--det-only run);
             fraction of tiles whose hash sign flips for a new batch / a perturbed batch / a weight update
           bias: mean (op - exact) / rms(exact) vs the FP64 product of the dequantized operands, many draws; hash
             sign balance and correlation with the tile coordinates
           worst case: identical inputs every step (hash sign fixed): bias of one call, +/- tile means, vs the seed
             sign renewed over the steps
           overhead: kernel time per arm (us), hash vs seed (%)
  det    training path (gemm_bias_entry dense fwd + dgrad + wgrad; grouped_gemm_fp8 fwd + backward) under the
         configured sign: the same inputs again in the same step (recompute), after unrelated GEMMs (call order), in
         another step, on another DP rank, from copies -> bitwise compare
  split  split-output epilogue (dsv4up / dsv4s split) and beta-1 accumulate epilogues under hash: == the unsplit GEMM
         restricted to each output, == the unfused accumulate reference; repeat / side stream / copies; kernel time
  pf     variable-K wgrad hash with the key words loaded one tile ahead (the default) == at the tile == the definition,
         bit for bit, with more tiles than programs and empty groups; MoE perf also times the at-the-tile form (hash_pf0)
Prints one `record {json}` per result and PASS / FAIL lines; exits 1 on any FAIL.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

BF, F8 = torch.bfloat16, torch.float8_e4m3fn
GK = None  # primus_turbo.triton.grouped_gemm.grouped_gemm_fp8_kernel (set by Grouped())
M32 = 0xFFFFFFFF
INTS = {1: torch.uint8, 2: torch.int16, 4: torch.int32}
FAILS = []
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def rec(**kw):
    print("record " + json.dumps(kw, default=float), flush=True)


def verdict(name, ok, detail=""):
    log(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def bits(t):
    return t.contiguous().view(INTS[t.element_size()])


def ndiff(a, b):
    return -1 if (a.shape != b.shape or a.dtype != b.dtype) else int((bits(a) != bits(b)).sum().item())


def neg8(x):
    return (x.contiguous().view(torch.uint8) ^ 0x80).view(x.dtype)


def negbits(t):
    i = bits(t)
    return (i ^ torch.tensor(-(1 << (8 * t.element_size() - 1)), dtype=i.dtype, device=t.device)).view(t.dtype)


# ----------------------------------------------------------------------------------------------- host references
def fmix_t(x):
    x = x & M32
    x = x ^ (x >> 16)
    x = (x * 0x85EBCA6B) & M32
    x = x ^ (x >> 13)
    x = (x * 0xC2B2AE35) & M32
    return x ^ (x >> 16)


def fold4_t(h, rows):
    """vectorized _nb_fold4: h int64 [T], rows uint8 [T, L] (each tile's row over its K range)."""
    L = rows.shape[1]
    r = rows.to(torch.int64)
    for i in range(4):
        o = 4 * ((i * L // 4) // 4)
        w = (r[:, o] | (r[:, o + 1] << 8) | (r[:, o + 2] << 16) | (r[:, o + 3] << 24)) if L else torch.zeros_like(h)
        h = fmix_t(h ^ w)
    return h


def content_keys_t(k, rowsets):
    """vectorized scheme2.content_key_ref for T tiles: rowsets = [A rows, A scale rows, B rows, B scale rows]."""
    h = torch.full((rowsets[0].shape[0],), k & M32, dtype=torch.int64, device=rowsets[0].device)
    for r in rowsets:
        h = fold4_t(h, r)
    return h


def dense_geom(gk, g, M, N, K):
    """(BM, BN, coordinate step) of a dense launch: dsv4up (256c)x(256c) cluster tiles at canonical coordinates
    (pid * c), or the dsv4s tile PRIMUS_TURBO_DSV4UP_SMALLTILE assigns (coordinates pid)."""
    t = g.small_tile_of(M, N, K, False)
    if t:
        from primus_turbo.gluon.gemm.gemm_fp8blk_smalltile_kernel import TILES

        return TILES[t][0], TILES[t][1], 1, "dsv4s_" + t
    cl = gk.cluster_of(M, N, K)
    return 256 * cl, 256 * cl, cl, f"dsv4up_c{cl}"


def dense_sigma_ref(s2, gk, g, a, b, pa, pb, role):
    """sigma per program tile [TM, TN] (int64 0/1), per element [M, N] (bool) and geometry of a dense hash launch."""
    M, K = a.shape
    N = b.shape[0]
    bm, bn, cs, kname = dense_geom(gk, g, M, N, K)
    TM, TN = M // bm, N // bn
    a8, b8 = a.view(torch.uint8), b.view(torch.uint8)
    pa8, pb8 = pa.view(torch.uint8), pb.view(torch.uint8)
    m0 = torch.arange(TM, device=a.device) * bm
    n0 = torch.arange(TN, device=a.device) * bn
    ar, asr, br, bsr = a8[m0], pa8[m0 // 128], b8[n0], pb8[n0 // 128]
    ii = torch.arange(TM, device=a.device).repeat_interleave(TN)
    jj = torch.arange(TN, device=a.device).repeat(TM)
    key = content_keys_t(s2.role_key(role), [ar[ii], asr[ii], br[jj], bsr[jj]])
    z = torch.zeros_like(ii)
    sg = s2.tile_bits(z, ii * cs, jj * cs, key).reshape(TM, TN)
    el = sg.repeat_interleave(bm, 0).repeat_interleave(bn, 1).bool()
    return sg, el, (bm, bn, kname)


# ----------------------------------------------------------------------------------------------- dense launches
class Dense:
    def __init__(self):
        from primus_turbo.gluon.gemm import gemm_fp8blk_kernel as gk
        from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import mx_quant_dual
        from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
        from primus_turbo.pytorch.ops import scheme2 as s2

        self.gk, self.g, self.s2, self.mxq = gk, g, s2, mx_quant_dual
        self.c = 5000

    def quant(self, x):
        q, e, _, _ = self.mxq(x.contiguous(), F8, row=True, col=False)
        return q, e

    def exact(self, a, pa, b, pb):
        s2 = self.s2
        M, K = a.shape
        N = b.shape[0]
        ad = s2._deq(a, s2.unpack_scales(pa, M, K))
        bd = s2._deq(b, s2.unpack_scales(pb, N, K))
        return ad @ bd.T

    def plain(self, a, b, pa, pb):
        with self.s2.raw():
            return self.g._gemm_nt_raw(a, b, pa, pb, BF)

    def s1(self, a, b, pa, pb):  # validated presigned Scheme 1 (host-signed A, C-neg compile, output sign)
        self.c += 1
        return self.s2.dense_gemm(self.g._gemm_nt_raw, a, b, pa, pb, BF, self.c, rows=0, alt=True, fused=True)

    def s1k(self, a, b, pa, pb):  # in-kernel Scheme 1 (NB_OPS=1: the K-block sign XOR in the main loop, no presign)
        s2 = self.s2
        self.c += 1
        nb = s2.dense_nb(self.c, a.shape[1], 0, True)
        s2.CNEG_NOW = True
        try:
            with s2.raw():
                return self.g._gemm_nt_raw(a, b, pa, pb, BF, nb=nb)
        finally:
            s2.CNEG_NOW = False

    def s4(self, a, b, pa, pb, sign, role="fwd", c=None):
        s2 = self.s2
        if c is None:
            self.c += 1
            c = self.c
        nb = s2.dense_nb(c, a.shape[1], 0, True, ts=True, dev=a.device, sign=sign, role=role)
        s2.CNEG_NOW = True
        try:
            with s2.raw():
                return self.g._gemm_nt_raw(a, b, pa, pb, BF, nb=nb)
        finally:
            s2.CNEG_NOW = False

    def sigma_from_output(self, out, sp, sn, geo):
        """per program tile: +1 tile == S1(A), -1 tile == -S1(-A); returns sigma [TM, TN] (0 / 1; -1 ambiguous, -2
        neither)."""
        M, N = out.shape
        bm, bn = geo[0], geo[1]
        TM, TN = M // bm, N // bn
        eq_p = (bits(out) == bits(sp)).reshape(TM, bm, TN, bn).all(3).all(1)
        eq_n = (bits(out) == bits(negbits(sn))).reshape(TM, bm, TN, bn).all(3).all(1)
        s = torch.full((TM, TN), -2, dtype=torch.int64, device=out.device)
        s[eq_p & ~eq_n] = 0
        s[eq_n & ~eq_p] = 1
        s[eq_p & eq_n] = -1
        return s


# ----------------------------------------------------------------------------------------------- grouped launches
class Grouped:
    KN = ("_grouped_mxfp8_persistent_gemm_kernel", "_grouped_mxfp8_variable_k_gemm_kernel")

    def __init__(self):
        import importlib

        from primus_turbo.pytorch.core.backend import BackendType
        from primus_turbo.pytorch.core.low_precision import ScalingGranularity
        from primus_turbo.pytorch.core.low_precision import ScalingRecipe as R
        from primus_turbo.pytorch.core.low_precision import mxfp8_weight_scaling_recipe
        from primus_turbo.pytorch.ops import scheme2 as s2
        from primus_turbo.pytorch.ops.quantization import grouped_quantize_fp8_with_trans, quantize_fp8_with_trans
        from primus_turbo.triton.grouped_gemm import nb_xpost  # noqa: F401  (registers the XPOST TTGIR hook)
        global GK
        from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_kernel as GK  # HASH_PF (stage pf, MoE perf)

        self.s2, self.R, self.BT = s2, R, BackendType
        self.wr_ = mxfp8_weight_scaling_recipe()
        self.MX = ScalingGranularity.MX_BLOCKWISE
        self.gq_, self.q_ = grouped_quantize_fp8_with_trans, quantize_fp8_with_trans
        self.gg = importlib.import_module("primus_turbo.pytorch.ops.grouped_gemm_fp8")

    def operands(self, lens_l, N, K, seed, wscale=0.05, outlier=False, real=None):
        """x [T, K], dy [T, N], w [G, N, K] quantized as in grouped_gemm_fp8. real = (true N, true K) of a padded
        expert GEMM (GPT-OSS: hidden / intermediate 2880 padded to 2944): x / dy / w zero beyond the true sizes and the
        outputs restricted to them, as in training (fwd T x true N, dgrad T x true K, wgrad true N x true K: the weight
        row / column copies and the colwise x / dy copies keep their true rows only)."""
        G, T = len(lens_l), sum(lens_l)
        lens = torch.tensor(lens_l, dtype=torch.int64, device="cuda")
        offs = torch.zeros(G + 1, dtype=torch.int64, device="cuda")
        offs[1:] = torch.cumsum(lens, 0)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn(T, K, device="cuda", generator=gen)
        dy = torch.randn(T, N, device="cuda", generator=gen) * 0.01
        if outlier:  # persistent outlier channels (x 20 on 1/64 of the channels) and massive tokens (x 10 on 1/256)
            x = x * outlier_scale(K, gen)[None, :] * outlier_scale(T, gen, 256, 10.0)[:, None]
            dy = dy * outlier_scale(T, gen, 256, 10.0)[:, None]
        x, dy = x.to(BF), dy.to(BF)
        w = (torch.randn(G, N, K, device="cuda", generator=gen) * wscale).to(BF)
        rN, rK = real or (N, K)
        if (rN, rK) != (N, K):
            x[:, rK:] = 0
            dy[:, rN:] = 0
            w[:, rN:] = 0
            w[:, :, rK:] = 0
        R = self.R

        def gq(t):
            return self.gq_(t, F8, self.MX, lens, offs, block_size=32, scaling_recipe=R(), scaling_recipe_for_trans=R())

        xq, gq2 = gq(x), gq(dy)
        wr = self.wr_  # the production expert-weight recipe (1x32 by default)
        wq = self.q_(w, F8, self.MX, block_size=32, scaling_recipe=wr, scaling_recipe_for_trans=wr)
        if (rN, rK) != (N, K):
            xq, gq2 = list(xq), list(gq2)
            xq[2], xq[3] = xq[2][:rK].contiguous(), xq[3][:rK].contiguous()  # colwise x [K, T'] (wgrad RHS)
            gq2[2], gq2[3] = gq2[2][:rN].contiguous(), gq2[3][:rN].contiguous()  # colwise dy [N, T'] (wgrad LHS)
            wq = (wq[0][:, :rN].contiguous(), wq[1][:, :rN].contiguous(), wq[2][:, :rK].contiguous(),
                  wq[3][:, :rK].contiguous())
        return dict(lens_l=lens_l, lens=lens, offs=offs, G=G, T=T, N=rN, K=rK, Np=N, Kp=K, xq=xq, gq=gq2, wq=wq)

    def launch(self, name, nb, fn, alt=True):
        with self.s2.grouped_launch(alt, name, nb):
            return fn()

    def run(self, o, gtype, arm, c=None, A=None):
        """one grouped launch: gtype fwd / dgrad (persistent) or wgrad (variable-K); arm plain / s1 / seed / hash."""
        s2 = self.s2
        if gtype == "wgrad":
            A = o["gq"][2] if A is None else A
            if arm == "plain":
                return self.vark(o, A, None, alt=False)
            nb = (self.nb("vark", False) if arm == "s1" else
                  self.nb("vark", True, arm, "wgrad", key=s2.key(c, "A") if arm == "seed" else 0))
            return self.vark(o, A, nb)
        A = (o["xq"][0] if gtype == "fwd" else o["gq"][0]) if A is None else A
        if arm == "plain":
            return self.pers(o, gtype, A, None, alt=False)
        nb = (self.nb("pers", False, A_K=A.shape[1]) if arm == "s1" else
              self.nb("pers", True, arm, gtype, A_K=A.shape[1], key=s2.key(c, "A") if arm == "seed" else 0))
        return self.pers(o, gtype, A, nb)

    def exact(self, o, gtype, nrow=16):
        """FP64 product of the dequantized operands on sampled output rows: (index into the output, exact values).
        Persistent: (row index tensor into out[T, ncols], exact [R, ncols]); variable-K: list per group of (row index
        into out[g], exact [R, K])."""
        _deq = self.s2._deq
        a_row, a_srow, a_col, a_scol, _, offs_pad_row, _, _ = o["xq"]
        g_row, g_srow, g_col, g_scol, _, goffs_pad_row, lens_pc, offs_pc = o["gq"]
        b_row, b_srow, b_col, b_scol = o["wq"]
        u8 = lambda t: t.view(torch.uint8)  # noqa: E731  (E8M0 codes)
        if gtype == "wgrad":
            go = offs_pc.tolist()
            N = o["N"]
            rsub = torch.arange(0, N, max(1, N // 64), device="cuda")
            res = []
            for gi in range(o["G"]):
                ms, mg = go[gi], go[gi + 1] - go[gi]
                if not mg:
                    continue
                L = _deq(g_col[rsub, ms:ms + mg], u8(g_scol)[rsub, ms // 32:(ms + mg) // 32])
                Rr = _deq(a_col[:, ms:ms + mg], u8(a_scol)[:, ms // 32:(ms + mg) // 32])
                res.append((gi, rsub, L @ Rr.T))
            return res
        A, sA, B, sB, opad = ((a_row, a_srow, b_row, b_srow, offs_pad_row) if gtype == "fwd" else
                              (g_row, g_srow, b_col, b_scol, goffs_pad_row))
        K = A.shape[1]
        assert tuple(u8(sB).shape[1:]) == (B.shape[1], K // 32), (sB.shape, B.shape)
        idx, ex = [], []
        op, of = opad.tolist(), o["offs"].tolist()
        for gi, L in enumerate(o["lens_l"]):
            if not L:
                continue
            r = torch.arange(0, L, max(1, L // nrow), device="cuda")
            ad = _deq(A[op[gi] + r], u8(sA)[op[gi] + r][:, :K // 32])
            bd = _deq(B[gi], u8(sB)[gi])
            idx.append(of[gi] + r)
            ex.append(ad @ bd.T)
        return torch.cat(idx), torch.cat(ex)

    def pers(self, o, gtype, a, nb, alt=True):
        a_row, a_srow, a_col, a_scol, _, offs_pad_row, _, _ = o["xq"]
        g_row, g_srow, g_col, g_scol, _, goffs_pad_row, lens_pc, offs_pc = o["gq"]
        b_row, b_srow, b_col, b_scol = o["wq"]
        B, sA, sB, offs_pad = ((b_row, a_srow, b_srow, offs_pad_row) if gtype == "fwd" else
                               (b_col, g_srow, b_scol, goffs_pad_row))
        return self.launch(self.KN[0], nb, lambda: self.gg.grouped_gemm_fp8_impl(
            a, B, sA, sB, o["lens"], offs_pad, trans_a=False, trans_b=True, out_dtype=BF, granularity=self.MX.value,
            num_cu=None, default_backend=self.BT.FLYDSL.value, group_offs_out=o["offs"])[:o["T"]], alt)

    def vark(self, o, lhs, nb, alt=True):
        a_row, a_srow, a_col, a_scol, _, offs_pad_row, _, _ = o["xq"]
        g_row, g_srow, g_col, g_scol, _, goffs_pad_row, lens_pc, offs_pc = o["gq"]
        return self.launch(self.KN[1], nb, lambda: self.gg._grouped_gemm_fp8_variable_k_impl_wrapper(
            lhs, a_col, g_scol, a_scol, lens_pc, offs_pc, trans_a=False, trans_b=False, trans_c=False,
            out_dtype=BF, granularity=self.MX.value, num_cu=None, default_backend=self.BT.FLYDSL.value), alt)

    def nb(self, kind, ts, sign=None, role=None, A_K=None, key=0):
        s2 = self.s2
        if kind == "pers":
            return s2.grouped_nb(key, 0, False, True, glob=s2.epi_glob(A_K), ops=1, ts=ts, role=role, sign=sign)
        return s2.grouped_nb(key, 0, False, True, gglob=True, ops=1, ts=ts, role=role, sign=sign)

    def pers_sigma_ref(self, o, gtype, role, want_el=True):
        """hash sigma of a persistent hash launch: per element [T, ncols] (bool; None unless want_el) and per tile
        (flat int64 0/1), with the tiles' (group, tile m, tile n) coordinates."""
        s2 = self.s2
        a_row, a_srow, a_col, a_scol, _, offs_pad_row, _, _ = o["xq"]
        g_row, g_srow, g_col, g_scol, _, goffs_pad_row, lens_pc, offs_pc = o["gq"]
        b_row, b_srow, b_col, b_scol = o["wq"]
        A, sA, B, sB, offs_pad, ncols = ((a_row, a_srow, b_row, b_srow, offs_pad_row, o["N"]) if gtype == "fwd" else
                                         (g_row, g_srow, b_col, b_scol, goffs_pad_row, o["K"]))
        K = A.shape[1]
        A8, sA8, B8, sB8 = (t.view(torch.uint8) for t in (A, sA, B, sB))
        sg_rows = torch.zeros((o["T"], -(-ncols // 256)), dtype=torch.bool, device="cuda") if want_el else None
        tiles, coords = [], []
        kr = s2.role_key(role)
        opad = offs_pad.tolist()
        for gi, L in enumerate(o["lens_l"]):
            if not L:
                continue
            TMg, TN = -(-L // 256), -(-ncols // 256)
            r0 = torch.tensor([opad[gi] + 256 * t for t in range(TMg)], device="cuda")
            c0 = torch.arange(TN, device="cuda") * 256
            ii = torch.arange(TMg, device="cuda").repeat_interleave(TN)
            jj = torch.arange(TN, device="cuda").repeat(TMg)
            key = content_keys_t(kr, [A8[r0[ii], :K], sA8[r0[ii], :K // 32], B8[gi, c0[jj], :K], sB8[gi, c0[jj], :K // 32]])
            sg = s2.tile_bits(torch.full_like(ii, gi), ii, jj, key).reshape(TMg, TN)
            tiles.append(sg.flatten())
            coords.append(torch.stack([torch.full_like(ii, gi), ii, jj], 1))
            if want_el:
                o0 = o["offs"][gi].item()
                sg_rows[o0:o0 + L] = sg.repeat_interleave(256, 0)[:L].bool()
        el = sg_rows.repeat_interleave(256, 1)[:, :ncols] if want_el else None
        self.last_coords = torch.cat(coords)
        return el, torch.cat(tiles)

    def vark_sigma_ref(self, o, role="wgrad", want_el=True):
        s2 = self.s2
        a_row, a_srow, a_col, a_scol, _, offs_pad_row, _, _ = o["xq"]
        g_row, g_srow, g_col, g_scol, _, goffs_pad_row, lens_pc, offs_pc = o["gq"]
        N, K, G = o["N"], o["K"], o["G"]
        L8, LS8, R8, RS8 = (t.view(torch.uint8) for t in (g_col, g_scol, a_col, a_scol))
        go = offs_pc.tolist()
        TM, TN = -(-N // 256), -(-K // 128)
        kr = s2.role_key(role)
        sg = torch.zeros((G, TM, TN), dtype=torch.int64, device="cuda")
        for gi in range(G):
            ms, mg = go[gi], go[gi + 1] - go[gi]
            ii = torch.arange(TM, device="cuda").repeat_interleave(TN)
            jj = torch.arange(TN, device="cuda").repeat(TM)
            key = content_keys_t(kr, [L8[ii * 256, ms:ms + mg], LS8[ii * 256, ms // 32:(ms + mg) // 32],
                                      R8[jj * 128, ms:ms + mg], RS8[jj * 128, ms // 32:(ms + mg) // 32]])
            sg[gi] = s2.tile_bits(torch.full_like(ii, gi), ii, jj, key).reshape(TM, TN)
        el = sg.repeat_interleave(256, 1).repeat_interleave(128, 2)[:, :N, :K].bool() if want_el else None
        gg_, mm_, nn_ = torch.meshgrid(torch.arange(G, device="cuda"), torch.arange(TM, device="cuda"),
                                       torch.arange(TN, device="cuda"), indexing="ij")
        self.last_coords = torch.stack([gg_.flatten(), mm_.flatten(), nn_.flatten()], 1)
        return el, sg.flatten()


# ----------------------------------------------------------------------------------------------- stages
def stage_smoke(quick):
    s2 = __import__("primus_turbo.pytorch.ops.scheme2", fromlist=["x"])
    D = Dense()
    gen = torch.Generator(device="cuda").manual_seed(11)
    # dsv4up 1x1 cluster, dsv4up 2x2 cluster (>= 256 CTAs), dsv4s 256x128 (a default PRIMUS_TURBO_DSV4UP_SMALLTILE shape)
    for (M, N, K) in [(512, 512, 1024)] + ([] if quick else [(4096, 4096, 1024), (4096, 1536, 4096)]):
        a, pa = D.quant(torch.randn(M, K, device="cuda", generator=gen).to(BF))
        b, pb = D.quant((torch.randn(N, K, device="cuda", generator=gen) * 0.05).to(BF))
        sp, sn = D.s1(a, b, pa, pb), D.s1(neg8(a), b, pa, pb)
        o1 = D.s4(a, b, pa, pb, "hash")
        torch.cuda.synchronize()
        o2 = D.s4(a, b, pa, pb, "hash")
        sg, el, geo = dense_sigma_ref(s2, D.gk, D.g, a, b, pa, pb, "fwd")
        torch.cuda.synchronize()
        r = dict(stage="smoke", kernel=geo[2], M=M, N=N, K=K, tiles=sg.numel(), neg=int(sg.sum()),
                 vs_definition=ndiff(o1, torch.where(el, negbits(sn), sp)), repeat=ndiff(o1, o2),
                 arms_differ=ndiff(sp, negbits(sn)))
        rec(**r)
        verdict(f"smoke dense {geo[2]} {M}x{N}x{K}", r["vs_definition"] == 0 and r["repeat"] == 0)
    Gp = Grouped()
    o = Gp.operands([100, 1, 130, 0, 257], 768, 1024, 5)
    for gtype, A in (("fwd", o["xq"][0]), ("dgrad", o["gq"][0])):
        sp = Gp.pers(o, gtype, A, Gp.nb("pers", False, A_K=A.shape[1]))
        sn = Gp.pers(o, gtype, neg8(A), Gp.nb("pers", False, A_K=A.shape[1]))
        out = Gp.pers(o, gtype, A, Gp.nb("pers", True, "hash", gtype, A_K=A.shape[1]))
        el, tiles = Gp.pers_sigma_ref(o, gtype, gtype)
        torch.cuda.synchronize()
        r = dict(stage="smoke", kernel="persistent_" + gtype, tiles=tiles.numel(), neg=int(tiles.sum()),
                 vs_definition=ndiff(out, torch.where(el, negbits(sn), sp)))
        rec(**r)
        verdict(f"smoke grouped persistent {gtype}", r["vs_definition"] == 0)
    gcol = o["gq"][2]
    sp = Gp.vark(o, gcol, Gp.nb("vark", False))
    sn = Gp.vark(o, neg8(gcol), Gp.nb("vark", False))
    out = Gp.vark(o, gcol, Gp.nb("vark", True, "hash", "wgrad"))
    el, tiles = Gp.vark_sigma_ref(o)
    torch.cuda.synchronize()
    r = dict(stage="smoke", kernel="variable_k_wgrad", tiles=tiles.numel(), neg=int(tiles.sum()),
             vs_definition=ndiff(out, torch.where(el, negbits(sn), sp)))
    rec(**r)
    verdict("smoke grouped variable-K wgrad", r["vs_definition"] == 0)
    for gt in ("fwd", "dgrad", "wgrad"):  # FP64 references of the gate: plain output within FP8 rounding of them
        pl = Gp.run(o, gt, "plain")
        ex = Gp.exact(o, gt)
        if gt == "wgrad":
            rel = max(float((pl[gi][r_].double() - x).pow(2).mean().sqrt() / x.pow(2).mean().sqrt()) for gi, r_, x in ex)
        else:
            rel = float((pl[ex[0]].double() - ex[1]).pow(2).mean().sqrt() / ex[1].pow(2).mean().sqrt())
        rec(stage="smoke", check="grouped exact reference", gtype=gt, rel_rms_err=rel)
        verdict(f"smoke grouped exact reference {gt} (rel rms err {rel:.2e})", rel < 2e-2)
    a, pa = D.quant(torch.randn(512, 1024, device="cuda", generator=gen).to(BF))
    b, pb = D.quant((torch.randn(512, 1024, device="cuda", generator=gen) * 0.05).to(BF))
    ex = D.exact(a, pa, b, pb)
    rel = float((D.plain(a, b, pa, pb).double() - ex).pow(2).mean().sqrt() / ex.pow(2).mean().sqrt())
    s1d = ndiff(D.s1k(a, b, pa, pb), D.s1(a, b, pa, pb))
    rec(stage="smoke", check="dense exact reference", rel_rms_err=rel, s1_inkernel_vs_presigned=s1d)
    verdict(f"smoke dense exact reference (rel rms err {rel:.2e}); in-kernel Scheme 1 == presigned", rel < 2e-2 and s1d == 0)
    from primus_turbo.triton.attention import fp8_attn_signs as fs

    q = torch.randn(2, 256, 4, 64, device="cuda").to(BF)
    k = torch.randn(2, 256, 2, 64, device="cuda").to(BF).transpose(1, 2).contiguous().transpose(1, 2)  # strided
    v = torch.randn(2, 256, 2, 64, device="cuda").to(BF)
    w1 = int(fs.content_word(q, k, v).item())
    w2 = int(fs.content_word(q.clone(), k.contiguous(), v.clone()).item())
    wr = fs.content_word_ref(q, k, v)
    v2 = v.clone()
    v2.view(-1)[0] += 1.0
    w3 = int(fs.content_word(q, k, v2).item())
    rec(stage="smoke", kernel="attn_content_word", w=w1, w_copies=w2, ref=wr, w_changed_v=w3)
    verdict("smoke attention content word", w1 == wr == w2 and w3 != w1)


def stage_pf(quick):
    """variable-K wgrad hash with the content-key words loaded one tile ahead (grouped_gemm_fp8_kernel.HASH_PF 1, the
    default) and at the tile (HASH_PF 0): both equal to the definition, and to each other, bit for bit, on operands with
    more tiles than programs (every program runs the in-loop prefetch) and empty groups (first, middle, last)."""
    Gp = Grouped()
    ncu = torch.cuda.get_device_properties(0).multi_processor_count
    o = Gp.operands([0, 3000, 1, 2600, 0, 4100, 700, 0], 4096, 1024, 9)
    A = o["gq"][2]
    sp, sn = Gp.vark(o, A, Gp.nb("vark", False)), Gp.vark(o, neg8(A), Gp.nb("vark", False))
    el, tiles = Gp.vark_sigma_ref(o)
    ref = torch.where(el, negbits(sn), sp)
    r = dict(stage="pf", gtype="wgrad", tiles=tiles.numel(), cus=ncu, neg=int(tiles.sum()))
    outs = {}
    for pf in (0, 1):
        GK.HASH_PF = pf
        try:
            outs[pf] = Gp.run(o, "wgrad", "hash")
            torch.cuda.synchronize()
        finally:
            GK.HASH_PF = 1
        r[f"pf{pf}_vs_definition"] = ndiff(outs[pf], ref)
    r["pf1_vs_pf0"] = ndiff(outs[1], outs[0])
    rec(**r)
    verdict(f"pf grouped variable-K wgrad ({r['tiles']} tiles, {ncu} CUs)",
            r["pf0_vs_definition"] == 0 and r["pf1_vs_definition"] == 0 and r["pf1_vs_pf0"] == 0)


def stage_det(quick):
    """(a) the training path under the configured PRIMUS_TURBO_S4_SIGN: does the same input give the same bits?"""
    from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, Format, ScaleDtype, ScalingGranularity
    from primus_turbo.pytorch.ops import gemm_bias_entry as gbe
    from primus_turbo.pytorch.ops import scheme2 as s2
    from primus_turbo.pytorch.ops.grouped_gemm_fp8 import grouped_gemm_fp8

    mode = s2.S4_SIGN
    assert s2.TILE and s2.SCHEME == "s4", (s2.SCHEME, s2.TILE)
    cfg = Float8QuantConfig(granularity=ScalingGranularity.MX_BLOCKWISE, format=Format.E4M3, block_size=32,
                            scale_dtype=ScaleDtype.E8M0)
    gen = torch.Generator(device="cuda").manual_seed(41)
    M, K, N = (1024, 2880, 1280) if quick else (4096, 2880, 5120)  # GPT-OSS hidden 2880 (padded path), qkv out 5120
    x = torch.randn(M, K, device="cuda", generator=gen).to(BF)
    w = (torch.randn(N, K, device="cuda", generator=gen) * 0.02).to(BF)
    g = (torch.randn(M, N, device="cuda", generator=gen) * 0.01).to(BF)
    x2, w2, g2 = (t + 0.1 * torch.randn(t.shape, device="cuda", generator=gen).to(BF) for t in (x, w, g))
    lens_l = [700, 0, 1, 333, 1100, 256, 129, 1577]
    lens = torch.tensor(lens_l, dtype=torch.int64, device="cuda")
    Tt, Kg, Ng = sum(lens_l), 3072, 2048
    gx = torch.randn(Tt, Kg, device="cuda", generator=gen).to(BF)
    gw = (torch.randn(len(lens_l), Ng, Kg, device="cuda", generator=gen) * 0.02).to(BF)
    gg = (torch.randn(Tt, Ng, device="cuda", generator=gen) * 0.01).to(BF)

    variant = os.environ.get("PRIMUS_TURBO_FP8_PAD_SPLIT") == "1" or "PRIMUS_TURBO_DSV4UP_SMALLTILE" in os.environ
    backends = set()

    def dense(xx, ww, gg_):
        if not variant:
            return gbe.mxfp8_linear_fwd_bwd(xx, ww, gg_)
        # split epilogue / dsv4s: gemm_bias_entry's path (gemm_fp8 autograd, its config) without its check that every
        # call ran on plain dsv4up; the backends hit are recorded and checked below
        gbe._check_env()
        n0 = len(s2.LOG["calls"])
        s2.LOG["on"] = True
        try:
            xa = xx.detach().clone().requires_grad_(True)
            wa = torch.nn.Parameter(ww.detach().clone())
            y = gbe.gemm_fp8(xa, wa, trans_a=False, trans_b=True, out_dtype=None, config=gbe.CONFIG)
            y.backward(gg_)
        finally:
            s2.LOG["on"] = False
        calls = s2.LOG["calls"][n0:]
        if [c["type"] for c in calls] != ["fwd", "dgrad", "wgrad"] or not all(c.get("tile") for c in calls):
            raise RuntimeError(f"det: expected Scheme 4 fwd / dgrad / wgrad dense GEMMs, ran {calls}")
        backends.update(c["backend"] for c in calls)
        return y.detach(), xa.grad.detach(), wa.grad.detach()

    def grouped(xx, ww, gg_):
        xa = xx.detach().clone().requires_grad_(True)
        wa = torch.nn.Parameter(ww.detach().clone())
        y = grouped_gemm_fp8(xa, wa, lens, trans_b=True, config=cfg)
        y.backward(gg_)
        return y.detach(), xa.grad.detach(), wa.grad.detach()

    def both(xx, ww, gg_, gx_, gw_, gg2):
        return dense(xx, ww, gg_) + grouped(gx_, gw_, gg2)

    names = ("dense_y", "dense_dx", "dense_dw", "moe_y", "moe_dx", "moe_dw")
    s2.set_dp_rank(0)
    s2.set_iteration(100)
    base = both(x, w, g, gx, gw, gg)
    cases = []
    cases.append(("same inputs again in the same step (recompute)", lambda: both(x, w, g, gx, gw, gg)))

    def other_order():
        s2.set_iteration(100)
        both(x2, w2, g2, gx * 0.5, gw, gg * 2)  # unrelated GEMMs first: the counter moves
        return both(x, w, g, gx, gw, gg)

    cases.append(("same step, after unrelated GEMMs (call order)", other_order))

    def other_step():
        s2.set_iteration(101)
        return both(x, w, g, gx, gw, gg)

    cases.append(("another step (set_iteration 101)", other_step))

    def other_rank():
        s2.set_dp_rank(1)
        s2.set_iteration(100)
        try:
            return both(x, w, g, gx, gw, gg)
        finally:
            s2.set_dp_rank(0)

    cases.append(("another DP rank, same step", other_rank))

    def copies():
        s2.set_iteration(100)
        pad = torch.empty(4096 * 4096, dtype=torch.uint8, device="cuda")  # move the allocator
        r = both(x.clone(), w.clone(), g.clone(), gx.clone(), gw.clone(), gg.clone())
        del pad
        return r

    cases.append(("fresh step, input copies at other addresses", copies))
    for label, fn in cases:
        res = fn()
        torch.cuda.synchronize()
        d = {nm: ndiff(a_, b_) for nm, a_, b_ in zip(names, base, res)}
        tot = {nm: base[i].numel() for i, nm in enumerate(names)}
        rec(stage="det", mode=mode, case=label, differing=d, numel=tot)
        verdict(f"det [{mode}] {label}: bitwise identical", all(v == 0 for v in d.values()),
                "" if all(v == 0 for v in d.values()) else str(d))
    if variant:
        want = [w for w, on in (("_split", os.environ.get("PRIMUS_TURBO_FP8_PAD_SPLIT") == "1"),
                                ("dsv4s", "PRIMUS_TURBO_DSV4UP_SMALLTILE" in os.environ)) if on]
        rec(stage="det", mode=mode, dense_backends=sorted(backends))
        verdict(f"det [{mode}] variant backends {sorted(backends)}", all(any(w in b for b in backends) for w in want))


# ----------------------------------------------------------------------------------------------- kernel-level gate
DENSE_SETS = {  # (label, M, N, K, role[, dsv4s tile]): GPT-OSS 20B dense GEMMs at MBS 3 x 8192 tokens on the padded
    # path (hidden 2880 -> 3072); FLUX.1 MXFP8 dense GEMMs of one training step (the 18 distinct shapes of the step-1 call
    # census: double-stream blocks at 4096 tokens per stream, single-stream blocks at 8192 tokens)
    "gptoss": [("gptoss qkv fwd", 24576, 5120, 3072, "fwd"), ("gptoss qkv dgrad", 24576, 3072, 5120, "dgrad"),
               ("gptoss qkv wgrad", 5120, 3072, 24576, "wgrad"), ("gptoss proj fwd", 24576, 3072, 4096, "fwd"),
               ("gptoss proj dgrad", 24576, 4096, 3072, "dgrad"), ("gptoss proj wgrad", 3072, 4096, 24576, "wgrad")],
    "flux": [("flux dbl qkv fwd", 4096, 9216, 3072, "fwd"), ("flux dbl proj fwd", 4096, 3072, 3072, "fwd"),
             ("flux dbl mlp0 fwd", 4096, 12288, 3072, "fwd"), ("flux dbl mlp2 fwd", 4096, 3072, 12288, "fwd"),
             ("flux sgl lin1 fwd", 8192, 21504, 3072, "fwd"), ("flux sgl lin2 fwd", 8192, 3072, 15360, "fwd"),
             ("flux dbl qkv dgrad", 4096, 3072, 9216, "dgrad"), ("flux dbl proj dgrad", 4096, 3072, 3072, "dgrad"),
             ("flux dbl mlp0 dgrad", 4096, 3072, 12288, "dgrad"), ("flux dbl mlp2 dgrad", 4096, 12288, 3072, "dgrad"),
             ("flux sgl lin1 dgrad", 8192, 3072, 21504, "dgrad"), ("flux sgl lin2 dgrad", 8192, 15360, 3072, "dgrad"),
             ("flux dbl qkv wgrad", 9216, 3072, 4096, "wgrad"), ("flux dbl proj wgrad", 3072, 3072, 4096, "wgrad"),
             ("flux dbl mlp0 wgrad", 12288, 3072, 4096, "wgrad"), ("flux dbl mlp2 wgrad", 3072, 12288, 4096, "wgrad"),
             ("flux sgl lin1 wgrad", 21504, 3072, 8192, "wgrad"), ("flux sgl lin2 wgrad", 3072, 15360, 8192, "wgrad")],
    "flux5": [("flux lin1 fwd", 8192, 21504, 3072, "fwd"), ("flux lin1 dgrad", 8192, 3072, 21504, "dgrad"),
              ("flux lin1 wgrad", 21504, 3072, 8192, "wgrad"), ("flux mlp0 fwd", 8192, 12288, 3072, "fwd"),
              ("flux mlp2 fwd", 8192, 3072, 12288, "fwd")],  # the first gate's FLUX set (mlp0 / mlp2 at 8192 tokens)
    # dsv4s (PRIMUS_TURBO_DSV4UP_SMALLTILE; not selected by the shipping GPT-OSS / FLUX configs): production shapes
    # assigned to the smaller-tile kernel by this run only (run alone: --sets dsv4s)
    "dsv4s": [("dsv4s gptoss qkv fwd", 24576, 5120, 3072, "fwd", "256x128s3"),
              ("dsv4s gptoss qkv dgrad", 24576, 3072, 5120, "dgrad", "256x128s3"),
              ("dsv4s gptoss qkv wgrad", 5120, 3072, 24576, "wgrad", "256x128s3"),
              ("dsv4s gptoss proj fwd", 24576, 3072, 4096, "fwd", "128x256s3"),
              ("dsv4s gptoss proj dgrad", 24576, 4096, 3072, "dgrad", "128x256s3"),
              ("dsv4s gptoss proj wgrad", 3072, 4096, 24576, "wgrad", "128x256s3"),
              ("dsv4s flux dbl proj fwd", 4096, 3072, 3072, "fwd", "256x128s3"),
              ("dsv4s flux sgl lin1 fwd", 8192, 21504, 3072, "fwd", "128x256s3"),
              ("dsv4s flux sgl lin2 dgrad", 8192, 15360, 3072, "dgrad", "256x128s3")],
}
# split-output epilogue (gemm_nt_split; PRIMUS_TURBO_FP8_PAD_SPLIT=1 / lm_head_fp8, not on in the shipping configs):
# the GPT-OSS padded GEMMs whose output padding lies along one dim, (label, M, N, K, role, axis, true size); columns /
# rows [0, s0) (s0 = 2560, the largest multiple of 512 <= 2880) go to out0, the rest to out1. Zero padding as in
# gemm_fp8_pad (B rows >= 2880 of the qkv GEMMs, A rows >= 2880 of the proj wgrad).
SPLIT_SETS = [("gptoss qkv dgrad split", 24576, 3072, 5120, "dgrad", "n", 2880),
              ("gptoss qkv wgrad split", 5120, 3072, 24576, "wgrad", "n", 2880),
              ("gptoss proj wgrad split", 3072, 4096, 24576, "wgrad", "m", 2880)]


def set_smalltile(spec):
    """PRIMUS_TURBO_DSV4UP_SMALLTILE for this process (before the first dense launch; envs caches its first read)."""
    import primus_turbo.common.envs as envs

    os.environ["PRIMUS_TURBO_DSV4UP_SMALLTILE"] = spec
    getattr(envs, "_cache", {}).pop("PRIMUS_TURBO_DSV4UP_SMALLTILE", None)
    log(f"PRIMUS_TURBO_DSV4UP_SMALLTILE={spec}")
# (label, padded N, padded K, (true N, true K)): GPT-OSS 20B expert GEMMs, 32 experts, top-4 of 24576 tokens; kernel
# shapes of the step census (fc1 fwd T x 5760 K 2944, fc1 dgrad T x 2880 K 5760, fc2 fwd / dgrad T x 2880 K 2944, wgrad
# 5760 x 2880 / 2880 x 2880). moe_pad: the first gate's form (random padding, 2944-wide outputs).
MOE_SETS = {"moe": [("gptoss moe fc1", 5760, 2944, (5760, 2880)), ("gptoss moe fc2", 2944, 2944, (2880, 2880))],
            "moe_pad": [("gptoss moe fc1", 5760, 2944, None), ("gptoss moe fc2", 2944, 2944, None)]}
ARMS = ("plain", "s1", "seed", "hash")
PERF_ONLY = [False, 7, 20]  # --perf-only, rounds, reps


def outlier_scale(n, gen, frac=64, mult=20.0):
    s = torch.ones(n, device="cuda")
    s[torch.randperm(n, generator=gen, device="cuda")[: max(1, n // frac)]] = mult
    return s


def digest(t):
    """order-sensitive 64-bit digest of the bits of t (compared across processes)."""
    x = bits(t).flatten().to(torch.int64)
    i = torch.arange(x.numel(), device=x.device, dtype=torch.int64)
    return int((((x + 0x1F) * 0x2545F4914F6CDD1D) ^ (i * 0x5851F42D4C957F2D)).sum().item())


def corr(u, v):
    u, v = u.double() - u.double().mean(), v.double() - v.double().mean()
    d = (u.pow(2).sum() * v.pow(2).sum()).sqrt()
    return float((u * v).sum() / d) if d > 0 else 0.0


def side_stream(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        r = fn()
    torch.cuda.current_stream().wait_stream(s)
    return r


def timeit(fn, reps):
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
    fn()
    torch.cuda.synchronize()
    ev[0].record()
    for i in range(reps):
        fn()
        ev[i + 1].record()
    torch.cuda.synchronize()
    return sorted(ev[i].elapsed_time(ev[i + 1]) for i in range(reps))[reps // 2] * 1000.0  # us


def perf_arms(fns, rounds=3, reps=10):
    t = {k: [] for k in fns}
    for _ in range(rounds):  # interleaved arms (clock / power drift hits every arm alike)
        for k, f in fns.items():
            t[k].append(timeit(f, reps))
    return {k: sorted(v)[len(v) // 2] for k, v in t.items()}


def balance_stats(sg, coords, dims):
    """sigma bits (0/1, pooled over calls) vs tile coordinates: fraction of -1 tiles, correlations."""
    n = sg.numel()
    out = dict(tiles=n, frac_neg=float(sg.double().mean()), se=math.sqrt(0.25 / n))
    for j, nm in enumerate(dims):
        if coords[:, j].max() > 0:
            out["corr_" + nm] = corr(sg, coords[:, j])
    out["corr_parity"] = corr(sg, coords[:, -2:].sum(1) & 1)
    out["corr_first_tile"] = corr(sg, (coords[:, -2:].sum(1) == 0).long())
    return out


def bias_of(out, idx, ex):
    """mean (out - exact) / rms(exact) on the sampled rows."""
    e = out[idx].double() - ex
    return float(e.mean() / ex.pow(2).mean().sqrt())


def summarize_bias(name, b):
    res = {}
    for arm, v in b.items():
        t = torch.tensor(v, dtype=torch.float64)
        res[arm] = dict(mean=float(t.mean()), se=float(t.std() / math.sqrt(len(t))) if len(t) > 1 else 0.0,
                        mean_abs=float(t.abs().mean()), n=len(t))
    return res


def gate_dense(D, s2, label, M, N, K, role, draws, n_out, repeats, perf, det_only, si):
    gen = torch.Generator(device="cuda").manual_seed(1000 + si)
    bm, bn, cs, kname = dense_geom(D.gk, D.g, M, N, K)
    rows = torch.arange(0, M, max(1, M // 1024), device="cuda")
    b = {k: [] for k in ARMS}
    sgs, coords = [], None
    TM, TN = M // bm, N // bn

    def mk(d):
        A = torch.randn(M, K, device="cuda", generator=gen)
        if d >= draws - n_out:  # last n_out draws: outlier channels / massive rows
            A = A * outlier_scale(K, gen)[None, :] * outlier_scale(M, gen, 256, 10.0)[:, None]
        B = torch.randn(N, K, device="cuda", generator=gen) * 0.02
        return A.to(BF), B.to(BF)

    def exact(a, pa, b_, pb):
        ad = s2._deq(a[rows], s2.unpack_scales(pa, M, K)[rows])
        bd = s2._deq(b_, s2.unpack_scales(pb, N, K))
        return ad @ bd.T

    s1fn = D.s1 if kname.startswith("dsv4s") else D.s1k  # dsv4s: producer-signed Scheme 1 only (host pre-sign)

    def call(arm, a, pa, b_, pb, c=None):
        return (D.plain(a, b_, pa, pb) if arm == "plain" else s1fn(a, b_, pa, pb) if arm == "s1"
                else D.s4(a, b_, pa, pb, arm, role=role, c=c))

    def tile_bias(out, ex):  # per program tile bias (sampled rows), / rms(exact)
        e = (out[rows].double() - ex).reshape(len(rows), TN, bn).mean(2)
        t = torch.zeros(TM, TN, dtype=torch.float64, device="cuda").index_add_(0, rows // bm, e)
        cnt = torch.bincount(rows // bm, minlength=TM).double()[:, None]
        return (t / cnt / ex.pow(2).mean().sqrt())

    if PERF_ONLY[0]:  # dedicated timing run: draw-0 operands, more rounds / reps
        A, B = mk(0)
        a, pa = D.quant(A)
        b_, pb = D.quant(B)
        del A, B
        s2.set_iteration(3000)
        s2.set_dseed(s2.dseed_value(3000))
        p = perf_arms({arm: (lambda arm=arm: call(arm, a, pa, b_, pb)) for arm in ARMS}, PERF_ONLY[1], PERF_ONLY[2])
        rec(stage="gate_perf", mode="perf_only", shape=label, kernel=kname, M=M, N=N, K=K, us=p,
            hash_minus_seed_us=p["hash"] - p["seed"], hash_vs_seed_pct=100.0 * (p["hash"] / p["seed"] - 1),
            seed_vs_plain_pct=100.0 * (p["seed"] / p["plain"] - 1), hash_vs_plain_pct=100.0 * (p["hash"] / p["plain"] - 1))
        log(f"perf {label}: " + " ".join(f"{k} {v:.1f} us" for k, v in p.items()) +
            f"  hash - seed {p['hash'] - p['seed']:+.1f} us ({100.0 * (p['hash'] / p['seed'] - 1):+.2f}%)")
        return
    for d in range(1 if det_only else draws):
        A, B = mk(d)
        a, pa = D.quant(A)
        b_, pb = D.quant(B)
        del A, B
        s2.set_iteration(3000 + d)
        s2.set_dseed(s2.dseed_value(3000 + d))
        outs = {}
        for arm in ARMS:
            if arm == "seed":  # remember the seed launch's call index (repeat it in the same step below)
                D.c += 1
                seed_c = D.c
            outs[arm] = call(arm, a, pa, b_, pb, c=seed_c if arm == "seed" else None)
        sg, el, _ = dense_sigma_ref(s2, D.gk, D.g, a, b_, pa, pb, role)
        ex = None if det_only else exact(a, pa, b_, pb)
        if d == 0:
            # determinism and definition (the first draw), presigned Scheme 1 as the reference
            sp, sn = D.s1(a, b_, pa, pb), D.s1(neg8(a), b_, pa, pb)
            r = dict(stage="gate_det", shape=label, kernel=kname, M=M, N=N, K=K,
                     hash_vs_definition=ndiff(outs["hash"], torch.where(el, negbits(sn), sp)),
                     s1_inkernel_vs_presigned=ndiff(outs["s1"], sp),
                     hash_repeat=ndiff(outs["hash"], call("hash", a, pa, b_, pb)),
                     hash_side_stream=ndiff(outs["hash"], side_stream(lambda: call("hash", a, pa, b_, pb))),
                     hash_copies=ndiff(outs["hash"], call("hash", a.clone(), pa.clone(), b_.clone(), pb.clone())),
                     seed_repeat_next_call=ndiff(outs["seed"], call("seed", a, pa, b_, pb)),
                     seed_repeat_next_step=None, numel=outs["hash"].numel(),
                     digest_hash=digest(outs["hash"]), digest_seed=digest(outs["seed"]), digest_s1=digest(outs["s1"]))
            s2.set_iteration(3001)
            s2.set_dseed(s2.dseed_value(3001))
            r["seed_repeat_next_step"] = ndiff(outs["seed"], call("seed", a, pa, b_, pb, c=seed_c))
            s2.set_iteration(3000)
            s2.set_dseed(s2.dseed_value(3000))
            r["seed_same_call_same_step"] = ndiff(outs["seed"], call("seed", a, pa, b_, pb, c=seed_c))
            # sign pattern vs input changes (hash): fraction of tiles whose sigma flips
            fl = {}
            gn = torch.Generator(device="cuda").manual_seed(77 + si)
            A2, _ = mk(1)
            for nm, (aa, bb) in {
                "new_batch": (A2, None),
                "batch_plus_1pct_noise": ((s2._deq(a, s2.unpack_scales(pa, M, K)).float() *
                                           (1 + 0.01 * torch.randn(M, K, device="cuda", generator=gn))).to(BF), None),
                "weight_update_1e-3": (None, (s2._deq(b_, s2.unpack_scales(pb, N, K)).float() *
                                              (1 + 1e-3 * torch.randn(N, K, device="cuda", generator=gn))).to(BF)),
            }.items():
                a3, pa3 = D.quant(aa) if aa is not None else (a, pa)
                b3, pb3 = D.quant(bb) if bb is not None else (b_, pb)
                sg3, _, _ = dense_sigma_ref(s2, D.gk, D.g, a3, b3, pa3, pb3, role)
                fl[nm] = float((sg3 != sg).double().mean())
                del a3, b3
            del A2
            r["sigma_flip_frac"] = fl
            r["hash_tiles"], r["hash_neg_tiles"] = sg.numel(), int(sg.sum())
            torch.cuda.synchronize()
            rec(**r)
            ok = (r["hash_vs_definition"] == 0 and r["hash_repeat"] == 0 and r["hash_side_stream"] == 0
                  and r["hash_copies"] == 0 and r["seed_same_call_same_step"] == 0)
            verdict(f"gate det {label} ({kname})", ok, "" if ok else json.dumps(r, default=float))
            del sn, sp
            if det_only:
                return
            # worst case: identical inputs every step -> hash sigma fixed; does one GEMM's +- tiles cancel?
            tb_h = tile_bias(outs["hash"], ex)
            sgf = sg.bool()
            wc = dict(stage="gate_worst", shape=label, kernel=kname, tiles=sg.numel(), neg_tiles=int(sg.sum()),
                      plain=bias_of(outs["plain"], rows, ex), s1=bias_of(outs["s1"], rows, ex),
                      hash_per_call=bias_of(outs["hash"], rows, ex),
                      hash_tile_bias_pos=float(tb_h[~sgf].mean()) if (~sgf).any() else None,
                      hash_tile_bias_neg=float(tb_h[sgf].mean()) if sgf.any() else None)
            seed_calls = []
            for rr in range(repeats):  # the step-seeded sign renews every step on the same inputs
                s2.set_iteration(5000 + rr)
                s2.set_dseed(s2.dseed_value(5000 + rr))
                seed_calls.append(bias_of(call("seed", a, pa, b_, pb), rows, ex))
                if rr < 2:
                    assert ndiff(call("hash", a, pa, b_, pb), outs["hash"]) == 0
            wc["seed_per_call_abs_mean"] = float(torch.tensor(seed_calls).abs().mean())
            wc["seed_mean_over_steps"] = float(torch.tensor(seed_calls).mean())
            wc["steps"] = repeats
            wc["hash_mean_over_steps"] = wc["hash_per_call"]  # same sigma every step
            rec(**wc)
        for arm in ARMS:
            b[arm].append(bias_of(outs[arm], rows, ex))
        sgs.append(sg.flatten())
        if coords is None:
            ii = torch.arange(TM, device="cuda").repeat_interleave(TN)
            jj = torch.arange(TN, device="cuda").repeat(TM)
            coords = torch.stack([ii, jj], 1)
        if perf and d == draws - 1:
            p = perf_arms({arm: (lambda arm=arm: call(arm, a, pa, b_, pb)) for arm in ARMS})
            rec(stage="gate_perf", shape=label, kernel=kname, M=M, N=N, K=K, us=p,
                hash_vs_seed_pct=100.0 * (p["hash"] / p["seed"] - 1), seed_vs_s1_pct=100.0 * (p["seed"] / p["s1"] - 1),
                hash_vs_s1_pct=100.0 * (p["hash"] / p["s1"] - 1), hash_vs_plain_pct=100.0 * (p["hash"] / p["plain"] - 1),
                seed_vs_plain_pct=100.0 * (p["seed"] / p["plain"] - 1))
        del outs, ex, a, b_, pa, pb, el
    bs = balance_stats(torch.cat(sgs), coords.repeat(len(sgs), 1), ("tm", "tn"))
    rec(stage="gate_bias", shape=label, kernel=kname, M=M, N=N, K=K, draws=draws, outlier_draws=n_out,
        bias=summarize_bias(label, b), sigma=bs)
    hb, sb, pl = (summarize_bias(label, b)[k] for k in ("hash", "seed", "plain"))
    ok = abs(hb["mean"]) <= max(4 * hb["se"], 0.1 * abs(pl["mean"])) and hb["mean_abs"] <= 2.0 * sb["mean_abs"] + 1e-9
    ok_b = abs(bs["frac_neg"] - 0.5) <= 4 * bs["se"] + 1e-12 and all(
        abs(v) <= 4 / math.sqrt(bs["tiles"]) for k_, v in bs.items() if k_.startswith("corr_"))
    verdict(f"gate bias {label}: hash {hb['mean']:.2e} +- {hb['se']:.1e} (|call| {hb['mean_abs']:.2e}), seed "
            f"{sb['mean']:.2e} (|call| {sb['mean_abs']:.2e}), plain {pl['mean']:.2e}", ok)
    verdict(f"gate sigma balance {label}: frac -1 {bs['frac_neg']:.3f} over {bs['tiles']} tiles", ok_b,
            json.dumps(bs))


def moe_lens(seed, G=32, T=98304):
    """imbalanced expert loads (Dirichlet(2)-like: Gamma(2) = sum of two exponentials), total T routed tokens."""
    g = torch.Generator().manual_seed(seed)
    p = -(torch.rand(G, generator=g) * torch.rand(G, generator=g)).log()
    lens = (p / p.sum() * T).floor().long()
    lens[0] += T - int(lens.sum())
    return [int(x) for x in lens]


def gate_moe(Gp, s2, label, N, K, real, draws, n_out, repeats, perf, det_only, si):
    lens = moe_lens(500 + si)
    b = {(gt, arm): [] for gt in ("fwd", "dgrad", "wgrad") for arm in ARMS}
    sgs = {gt: [] for gt in ("fwd", "dgrad", "wgrad")}
    coords = {}
    if PERF_ONLY[0]:
        o = Gp.operands(lens, N, K, 7000 + 100 * si, wscale=0.02, real=real)
        s2.set_iteration(3000)
        s2.set_dseed(s2.dseed_value(3000))
        for gt in ("fwd", "dgrad", "wgrad"):
            def callp(arm, gt=gt):
                c = None
                if arm == "seed":
                    Gp.c = getattr(Gp, "c", 7000) + 1
                    c = Gp.c
                return Gp.run(o, gt, arm, c=c)

            def callpf0(gt=gt):  # variable-K hash with the key words loaded at the tile (HASH_PF 0, as 9423566a)
                GK.HASH_PF = 0
                try:
                    return Gp.run(o, gt, "hash")
                finally:
                    GK.HASH_PF = 1

            arms = ("plain", "seed", "hash")  # the in-kernel Scheme 1 control spills on variable-K (LHS-side signs)
            fns = {arm: (lambda arm=arm: callp(arm)) for arm in arms}
            if gt == "wgrad":
                fns["hash_pf0"] = callpf0
            p = perf_arms(fns, PERF_ONLY[1], max(3, PERF_ONLY[2] // 2))
            kname = "variable_k" if gt == "wgrad" else "persistent"
            rec(stage="gate_perf", mode="perf_only", shape=f"{label} {gt}", kernel=kname, us=p,
                hash_minus_seed_us=p["hash"] - p["seed"], hash_vs_seed_pct=100.0 * (p["hash"] / p["seed"] - 1),
                seed_vs_plain_pct=100.0 * (p["seed"] / p["plain"] - 1),
                hash_vs_plain_pct=100.0 * (p["hash"] / p["plain"] - 1))
            log(f"perf {label} {gt}: " + " ".join(f"{k} {v:.1f} us" for k, v in p.items()) +
                f"  hash - seed {p['hash'] - p['seed']:+.1f} us ({100.0 * (p['hash'] / p['seed'] - 1):+.2f}%)" +
                f"  hash vs plain {100.0 * (p['hash'] / p['plain'] - 1):+.2f}%")
        return
    for d in range(1 if det_only else draws):
        o = Gp.operands(lens, N, K, 7000 + 100 * si + d, wscale=0.02, outlier=d >= draws - n_out, real=real)
        s2.set_iteration(3000 + d)
        s2.set_dseed(s2.dseed_value(3000 + d))
        for gt in ("fwd", "dgrad", "wgrad"):
            def call(arm, A=None, c=None, gt=gt):
                if arm == "seed" and c is None:  # the step-seeded sign: a new call index per launch (as in training)
                    Gp.c = getattr(Gp, "c", 7000) + 1
                    c = Gp.c
                return Gp.run(o, gt, arm, c=c, A=A)

            outs = {arm: call(arm) for arm in ARMS}
            want = d == 0
            if gt == "wgrad":
                el, sg = Gp.vark_sigma_ref(o, want_el=want)
            else:
                el, sg = Gp.pers_sigma_ref(o, gt, gt, want_el=want)
            if gt not in coords:
                coords[gt] = Gp.last_coords
            kname = "variable_k" if gt == "wgrad" else "persistent"
            ex = None if det_only else Gp.exact(o, gt)
            if d == 0:
                A = o["gq"][2] if gt == "wgrad" else (o["xq"][0] if gt == "fwd" else o["gq"][0])
                sn = call("s1", A=neg8(A))
                Gp.c = getattr(Gp, "c", 7000) + 1
                c0 = Gp.c
                o_seed = call("seed", c=c0)
                oc = {k: (tuple(t.clone() if torch.is_tensor(t) else t for t in v) if isinstance(v, (tuple, list))
                          else v.clone() if torch.is_tensor(v) else v) for k, v in o.items()}  # copies, other addresses
                r = dict(stage="gate_det", shape=f"{label} {gt}", kernel=kname, lens_minmax=[min(lens), max(lens)],
                         hash_vs_definition=ndiff(outs["hash"], torch.where(el, negbits(sn), outs["s1"])),
                         hash_repeat=ndiff(outs["hash"], call("hash")),
                         hash_side_stream=ndiff(outs["hash"], side_stream(lambda: call("hash"))),
                         hash_copies=ndiff(outs["hash"], Gp.run(oc, gt, "hash")),
                         seed_repeat_next_call=ndiff(o_seed, call("seed")),
                         seed_same_call_same_step=ndiff(o_seed, call("seed", c=c0)),
                         numel=outs["hash"].numel(), digest_hash=digest(outs["hash"]), digest_s1=digest(outs["s1"]),
                         hash_tiles=sg.numel(), hash_neg_tiles=int(sg.sum()))
                torch.cuda.synchronize()
                rec(**r)
                ok = (r["hash_vs_definition"] == 0 and r["hash_repeat"] == 0 and r["hash_side_stream"] == 0
                      and r["hash_copies"] == 0 and r["seed_same_call_same_step"] == 0)
                verdict(f"gate det {label} {gt} ({kname})", ok, "" if ok else json.dumps(r, default=float))
                del sn, el, o_seed, oc
                if not det_only:
                    seed_calls = []
                    for rr in range(repeats):
                        s2.set_iteration(5000 + rr)
                        s2.set_dseed(s2.dseed_value(5000 + rr))
                        seed_calls.append(moe_bias(call("seed"), gt, ex))
                    s2.set_iteration(3000 + d)
                    s2.set_dseed(s2.dseed_value(3000 + d))
                    rec(stage="gate_worst", shape=f"{label} {gt}", kernel=kname, tiles=sg.numel(),
                        neg_tiles=int(sg.sum()), plain=moe_bias(outs["plain"], gt, ex), s1=moe_bias(outs["s1"], gt, ex),
                        hash_per_call=moe_bias(outs["hash"], gt, ex),
                        seed_per_call_abs_mean=float(torch.tensor(seed_calls).abs().mean()),
                        seed_mean_over_steps=float(torch.tensor(seed_calls).mean()), steps=repeats)
            if det_only:
                continue
            for arm in ARMS:
                b[(gt, arm)].append(moe_bias(outs[arm], gt, ex))
            sgs[gt].append(sg)
            if perf and d == draws - 1:
                p = perf_arms({arm: (lambda arm=arm: call(arm)) for arm in ARMS}, rounds=3, reps=5)
                rec(stage="gate_perf", shape=f"{label} {gt}", kernel=kname, us=p,
                    hash_vs_seed_pct=100.0 * (p["hash"] / p["seed"] - 1),
                    seed_vs_s1_pct=100.0 * (p["seed"] / p["s1"] - 1), hash_vs_s1_pct=100.0 * (p["hash"] / p["s1"] - 1))
            del outs, ex
        del o
    if det_only:
        return
    for gt in ("fwd", "dgrad", "wgrad"):
        bb = {arm: b[(gt, arm)] for arm in ARMS}
        bs = balance_stats(torch.cat(sgs[gt]), coords[gt].repeat(len(sgs[gt]), 1), ("g", "tm", "tn"))
        sm = summarize_bias(label, bb)
        rec(stage="gate_bias", shape=f"{label} {gt}", draws=draws, outlier_draws=n_out, bias=sm, sigma=bs)
        hb, sb, pl = sm["hash"], sm["seed"], sm["plain"]
        ok = abs(hb["mean"]) <= max(4 * hb["se"], 0.1 * abs(pl["mean"])) and hb["mean_abs"] <= 2.0 * sb["mean_abs"] + 1e-9
        ok_b = abs(bs["frac_neg"] - 0.5) <= 4 * bs["se"] + 1e-12 and all(
            abs(v) <= 4 / math.sqrt(bs["tiles"]) for k_, v in bs.items() if k_.startswith("corr_"))
        verdict(f"gate bias {label} {gt}: hash {hb['mean']:.2e} +- {hb['se']:.1e} (|call| {hb['mean_abs']:.2e}), "
                f"seed {sb['mean']:.2e} (|call| {sb['mean_abs']:.2e}), plain {pl['mean']:.2e}", ok)
        verdict(f"gate sigma balance {label} {gt}: frac -1 {bs['frac_neg']:.3f} over {bs['tiles']} tiles", ok_b,
                json.dumps(bs))


def moe_bias(out, gt, ex):
    if gt == "wgrad":
        e = torch.cat([(out[gi][r].double() - x).flatten() for gi, r, x in ex])
        xx = torch.cat([x.flatten() for _, _, x in ex])
        return float(e.mean() / xx.pow(2).mean().sqrt())
    idx, x = ex
    return bias_of(out, idx, x)


def stage_split(args):
    """split-output epilogue (_gemm_nt_split_raw: dsv4up_gemm_split, or dsv4s_gemm_split with --split-tile) and the
    beta-1 accumulate epilogues under the hash sign, on SPLIT_SETS: each output == the unsplit GEMM restricted to it
    (plain, seed at the same call, hash), unsplit hash == the Scheme 4 definition, split hash repeat (the recompute
    pattern) / side stream / input copies, accumulate mode 1 (and mode 2 on dsv4up) unsplit and split == the
    unfused reference (product, then acc_add_), kernel time per arm."""
    from primus_turbo.pytorch.ops import scheme2 as s2

    assert s2.SCHEME == "" and s2.GRAN == "tile", (s2.SCHEME, s2.GRAN)
    tile = args.split_tile
    if tile:
        set_smalltile(",".join(f"{x[1]}x{x[2]}x{x[3]}{acc}:{tile}" for x in SPLIT_SETS for acc in ("", "a")))
    D = Dense()
    g = D.g
    gen = torch.Generator(device="cuda").manual_seed(2024)
    for si, (label, M, N, K, role, axis, size) in enumerate(SPLIT_SETS):
        log(f"split {label}")
        s0 = size // 512 * 512
        A = torch.randn(M, K, device="cuda", generator=gen)
        B = torch.randn(N, K, device="cuda", generator=gen) * 0.02
        if axis == "n":
            B[size:] = 0
        else:
            A[size:] = 0
        a, pa = D.quant(A.to(BF))
        b_, pb = D.quant(B.to(BF))
        del A, B
        kname = dense_geom(D.gk, g, M, N, K)[3]
        if tile and kname != "dsv4s_" + tile:
            raise SystemExit(f"{label}: launches {kname}, expected dsv4s_{tile}")
        s2.set_iteration(3000)
        s2.set_dseed(s2.dseed_value(3000))

        def nbf(arm, c):
            return None if arm == "plain" else s2.dense_nb(c, K, 0, True, ts=True, dev=a.device, sign=arm, role=role)

        def launch(fn, nb):
            s2.CNEG_NOW = nb is not None
            try:
                with s2.raw():
                    return fn(nb)
            finally:
                s2.CNEG_NOW = False

        def full(arm, c=0, C=None, mode=1, odt=BF, ops=None):
            a_, pa_, b2, pb2 = ops or (a, pa, b_, pb)
            out = None if C is None else C.clone()
            acc = False if C is None else (2 if mode == 2 else True)
            return launch(lambda nb: g._gemm_nt_raw(a_, b2, pa_, pb2, odt, out=out, accumulate=acc, nb=nb), nbf(arm, c))

        def parts(t):
            return (t[:, :s0], t[:, s0:]) if axis == "n" else (t[:s0], t[s0:])

        def split(arm, c=0, C=None, mode=1, ops=None):
            """as gemm_fp8_pad._gemm_into: out0 = the first s0 columns / rows of the destination (row stride = the true
            size), out1 = a separate tail buffer (the padded remainder)."""
            a_, pa_, b2, pb2 = ops or (a, pa, b_, pb)
            if axis == "n":
                dst = torch.empty((M, size), dtype=BF, device="cuda") if C is None else C[:, :size].clone()
                o0 = dst[:, :s0]
                o1 = torch.empty((M, N - s0), dtype=BF, device="cuda") if C is None else C[:, s0:].clone()
            else:
                dst = torch.empty((size, N), dtype=BF, device="cuda") if C is None else C[:size].clone()
                o0 = dst[:s0]
                o1 = torch.empty((M - s0, N), dtype=BF, device="cuda") if C is None else C[s0:].clone()
            acc = False if C is None else (2 if mode == 2 else True)
            launch(lambda nb: g._gemm_nt_split_raw(a_, b2, pa_, pb2, o0, o1, axis, accumulate=acc, nb=nb), nbf(arm, c))
            return o0, o1

        def nd2(x, y):
            d = [ndiff(x[0], y[0]), ndiff(x[1], y[1])]
            return -1 if -1 in d else sum(d)

        r = dict(stage="split", shape=label, kernel=kname + "_split", M=M, N=N, K=K, axis=axis, s0=s0, true_size=size)
        f = {arm: full(arm, 9001) for arm in ("plain", "seed", "hash")}
        for arm in ("plain", "seed", "hash"):
            r[f"{arm}_split_vs_unsplit"] = nd2(split(arm, 9001), parts(f[arm]))
        sp, sn = D.s1(a, b_, pa, pb), D.s1(neg8(a), b_, pa, pb)
        sg, el, _ = dense_sigma_ref(s2, D.gk, g, a, b_, pa, pb, role)
        r["hash_unsplit_vs_definition"] = ndiff(f["hash"], torch.where(el, negbits(sn), sp))
        r["hash_tiles"], r["hash_neg_tiles"] = sg.numel(), int(sg.sum())
        del sp, sn, el
        hs = split("hash", 9002)
        r["hash_split_repeat"] = nd2(split("hash", 9003), hs)
        r["hash_split_side_stream"] = nd2(side_stream(lambda: split("hash", 9004)), hs)
        r["hash_split_copies"] = nd2(split("hash", 9005, ops=(a.clone(), pa.clone(), b_.clone(), pb.clone())), hs)
        r["seed_split_next_call"] = nd2(split("seed", 9006), split("seed", 9001))
        C0 = (torch.randn(M, N, device="cuda", generator=gen) * 0.1).to(BF)
        modes = (1,) if kname.startswith("dsv4s") else (1, 2)  # dsv4s has no accumulate=2 epilogue
        for mode in modes:
            try:
                prod = full("hash", 9001, odt=torch.float32 if mode == 1 else BF)
                ref = s2.acc_add_(C0.clone(), prod, mode)
                r[f"acc{mode}_hash_unsplit_vs_reference"] = ndiff(full("hash", 9001, C=C0, mode=mode), ref)
                r[f"acc{mode}_hash_split_vs_reference"] = nd2(split("hash", 9001, C=C0, mode=mode), parts(ref))
                del prod, ref
            except Exception as e:  # noqa: BLE001  (recorded as a FAIL, the other checks go on)
                r[f"acc{mode}_error"] = f"{type(e).__name__}: {e}"[:300]
        torch.cuda.synchronize()
        if not args.no_perf:
            p = perf_arms({"plain": lambda: split("plain"), "seed": lambda: split("seed", 9001),
                           "hash": lambda: split("hash"), "hash_unsplit": lambda: full("hash")},
                          args.perf_rounds, args.perf_reps)
            r["us"] = p
            r["hash_vs_seed_pct"] = 100.0 * (p["hash"] / p["seed"] - 1)
            r["hash_vs_plain_pct"] = 100.0 * (p["hash"] / p["plain"] - 1)
            r["seed_vs_plain_pct"] = 100.0 * (p["seed"] / p["plain"] - 1)
        rec(**r)
        keys = [k for k in r if k.endswith(("_vs_unsplit", "_vs_definition", "_repeat", "_side_stream", "_copies",
                                             "_vs_reference"))]
        ok = all(r[k] == 0 for k in keys) and not any(k.endswith("_error") for k in r) and r["seed_split_next_call"] > 0
        verdict(f"split {label} ({kname}_split)", ok, "" if ok else json.dumps(r, default=float))
        del a, b_, pa, pb, f, hs, C0
        torch.cuda.empty_cache()


def stage_gate(args):
    from primus_turbo.pytorch.ops import scheme2 as s2

    assert s2.SCHEME == "" and s2.GRAN == "tile", (s2.SCHEME, s2.GRAN)
    sets = args.sets.split(",")
    if "dsv4s" in sets:
        if sets != ["dsv4s"]:
            raise SystemExit("--sets dsv4s runs alone (it assigns production shapes to dsv4s for the whole process)")
        set_smalltile(",".join(f"{x[1]}x{x[2]}x{x[3]}:{x[5]}" for x in DENSE_SETS["dsv4s"]))
    D = Dense()
    if args.warm:  # unrelated GEMMs first (cross-process check: other call counter, allocator state)
        for _ in range(args.warm):
            a, pa = D.quant(torch.randn(1024, 2048, device="cuda").to(BF))
            D.s4(a, a, pa, pa, "seed")
            D.s4(a, a, pa, pa, "hash")
        del a, pa
    jobs = []
    for nm in sets:
        if nm in DENSE_SETS:
            jobs += [("dense", x) for x in DENSE_SETS[nm]]
        elif nm in MOE_SETS:
            jobs += [("moe", x) for x in MOE_SETS[nm]]
        else:
            raise SystemExit(f"unknown set {nm}")
    order = list(enumerate(jobs))
    if args.order == "rev":
        order = order[::-1]
    Gp = None
    for si, (kind, x) in order:
        log(f"gate {kind} {x[0]}")
        if kind == "dense":
            label, M, N, K, role = x[:5]
            if len(x) > 5:
                kn = dense_geom(D.gk, D.g, M, N, K)[3]
                if kn != "dsv4s_" + x[5]:
                    raise SystemExit(f"{label}: launches {kn}, expected dsv4s_{x[5]}")
            gate_dense(D, s2, label, M, N, K, role, args.draws, args.outlier_draws, args.repeats, not args.no_perf,
                       args.det_only, si)
        else:
            Gp = Gp or Grouped()
            label, N, K, real = x
            gate_moe(Gp, s2, label, N, K, real, max(2, args.draws // 2), max(1, args.outlier_draws // 2), args.repeats,
                     not args.no_perf, args.det_only, si)
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "det", "gate", "pf", "split"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sets", default="gptoss,flux,moe", help="gate: gptoss,flux,moe")
    ap.add_argument("--draws", type=int, default=12, help="gate: random operand draws per dense shape (MoE: half)")
    ap.add_argument("--outlier-draws", type=int, default=4, help="gate: of which with outlier channels / rows")
    ap.add_argument("--repeats", type=int, default=8, help="gate: steps on identical inputs (worst case)")
    ap.add_argument("--no-perf", action="store_true")
    ap.add_argument("--det-only", action="store_true", help="gate: first draw only (cross-process digests)")
    ap.add_argument("--order", default="fwd", choices=["fwd", "rev"])
    ap.add_argument("--warm", type=int, default=0, help="gate: unrelated Scheme 4 GEMMs before the shapes")
    ap.add_argument("--perf-only", action="store_true", help="gate: kernel time per arm only (draw-0 operands)")
    ap.add_argument("--perf-rounds", type=int, default=7)
    ap.add_argument("--perf-reps", type=int, default=20)
    ap.add_argument("--split-tile", default="", help="split: run SPLIT_SETS on this dsv4s tile (default dsv4up)")
    args = ap.parse_args()
    PERF_ONLY[:] = [args.perf_only, args.perf_rounds, args.perf_reps]
    torch.backends.cuda.matmul.allow_tf32 = False
    log(f"stage {args.stage} on {torch.cuda.get_device_name()} ({os.environ.get('HIP_VISIBLE_DEVICES')}); "
        f"S4_SIGN={os.environ.get('PRIMUS_TURBO_S4_SIGN', '(unset)')} NUMBUG_SCHEME={os.environ.get('NUMBUG_SCHEME', '')} "
        f"args={vars(args)}")
    if args.stage == "gate":
        stage_gate(args)
    elif args.stage == "split":
        stage_split(args)
    else:
        dict(smoke=stage_smoke, det=stage_det, pf=stage_pf)[args.stage](args.quick)
    log(f"DONE stage {args.stage}: {'FAIL ' + str(FAILS) if FAILS else 'PASS'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
