###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""gfx1250 check of the Scheme 4 content-hash signs of the FP8 attention kernels (GPT-OSS sink attention, full and
window; FLUX attention), forward + backward, against the step-seeded call word. Not a pytest file; one process per
stage, NUMBUG_SCHEME unset (the arms are switched in-process: fa.SCH / S4_HASH / S4_TILE).

  python3 gpu_check_s4_hash_attn.py --stage smoke                  tiny shapes (the new kernels' first run)
  python3 gpu_check_s4_hash_attn.py --stage gate [--cases gptoss_full,gptoss_win,flux] [--draws 8]
         [--det-only --order rev --warm 3] [--no-perf] [--perf-only] [--worst-only --worst-steps 8]

Arms: plain (no signs), seed (Scheme 4, step-seeded call word), hashcall (Scheme 4, one content word per call,
PRIMUS_TURBO_S4_ATTN_KEY=call, the default hash mode), hashtile (Scheme 4, a content word per program tile,
PRIMUS_TURBO_S4_ATTN_KEY=tile).
  definition  hashtile: every output tile equals the tile of the run with every sigma forced to the tile's sigma
              (+1 / -1), sigma from the host replica of the tile words (fp8_attn_signs.tile_word_ref); FLUX: the
              stored Q K^T words == the replica
  det         repeat from a cloned state, the next call (continuing state), a side stream, input copies; digests
              (compared across two processes: --det-only --order rev --warm 3)
  bias        mean (out - ref) / rms(ref) and rms(out - ref) / rms(ref) of O, dQ, dK, dV, dsink vs an FP64 reference
              on the same bf16 inputs (GPT-OSS: kv heads 0-1 of every batch; FLUX: batches 0-3), --draws draws
  balance     per kernel and product: fraction of -1 tiles, correlation with the tile coordinates and lag-1 within
              a head; the per-call word over many words (tiles sharing one word: pooled lag correlations)
  worst       identical inputs every step (--worst-only): the hash arms' one-call bias vs the seed arm per call and
              over --worst-steps steps
  perf        forward / backward time per arm (CUDA graphs, arms interleaved per round, median), us and % vs seed
Prints one `record {json}` per result and PASS / FAIL lines; exits 1 on any FAIL.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

M32 = 0xFFFFFFFF
INTS = {1: torch.uint8, 2: torch.int16, 4: torch.int32}
FAILS = []
T0 = time.time()
ARMS = ("plain", "seed", "hashcall", "hashtile")
NAMES_G = ("o", "lse", "dq", "dk", "dv", "dsink")
NAMES_F = ("o", "lse", "dq", "dk", "dv")
CASES = {  # name: (model, B, S, H, HK, D, window)
    "gptoss_full": ("gptoss", 3, 8192, 64, 8, 64, -1),
    "gptoss_win": ("gptoss", 3, 8192, 64, 8, 64, 127),
    "flux": ("flux", 16, 512, 24, 24, 128, -1),
}
SMOKE = {
    "gptoss_full": ("gptoss", 1, 512, 8, 1, 64, -1),
    "gptoss_win": ("gptoss", 1, 512, 8, 1, 64, 128),
    "flux": ("flux", 2, 256, 8, 8, 128, -1),
}
s2 = sg = fa = fl = None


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


def fmix(x):
    return s2._fmix_t(x)


_W = {}


def digest(outs, names):
    """order-independent fingerprint (sums mod 2^64 of the bits times 2 pseudo-random weights) of every output."""
    acc = []
    for n in names:
        x = bits(outs[n]).reshape(-1).to(torch.int64)
        w = _W.get(x.numel())
        if w is None:
            i = torch.arange(x.numel(), device=x.device, dtype=torch.int64)
            w = _W[x.numel()] = (fmix(i ^ 0x2545F491) | 1, fmix(i ^ 0x6A09E667) | 1)
        acc += [int((x * w[0]).sum().item()) & ((1 << 64) - 1), int((x * w[1]).sum().item()) & ((1 << 64) - 1)]
    return "%016x" % (hash(tuple(acc)) & ((1 << 64) - 1)) + "-" + "%08x" % (sum(acc) & M32)


# ------------------------------------------------------------------ arms, calls
def set_arm(arm):
    sch = 0 if arm == "plain" else 4
    fa.SCH = sch
    for m in (fa, fl):
        m.S4_HASH = arm in ("hashcall", "hashtile")
        m.S4_TILE = arm == "hashtile"
    return sch


class GState:
    def __init__(self, layer):
        self.st = fa.Fp8AttnState(layer=layer)

    def clone(self):
        st = self.st
        c = GState.__new__(GState)
        n = fa.Fp8AttnState(layer=st.seed.layer)
        n.deq = st.deq.clone()
        n.seed.ctr, n.seed.word = st.seed.ctr.clone(), st.seed.word.clone()
        n.q_init, n.do_init, n.kv_init = st.q_init, st.do_init, st.kv_init
        c.st = n
        return c


class FState:
    def __init__(self, layer):
        self.cs = sg.CallSeed(layer)
        self.cs.ensure(torch.device("cuda", torch.cuda.current_device()))

    def clone(self):
        c = FState.__new__(FState)
        c.cs = sg.CallSeed(self.cs.layer)
        c.cs.ctr, c.cs.word = self.cs.ctr.clone(), self.cs.word.clone()
        return c


def g_fwd(X, st, win, fs=0):
    q, k, v, do, sink = X
    fa.DBG_FS = fs
    o, lse, q8, k8, v8, sc, _ = fa.fp8_attn_fwd(q, k, v, sink, q.shape[-1] ** -0.5, (win, 0), st.st)
    fa.DBG_FS = 0
    return dict(o=o, lse=lse, q8=q8, k8=k8, v8=v8, sc=sc)


def g_bwd(X, r, st, win, fs=0):
    q, k, v, do, sink = X
    fa.DBG_FS = fs
    scb = r["sc"].clone()   # the backward writes dO's dequant scale into SC[3]
    dq, dk, dv, dsink = fa.fp8_attn_bwd(do, r["q8"], r["k8"], r["v8"], r["o"], r["lse"], scb, sink,
                                        q.shape[-1] ** -0.5, (win, 0), st.st)
    fa.DBG_FS = 0
    return dict(dq=dq, dk=dk, dv=dv, dsink=dsink, scb=scb)


def f_fwd(X, st, sch, fs=0):
    q, k, v, do = X
    word = st.cs.next(q.device) if (sch == 4 and not fl.S4_HASH) else None
    o, lse, ctx = fl.flux_attn_fp8_fwd(q, k, v, q.shape[-1] ** -0.5, word=word, scheme=sch, fs=fs)
    return dict(o=o, lse=lse, ctx=ctx)


def f_bwd(X, r, st, sch, fs=0):
    q, k, v, do = X
    dq, dk, dv = fl.flux_attn_fp8_bwd(do, r["o"], r["lse"], r["ctx"], q.shape[-1] ** -0.5, scheme=sch, fs=fs)
    return dict(dq=dq, dk=dk, dv=dv)


def call(case, X, st, arm):
    """one forward + backward of the arm (the state advances)."""
    model, win = case[0], case[6]
    sch = set_arm(arm)
    if model == "gptoss":
        r = g_fwd(X, st, win)
        r.update(g_bwd(X, r, st, win))
    else:
        r = f_fwd(X, st, sch)
        r.update(f_bwd(X, r, st, sch))
    return r


def new_state(case, layer=3):
    return GState(layer) if case[0] == "gptoss" else FState(layer)


def inputs(case, seed):
    model, B, S, H, HK, D, win = case
    g = torch.Generator(device="cuda").manual_seed(seed)
    if model == "gptoss":   # sbhd storage, as Megatron hands it over (bench_e5_attn.py)
        def t(h, sc):
            return (torch.randn((S, B, h, D), device="cuda", generator=g) * sc).bfloat16().permute(1, 0, 2, 3)
        q, k, v, do = t(H, 2.0), t(HK, 2.0), t(HK, 1.0), t(H, 0.1)
        sink = (torch.randn((H,), device="cuda", generator=g) * 0.5).float()
        return (q, k, v, do, sink)
    q, k, v = (torch.randn((B, S, H, D), device="cuda", generator=g).bfloat16() for _ in range(3))
    do = (torch.randn((B, S, H, D), device="cuda", generator=g) * 1e-2).bfloat16()
    return (q, k, v, do)


def names(case):
    return NAMES_G if case[0] == "gptoss" else NAMES_F


# ------------------------------------------------------------------ host replica of the tile signs
def _rows(x, b, r, h):
    """int32 words (i L / 4) / 4, i = 0..3, of rows x[b, r, h] (int64 index tensors) -> [T, 4] int64 (uint32 bits)."""
    rows = x[b, r, h].contiguous()
    w = rows.view(torch.uint8).reshape(rows.shape[0], -1)
    L = w.shape[1]
    w32 = w.view(torch.int32)
    idx = torch.tensor([(i * L // 4) // 4 for i in range(4)], device=x.device)
    return w32[:, idx].to(torch.int64) & M32


def tile_words(key, ops):
    """vectorized _tile_word: ops = list of [T, 4] word tensors in fold order."""
    h = torch.full_like(ops[0][:, 0], key & M32)
    for w in ops:
        for i in range(4):
            h = fmix(h ^ w[:, i])
    return h


def sigma(words, salt, tkey):
    """+1 / -1 (int64) of the kernels' _rsign(_pseedw(word, salt), tkey); words: int64 uint32 bits (or one int)."""
    w = words if torch.is_tensor(words) else torch.full_like(tkey, words & M32)
    ps = fmix(fmix(w & M32) ^ salt)
    return 1 - 2 * (fmix(ps ^ fmix(tkey & M32)) & 1)


def tile_map(case, which, geo):
    """tiles of a kernel: dict(b, h (query-side head), hk, r0 (first row), tkey, rows, heads) (int64 tensors);
    rows / heads: the output rows / query heads of the tile (for the output masks)."""
    model, B, S, H, HK, D, win = case
    dev = "cuda"
    G = H // HK
    if model == "gptoss":
        if which == "fwd" and geo["kernel"] == "_s4_fwd_kernel":   # per head, BLOCK_M rows
            bm = geo["rows"]
            nmb = S // bm
            b, h, m = torch.meshgrid(torch.arange(B), torch.arange(H), torch.arange(nmb), indexing="ij")
            b, h, m = (x.reshape(-1).to(dev) for x in (b, h, m))
            return dict(b=b, h=h, hk=h // G, r0=m * bm, tkey=(b * H + h) * nmb + m, nrow=bm, per_head=True)
        br = geo["rows"]   # GQA-packed: BR rows x the G heads of kv head hk
        n = S // br
        b, hk, m = torch.meshgrid(torch.arange(B), torch.arange(HK), torch.arange(n), indexing="ij")
        b, hk, m = (x.reshape(-1).to(dev) for x in (b, hk, m))
        return dict(b=b, h=hk * G, hk=hk, r0=m * br, tkey=(b * HK + hk) * n + m, nrow=br, per_head=False)
    bm = geo["rows"]
    n = S // bm
    bh, m = torch.meshgrid(torch.arange(B * H), torch.arange(n), indexing="ij")
    bh, m = (x.reshape(-1).to(dev) for x in (bh, m))
    return dict(b=bh // H, h=bh % H, hk=bh % H, r0=m * bm, tkey=bh * n + m, nrow=bm, per_head=True)


def kernel_tiles(case):
    """{kernel: (tile map, products, operands)} of the call's launch geometry (fa.LAST / fl.CFG)."""
    model = case[0]
    if model == "gptoss":
        f, bw = fa.LAST["fwd"], fa.LAST["bwd"]
        return {
            "fwd": (tile_map(case, "fwd", dict(kernel=f["kernel"], rows=f["rows"])), ("PV", "QKF"), ("q", "k8", "v8")),
            "dkdv": (tile_map(case, "dkdv", dict(rows=bw["dkdv"][1])), ("DKV", "DPB", "QKB"),
                     ("q8", "k8", "v8", "do8")),
            "dq": (tile_map(case, "dq", dict(rows=bw["dq"][0])), ("DQ", "QKQ"), ("q8", "k8", "v8", "do8")),
        }
    return {
        "fwd": (tile_map(case, "fwd", dict(rows=fl.CFG["fwd"][0])), ("PV", "QKF"), ("q8", "k8", "v8")),
        "dkdv": (tile_map(case, "dkdv", dict(rows=fl.CFG["dkdv"][1])), ("DKV", "DPB"), ("q8", "k8", "v8", "do8")),
        "dq": (tile_map(case, "dq", dict(rows=fl.CFG["dq"][0])), ("DQ",), ("q8", "k8", "v8", "do8")),
    }


def tile_sigmas(case, cap, arm, word):
    """{kernel: (tile map, {product: sigma [T]})} of one call: hashtile from the replica of the per-tile words
    (cap: the call's operands), else from the call word."""
    out = {}
    for kn, (tm, prods, ops) in kernel_tiles(case).items():
        if arm == "hashtile":
            tw = tile_words(sg.attn_base_key(),
                            [_rows(cap[o], tm["b"], tm["r0"], tm["hk"] if o in ("k8", "v8") else tm["h"])
                             for o in ops])
        else:
            tw = word
        # (FLUX Q K^T: the 128-row block word = the forward tile word at BLOCK_M 128, same tile key)
        out[kn] = (tm, {p: sigma(tw, sg.SALTS[p], tm["tkey"]) for p in prods}, tw)
    return out


def tile_mask(case, tm, sel, kind):
    """output mask [B, S, H or HK] of the tiles sel (bool [T]); kind q: query-side output, k: key-side (kv head)."""
    model, B, S, H, HK, D, win = case
    nh = HK if (kind == "k" and model == "gptoss") else H
    m = torch.zeros((B, S, nh), dtype=torch.bool, device="cuda")
    b, r0, n = tm["b"][sel], tm["r0"][sel], tm["nrow"]
    hh = tm["hk"][sel] if (kind == "k" and model == "gptoss") else tm["h"][sel]
    G = H // HK
    for j in range(n):
        if tm["per_head"] or kind == "k":
            m[b, r0 + j, hh] = True
        else:
            for g in range(G):
                m[b, r0 + j, hh + g] = True
    return m


# ------------------------------------------------------------------ definition (hashtile)
def check_definition(case, X, tag):
    """hashtile: outputs == the forced-sigma runs on the tiles whose product sigmas agree (replica)."""
    model, B, S, H, HK, D, win = case
    set_arm("hashtile")
    st0 = new_state(case)
    call(case, X, st0, "hashtile")   # steady delayed scales
    sch = 4
    if model == "gptoss":
        fwd = {}
        caps = {}
        for fs in (0, 1, 2):
            st = st0.clone()
            fa.CAP = {}
            fwd[fs] = g_fwd(X, st, win, fs)
            caps[fs] = dict(fa.CAP)
            fa.CAP = None
        cap = dict(caps[0], q=X[0])
        bw = {}
        for fs in (0, 1, 2):
            fa.CAP = {}
            bw[fs] = g_bwd(X, fwd[0], st0.clone(), win, fs)
            if fs == 0:
                cap["do8"] = fa.CAP["do8"]
            fa.CAP = None
        torch.cuda.synchronize()
        ts = tile_sigmas(case, cap, "hashtile", None)
        checks = [("fwd", ("PV", "QKF"), "o", "q", fwd), ("dkdv", ("DKV", "QKB"), "dv", "k", bw),
                  ("dkdv", ("DKV", "DPB", "QKB"), "dk", "k", bw), ("dq", ("DQ", "QKQ"), "dq", "q", bw)]
        fsv = {1: 1, 2: 2}
    else:
        fwd = {}
        fl.CAP = {}
        fwd[0] = f_fwd(X, st0.clone(), sch, 0)
        cap = dict(fl.CAP)
        fl.CAP = None
        for fs in (5, 10):   # PV forced, Q K^T from its hash word (c = 0) in every run
            fwd[fs] = f_fwd(X, st0.clone(), sch, fs)
        bw = {}
        for fs in (0, 5, 10):
            fl.CAP = {}
            bw[fs] = f_bwd(X, fwd[0], st0.clone(), sch, fs)
            if fs == 0:
                cap["do8"] = fl.CAP["do8"]
            fl.CAP = None
        torch.cuda.synchronize()
        ts = tile_sigmas(case, cap, "hashtile", None)
        # the stored Q K^T words (SDS[1:]) == the replica words of the forward tiles (BLOCK_M 128)
        tm, sig, tw = ts["fwd"]
        sds = fwd[0]["ctx"][4]
        want = torch.zeros(sds.numel() - 1, dtype=torch.int64, device="cuda")
        want[tm["tkey"]] = tw
        got = sds[1:].to(torch.int64) & M32
        verdict(f"{tag} flux stored Q K^T words == replica", bool((got == want).all()),
                f"{int((got != want).sum())} of {got.numel()} differ")
        checks = [("fwd", ("PV",), "o", "q", fwd), ("dkdv", ("DKV",), "dv", "k", bw),
                  ("dkdv", ("DKV", "DPB"), "dk", "k", bw), ("dq", ("DQ",), "dq", "q", bw)]
        fsv = {1: 5, 2: 10}
    for kn, prods, out, kind, res in checks:
        tm, sig, _ = ts[kn]
        s_ = torch.stack([sig[p] for p in prods])
        agree = s_.eq(s_[0]).all(0)
        tot = 0
        bad = 0
        for want, fs in ((1, fsv[1]), (-1, fsv[2])):
            sel = agree & (s_[0] == want)
            m = tile_mask(case, tm, sel, kind)
            a, b_ = res[0][out], res[fs][out]
            bad += int((bits(a)[m] != bits(b_)[m]).sum())
            tot += int(m.sum()) * D
        # the forced runs must differ from each other somewhere (else the check is vacuous)
        dif = ndiff(res[fsv[1]][out], res[fsv[2]][out])
        verdict(f"{tag} definition {out} ({kn}: {'+'.join(prods)})", bad == 0 and tot > 0 and dif > 0,
                f"{bad} of {tot} elements differ on {int(agree.sum())} of {agree.numel()} agreeing tiles; "
                f"forced +1 vs -1 differ in {dif}")
        if out == "o":   # lse rows too
            sel_all = []
            lbad = 0
            for want, fs in ((1, fsv[1]), (-1, fsv[2])):
                m = tile_mask(case, tm, agree & (s_[0] == want), kind)   # [B, S, H]
                lm = m.permute(0, 2, 1)
                lbad += int((bits(res[0]["lse"])[lm] != bits(res[fs]["lse"])[lm]).sum())
            verdict(f"{tag} definition lse ({kn})", lbad == 0, f"{lbad} differ")
    return ts


# ------------------------------------------------------------------ FP64 reference
def ref_gptoss(X, win, hks, do_sink=None):
    """FP64 sink attention + gradients for kv heads hks of every batch: o / dq [B, S, len(hks) G, D], dk / dv
    [B, S, len(hks), D], dsink [len(hks) G] (summed over the batch). do_sink: the dO of the sink gradient's delta
    (default do; the kernels take the bf16 dO there, the dequantized dO8 in dS)."""
    q, k, v, do, sink = X
    do_sink = do if do_sink is None else do_sink
    B, S, H, D = q.shape
    HK = k.shape[2]
    G = H // HK
    sc = D ** -0.5
    i = torch.arange(S, device="cuda")
    mask = i[None, :] <= i[:, None]
    if win >= 0:
        mask &= i[None, :] >= i[:, None] - win
    nh = len(hks) * G
    o = torch.zeros((B, S, nh, D), dtype=torch.float64, device="cuda")
    dq = torch.zeros_like(o)
    dk = torch.zeros((B, S, len(hks), D), dtype=torch.float64, device="cuda")
    dv = torch.zeros_like(dk)
    dsink = torch.zeros((nh,), dtype=torch.float64, device="cuda")
    for b in range(B):
        for jk, hk in enumerate(hks):
            kk, vv = k[b, :, hk].double(), v[b, :, hk].double()
            for g in range(G):
                h = hk * G + g
                j = jk * G + g
                qq, dd, dds = q[b, :, h].double(), do[b, :, h].double(), do_sink[b, :, h].double()
                s = (qq @ kk.T) * sc
                s.masked_fill_(~mask, float("-inf"))
                zs = sink[h].double()
                mx = torch.maximum(s.max(1).values, zs)
                p = torch.exp(s - mx[:, None])
                ps = torch.exp(zs - mx)
                l = p.sum(1) + ps
                p /= l[:, None]
                ps = ps / l
                oo = p @ vv
                o[b, :, j] = oo
                delta = (dd * oo).sum(1)
                dp = dd @ vv.T
                ds = p * (dp - delta[:, None])
                del dp, s
                dq[b, :, j] = (ds @ kk) * sc
                dk[b, :, jk] += (ds.T @ qq) * sc
                dv[b, :, jk] += p.T @ dd
                dsink[j] += -(ps * (dds * oo).sum(1)).sum()
                del p, ds
    return dict(o=o, dq=dq, dk=dk, dv=dv, dsink=dsink)


def ref_flux(X, bs, do_delta=None):
    """FP64 attention + gradients of batches bs; do_delta: the dO of delta (the kernel's: bf16 dO, default)."""
    q, k, v, do = (x[bs].double() for x in X)
    dod = do if do_delta is None else do_delta[bs].double()
    D = q.shape[-1]
    sc = D ** -0.5
    s = torch.einsum("bqhd,bkhd->bhqk", q, k) * sc
    p = torch.softmax(s, -1)
    o = torch.einsum("bhqk,bkhd->bqhd", p, v)
    dp = torch.einsum("bqhd,bkhd->bhqk", do, v)
    delta = (dod * o).sum(-1).permute(0, 2, 1)   # [b, h, q]
    ds = p * (dp - delta[..., None])
    dq = torch.einsum("bhqk,bkhd->bqhd", ds, k) * sc
    dk = torch.einsum("bhqk,bqhd->bkhd", ds, q) * sc
    dv = torch.einsum("bhqk,bqhd->bkhd", p, do)
    return dict(o=o, dq=dq, dk=dk, dv=dv)


def sub_out(case, r, which):
    """the outputs on the reference subset."""
    model, B, S, H, HK, D, win = case
    if model == "gptoss":
        G = H // HK
        hk = list(range(2))
        nh = len(hk) * G
        if which in ("o", "dq"):
            return r[which][:, :, :nh].double()
        if which in ("dk", "dv"):
            return r[which][:, :, :len(hk)].double()
        return r["dsink"][:nh].double()
    return r[which][:4].double()


def ref_of(case, X):
    if case[0] == "gptoss":
        return ref_gptoss(X, case[6], list(range(2)))
    return ref_flux(X, slice(0, 4))


def ref_deq(case, X, cap, r):
    """FP64 reference on the call's dequantized FP8 operands (Q8, K8, V8, dO8 times their dequant scales): the
    input casts drop out, the in-kernel errors (P / dS casts, accumulation) stay."""
    if case[0] == "gptoss":
        sc, scb = cap["sc"], r["scb"]
        G = case[3] // case[4]   # the reference subset: kv heads 0-1, query heads 0 .. 2 G - 1
        Xd = (cap["q8"][:, :, :2 * G].double() * sc[0].double(), cap["k8"][:, :, :2].double() * sc[1].double(),
              cap["v8"][:, :, :2].double() * sc[2].double(), cap["do8"][:, :, :2 * G].double() * scb[3].double(),
              X[4])
        return ref_gptoss(Xd, case[6], list(range(2)), do_sink=X[3][:, :, :2 * G])
    sc, scb = cap["sc"], cap["sc_bwd"]
    Xd = tuple(cap[n][:4].double() * sc[i].double() for i, n in enumerate(("q8", "k8", "v8"))) + (
        cap["do8"][:4].double() * scb[3].double(),)
    return ref_flux(Xd, slice(0, 4), do_delta=X[3][:4])


# ------------------------------------------------------------------ balance statistics
def corr(a, b):
    a, b = a.double(), b.double()
    a, b = a - a.mean(), b - b.mean()
    d = (a.norm() * b.norm()).item()
    return 0.0 if d == 0 else float((a * b).sum().item() / d)


def balance(tm, s):
    """fraction of -1, max |corr| with the tile coordinates (row block, its parity, head, batch) and lag-1 along the
    row blocks of a head (adjacent tiles)."""
    f = float((s < 0).double().mean())
    r = tm["r0"] // tm["nrow"]
    cs = {"block": corr(s, r), "parity": corr(s, r % 2), "head": corr(s, tm["h"]), "batch": corr(s, tm["b"])}
    same = (tm["b"][1:] == tm["b"][:-1]) & (tm["h"][1:] == tm["h"][:-1])
    cs["lag1"] = corr(s[1:][same], s[:-1][same]) if bool(same.any()) else 0.0
    return f, cs, s.numel()


# ------------------------------------------------------------------ stages
def run_smoke(args):
    for name, case in SMOKE.items():
        X = inputs(case, 1)
        log(f"smoke {name} {case}")
        for arm in ARMS:   # every arm runs and is finite
            r = call(case, X, new_state(case), arm)
            torch.cuda.synchronize()
            ok = all(bool(torch.isfinite(r[n].float()).all()) for n in names(case))
            verdict(f"smoke {name} {arm} finite", ok)
        check_definition(case, X, f"smoke {name}")
        det_case(name, case, X, ARMS)


def det_case(name, case, X, arms, extra=0):
    """repeat (cloned state), the next call (continuing state), side stream, copies; digests (extra: more calls
    on the same inputs before the digest, as an instrumentation / call-order shift)."""
    nm = names(case)
    for arm in arms:
        st = new_state(case)
        for _ in range(4 + extra):   # steady delayed scales (the dS multiplier settles in 2-3 calls) (+ extra calls)
            call(case, X, st, arm)
        base = st.clone()
        ref = call(case, X, base.clone(), arm)
        rep = call(case, X, base.clone(), arm)
        s3 = base.clone()
        call(case, X, s3, arm)
        # the delayed scales the next call reads (GPT-OSS: Q, dO, dS multiplier, K, V) moved? (then its bits may too)
        moved = (torch.nonzero(s3.st.deq != base.st.deq).reshape(-1).tolist() if case[0] == "gptoss" else [])
        nxt = call(case, X, s3, arm)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            ss = base.clone()
            sid = call(case, X, ss, arm)
        torch.cuda.current_stream().wait_stream(side)
        Xc = tuple(x.clone() for x in X)   # fresh storage, same strides (sbhd stays sbhd)
        cop = call(case, Xc, base.clone(), arm)
        torch.cuda.synchronize()
        d = {k: sum(ndiff(r_[n], ref[n]) for n in nm) for k, r_ in (("repeat", rep), ("next", nxt), ("stream", sid),
                                                                    ("copies", cop))}
        tot = sum(ref[n].numel() for n in nm)
        dg = digest(ref, nm)
        per = {k: {n: ndiff(r_[n], ref[n]) for n in nm} for k, r_ in (("repeat", rep), ("next", nxt), ("stream", sid),
                                                                     ("copies", cop))}
        rec(stage="det", case=name, arm=arm, diffs=d, per_output=per, total=tot, next_frac=d["next"] / tot,
            digest=dg, scales_moved=moved)
        hashed = arm.startswith("hash")
        ok = d["repeat"] == 0 and d["stream"] == 0 and d["copies"] == 0 and (
            (d["next"] == 0) == (hashed or arm == "plain") or bool(moved))
        verdict(f"det {name} {arm}", ok, f"{d}; next {d['next'] / tot:.4f}; scales moved {moved}; digest {dg}")


def _stat(v):
    v = torch.tensor(v, dtype=torch.float64)
    return float(v.mean()), (float(v.std() / math.sqrt(len(v))) if len(v) > 1 else 0.0), (
        float(v.std()) if len(v) > 1 else 0.0)


def bias_case(name, case, draws):
    """per draw (fresh inputs, steady scales), per arm and output: mean (out - ref) / rms(ref) against (deq) the FP64
    reference on the call's dequantized FP8 operands and (bf16) the FP64 reference on the bf16 inputs; the hash arms
    also paired with seed (the per-draw difference: the input noise common to the arms drops out)."""
    nm = [n for n in names(case) if n != "lse"]
    acc = {r_: {a: {n: [] for n in nm} for a in ARMS} for r_ in ("deq", "bf16")}
    rel = {r_: {a: {n: [] for n in nm} for a in ARMS} for r_ in ("deq", "bf16")}
    mod = fa if case[0] == "gptoss" else fl
    for d in range(draws):
        X = inputs(case, 1000 + d)
        t0 = time.time()
        refb = ref_of(case, X)
        torch.cuda.synchronize()
        tr = time.time() - t0
        for arm in ARMS:
            if arm == "seed":
                s2.set_dseed(s2.dseed_value(7000 + d))
            st = new_state(case, layer=5)
            call(case, X, st, arm)   # steady delayed scales on this draw's inputs
            mod.CAP = {}
            r = call(case, X, st, arm)
            cap = dict(mod.CAP)
            mod.CAP = None
            refd = ref_deq(case, X, cap, r)
            for rn, ref in (("deq", refd), ("bf16", refb)):
                for n in nm:
                    e = sub_out(case, r, n) - ref[n]
                    rms = ref[n].pow(2).mean().sqrt().item()
                    acc[rn][arm][n].append(e.mean().item() / rms)
                    rel[rn][arm][n].append(e.pow(2).mean().sqrt().item() / rms)
            del r, cap, refd
        log(f"bias {name} draw {d}: ref {tr:.1f}s; o vs deq ref (x1e-6): " + " ".join(
            f"{a} {acc['deq'][a]['o'][-1] * 1e6:+.2f}" for a in ARMS))
        del refb, X
        torch.cuda.empty_cache()
    for rn in ("deq", "bf16"):
        for arm in ARMS:
            row = {}
            for n in nm:
                m, se, sd = _stat(acc[rn][arm][n])
                row[n] = dict(bias=m, se=se, sd=sd, rel=_stat(rel[rn][arm][n])[0])
                if arm != "seed" and arm != "plain":
                    pm, pse, _ = _stat([x - y for x, y in zip(acc[rn][arm][n], acc[rn]["seed"][n])])
                    row[n].update(minus_seed=pm, minus_seed_se=pse)
            rec(stage="bias", case=name, ref=rn, arm=arm, draws=draws, **row)
            log(f"bias[{rn}] {name} {arm:8s}: " + "  ".join(
                f"{n} {row[n]['bias'] * 1e6:+8.2f}+-{row[n]['se'] * 1e6:6.2f}"
                + (f" (-seed {row[n]['minus_seed'] * 1e6:+.2f}+-{row[n]['minus_seed_se'] * 1e6:.2f})"
                   if 'minus_seed' in row[n] else "") for n in nm))
    for n in nm:   # gate on the deq reference: |bias| no worse than seed's (3 SE), and the paired difference
        ps = abs(_stat(acc["deq"]["plain"][n])[0])
        ms, ses, _ = _stat(acc["deq"]["seed"][n])
        for arm in ("hashcall", "hashtile"):
            m, se, _ = _stat(acc["deq"][arm][n])
            pm, pse, _ = _stat([x - y for x, y in zip(acc["deq"][arm][n], acc["deq"]["seed"][n])])
            ok = abs(m) <= abs(ms) + 3 * math.hypot(se, ses) + 1e-9
            verdict(f"bias {name} {n} {arm} no worse than seed", ok,
                    f"{m * 1e6:+.2f}+-{se * 1e6:.2f} vs seed {ms * 1e6:+.2f}+-{ses * 1e6:.2f} (paired "
                    f"{pm * 1e6:+.2f}+-{pse * 1e6:.2f}); plain |{ps * 1e6:.1f}| (x1e-6 of rms)")


def balance_case(name, case, ts_tile):
    """hashtile balance (the call's replica signs) and the per-call word over many words."""
    for kn, (tm, sig, _) in ts_tile.items():
        for p, s in sig.items():
            f, cs, n = balance(tm, s)
            bound = 4 / math.sqrt(n)
            mx = max(abs(x) for x in cs.values())
            rec(stage="balance", case=name, arm="hashtile", kernel=kn, product=p, frac_neg=f, corr=cs, n=n)
            verdict(f"balance {name} hashtile {kn} {p}", abs(f - 0.5) <= 2 / math.sqrt(n) + 1e-9 and mx <= bound,
                    f"frac -1 {f:.4f} (n {n}), max |corr| {mx:.4f} (bound {bound:.4f})")
    # the per-call word: every tile of a call shares it; pooled over 256 random words
    g = torch.Generator(device="cuda").manual_seed(11)
    words = torch.randint(0, 1 << 32, (256,), device="cuda", generator=g, dtype=torch.int64)
    for kn, (tm, sig, _) in ts_tile.items():
        for p in sig:
            s_all = torch.stack([sigma(int(w), sg.SALTS[p], tm["tkey"]) for w in words.tolist()])   # [W, T]
            f = float((s_all < 0).double().mean())
            same = (tm["b"][1:] == tm["b"][:-1]) & (tm["h"][1:] == tm["h"][:-1])
            lag1 = corr(s_all[:, 1:][:, same].reshape(-1), s_all[:, :-1][:, same].reshape(-1))
            # each tile across the words: sign correlation of tile pairs (tile t vs t + 1, + 7, + 64) over the words
            pc = {}
            T = s_all.shape[1]
            for lag in (1, 7, 64):
                if T > lag:
                    pc[str(lag)] = corr(s_all[:, lag:].reshape(-1), s_all[:, :-lag].reshape(-1))
            wm = s_all.double().mean(1)   # per-call mean sign: the spread a shared word leaves
            n = s_all.numel()
            rec(stage="callword", case=name, kernel=kn, product=p, frac_neg=f, lag1=lag1, pair_corr=pc,
                call_mean_sd=float(wm.std()), call_mean_sd_iid=1 / math.sqrt(T), n=n)
            bound = 4 / math.sqrt(n)
            ok = abs(f - 0.5) <= 2 / math.sqrt(n) + 1e-9 and max([abs(lag1)] + [abs(x) for x in pc.values()]) <= bound
            verdict(f"callword {name} {kn} {p}", ok,
                    f"frac -1 {f:.4f}, lag1 {lag1:+.4f}, pairs {pc}, sd of the per-call mean {wm.std():.4f} "
                    f"(iid {1 / math.sqrt(T):.4f})")


def perf_case(name, case, rounds, reps):
    """GPU time of the forward and the backward call per arm: each call captured into a CUDA graph (no host launch
    gaps; the seed arm's counter advances in-stream on every replay), replays back to back, arms interleaved."""
    X = inputs(case, 77)
    model, win = case[0], case[6]
    s2.set_dseed(s2.dseed_value(9000))
    gr = {}
    for a in ARMS:
        st = new_state(case, layer=9)
        for _ in range(3):   # compile + steady state
            call(case, X, st, a)
        sch = set_arm(a)
        torch.cuda.synchronize()
        gf, gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(gf):
            r = g_fwd(X, st, win) if model == "gptoss" else f_fwd(X, st, sch)
        with torch.cuda.graph(gb):
            g_bwd(X, r, st, win) if model == "gptoss" else f_bwd(X, r, st, sch)
        gr[a] = (gf, gb, r, st)
    torch.cuda.synchronize()
    tf = {a: [] for a in ARMS}
    tb = {a: [] for a in ARMS}
    for rd in range(rounds):
        for a in (ARMS if rd % 2 == 0 else ARMS[::-1]):
            gf, gb = gr[a][:2]
            gf.replay()
            gb.replay()
            e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            e0.record()
            for _ in range(reps):
                gf.replay()
            e1.record()
            for _ in range(reps):
                gb.replay()
            e2.record()
            e2.synchronize()
            tf[a].append(e0.elapsed_time(e1) * 1e3 / reps)
            tb[a].append(e1.elapsed_time(e2) * 1e3 / reps)
    med = lambda v: sorted(v)[len(v) // 2]
    row = {a: dict(fwd=med(tf[a]), bwd=med(tb[a]), tot=med([x + y for x, y in zip(tf[a], tb[a])])) for a in ARMS}
    rec(stage="perf", case=name, rounds=rounds, reps=reps, **row)
    sd = row["seed"]
    for a in ARMS:
        r_ = row[a]
        log(f"perf {name} {a:9s} fwd {r_['fwd']:8.1f} bwd {r_['bwd']:8.1f} tot {r_['tot']:8.1f} us; vs seed "
            f"{(r_['fwd'] / sd['fwd'] - 1) * 100:+.2f}% / {(r_['bwd'] / sd['bwd'] - 1) * 100:+.2f}% / "
            f"{(r_['tot'] / sd['tot'] - 1) * 100:+.2f}%; vs plain {(r_['tot'] / row['plain']['tot'] - 1) * 100:+.2f}%")
    del gr
    torch.cuda.synchronize()


def worst_case(name, case, reps):
    """identical inputs every step: the hash arms draw the same signs on every call (their mean over steps is the
    one-call bias), the seed arm renews its word every step. Per output: one call's mean (out - ref) / rms(ref) vs the
    FP64 reference on the call's dequantized operands, per-call |bias| and mean over steps per arm."""
    nm = [n for n in names(case) if n != "lse"]
    X = inputs(case, 1000)
    mod = fa if case[0] == "gptoss" else fl
    b = {a: {n: [] for n in nm} for a in ARMS}
    for arm in ARMS:
        st = new_state(case, layer=5)
        s2.set_dseed(s2.dseed_value(5000))
        call(case, X, st, arm)   # steady delayed scales
        for rr in range(reps):
            if arm == "seed":
                s2.set_dseed(s2.dseed_value(5001 + rr))   # the step seed renews every step
            mod.CAP = {}
            r = call(case, X, st, arm)
            cap = dict(mod.CAP)
            mod.CAP = None
            refd = ref_deq(case, X, cap, r)
            for n in nm:
                e = sub_out(case, r, n) - refd[n]
                b[arm][n].append(e.mean().item() / refd[n].pow(2).mean().sqrt().item())
            del r, cap, refd
        torch.cuda.empty_cache()
    # On fixed inputs the error vs the deq reference also holds the call's fixed FP8 rounding of P / dS (the same in
    # every signed arm); the sign-dependent part is the arm's bias minus the seed arm's mean over steps. Worst case
    # PASS: the fixed hash signs leave <= 5% of the floor bias Scheme 4 removes (plain - seed), or sit within 3 SD of
    # the seed arm's per-step spread.
    row = {}
    for n in nm:
        row[n] = {a: dict(per_call_abs=sum(abs(x) for x in b[a][n]) / reps, over_steps=sum(b[a][n]) / reps,
                          sd=_stat(b[a][n])[2]) for a in ARMS}
    rec(stage="worst", case=name, steps=reps, **row)
    for n in nm:
        r_ = row[n]
        sm, ssd = r_["seed"]["over_steps"], r_["seed"]["sd"]
        fl_ = abs(r_["plain"]["over_steps"] - sm)
        for a in ("hashcall", "hashtile"):
            res = r_[a]["over_steps"] - sm
            ok = abs(res) <= 0.05 * fl_ or abs(res) <= 3 * ssd * math.sqrt(1 + 1 / reps) + 1e-9
            verdict(f"worst {name} {n} {a}", ok,
                    f"{a} {r_[a]['over_steps'] * 1e6:+.2f}, seed mean over {reps} steps {sm * 1e6:+.2f} (SD per step "
                    f"{ssd * 1e6:.2f}): residual {res * 1e6:+.2f} = {100 * abs(res) / max(fl_, 1e-30):.2f}% of the floor "
                    f"bias removed (plain - seed {(r_['plain']['over_steps'] - sm) * 1e6:+.1f}) (x1e-6 of rms)")


def run_gate(args):
    cases = [c for c in args.cases.split(",") if c]
    if args.order == "rev":
        cases = cases[::-1]
    for name in cases:
        case = CASES[name]
        log(f"gate {name} {case}")
        s2.set_dseed(s2.dseed_value(100))
        X = inputs(case, 1)
        if args.worst_only:
            worst_case(name, case, args.worst_steps)
            continue
        if not args.perf_only:
            det_case(name, case, X, ARMS, extra=args.warm)
            if args.det_only:
                continue
            ts = check_definition(case, X, f"gate {name}")
            balance_case(name, case, {k: v for k, v in ts.items()})
            bias_case(name, case, args.draws)
        if not args.no_perf:
            perf_case(name, case, args.perf_rounds, args.perf_reps)
        torch.cuda.empty_cache()


def main():
    global s2, sg, fa, fl
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("smoke", "gate"))  # gate --perf-only: the quiet perf run
    ap.add_argument("--cases", default="gptoss_full,gptoss_win,flux")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--order", default="fwd")
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--det-only", action="store_true")
    ap.add_argument("--no-perf", action="store_true")
    ap.add_argument("--perf-only", action="store_true")
    ap.add_argument("--perf-rounds", type=int, default=7)
    ap.add_argument("--perf-reps", type=int, default=10)
    ap.add_argument("--worst-only", action="store_true")
    ap.add_argument("--worst-steps", type=int, default=8)
    args = ap.parse_args()
    if os.environ.get("NUMBUG_SCHEME"):
        raise SystemExit("run with NUMBUG_SCHEME unset (the arms are switched in-process)")
    from primus_turbo.pytorch.ops import scheme2
    from primus_turbo.triton.attention import fp8_attn_signs, flux_attn_fp8, gptoss_sink_attn_fp8

    s2, sg, fa, fl = scheme2, fp8_attn_signs, gptoss_sink_attn_fp8, flux_attn_fp8
    fa.install_hooks()
    fl.install_hooks()
    log(f"stage {args.stage} on {torch.cuda.get_device_name()} ({os.environ.get('HIP_VISIBLE_DEVICES')}); "
        f"ATTN_KEY default {sg.ATTN_KEY}; SGRAN {sg.SGRAN}; QK_SIG {sg.QK_SIG}")
    s2.dseed("cuda")
    s2.set_dseed(s2.dseed_value(100))
    if args.stage == "smoke":
        run_smoke(args)
    else:
        run_gate(args)
    log(f"DONE fails={len(FAILS)} {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
