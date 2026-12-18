###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""numbug in-situ bias check of the FLUX.1 FP8 attention products (flux_attn_fp8), for the per-kernel census step
(Primus diffusion numbug_census.py hooks the custom ops flux_fp8::attn_fwd / attn_bwd and calls fwd() / bwd()).

Per training call, a sub-problem (batch 0, heads [0, Hs), the full sequence: the same tile keys as in the training
call) is replayed from the call's exact e4m3 operands and scales (the forward's q8 / k8 / v8 / sc / seed word, the
backward's do8 / sc / nl / nd captured from the training call through flux_attn_fp8.CAP) with the kernels' product
dump (DBGM 2). Every product value is the production kernel's own fp32 result:

  product   pass  value (dump)                     fp64 reference of the same e4m3 operands
  QK        fwd   raw S (sigma undone)             q8 k8^T
  PV        fwd   acc (x last sign)                sum_j W_j P8_j V8_j, W_j = prod_{i>j} alpha_i
  Psum      fwd   l (FLUX_FP8_ATTN_LSUM=1 only)    W_all 0 + sum_j W_j rowsum(P8_j)
  dP_dkdv   bwd   dP^T (sigma undone)              v8 do8^T
  dV        bwd   dv acc (x last sign)             P^T8 do8
  dK        bwd   dk acc (x last sign)             sc_final (dS^T8 / scn) q8 (exact power-of-2 row rescales)
  dP_dq     bwd   dP (sigma undone)                do8 v8^T
  dQ        bwd   dq acc (x last sign)             sc_final (dS8 / scn) k8
  QK_dkdv / QK_dq: the backward's recomputations of S (same sigma map as QK: one sigma per 128-row query block):
            the same bits as QK when the WMMA is symmetric in its operands, checked per call with the probe WMMA
            (record "qk_recompute").

Error = value - RN_fp32(ref) (beyond correct rounding). Replays: "kernel" = the call's scheme, "plain" = SCH 0 (the
positive control), Scheme 4: "fs1" / "fs2" = every sigma forced +1 / -1 -> kappa. Statistics and the verdict are
fp8_attn_probe's (_stats, _kstats, _verdict: z_tile over the sigma tiles, z_2way over tiles x the operand index the
tile does not cover). Repro gate: the kernel replay's o / lse (forward) and dq / dk / dv (backward) equal the training
call's sub-block bit for bit.

Read-only on training: own buffers; the training call's tensors are only read.
"""

import math
import os

import torch

from . import fp8_attn_probe as gp
from . import flux_attn_fp8 as fa

ELEMS = int(os.environ.get("NUMBUG_FLUX_ATTN_PROBE_ELEMS", str(1 << 25)))   # Hs S^2 budget of the sub-problem
HEADS = os.environ.get("NUMBUG_FLUX_ATTN_PROBE_HEADS")                       # fixed head count (overrides ELEMS)
KAPPA = os.environ.get("NUMBUG_ATTN_PROBE_KAPPA", "1") == "1"
SCH_NAME = {0: "plain", 1: "s1", 4: "s4"}
# forced sigma (FS) per kernel: fwd a + 16 c (PV, Q K^T); dK / dV a + 4 b + 16 c (P^T / dS^T, dP^T, K Q^T); dQ a + 16 c
FS = {0: (0, 0, 0), 1: (17, 21, 17), 2: (34, 42, 34)}


def heads(H, S):
    return min(H, int(HEADS)) if HEADS else max(1, min(H, ELEMS // (S * S)))


def products(pas, sch, qk, lsum):
    """{product: per-call scheme} of one call: chained products plain / s1 / s4; single-WMMA products sigma (Scheme 4
    tile sign) or plain (Q K^T: only with QK_SIG)."""
    s = SCH_NAME[sch]
    sig = lambda on: "sigma" if on else "plain"
    if pas == "fwd":
        d = {"QK": sig(sch == 4 and qk), "PV": s}
        if lsum == 1:
            d["Psum"] = s
        return d
    return {"QK_dkdv": sig(sch == 4 and qk), "dP_dkdv": sig(sch == 4), "dV": s, "dK": s,
            "QK_dq": sig(sch == 4 and qk), "dP_dq": sig(sch == 4), "dQ": s}


def label(prods):
    """per-call scheme label of a products dict (scheme2.attn_label rules)."""
    ch = {v for k, v in prods.items() if not k.startswith(("QK", "dP"))}
    single = {v for k, v in prods.items() if k.startswith(("QK", "dP"))}
    if ch == {"plain"} and single == {"plain"}:
        return "plain"
    if ch == {"s1"} and single == {"plain"}:
        return "s1"
    if ch == {"s4"}:
        return "s4" if single == {"sigma"} else "s4-partial"
    return "mixed"


# ----------------------------------------------------------------------------------------------
# replays (the launchers' kernel launches, from given e4m3 operands)
# ----------------------------------------------------------------------------------------------
def _fwd(q8, k8, v8, sc, word, sch, fs, qks, sm):
    B, S, H, D = q8.shape
    BM, BN, nw, ns = fa.CFG["fwd"]
    dev = q8.device
    o = torch.empty((B, S, H, D), dtype=torch.bfloat16, device=dev)
    lse = torch.empty((B, H, S), dtype=torch.float32, device=dev)
    sds = torch.zeros((1,), dtype=torch.int32, device=dev)
    d1 = torch.zeros((B * H * S * D + B * H * S,), dtype=torch.float32, device=dev)
    d2 = torch.zeros((2 * B * H * S * S + B * H * S * (S // BN),), dtype=torch.float32, device=dev)
    fa._flux_fp8_fwd_kernel[(S // BM, B * H)](
        q8, k8, v8, o, lse, sc, word if word is not None else sds, sds, d1, d2,
        q8.stride(0), q8.stride(1), q8.stride(2), o.stride(0), o.stride(1), o.stride(2),
        S, H, sm,
        BLOCK_M=BM, BLOCK_N=BN, D=D, LSUM=fa.LSUM, SCH=sch, FS=fs, DBGM=2, QKS=qks, num_warps=nw, num_stages=ns,
    )
    return dict(o=o, lse=lse, d1=d1, d2=d2, bm=BM, bn=BN)


def _bwd(q8, k8, v8, do8, nl, nd, sc, sds, sch, fs_kv, fs_q, qks, sm):
    B, S, H, D = q8.shape
    dev = q8.device
    dq, dk, dv = (torch.empty((B, S, H, D), dtype=torch.bfloat16, device=dev) for _ in range(3))
    d1 = torch.zeros((2 * B * H * S * D + B * H * S,), dtype=torch.float32, device=dev)
    d3 = torch.zeros((B * H * S * D + B * H * S,), dtype=torch.float32, device=dev)
    d2 = torch.zeros((3 * B * H * S * S,), dtype=torch.float32, device=dev)
    d4 = torch.zeros((2 * B * H * S * S,), dtype=torch.float32, device=dev)
    BM, BN, nw, ns = fa.CFG["dkdv"]
    fa._flux_fp8_dkdv_kernel[(S // BN, B * H)](
        q8, k8, v8, do8, nl, nd, dk, dv, sc, sds, d1, d2,
        q8.stride(0), q8.stride(1), q8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), S, H, sm,
        BLOCK_M=BM, BLOCK_N=BN, D=D, SCH=sch, FS=fs_kv, DBGM=2, QKS=qks, num_warps=nw, num_stages=ns,
    )
    kvn = BN
    BM, BN, nw, ns = fa.CFG["dq"]
    fa._flux_fp8_dq_kernel[(S // BM, B * H)](
        q8, k8, v8, do8, nl, nd, dq, sc, sds, d3, d4,
        q8.stride(0), q8.stride(1), q8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2), S, H, sm,
        BLOCK_M=BM, BLOCK_N=BN, D=D, SCH=sch, FS=fs_q, DBGM=2, QKS=qks, num_warps=nw, num_stages=ns,
    )
    return dict(dq=dq, dk=dk, dv=dv, d1=d1, d2=d2, d3=d3, d4=d4, kvn=kvn, qm=BM)


# ----------------------------------------------------------------------------------------------
# products of one replay: {name: (error beyond RN, fp64 ref, sigma tile, column)} (flattened)
# ----------------------------------------------------------------------------------------------
def _heads64(x8, hs):
    """[1, S, H, D] e4m3 (sub-block) -> fp64 [Hs, S, D]."""
    return x8[0, :, :hs].float().double().permute(1, 0, 2).contiguous()


def _grid(hs, S, n2, dev):
    h = torch.arange(hs, device=dev)[:, None, None]
    a = torch.arange(S, device=dev)[None, :, None]
    b = torch.arange(n2, device=dev)[None, None, :]
    return h, a, b


def _fwd_products(r, q, k, v, hs, S, D, lsum):
    """r: fwd replay; q / k / v fp64 [Hs, S, D]."""
    dev = q.device
    BM, BN = r["bm"], r["bn"]
    n2 = hs * S * S
    d1, d2 = r["d1"], r["d2"]
    out = {}
    h, m, n = _grid(hs, S, S, dev)
    ref = torch.matmul(q, k.transpose(1, 2))
    tq = (h * (S // 128) + m // 128).expand(hs, S, S)
    out["QK"] = gp._ev(d2[:n2].view(hs, S, S).double(), ref, tq, (h * S + n).expand(hs, S, S))
    del ref
    nst = S // BN
    al = d2[2 * n2:2 * n2 + hs * S * nst].view(hs, S, nst).double()
    rc = torch.flip(torch.cumprod(torch.flip(al, [2]), 2), [2])
    w = torch.ones_like(al)
    w[:, :, :-1] = rc[:, :, 1:]
    p8 = d2[n2:2 * n2].view(hs, S, S)
    pw = p8.double() * w.repeat_interleave(BN, dim=2)
    _, mm, dd = _grid(hs, S, D, dev)
    hh = torch.arange(hs, device=dev)[:, None, None]
    tf = (hh * (S // BM) + mm // BM).expand(hs, S, D)
    out["PV"] = gp._ev(d1[:hs * S * D].view(hs, S, D).double(), torch.matmul(pw, v), tf, (hh * D + dd).expand(hs, S, D))
    if lsum == 1:
        tl1 = (torch.arange(hs, device=dev)[:, None] * (S // BM) + torch.arange(S, device=dev)[None, :] // BM)
        out["Psum"] = gp._ev(d1[hs * S * D:hs * S * D + hs * S].view(hs, S).double(), pw.sum(2), tl1)
    del pw, w, rc, al, p8
    return out


def _bwd_products(r, q, k, v, do, hs, S, D):
    dev = q.device
    n2 = hs * S * S
    d1, d2, d3, d4 = r["d1"], r["d2"], r["d3"], r["d4"]
    nsd = hs * S * D
    kvn, qm = r["kvn"], r["qm"]
    out = {}
    hh = torch.arange(hs, device=dev)[:, None, None]
    _, nn, dd = _grid(hs, S, D, dev)
    tk = (hh * (S // kvn) + nn // kvn).expand(hs, S, D)
    cd = (hh * D + dd).expand(hs, S, D)
    sck = d1[2 * nsd:2 * nsd + hs * S].view(hs, S, 1).double()
    out["dV"] = gp._ev(d1[nsd:2 * nsd].view(hs, S, D).double(), torch.matmul(d2[:n2].view(hs, S, S).double(), do), tk, cd)
    out["dK"] = gp._ev(d1[:nsd].view(hs, S, D).double(),
                       sck * torch.matmul(d2[n2:2 * n2].view(hs, S, S).double(), q), tk, cd)
    h, a, b = _grid(hs, S, S, dev)
    ref = torch.matmul(v, do.transpose(1, 2))   # dP^T [n, m]
    out["dP_dkdv"] = gp._ev(d2[2 * n2:3 * n2].view(hs, S, S).double(), ref, (h * (S // kvn) + a // kvn).expand(hs, S, S),
                            (h * S + b).expand(hs, S, S))
    del ref
    tq = (hh * (S // qm) + nn // qm).expand(hs, S, D)
    scq = d3[nsd:nsd + hs * S].view(hs, S, 1).double()
    out["dQ"] = gp._ev(d3[:nsd].view(hs, S, D).double(), scq * torch.matmul(d4[:n2].view(hs, S, S).double(), k), tq, cd)
    ref = torch.matmul(do, v.transpose(1, 2))   # dP [m, n]
    out["dP_dq"] = gp._ev(d4[n2:2 * n2].view(hs, S, S).double(), ref, (h * (S // qm) + a // qm).expand(hs, S, S),
                          (h * S + b).expand(hs, S, S))
    del ref
    return out


def _qk_recompute(q8s, k8s):
    """the dK / dV recomputation K (s Q)^T is the same WMMA with the operands swapped: bit equality of
    WMMA(k, q) vs WMMA(q, k)^T for both signs of q (head 0, the probe WMMA kernel: K = D in one instruction)."""
    q0 = q8s[0, :, 0].contiguous()
    k0 = k8s[0, :, 0].contiguous()
    qn = (q0.view(torch.uint8) ^ 0x80).view(q0.dtype)
    bad = gp._nbad(gp._wmma(k0, q0, False), gp._wmma(q0, k0, False).T.contiguous())
    bad += gp._nbad(gp._wmma(k0, qn, False), gp._wmma(qn, k0, False).T.contiguous())
    return dict(ab_symmetric=bad == 0, mismatches=int(bad))


# ----------------------------------------------------------------------------------------------
# entry points (census hooks)
# ----------------------------------------------------------------------------------------------
def _records(pas, sch, qk, lsum, ch, repro, hs, S, extra):
    prod = products(pas, sch, qk, lsum)
    recs = []
    for p in prod:
        src = p
        if p in ("QK_dkdv", "QK_dq"):
            continue   # recomputations: reported in the forward's QK record (qk_recompute)
        if src not in ch["kernel"]:
            continue
        ks, ps = gp._stats(*ch["kernel"][src]), gp._stats(*ch["plain"][src])
        kap = None
        if "fs1" in ch:
            ep, ref, tile, col = ch["fs1"][src]
            kap = gp._kstats(ep, ch["fs2"][src][0], ref, tile, col)
        rec = dict(kind="flux_attn", type=pas, gemm=p, K=128 if p.startswith(("QK", "dP")) else S, scheme=SCH_NAME[sch],
                   product_scheme=prod[p], kernel=ks, plain_rerun=ps, verdict=gp._verdict(sch, ks, ps, kap),
                   heads=hs, S=S, repro=repro, **extra)
        if kap is not None:
            rec["kappa"] = kap
        recs.append(rec)
    return recs


def _sub(x, hs):
    return x[0:1, :, :hs]


def fwd(q8, k8, v8, sc, sds, o, lse, sch=None, qk=None):
    """after a training forward (flux_fp8::attn_fwd outputs): per-product records of the forward products."""
    sch = fa._scheme(sch)
    B, S, H, D = q8.shape
    hs = heads(H, S)
    qks = fa._qks(sch, qk)
    sm = 1.0 / math.sqrt(D)
    q8s, k8s, v8s = _sub(q8, hs), _sub(k8, hs), _sub(v8, hs)
    q, k, v = _heads64(q8s, hs), _heads64(k8s, hs), _heads64(v8s, hs)
    word = sds if sch == 4 else None
    runs = {"kernel": (sch, 0, qks), "plain": (0, 0, 0)}
    if sch == 4 and KAPPA:
        runs.update(fs1=(4, FS[1][0], qks), fs2=(4, FS[2][0], qks))
    ch, repro = {}, None
    for name, (s, fs, qq) in runs.items():
        r = _fwd(q8s, k8s, v8s, sc, word, s, fs, qq, sm)
        if name == "kernel":
            repro = dict(o=gp._nbad(r["o"][0], o[0, :, :hs]), lse=gp._nbad(r["lse"][0], lse[0, :hs]))
            repro["ok"] = all(x == 0 for x in repro.values())
        ch[name] = _fwd_products(r, q, k, v, hs, S, D, fa.LSUM)
        del r
    extra = dict(qk_recompute=_qk_recompute(q8s, k8s), lsum=fa.LSUM, qk_sig=bool(qks))
    return _records("fwd", sch, bool(qks), fa.LSUM, ch, repro, hs, S, extra)


def bwd(q8, k8, v8, sc, sds, cap, dq, dk, dv, sch=None, qk=None):
    """after a training backward (flux_fp8::attn_bwd) run with flux_attn_fp8.CAP = cap: per-product records of the
    backward products (cap: do8, sc_bwd, nl, nd of the training call)."""
    sch = fa._scheme(sch)
    B, S, H, D = q8.shape
    hs = heads(H, S)
    qks = fa._qks(sch, qk)
    sm = 1.0 / math.sqrt(D)
    q8s, k8s, v8s, do8s = _sub(q8, hs), _sub(k8, hs), _sub(v8, hs), _sub(cap["do8"], hs)
    nl, nd = cap["nl"][0:1, :hs].contiguous(), cap["nd"][0:1, :hs].contiguous()
    scb = cap["sc_bwd"]
    q, k, v, do = (_heads64(x, hs) for x in (q8s, k8s, v8s, do8s))
    runs = {"kernel": (sch, 0, 0, qks), "plain": (0, 0, 0, 0)}
    if sch == 4 and KAPPA:
        runs.update(fs1=(4, FS[1][1], FS[1][2], qks), fs2=(4, FS[2][1], FS[2][2], qks))
    ch, repro = {}, None
    for name, (s, fkv, fq, qq) in runs.items():
        r = _bwd(q8s, k8s, v8s, do8s, nl, nd, scb, sds, s, fkv, fq, qq, sm)
        if name == "kernel":
            repro = dict(dq=gp._nbad(r["dq"][0], dq[0, :, :hs]), dk=gp._nbad(r["dk"][0], dk[0, :, :hs]),
                         dv=gp._nbad(r["dv"][0], dv[0, :, :hs]))
            repro["ok"] = all(x == 0 for x in repro.values())
        ch[name] = _bwd_products(r, q, k, v, do, hs, S, D)
        del r
    return _records("bwd", sch, bool(qks), fa.LSUM, ch, repro, hs, S, dict(qk_sig=bool(qks)))
