###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""numbug in-situ bias probe of the FP8 GPT-OSS attention (gptoss_sink_attn_fp8): the attention counterpart of the
scheme2 GEMM probe (probe_dense / probe_gnt / probe_gwg), records in scheme2.PROBE["out"] (-> probe.jsonl).

On probe steps (scheme2.PROBE on), for the probed layers (PROBE["layers"]), the first training call of the step is
replayed after its training backward on a sub-problem from the call's exact inputs and pre-call state (delayed
scales, Scheme 4 seed counter): batch 0, KV head 0 with its G query heads, the first S_p = NUMBUG_ATTN_PROBE_S (2048)
positions (causal: those rows see the same keys as in the full call). The replay runs the _s4 kernels with the probe
dump (DBG_OPS 2 = DBGM 3): each chained product's e4m3 operands as its accumulator takes them and its fp32 result.
Per product, the signed error beyond correct rounding, value - RN_fp32(ref), ref = fp64 of the same e4m3 operands
(every probed value is an fp32 WMMA result or accumulator; the output's own rounding is not the WMMA bias):

  product   pass  accumulation              operands                          fp64 reference
  QK        fwd   one WMMA (K = D)          q8, k8                            q8 k8^T on the causal / window entries
  PV        fwd   key steps, alpha rescale  P8 [G S, S], alpha [G S, steps]   sum_j W_j P8_j V8_j, W_j = prod_{i>j} alpha_i
  Psum      fwd   (LSUM dot only)           P8, alpha                         W_all l_0 + sum_j W_j rowsum(P8_j)
  QK_dkdv   bwd   one WMMA                  k8, q8                            as QK (dK / dV kernel's sigma map)
  dP_dkdv   bwd   one WMMA                  v8, do8                           do8 v8^T
  dV        bwd   query-row steps           P^T8                              sum_{h,q} P8[h q, n] do8[q, h]
  dK        bwd   query-row steps           dS^T8 (row multiplier out)        sum_{h,q} dS8[h q, n] q8[q, h]
  QK_dq     bwd   one WMMA                  q8, k8                            as QK (dQ kernel's sigma map)
  dP_dq     bwd   one WMMA                  do8, v8                           as dP_dkdv (dQ kernel's sigma map)
  dQ        bwd   key steps                 dS8 (row multiplier out)          dS8 k8

Single-WMMA products: _wmma_probe_kernel runs the same e4m3 WMMA (K = D, C = 0) on the replay's operands with both
signs, S+ = A B^T and S- = -((-A) B^T). The production value per element is S+ or S- by the kernel's sigma map (torch
replica of the tile hash with the call's seed word; Scheme 4 only, QK only if A4_QK), the plain value is S+.

Replays: "kernel" = the arm's scheme, "plain" = SCH 0 on the same inputs (the positive control), and for Scheme 4 also
"fs1" / "fs2" = every sigma forced to +1 / -1 (DBG_FS): kappa = (e+ + e-) / 2 is the residual bias Scheme 4 cannot
cancel, d = (e+ - e-) / 2 the sigma-carried part whose tile sums give the Scheme 4 noise (fs1 = Scheme 1 for the
chained products). Statistics per product: bias = mean(e) / rms(ref); z_tile = mean(e) / cluster-robust standard
error over the sigma tiles (the elements of one program tile share its sigma); z_iid; bias_total / z_tile_total
of value - ref (rounding included) for reference. Pass bars (verdict):
  * plain replay (positive control): z_2way <= -5 ("weak-control" otherwise);
  * Scheme 4 with kappa: the bias Scheme 4 leaves in expectation over sigma, |kappa z| <= 3 (two-way clustered: sigma
    tiles x the operand index the tile does not cover, whose effects are common to all tiles); the realized error of this
    sigma draw is zero-mean noise of sd s4_sd, so its z_tile is held to the outlier bar |z_tile| <= 4.5 per record
    (a run has ~30 records per probe step: a 3-sigma bar per record fails ~8% of null probe steps); the 3-sigma bar on
    the realized error applies to the pooled z of a product over a run's records (Stouffer, analysis side);
  * Scheme 1: |z_2way| <= 3; Scheme 4 without kappa (NUMBUG_ATTN_PROBE_KAPPA=0): |z_tile| <= 3.

Repro gate (record "repro"): the kernel replay's e4m3 Q / K / V and scales equal the training call's sub-block bit for
bit, and so do its outputs where the tile keys coincide: o / lse / dQ of all G heads (Scheme 4 full-causal forward:
head 0, the per-head kernel's tile keys carry the head count), dK / dV of window layers for the key blocks whose query
rows lie inside S_p.

Read-only on training: own tensors and a cloned state; the module switches, the census (NB_QUIET) and scheme2's
Scheme 4 launch counter are restored. NUMBUG_ATTN_PROBE_STRICT=1 raises on a probe error or a failed repro gate
(default: an error record, training goes on).
"""

import math
import os

import torch
import triton
import triton.language as tl

from . import fp8_attn_signs as signs
from . import gptoss_sink_attn_fp8 as fa

PROBE_S = int(os.environ.get("NUMBUG_ATTN_PROBE_S", "2048"))
KAPPA = os.environ.get("NUMBUG_ATTN_PROBE_KAPPA", "1") == "1"
STRICT = os.environ.get("NUMBUG_ATTN_PROBE_STRICT", "0") == "1"
Z_ARM = 3.0     # the arm's bias: |kappa z| (Scheme 4), |z_tile| (Scheme 1, Scheme 4 without kappa)
Z_OUT = 4.5     # Scheme 4 with kappa: the realized error's |z_tile| per record (outlier bar)
Z_CTRL = -5.0   # the plain replay's z_tile (positive control)
M32 = 0xFFFFFFFF
SWITCHES = ("SCH", "DBG", "DBG_OPS", "DBG_FS", "DBG_NODPS", "CAP", "DO_CURRENT")
ORDER = ("QK", "PV", "Psum", "QK_dkdv", "dP_dkdv", "dV", "dK", "QK_dq", "dP_dq", "dQ")


@triton.jit
def _wmma_probe_kernel(A, B, C, N, NEG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    """C [M, N] fp32 = A [M, D] B [N, D]^T, e4m3, K = D in one WMMA per output (C = 0), as the attention kernels' single
    products; NEG: -((-A) B^T) (A's sign bits flipped: the same products with the other sign)."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    od = tl.arange(0, D)
    a = tl.load(A + om[:, None] * D + od[None, :])
    if NEG:
        a = (a.to(tl.int8, bitcast=True) ^ -128).to(a.dtype, bitcast=True)
    bt = tl.load(B + od[:, None] + on[None, :] * D)
    c = tl.dot(a, bt)
    if NEG:
        c = -c
    tl.store(C + om[:, None] * N + on[None, :], c)


def _wmma(a8, b8, neg):
    m, d = a8.shape
    n = b8.shape[0]
    c = torch.empty((m, n), dtype=torch.float32, device=a8.device)
    _wmma_probe_kernel[(m // 64, n // 64)](a8, b8, c, n, NEG=neg, BM=64, BN=64, D=d, num_warps=4)
    return c


def _s2():
    from primus_turbo.pytorch.ops import scheme2

    return scheme2


def _sigma(word, salt, tkey):
    """torch replica of the kernels' tile sign (fp8_attn_signs._rsign of _pseed): +1 / -1 (int64) per tile key."""
    fm = _s2()._fmix_t
    ps = fm(fm(word & M32) ^ salt)
    return 1 - 2 * (fm(ps ^ fm(tkey.long())) & 1)


def _cp(x):
    return None if x is None else x.detach().contiguous().clone()


def _rows8(x8, g, s, d):
    """[1, S, G, D] e4m3 -> [G S, D] (row h S + q), e4m3."""
    return x8[0].view(torch.uint8).permute(1, 0, 2).reshape(g * s, d).contiguous().view(x8.dtype)


def _f64(x8):
    return x8.float().double()


def _bits(x):
    x = x.contiguous()
    return x.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()])


def _nbad(a, b):
    return int((_bits(a) != _bits(b)).sum())


def _unsupported(sp, g, win):
    if sp < 128:
        return f"probe sequence {sp} < 128"
    if fa.LEGACY or fa.QK_BF16 or fa.ONE_LOAD_DKDV or fa.ONE_LOAD_DQ:
        return "LEGACY / QK_BF16 / ONE_LOAD kernels have no probe dump"
    if fa.SCH > 0 and 3 in (fa._pxk(fa.PX_FWD), fa._pxk(fa.PX_WIN), fa._pxk(fa.PX_DKV)):
        return "A4_PSIGN neg loops have no probe dump"
    if fa.SCH == 4 and not fa.SGRAN:
        return "A4_SGRAN=row: the probe replicates the tile sigma map only"
    r = fa._s4_unsupported(sp, g, win)
    return None if r is None else f"sub-problem S={sp}: {r}"


def _error(layer, win, why):
    if STRICT:
        raise RuntimeError(f"numbug FP8 attention probe, layer {layer}: {why}")
    _s2().PROBE["out"].append(dict(kind="attn", type="-", layer=int(layer), gemm="-", window=int(win), error=str(why)))


# ----------------------------------------------------------------------------------------------
# hooks (gptoss_sink_attn_fp8 -> GptOssSinkAttnFp8Func)
# ----------------------------------------------------------------------------------------------
def begin(q, k, v, sink, sm_scale, window_size, st):
    """gptoss_sink_attn_fp8, before the training call (grad mode is off inside the Function's forward): on a probe
    step, the first call of a probed layer (grad mode, not in a graph capture, every delayed scale initialized): its
    sub-problem inputs and pre-call state. None otherwise."""
    pr = _s2().PROBE
    layer = st.seed.layer if st.seed is not None else None
    if not pr["on"] or layer not in pr.get("layers", ()) or ("attn", layer) in pr["done"]:
        return None
    if not torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing():
        return None
    kv_cur = not (fa.KV_DELAYED and _qstride(k) == _qstride(v))
    if st.deq is None or not (st.q_init and st.do_init and (kv_cur or st.kv_init)):
        return None   # a layer's first call takes current scales from the whole tensors: probe a later call
    pr["done"].add(("attn", layer))
    b, s, h, d = q.shape
    g = h // k.shape[2]
    win = fa._win(window_size)
    sp = min(PROBE_S, s) // 128 * 128
    why = _unsupported(sp, g, win)
    if why is not None:
        _error(layer, win, why)
        return None
    return dict(layer=int(layer), win=win, ws=tuple(window_size), sm=sm_scale, sch=fa.SCH,
                qk=bool(fa.QK_SIG and fa.SCH == 4), g=g, sp=sp, d=d,
                q=_cp(q[0:1, :sp, 0:g]), k=_cp(k[0:1, :sp, 0:1]), v=_cp(v[0:1, :sp, 0:1]),
                sink=_cp(sink[0:g]) if sink is not None else None,
                deq=st.deq.clone(), ctr=st.seed.ctr.clone(), word=st.seed.word.clone(),
                kv_amax=_kv_amax(k, v) if kv_cur else None)


def _qstride(t):
    """the strides of the tensor fp8_attn_fwd quantizes (t itself when dense, else its contiguous copy)."""
    if fa._dense(t):
        return tuple(t.stride())
    st, acc = [], 1
    for n in reversed(t.shape):
        st.append(acc)
        acc *= n
    return tuple(reversed(st))


def _kv_amax(k, v):
    """K / V with unequal strides (Megatron: K a fresh RoPE output, V a view of the fused QKV projection) or
    KV_DELAYED off: fp8_attn_fwd quantizes them with current scales from the whole tensors (quant_fp8_current) and the
    layer's kv_init never turns on. The replay of the sub-problem needs those whole-tensor amaxes ([K, V] fp32, exact:
    a max), computed here as quant_fp8_current does."""
    am = torch.empty((2,), dtype=torch.float32, device=k.device)
    for i, x in enumerate((k, v)):
        fa._amax_into(x if fa._dense(x) else x.contiguous(), am[i:], 2)
    return am


def _quant_given(amax, xs, scale):
    """quant_fp8_current with the training call's whole-tensor amaxes instead of the sub-problem's (same _quant_kernel:
    the same e4m3 codes and dequant scales as the training call on the sub-problem's elements)."""
    outs = []
    for i, x in enumerate(xs):
        n = x.numel()
        y = torch.empty_strided(x.shape, x.stride(), dtype=fa.FP8, device=x.device)
        fa._quant_kernel[(triton.cdiv(n, fa._QB * fa._QI),)](x, y, amax[i:], scale[i:], n, BLOCK=fa._QB, ITERS=fa._QI,
                                                             num_warps=8)
        outs.append(y)
    return outs


def run(nb, do, q8, k8, v8, o, lse, sc, dq, dk, dv):
    """backward, after the training backward of the begin() call: replays, statistics, records."""
    try:
        with torch.no_grad():
            recs = _probe(nb, do, (q8, k8, v8, o, lse, sc, dq, dk, dv))
    except Exception as e:   # the probe must not stop training unless STRICT
        if STRICT:
            raise
        _error(nb["layer"], nb["win"], f"{type(e).__name__}: {e}")
        return
    if STRICT and not recs[0]["repro"]["ok"]:
        raise RuntimeError(f"numbug FP8 attention probe, layer {nb['layer']}: the replay is not the training call "
                           f"(bit mismatches {recs[0]['repro']})")
    _s2().PROBE["out"].extend(recs)


# ----------------------------------------------------------------------------------------------
# replays
# ----------------------------------------------------------------------------------------------
def _probe(nb, do, train):
    s2 = _s2()
    do_s = _cp(do[0:1, :nb["sp"], 0:nb["g"]])
    # A4_DO_CURRENT: the training call's dO scale is the whole dO's amax (its sc[3]), not the sub-problem's
    nb["do_scale"] = train[5][3:4].clone() if fa.DO_CURRENT else None
    sav = {k: getattr(fa, k) for k in SWITCHES}
    s4n = s2._S4F["n"]
    fa.NB_QUIET[0] += 1
    try:
        r = _replay(nb, do_s, nb["sch"], 0)
        repro = _repro(nb, r, train)
        geo, word = (r["lf"], r["lb"]), r["word"]
        single = _single(nb, r)
        ch = {"kernel": _chained(nb, r)}
        del r
        if nb["sch"] != 0:
            ch["plain"] = _chained(nb, _replay(nb, do_s, 0, 0))
        else:
            ch["plain"] = ch["kernel"]
        if nb["sch"] == 4 and KAPPA:
            for name, fs in (("fs1", 1), ("fs2", 2)):
                ch[name] = _chained(nb, _replay(nb, do_s, 4, fs))
    finally:
        for k, v in sav.items():
            setattr(fa, k, v)
        fa.NB_QUIET[0] -= 1
        s2._S4F["n"] = s4n
    return _records(nb, ch, single, repro, geo, word)


def _replay(nb, do_s, sch, fs):
    """one forward + backward of the sub-problem at scheme sch (fs: forced sigma) from the cloned pre-call state."""
    fa.SCH, fa.DBG_FS, fa.DBG_NODPS = sch, fs, 0
    fa.DBG, fa.DBG_OPS, fa.CAP = {}, 2, {}
    st = fa.Fp8AttnState(layer=nb["layer"])
    st.deq = nb["deq"].clone()
    st.seed.ctr, st.seed.word = nb["ctr"].clone(), nb["word"].clone()
    st.q_init = st.kv_init = st.do_init = True
    if nb.get("do_scale") is not None:   # the training call's current dO scale, as the delayed one (same dO8 codes)
        st.deq[1:2].copy_(nb["do_scale"])
        fa.DO_CURRENT = False
    kva = nb.get("kv_amax")
    sav = fa.KV_DELAYED, fa.quant_fp8_current
    if kva is not None:   # the training call took the current K / V scales: same path, its whole-tensor amaxes
        fa.KV_DELAYED = False
        fa.quant_fp8_current = lambda xs, scale: _quant_given(kva, xs, scale)
    try:
        o, lse, q8, k8, v8, sc, _ = fa.fp8_attn_fwd(nb["q"], nb["k"], nb["v"], nb["sink"], nb["sm"], nb["ws"], st)
    finally:
        fa.KV_DELAYED, fa.quant_fp8_current = sav
    lf = dict(fa.LAST["fwd"])
    dq, dk, dv, _ = fa.fp8_attn_bwd(do_s, q8, k8, v8, o, lse, sc, nb["sink"], nb["sm"], nb["ws"], st)
    lb = dict(fa.LAST["bwd"])
    miss = [k for k in ("fwd", "dkdv", "dq") if k not in fa.DBG]
    if miss:
        raise RuntimeError(f"no probe dump from {miss} (kernels {lf['kernel']}, {lb['kernels']})")
    word = int(sc.view(torch.int32)[4].item()) & M32 if sch == 4 else None
    return dict(o=o, lse=lse, dq=dq, dk=dk, dv=dv, sc=sc, cap=dict(fa.CAP), dbg=dict(fa.DBG), lf=lf, lb=lb, word=word)


def _repro(nb, r, train):
    q8, k8, v8, o, lse, sc, dq, dk, dv = train
    g, sp, win = nb["g"], nb["sp"], nb["win"]
    cap = r["cap"]
    ops = dict(q8=_nbad(cap["q8"], q8[0:1, :sp, 0:g]), k8=_nbad(cap["k8"], k8[0:1, :sp, 0:1]),
               v8=_nbad(cap["v8"], v8[0:1, :sp, 0:1]), sc=_nbad(r["sc"][:4], sc[:4]))
    hs = g if nb["sch"] != 4 or "packed" in r["lf"]["kernel"] else 1
    out = dict(o=_nbad(r["o"][0, :, :hs], o[0, :sp, :hs]), lse=_nbad(r["lse"][0, :hs], lse[0, :hs, :sp]),
               dq=_nbad(r["dq"][0, :, :hs], dq[0, :sp, :hs]))
    nk = 0
    if win >= 0:
        bnk = r["lb"]["dkdv"][1]
        nk = max(0, (sp - win - 2 * bnk) // bnk * bnk)
        if nk:
            out.update(dk=_nbad(r["dk"][0, :nk], dk[0, :nk, 0:1]), dv=_nbad(r["dv"][0, :nk], dv[0, :nk, 0:1]))
    return dict(ok=all(v == 0 for v in list(ops.values()) + list(out.values())), heads=hs, keys=nk, ops=ops, out=out)


def _ftile(lf, g, s, dev):
    """forward sigma tile of each row h S + q (the forward kernels' tile key with b = hk = 0)."""
    r = torch.arange(g * s, device=dev)
    rows = lf["rows"]
    if "packed" in lf["kernel"]:
        return (r % s) // rows
    return (r // s) * (s // rows) + (r % s) // rows


def _rn(ref):
    """the correctly rounded fp32 value of the fp64 reference (every probed value is an fp32 WMMA / accumulator)."""
    return ref.float().double()


def _ev(val, ref, tile, col=None):
    """(error beyond correct rounding = value - RN_fp32(ref), fp64 reference, sigma tile, column), flattened; column:
    the index of the operand the tile does not cover (shared by every tile: the second clustering of z_2way)."""
    ref = ref.reshape(-1)
    col = None if col is None else col.reshape(-1).contiguous()
    return val.reshape(-1) - _rn(ref), ref, tile.reshape(-1).contiguous(), col


def _chained(nb, r):
    """{product: (error, fp64 reference, sigma tile, column)} of the chained products of one replay (flattened)."""
    g, S, D = nb["g"], nb["sp"], nb["d"]
    R = g * S
    lf, lb, dbg, cap = r["lf"], r["lb"], r["dbg"], r["cap"]
    dev = dbg["fwd"].device
    q8, do8 = _f64(_rows8(cap["q8"], g, S, D)), _f64(_rows8(cap["do8"], g, S, D))
    k8, v8 = _f64(cap["k8"][0, :, 0]), _f64(cap["v8"][0, :, 0])
    out = {}
    # forward dump: [acc R x D | l R | P8 R x S | alpha R x steps]
    f = dbg["fwd"]
    bn = lf["bn"]
    nst = -(-S // bn)
    o1 = R * (D + 1)
    al = f[o1 + R * S:o1 + R * S + R * nst].view(R, nst).double()
    rc = torch.flip(torch.cumprod(torch.flip(al, [1]), 1), [1])   # prod_{i >= j} alpha_i
    w = torch.ones_like(al)
    w[:, :-1] = rc[:, 1:]
    pw = f[o1:o1 + R * S].view(R, S).double() * w.repeat_interleave(bn, dim=1)[:, :S]
    tf = _ftile(lf, g, S, dev)
    cd = torch.arange(D, device=dev)
    out["PV"] = _ev(f[:R * D].view(R, D).double(), pw @ v8, tf[:, None].expand(R, D), cd[None, :].expand(R, D))
    l0 = 256.0 if nb["sink"] is not None else 0.0
    if lf["lsum"] == 1:
        out["Psum"] = _ev(f[R * D:o1].double(), rc[:, 0] * l0 + pw.sum(1), tf)
    del pw, w, rc
    # "@chain": the same products against the correctly rounded fp32 chain of the Scheme 4 step, acc <- RN(RN(alpha acc)
    # + exact step product) (the rescale alpha acc is an fp32 multiply, not exact): the WMMA's own error per step
    p8 = f[o1:o1 + R * S].view(R, S)
    ch_pv = torch.zeros((R, D), dtype=torch.float32, device=dev)
    ch_l = torch.full((R,), l0, dtype=torch.float32, device=dev)
    for j in range(nst):
        a = al[:, j].float()
        blk = p8[:, j * bn:(j + 1) * bn].double()
        ch_pv = ((ch_pv * a[:, None]).double() + blk @ v8[j * bn:(j + 1) * bn]).float()
        ch_l = ((ch_l * a).double() + blk.sum(1)).float()
    out["PV@chain"] = (f[:R * D].double() - ch_pv.double().reshape(-1),) + out["PV"][1:]
    if lf["lsum"] == 1:
        out["Psum@chain"] = (f[R * D:o1].double() - ch_l.double(),) + out["Psum"][1:]
    del al, p8, ch_pv, ch_l
    # dK / dV dump: [dk S x D | dv S x D | P^T8 R x S | dS^T8 R x S] (operand rows h S + q, columns = keys)
    kd = dbg["dkdv"]
    o2 = 2 * S * D
    tk = (torch.arange(S, device=dev) // lb["dkdv"][1])[:, None].expand(S, D)
    ck = cd[None, :].expand(S, D)
    out["dV"] = _ev(kd[S * D:o2].view(S, D).double(), kd[o2:o2 + R * S].view(R, S).double().T @ do8, tk, ck)
    out["dK"] = _ev(kd[:S * D].view(S, D).double(), kd[o2 + R * S:o2 + 2 * R * S].view(R, S).double().T @ q8, tk, ck)
    # dQ dump: [dq R x D | dS8 R x S]
    qd = dbg["dq"]
    tq = ((torch.arange(R, device=dev) % S) // lb["dq"][0])[:, None].expand(R, D)
    out["dQ"] = _ev(qd[:R * D].view(R, D).double(), qd[R * D:R * D + R * S].view(R, S).double() @ k8, tq,
                    cd[None, :].expand(R, D))
    return out


def _single(nb, r):
    """{product: (kernel stats, plain stats, kappa stats or None)} of the single-WMMA products."""
    g, S, D = nb["g"], nb["sp"], nb["d"]
    R = g * S
    cap, lf, lb = r["cap"], r["lf"], r["lb"]
    dev = cap["q8"].device
    qpos = torch.arange(R, device=dev) % S
    n = torch.arange(S, device=dev)
    ok = n[None, :] <= qpos[:, None]
    if nb["win"] >= 0:
        ok &= n[None, :] >= qpos[:, None] - nb["win"]
    tiles = dict(f=_ftile(lf, g, S, dev)[:, None].expand(R, S)[ok],
                 kv=(n // lb["dkdv"][1])[None, :].expand(R, S)[ok],
                 q=(qpos // lb["dq"][0])[:, None].expand(R, S)[ok])
    # second clustering (z_2way): the operand index the tile does not cover (keys for query-row tiles, rows for key tiles)
    kcol = n[None, :].expand(R, S)[ok]
    cols = dict(f=kcol, kv=torch.arange(R, device=dev)[:, None].expand(R, S)[ok], q=kcol)
    s4 = nb["sch"] == 4
    sites = {"QK": (("QK", "QKF", "f", nb["qk"]), ("QK_dkdv", "QKB", "kv", nb["qk"]), ("QK_dq", "QKQ", "q", nb["qk"])),
             "dP": (("dP_dkdv", "DPB", "kv", s4), ("dP_dq", "DQ", "q", s4))}
    ops = {"QK": (_rows8(cap["q8"], g, S, D), cap["k8"][0, :, 0].contiguous()),
           "dP": (_rows8(cap["do8"], g, S, D), cap["v8"][0, :, 0].contiguous())}
    out = {}
    for op, (a8, b8) in ops.items():
        ref = (_f64(a8) @ _f64(b8).T)[ok]
        rn = _rn(ref)
        ep = _wmma(a8, b8, False)[ok].double() - rn
        em = _wmma(a8, b8, True)[ok].double() - rn
        ps = None
        for name, salt, tk, sig in sites[op]:
            tile = tiles[tk]
            ek = torch.where(_sigma(r["word"], signs.SALTS[salt], tile) > 0, ep, em) if sig else ep
            col = cols[tk]
            pt = _stats(ep, ref, tile, col)
            out[name] = (_stats(ek, ref, tile, col) if sig else pt, pt, _kstats(ep, em, ref, tile, col) if s4 else None)
        del ref, rn, ep, em
    return out


# ----------------------------------------------------------------------------------------------
# statistics, records
# ----------------------------------------------------------------------------------------------
def _z(m, se):
    if se > 0:
        return m / se
    return 0.0 if m == 0 else math.copysign(1e9, m)


def _cl_var(e, key, m):
    """cluster-robust variance of mean(e), clusters = the values of key (small-sample factor G / (G - 1)); G."""
    et = torch.bincount(key, weights=e)
    nt = torch.bincount(key).to(e.dtype)
    keep = nt > 0
    et, nt = et[keep], nt[keep]
    t = int(keep.sum())
    return float((et - nt * m).pow(2).sum()) * t / max(t - 1, 1) / e.numel() ** 2, t


def _tile_se(e, tile, m):
    """cluster-robust standard error of mean(e) over the sigma tiles; the number of tiles."""
    v, t = _cl_var(e, tile, m)
    return math.sqrt(v), t


def _se2(e, tile, col, m):
    """two-way cluster-robust standard error (Cameron-Gelbach-Miller) of mean(e): sigma tiles x columns (the operand
    index the tile does not cover: every tile shares it, so a column effect is common to all tiles). col None: tiles."""
    vt, _ = _cl_var(e, tile, m)
    if col is None:
        return math.sqrt(vt)
    vc, _ = _cl_var(e, col, m)
    vi, _ = _cl_var(e, tile * (int(col.max()) + 1) + col, m)
    v = vt + vc - vi
    return math.sqrt(v if v > 0 else max(vt, vc))


def _stats(e, ref, tile, col=None):
    """e = value - RN_fp32(fp64 reference) (flattened): the error beyond correct rounding, the pass metric (a correctly
    rounded product has e = 0; the rounding of the output itself is not the WMMA bias). tile: sigma tile per element
    (the clusters of z_tile: one Scheme 4 sigma per program tile, so elements of a tile are not independent).
    z_2way: mean(e) / the two-way (tiles x columns) cluster-robust standard error: the bias test of an error without
    a random sigma (plain, Scheme 1, kappa), where column effects shared by all tiles do not average out.
    *_total: the same for value - ref (rounding included); rn_bias: the bias of correct rounding alone."""
    n = e.numel()
    rr = float(ref.pow(2).mean().sqrt()) or 1.0
    m = float(e.mean())
    sd = float(e.std()) if n > 1 else 0.0
    es = float(e.pow(2).sum())
    se, t = _tile_se(e, tile, m)
    r = _rn(ref) - ref
    et = e + r
    mt = float(et.mean())
    nz = e != 0
    return dict(bias=m / rr, ci95=1.96 * sd / math.sqrt(n) / rr,
                below=float((e[nz] < 0).double().mean()) if bool(nz.any()) else float("nan"),
                rms=math.sqrt(es / n) / rr,
                snr_db=10 * math.log10(float(ref.pow(2).sum()) / es) if es > 0 else 999.0,
                n=int(n), tiles=t, z_iid=_z(m, sd / math.sqrt(n)), z_tile=_z(m, se), z_2way=_z(m, _se2(e, tile, col, m)),
                frac_exact=1.0 - float(nz.double().mean()),
                bias_total=mt / rr, z_tile_total=_z(mt, _tile_se(et, tile, mt)[0]), rn_bias=float(r.mean()) / rr)


def _kstats(ep, em, ref, tile, col=None):
    """forced sigma +1 / -1 errors (beyond correct rounding): kappa = (e+ + e-) / 2, the error Scheme 4 leaves in
    expectation over sigma (its bias); d = (e+ - e-) / 2 the sigma-carried part. z = mean(kappa) / its two-way
    (tiles x columns) cluster-robust standard error (the bias test); s4_sd = the Scheme 4 noise of mean(e) (tile sums of d);
    z_noise = mean(kappa) / s4_sd (the residual bias against one step's Scheme 4 noise)."""
    n = ep.numel()
    rr = float(ref.pow(2).mean().sqrt()) or 1.0
    ke = (ep + em) * 0.5
    k = float(ke.mean())
    sd4 = float(torch.bincount(tile, weights=(ep - em) * 0.5).pow(2).sum().sqrt()) / n
    return dict(bias=k / rr, z=_z(k, _se2(ke, tile, col, k)), z_noise=_z(k, sd4), s4_sd=sd4 / rr,
                plus_bias=float(ep.mean()) / rr, minus_bias=float(em.mean()) / rr)


def _verdict(sch, ks, ps, kap):
    if sch == 0:
        return "plain-arm"
    if kap is not None:
        ok = abs(kap["z"]) <= Z_ARM and abs(ks["z_tile"]) <= Z_OUT
    elif sch == 4:
        ok = abs(ks["z_tile"]) <= Z_ARM
    else:   # Scheme 1: no random sigma, column effects do not average out
        ok = abs(ks["z_2way"]) <= Z_ARM
    if not ok:
        return "fail"
    return "pass" if ps["z_2way"] <= Z_CTRL else "weak-control"


def _records(nb, ch, single, repro, geo, word):
    lf, lb = geo
    sch = nb["sch"]
    prod = dict(fa.products("fwd", sch, nb["qk"], lf["lsum"] == 1), **fa.products("bwd", sch, nb["qk"], False))
    fwd = set(fa.products("fwd", sch, nb["qk"], True))
    g, sp, d = nb["g"], nb["sp"], nb["d"]
    kk = dict(QK=d, QK_dkdv=d, QK_dq=d, dP_dkdv=d, dP_dq=d, PV=sp, Psum=sp, dV=g * sp, dK=g * sp, dQ=sp)
    common = dict(kind="attn", layer=nb["layer"], scheme={0: "plain", 1: "s1", 4: "s4"}[sch], window=nb["win"],
                  S_probe=sp, heads=g, fwd_kernel=lf["kernel"], bwd_kernels=list(lb["kernels"]), word=word,
                  repro=repro)
    recs = []
    for p in ORDER:
        if p in single:
            ks, ps, kap = single[p]
        elif p in ch["kernel"]:
            ks, ps = _stats(*ch["kernel"][p]), _stats(*ch["plain"][p])
            kap = None
            if "fs1" in ch:
                ep, ref, tile, col = ch["fs1"][p]
                kap = _kstats(ep, ch["fs2"][p][0], ref, tile, col)
        else:
            continue
        rec = dict(common, type="fwd" if p in fwd else "bwd", gemm=p, K=kk[p], product_scheme=prod.get(p),
                   kernel=ks, plain_rerun=ps, verdict=_verdict(sch, ks, ps, kap))
        if kap is not None:
            rec["kappa"] = kap
        pc = p + "@chain"
        if pc in ch["kernel"]:   # diagnostics: vs the correctly rounded fp32 chain (not part of the verdict)
            rec["chain"] = dict(kernel=_stats(*ch["kernel"][pc]))
            if "fs1" in ch:
                ep, ref, tile, col = ch["fs1"][pc]
                rec["chain"]["kappa"] = _kstats(ep, ch["fs2"][pc][0], ref, tile, col)
        recs.append(rec)
    return recs
