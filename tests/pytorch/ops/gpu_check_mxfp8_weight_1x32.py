###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""gfx1250 check of the MXFP8 weight quantization on GPT-OSS-20B shapes: every weight cast the training path makes must
equal the Transformer Engine 1x32 rule byte for byte, in both copies. One GPU, about 2 minutes. Not a pytest file.

  python3 gpu_check_mxfp8_weight_1x32.py [--experts 16] [--json out.json]

The parent runs three child processes (scheme2 and envs read their knobs at import):
  plain   default knobs (the weights must follow the 1x32 rule)
  s4h     NUMBUG_SCHEME=s4 PRIMUS_TURBO_S4_SIGN=hash (Scheme 4 content-hash signs; the kernels apply the signs, so the
          quantized weights must be the same 1x32 bytes)
  2d      PRIMUS_TURBO_MXFP8_WEIGHT_2D_BLOCK=1 (opt-out: the weights must follow the 32x32 tile rule, except in the
          padded dense path's Gluon dual quantization, which is 1x32 with either recipe, as before)
Each child runs the production calls with BF16 weights of the model's shapes (init scale, plus outlier rows / columns):
  dense    qkv W [5120, 2880], proj W [2880, 4096]: gemm_fp8(x, W, trans_b=True), forward + backward
           (PRIMUS_TURBO_FP8_PAD=1: the padded dsv4up path, weights through the Gluon dual quant)
  grouped  fc1 W [E, 5760, 2880], fc2 W [E, 2880, 2880]: grouped_gemm_fp8(x, W, group_lens, trans_b=True), forward +
           backward (weights through quantize_fp8_with_trans)
  cached   create_quantized_weight(W, need_weight_transpose_cache=True) on the same weights (weight-cache path)
Every quantizer call whose source is one of these weights (wrappers around quantize_mxfp8_impl and mx_quant_dual) is
compared with the rule on the real (unpadded) blocks:
  row-wise copy: 32-element blocks along the input features (forward K); column-wise copy: along the output features
  (dgrad K); 2d: one block per 32 x 32 tile for both copies.
  E8M0 byte = e + 127, 2^e = fl32(amax * fl32(1/448)) rounded up to a power of two (computed on the CPU from the bits);
  codes = RNE(satfinite(x * 2^-e)) with 2^-e built from the exponent bits (no ldexp: GPU torch.ldexp is not exact on
  every build).
Gates: every expected call seen in both copies, 0 scale-byte and 0 data-byte mismatches, and the 1x32 children's copies
differ from the 32x32 tiles (so the check can see the recipe). Also prints the quantizer time of one fc1 / fc2 weight
cast per recipe (information). Prints PASS / FAIL, exits 1 on any FAIL.
"""
import argparse
import json
import os
import subprocess
import sys
import time

FMAX = 448.0
MODES = {
    "plain": {},
    "s4h": {"NUMBUG_SCHEME": "s4", "PRIMUS_TURBO_S4_SIGN": "hash"},
    "2d": {"PRIMUS_TURBO_MXFP8_WEIGHT_2D_BLOCK": "1"},
}
SCHEME_ENV = ("NUMBUG_SCHEME", "PRIMUS_TURBO_S4_SIGN", "NUMBUG_S3_FUSED", "PRIMUS_TURBO_MXFP8_WEIGHT_2D_BLOCK")


# ---------------------------------------------------------------------------------------------- reference rule
def pow2_f32(e):
    """exact FP32 2^e (int tensor e in [-149, 127]) from the bits"""
    import torch

    e = e.to(torch.int32)
    nrm = (e.clamp(-126, 127) + 127) << 23
    sub = torch.ones_like(e) << (e.clamp(-149, -127) + 149)
    return torch.where(e >= -126, nrm, sub).contiguous().view(torch.float32)


def te_e8(amax):
    """TE UE8M0 byte of amax (FP32, NaN-free): fl32(amax * fl32(1/448)) rounded up to a power of two, on the CPU"""
    import torch

    val = amax.detach().float().cpu().contiguous() * torch.tensor(1.0 / FMAX, dtype=torch.float32)
    b = val.view(torch.int32)
    ex, man = (b >> 23) & 0xFF, b & 0x7FFFFF
    up = (man > 0) & (ex != 0xFE) & ~((ex == 0) & (man <= 0x400000))
    return (ex + up.to(torch.int32)).to(amax.device)


def rule_q(x, e8):
    """E4M3 codes (uint8) of x (FP32) with UE8M0 bytes e8 (broadcastable to x)"""
    import torch

    return (x * pow2_f32(127 - e8)).clamp(-FMAX, FMAX).to(torch.float8_e4m3fn).view(torch.uint8)


def rule_1x32(src):
    """src [R, K] -> (codes [R, K] uint8, bytes [R, K/32] int32, all-zero block mask): blocks of 32 along K"""
    R, K = src.shape
    xb = src.float().reshape(R, K // 32, 32)
    am = xb.abs().amax(-1)
    e8 = te_e8(am)
    return rule_q(xb, e8.unsqueeze(-1)).reshape(R, K), e8, am == 0


def rule_32x32(w, col):
    """w [N, K] under 32 x 32 tiles -> (codes, bytes [rows, cols/32], all-zero block mask) of the row-wise copy [N, K]
    or, col, of the column-wise copy [K, N]"""
    N, K = w.shape
    am = w.float().abs().view(N // 32, 32, K // 32, 32).amax(dim=(1, 3))  # [N/32, K/32]
    e8 = te_e8(am)
    q = rule_q(w.float(), e8.repeat_interleave(32, 0).repeat_interleave(32, 1))
    if col:
        return q.t().contiguous(), e8.t().repeat_interleave(32, 0), (am == 0).t().repeat_interleave(32, 0)
    return q, e8.repeat_interleave(32, 0), (am == 0).repeat_interleave(32, 0)


# ---------------------------------------------------------------------------------------------- child
class Cap:
    """weight source data_ptr -> name; captured quantizer outputs per weight"""

    def __init__(self):
        self.w, self.calls, self.errors = {}, [], []


CAP = Cap()


def _install():
    import importlib

    from primus_turbo.gluon.quantization import quant_mxfp8_dual_kernel as qd
    from primus_turbo.pytorch.ops import scheme2 as s2

    qi = importlib.import_module("primus_turbo.pytorch.kernels.quantization.quantization_impl")
    orig_q, orig_d = qi.quantize_mxfp8_impl, qd.mx_quant_dual

    def quantize_mxfp8_impl(x, out_dtype, axis, block_size, with_trans=False, scaling_recipe=None,
                            scaling_recipe_for_trans=None):
        out = orig_q(x, out_dtype, axis, block_size, with_trans, scaling_recipe, scaling_recipe_for_trans)
        nm = CAP.w.get(x.data_ptr()) if x.dim() in (2, 3) else None
        if nm is not None:
            if with_trans:
                CAP.calls.append((nm, "hip_dual", "row", x, out[0], out[1]))
                CAP.calls.append((nm, "hip_dual", "col", x, out[2], out[3]))
            else:
                col = axis in ((1, -2) if x.dim() == 3 else (0, -2))
                CAP.calls.append((nm, "hip_single", "col" if col else "row", x, out[0], out[1]))
        return out

    def mx_quant_dual(x, *a, **kw):
        out = orig_d(x, *a, **kw)
        nm = CAP.w.get(x.data_ptr()) if x.dim() == 2 else None
        if nm is not None:
            row = kw.get("row", a[1] if len(a) > 1 else True)
            col = kw.get("col", a[2] if len(a) > 2 else True)
            pad_to = kw.get("pad_to", a[7] if len(a) > 7 else None)
            M, N = pad_to if pad_to is not None else x.shape
            qr, er, qt, et = out
            if row and qr is not None:
                CAP.calls.append((nm, "gluon_dual", "row", x, qr, s2.unpack_scales(er, M, N)))
            if col and qt is not None:
                CAP.calls.append((nm, "gluon_dual", "col", x, qt, s2.unpack_scales(et, N, M)))
        return out

    for m in list(sys.modules.values()):
        if getattr(m, "__name__", "").startswith("primus_turbo"):
            if getattr(m, "quantize_mxfp8_impl", None) is orig_q:
                m.quantize_mxfp8_impl = quantize_mxfp8_impl
            if getattr(m, "mx_quant_dual", None) is orig_d:
                m.mx_quant_dual = mx_quant_dual


def _weight(torch, g, shape, outliers):
    w = torch.randn(*shape, device="cuda", generator=g) * 0.02
    if outliers:  # every 97th output row x30, every 13th input column x4 (heavy channels)
        w[..., ::97, :] *= 30
        w[..., :, ::13] *= 4
    return w.to(torch.bfloat16)


def _check_copy(torch, two_d, which, w2, got_q, got_s):
    """w2 [N, K] source of one weight matrix; got_q / got_s the copy's codes / bytes (row: [N, >=K], col: [K, >=N])"""
    N, K = w2.shape
    if two_d:
        q, e8, z = rule_32x32(w2, which == "col")
    else:
        q, e8, z = rule_1x32(w2 if which == "row" else w2.t().contiguous())
    R, L = q.shape
    gq = got_q.view(torch.uint8)[:R, :L]
    gs = got_s.view(torch.uint8)[:R, :L // 32].to(torch.int32)
    bad_s = gs != e8
    r = {"blocks": int(e8.numel()), "scale_mism": int((bad_s & ~z).sum()),
         "zero_block_scale_mism": int((bad_s & z).sum()), "data_mism": int((gq != q).sum()), "elems": int(q.numel())}
    if not two_d:  # how many dequantized values the 32 x 32 tiles would change (the check can see the recipe)
        q2, e2, _ = rule_32x32(w2, which == "col")
        r["differs_from_32x32_bytes"] = int((e2 != e8).sum())
    return r


def child(a):
    import torch

    from primus_turbo.pytorch.core import low_precision as lp
    from primus_turbo.pytorch.core.quantized_tensor import create_quantized_weight
    from primus_turbo.pytorch.ops import scheme2 as s2
    import primus_turbo.pytorch as pt

    _install()
    two_d = lp.mxfp8_weight_scaling_recipe().use_2d_block
    cfg = lp.Float8QuantConfig(format=lp.Format.E4M3, granularity=lp.ScalingGranularity.MX_BLOCKWISE,
                               block_size=lp.MXFP8_BLOCK_SIZE, scale_dtype=lp.ScaleDtype.E8M0)
    g = torch.Generator(device="cuda").manual_seed(20261220)
    res = {"mode": a.mode, "two_d": two_d, "scheme": s2.SCHEME, "hash": bool(getattr(s2, "HASH", False)),
           "device": torch.cuda.get_device_name(), "cases": [], "errors": []}
    E = a.experts
    T = 4096 * 3  # tokens of the dense calls (multiple of 512, as the padded dsv4up path needs)
    for outl in (False, True):
        tag = "outlier" if outl else "init"
        # dense (qkv, proj): gemm_fp8 fwd + backward
        for name, N, K in (("qkv", 5120, 2880), ("proj", 2880, 4096)):
            W = torch.nn.Parameter(_weight(torch, g, (N, K), outl))
            CAP.w, CAP.calls = {W.data_ptr(): f"{name}.{tag}"}, []
            if hasattr(s2, "set_iteration"):
                s2.set_iteration(1)
            x = (torch.randn(T, K, device="cuda", generator=g)).to(torch.bfloat16).requires_grad_(True)
            y = pt.ops.gemm_fp8(x, W, trans_a=False, trans_b=True, out_dtype=None, config=cfg)
            y.backward(torch.randn_like(y) * 1e-3)
            torch.cuda.synchronize()
            _record(torch, res, "dense", W.detach(), two_d)
            CAP.calls = []
            create_quantized_weight(W.detach(), torch.float8_e4m3fn, cfg, need_weight_transpose_cache=True)
            torch.cuda.synchronize()
            _record(torch, res, "cached", W.detach(), two_d)
            del W, x, y
        # grouped (fc1, fc2): grouped_gemm_fp8 fwd + backward
        for name, N, K in (("fc1", 5760, 2880), ("fc2", 2880, 2880)):
            W = torch.nn.Parameter(_weight(torch, g, (E, N, K), outl))
            CAP.w, CAP.calls = {W.data_ptr(): f"{name}.{tag}"}, []
            if hasattr(s2, "set_iteration"):
                s2.set_iteration(1)
            ms = [0] + [256 * (1 + (i % 5)) for i in range(E - 1)]
            x = torch.randn(sum(ms), K, device="cuda", generator=g).to(torch.bfloat16).requires_grad_(True)
            gl = torch.tensor(ms, dtype=torch.int64, device="cuda")
            y = pt.ops.grouped_gemm_fp8(x, W, gl, trans_b=True, config=cfg)
            y.backward(torch.randn_like(y) * 1e-3)
            torch.cuda.synchronize()
            _record(torch, res, "grouped", W.detach(), two_d)
            CAP.calls = []
            create_quantized_weight(W.detach(), torch.float8_e4m3fn, cfg, need_weight_transpose_cache=True)
            torch.cuda.synchronize()
            _record(torch, res, "cached", W.detach(), two_d)
            del W, x, y
            torch.cuda.empty_cache()
    # quantizer time of one weight cast (both copies), per recipe (information)
    from primus_turbo.pytorch.ops.quantization import quantize_fp8_with_trans

    res["timing_ms"] = {}
    for name, N, K in (("fc1", 5760, 2880), ("fc2", 2880, 2880)):
        W = _weight(torch, g, (E, N, K), False)
        for lab, rec in (("1x32", lp.ScalingRecipe()), ("32x32", lp.ScalingRecipe(use_2d_block=True))):
            def f(W=W, rec=rec):
                return quantize_fp8_with_trans(W, torch.float8_e4m3fn, lp.ScalingGranularity.MX_BLOCKWISE,
                                               block_size=32, scaling_recipe=rec, scaling_recipe_for_trans=rec)

            for _ in range(3):
                f()
            torch.cuda.synchronize()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(20):
                f()
            t1.record()
            torch.cuda.synchronize()
            res["timing_ms"][f"{name}[{E},{N},{K}] {lab}"] = t0.elapsed_time(t1) / 20
        del W
    with open(a.json, "w") as fh:
        json.dump(res, fh, indent=1)
    return 0


def _record(torch, res, path, W, two_d):
    """compare the captured copies of weight W (2-D [N, K] or 3-D [E, N, K]) with the rule"""
    seen = {}
    for nm, kind, which, x, q, s in CAP.calls:
        try:
            Ws = W if W.dim() == 3 else W.unsqueeze(0)
            qs = q if q.dim() == 3 else q.unsqueeze(0)
            ss = s if s.dim() == 3 else s.unsqueeze(0)
            agg = None
            for gi in range(Ws.shape[0]):
                # the Gluon dual quantization of the padded dense path is 1x32 with either recipe
                r = _check_copy(torch, two_d and kind != "gluon_dual", which, Ws[gi], qs[gi], ss[gi])
                agg = r if agg is None else {k: agg[k] + r[k] for k in agg}
            key = (nm, kind, which)
            seen[key] = agg if key not in seen else {k: seen[key][k] + agg[k] for k in agg}
        except Exception as ex:  # noqa: BLE001
            res["errors"].append(f"{path} {nm} {kind} {which}: {ex!r}")
    for (nm, kind, which), r in sorted(seen.items()):
        res["cases"].append({"path": path, "weight": nm, "kernel": kind, "copy": which, **r})
        print(f"  [{res['mode']:5s}] {path:7s} {nm:12s} {kind:10s} {which}: blocks {r['blocks']:9d} scale mism "
              f"{r['scale_mism']} (zero blocks {r['zero_block_scale_mism']}) data mism {r['data_mism']}"
              + (f" | bytes != 32x32 tiles {r['differs_from_32x32_bytes']}"
                 if "differs_from_32x32_bytes" in r else ""),
              flush=True)
    for which in ("row", "col"):
        if not any(k[2] == which for k in seen):
            res["errors"].append(f"{path} {W.shape}: no {which} copy of the weight was quantized")


# ---------------------------------------------------------------------------------------------- parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--json", default="gpu_check_mxfp8_weight_1x32.json")
    ap.add_argument("--child", default=None)
    ap.add_argument("--mode", default=None)
    a = ap.parse_args()
    if a.child:
        a.json = a.child
        return child(a)
    t0, fails, out = time.time(), [], {}
    for mode, extra in MODES.items():
        env = {k: v for k, v in os.environ.items() if k not in SCHEME_ENV}
        env.setdefault("PRIMUS_TURBO_FP8_PAD", "1")
        env.update(extra)
        cj = f"{a.json}.{mode}.json"
        print(f"[{time.time() - t0:6.1f}s] child {mode}: {extra}", flush=True)
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--child", cj, "--mode", mode,
                              "--experts", str(a.experts)], env=env)
        if rc != 0 or not os.path.exists(cj):
            fails.append(f"{mode}: child rc {rc}")
            continue
        r = json.load(open(cj))
        out[mode] = r
        want_2d = mode == "2d"
        if r["two_d"] != want_2d:
            fails.append(f"{mode}: recipe use_2d_block {r['two_d']} (want {want_2d})")
        if mode == "s4h" and not (r["scheme"] == "s4" and r["hash"]):
            fails.append(f"s4h: scheme2 SCHEME {r['scheme']!r} HASH {r['hash']}")
        fails += [f"{mode}: {e}" for e in r["errors"]]
        sm = sum(c["scale_mism"] for c in r["cases"])
        dm = sum(c["data_mism"] for c in r["cases"])
        paths = sorted({(c["path"], c["weight"].split(".")[0], c["copy"]) for c in r["cases"]})
        sets = (("dense", ("qkv", "proj")), ("grouped", ("fc1", "fc2")), ("cached", ("qkv", "proj", "fc1", "fc2")))
        want = {(p, w, c) for p, ws in sets for w in ws for c in ("row", "col")}
        miss = sorted(want - set(paths))
        if miss:
            fails.append(f"{mode}: weight copies not seen {miss}")
        if sm or dm:
            fails.append(f"{mode}: {sm} scale bytes / {dm} data bytes off the {'32x32' if want_2d else '1x32'} rule")
        if not want_2d and not all(c.get("differs_from_32x32_bytes", 0) > 0 for c in r["cases"]):
            fails.append(f"{mode}: some copies have no scale byte that differs from the 32x32 tiles (check blind?)")
        print(f"[{time.time() - t0:6.1f}s] {mode}: {len(r['cases'])} copies, scale mism {sm}, data mism {dm}, "
              f"zero-block scale mism {sum(c['zero_block_scale_mism'] for c in r['cases'])}; quantizer ms "
              + ", ".join(f"{k} {v:.3f}" for k, v in r.get("timing_ms", {}).items()), flush=True)
    with open(a.json, "w") as fh:
        json.dump({"fails": fails, "modes": out}, fh, indent=1)
    for f in fails:
        print(f"FAIL {f}")
    print(f"{'PASS' if not fails else 'FAIL'} gpu_check_mxfp8_weight_1x32 ({time.time() - t0:.0f} s) -> {a.json}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
