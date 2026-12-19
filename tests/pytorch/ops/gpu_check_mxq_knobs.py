###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""gfx1250 check of the MXFP8 experiment knobs (ops/mxq_knobs.py); one GPU, a few minutes. Not a pytest file.

  python3 gpu_check_mxq_knobs.py --old <HEAD copy of quant_mxfp8_dual_kernel.py> [--quick]
  (run it once plain and once with NUMBUG_SCHEME=s4; the tree with the knobs first on PYTHONPATH)

  1 default path: the knob-free MX dual quant (--old) and the new one give the same bytes (FastLaunch on and off);
    MXFP8GemmGfx1250Function with every knob unset = old quant + gemm_nt, bit for bit (fwd, dgrad, wgrad)
  2 SR (PRIMUS_TURBO_MXQ_SR): kernel = torch reference (mxq_knobs.mx_quant_ref) bit for bit, RNE too; rerun with the
    same keys identical, other keys different; exact zeros stay zero; unbiased on a census shape
  3 shrink fix (PRIMUS_TURBO_MXQ_SHRINK_FIX): sum(Y_q Y) / sum(Y Y) - 1 vs fp32 for fwd / dgrad / wgrad, off and on,
    FLUX shapes incl. the padded modulation shape; the fp32-output GEMM rounded to bf16 = the bf16-output GEMM
  4 BF16 backward (PRIMUS_TURBO_MXFP8_BWD_BF16): forward = the default forward; dgrad / wgrad = torch linear backward
  5 all three together: finite; step-time cost of each knob per shape
Prints PASS / FAIL lines and exits 1 on any FAIL.
"""
import argparse
import importlib.util
import os
import sys
import time

os.environ.setdefault("PRIMUS_TURBO_FP8_BLOCK_KERNEL", "dsv4up")
os.environ.setdefault("PRIMUS_TURBO_MXFP8_WGRAD_FUSE", "0")
for _v in ("PRIMUS_TURBO_MXQ_SHRINK_FIX", "PRIMUS_TURBO_MXQ_SR", "PRIMUS_TURBO_MXFP8_BWD_BF16"):
    if os.environ.get(_v, "") not in ("", "0"):
        sys.exit(f"unset {_v}: the script switches the knobs itself")

import torch  # noqa: E402

from primus_turbo import triton_fast_launch as _FL  # noqa: E402
from primus_turbo.gluon.quantization import quant_mxfp8_dual_kernel as mxq  # noqa: E402
from primus_turbo.pytorch.core.low_precision import (  # noqa: E402
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
)
from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g  # noqa: E402
from primus_turbo.pytorch.ops import gemm_mxfp8_gfx1250 as mxg  # noqa: E402
from primus_turbo.pytorch.ops import mxq_knobs as K_  # noqa: E402
from primus_turbo.pytorch.ops import scheme2 as s2  # noqa: E402

FAILS = []
CFG = Float8QuantConfig(granularity=ScalingGranularity.MX_BLOCKWISE, format=Format.E4M3, block_size=32,
                        scale_dtype=ScaleDtype.E8M0)
DEV = "cuda"
F8 = torch.float8_e4m3fn


def log(*a):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}Z]", *a, flush=True)


def check(name, ok, info=""):
    log(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        FAILS.append(name)


def step(it=1):
    """Same sign-scheme call indices for two runs that must match (Scheme 4 tile signs depend on them)."""
    s2.set_iteration(it)
    K_.sr_reset()


def knobs(shrink=False, sr=False, bf16=False, impl="triton"):
    K_.SHRINK_FIX, K_.SR, K_.BWD_BF16, K_.SHRINK_IMPL = shrink, sr, bf16, impl


def rnd(R, C, seed, scale=1.0, heavy=False):
    gg = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(R, C, generator=gg, device=DEV)
    if heavy:
        x = x * torch.exp(torch.randn(R, 1, generator=gg, device=DEV) * 1.5)
    return (x * scale).to(torch.bfloat16)


def u8(t):
    return t.view(torch.uint8)


def same(a, b):
    return a is None and b is None or torch.equal(u8(a) if a.dtype == F8 else a, u8(b) if b.dtype == F8 else b)


def proj(yq, y):
    yq, y = yq.double(), y.double()
    return ((yq * y).sum() / (y * y).sum() - 1).item()


def load_old(path):
    spec = importlib.util.spec_from_file_location("mxq_old_head", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fn_run(a, w, gy):
    a = a.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    y = mxg.MXFP8GemmGfx1250Function.apply(a, w, torch.bfloat16, CFG, None)
    y.backward(gy)
    torch.cuda.synchronize()
    return y.detach(), a.grad, w.grad


def ref_run(old, a, w, gy):
    """The knob-free MXFP8GemmGfx1250Function written out with the old quant (plain / Scheme 4: no producer signs)."""
    s2.set_type("fwd", "dense_mx")
    ar, asc, at, atsc = old.mx_quant_dual(a, F8)
    wq, wsc, wt, wtsc = old.mx_quant_dual(w, F8)
    y = g.gemm_nt(ar, wq, asc, wsc, torch.bfloat16)
    gr, gsc, gt, gtsc = old.mx_quant_dual(gy, F8)
    s2.set_type("dgrad", "dense_mx")
    da = g.gemm_nt(gr, wt, gsc, wtsc, torch.bfloat16)
    s2.set_type("wgrad", "dense_mx")
    dw = g.gemm_nt(gt, at, gtsc, atsc, torch.bfloat16)
    torch.cuda.synchronize()
    return y, da, dw


SHAPES = [  # (M tokens, N out, K in, real rows): FLUX.1 block Linears at MBS 16 (double: M = 256 * 16, single: 512 * 16)
    (4096, 9216, 3072, 0),  # double qkv
    (4096, 3072, 12288, 0),  # double mlp.2
    (8192, 3072, 15360, 0),  # single linear2
    (1024, 18432, 3072, 16),  # double modulation (FLUX_MXFP8_MOD=pad), 16 real rows padded to 1024
]


def operands(M, N, K, real, seed, heavy=False):
    a = rnd(M, K, seed, heavy=heavy)
    w = rnd(N, K, seed + 1, 0.02)
    gy = rnd(M, N, seed + 2, 1e-3)
    if real:
        a[real:] = 0
        gy[real:] = 0
    return a, w, gy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="HEAD copy of quant_mxfp8_dual_kernel.py (knob-free)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.cuda.init()
    log("device", torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).gcnArchName,
        "scheme", s2.SCHEME or "plain", "fast_launch", _FL.ENABLED)
    if not mxg.enabled():
        sys.exit("gemm_mxfp8_gfx1250 not enabled (gfx1250 + Gluon needed)")
    old = load_old(args.old)
    step()
    knobs()
    fl0 = _FL.ENABLED

    # ---------------------------------------------------------------- 1 default path
    for fl in (False, True):
        _FL.ENABLED = fl
        for (R, C) in ((4096, 3072), (4096, 12288), (4096, 15360), (9216, 3072), (3072, 12288), (1024, 3072)):
            x = rnd(R, C, R + C, heavy=True)
            x[:7] = 0
            o, n = old.mx_quant_dual(x, F8), mxq.mx_quant_dual(x, F8)
            torch.cuda.synchronize()
            check(f"1 default quant bytes = HEAD  {R}x{C} fast_launch={fl}", all(same(p, q) for p, q in zip(o, n)))
    _FL.ENABLED = fl0
    for (M, N, K, real) in SHAPES[: 2 if args.quick else 4]:
        a, w, gy = operands(M, N, K, real, 11, heavy=True)
        step()
        r = fn_run(a, w, gy)
        step()
        e = ref_run(old, a, w, gy)
        check(f"1 default MXFP8GemmGfx1250Function = HEAD quant + gemm_nt  {M}x{N}x{K}",
              all(torch.equal(p, q) for p, q in zip(r, e)))

    # ---------------------------------------------------------------- 2 SR
    for fl in (False, True):
        _FL.ENABLED = fl
        for (R, C) in ((512, 3072), (256, 15360), (1024, 3072)):
            x = rnd(R, C, 7 + R, heavy=True)
            x[:, 256:320] = 0
            x[3] = 0
            if R == 1024:
                x[16:] = 0  # modulation padding
            step(5)
            kr, kt = K_.sr_keys("a")
            qr, er, qt, et = mxq.mx_quant_dual(x, F8, sr=(kr, kt))
            q2 = mxq.mx_quant_dual(x, F8, sr=(kr, kt))
            q3 = mxq.mx_quant_dual(x, F8, sr=(K_._i32(kr + 1), K_._i32(kt + 1)))
            q0 = mxq.mx_quant_dual(x, F8)
            torch.cuda.synchronize()
            xc = x.cpu()
            rq, re = K_.mx_quant_ref(xc, key=kr)
            tq, te = K_.mx_quant_ref(xc.t().contiguous(), key=kt, col_copy=True)
            nq, ne = K_.mx_quant_ref(xc)
            ntq, nte = K_.mx_quant_ref(xc.t().contiguous())
            tag = f"{R}x{C} fast_launch={fl}"
            check(f"2 SR row copy = torch reference  {tag}", torch.equal(u8(qr).cpu(), u8(rq)),
                  f"mismatch {(u8(qr).cpu() != u8(rq)).sum().item()}")
            check(f"2 SR column copy = torch reference  {tag}", torch.equal(u8(qt).cpu(), u8(tq)),
                  f"mismatch {(u8(qt).cpu() != u8(tq)).sum().item()}")
            check(f"2 SR scales = RNE scales = reference  {tag}",
                  torch.equal(er, q0[1]) and torch.equal(et, q0[3])
                  and torch.equal(K_.unpack_scales(er.cpu(), R, C).int() - 127, re)
                  and torch.equal(K_.unpack_scales(et.cpu(), C, R).int() - 127, te))
            check(f"2 RNE kernel = torch reference  {tag}",
                  torch.equal(u8(q0[0]).cpu(), u8(nq)) and torch.equal(u8(q0[2]).cpu(), u8(ntq)))
            check(f"2 SR rerun bit-identical, other key differs  {tag}",
                  all(same(p, q) for p, q in zip((qr, er, qt, et), q2)) and not torch.equal(u8(qr), u8(q3[0]))
                  and not torch.equal(u8(qt), u8(q3[2])))
            z = (x == 0)
            check(f"2 SR exact zeros stay zero  {tag}",
                  bool(((u8(qr) & 0x7F)[z] == 0).all()) and bool(((u8(qt) & 0x7F)[z.t()] == 0).all()))
    _FL.ENABLED = fl0
    x = rnd(4096, 3072, 99)
    n = 8 if args.quick else 16
    ps = []
    for i in range(n):
        qr, er, _, _ = mxq.mx_quant_dual(x, F8, sr=(K_._i32(0x9E3779B1 * (i + 1)), 0), col=False)
        ps.append(proj(K_.dequant(qr, K_.unpack_scales(er, 4096, 3072)), x.float()))
    q0 = mxq.mx_quant_dual(x, F8, col=False)
    p_rne = proj(K_.dequant(q0[0], K_.unpack_scales(q0[1], 4096, 3072)), x.float())
    t = torch.tensor(ps, dtype=torch.float64)
    p, se = t.mean().item(), (t.std() / n ** 0.5).item()
    check("2 SR unbiased 4096x3072 (projection, mean over keys)", abs(p) < 4 * se + 1e-6 and p_rne < -20 * se,
          f"SR {p:+.2e} +- {se:.1e}  RNE {p_rne:+.2e}")

    # ---------------------------------------------------------------- 3 shrink fix
    for (M, N, K, real) in SHAPES[: 2 if args.quick else 4]:
        a, w, gy = operands(M, N, K, real, 21)
        y = a.float() @ w.float().t()
        dx = gy.float() @ w.float()
        dw = gy.float().t() @ a.float()
        res = {}
        for on in (False, True):
            knobs(shrink=on)
            step()
            yq, dxq, dwq = fn_run(a, w, gy)
            res[on] = (proj(yq.float(), y), proj(dxq.float(), dx), proj(dwq.float(), dw))
        knobs()
        info = "  ".join(f"{t} off {res[False][i]:+.2e} on {res[True][i]:+.2e}" for i, t in enumerate(("fwd", "dgrad", "wgrad")))
        check(f"3 shrink fix sum(YqY)/sum(YY)-1 {M}x{N}x{K} real={real or M}",
              all(r < -8e-4 for r in res[False])
              and all(abs(r1) < max(2.5e-4, 0.2 * abs(r0)) for r0, r1 in zip(res[False], res[True])), info)
        ar, asc, at, atsc = mxq.mx_quant_dual(a, F8)
        wq, wsc, _, _ = mxq.mx_quant_dual(w, F8, col=False)
        cs = {}
        for impl in ("triton", "torch"):
            knobs(impl=impl)
            cs[impl] = (K_.shrink_c_packed(a, ar, asc).item(), K_.shrink_c_packed(a.t(), at, atsc).item(),
                        K_.shrink_c_packed(w, wq, wsc).item())
        knobs()
        check(f"3 shrink c: one-pass Triton sums = torch expression  {M}x{N}x{K}",
              all(abs(p - q) < 2e-6 for p, q in zip(cs["triton"], cs["torch"])),
              f"c-1 triton {[f'{v - 1:+.3e}' for v in cs['triton']]} torch {[f'{v - 1:+.3e}' for v in cs['torch']]}")
        step()
        s2.set_type("fwd", "dense_mx")  # raw gemm_nt: declare the pass (NUMBUG_COUNT / sign schemes require it)
        y16 = g.gemm_nt(ar, wq, asc, wsc, torch.bfloat16)
        step()
        s2.set_type("fwd", "dense_mx")
        y32 = g.gemm_nt(ar, wq, asc, wsc, torch.float32)
        torch.cuda.synchronize()
        check(f"3 fp32-output GEMM rounded = bf16-output GEMM  {M}x{N}x{K}", torch.equal(y32.to(torch.bfloat16), y16))

    # ---------------------------------------------------------------- 4 BF16 backward
    for (M, N, K, real) in SHAPES[: 2 if args.quick else 4]:
        a, w, gy = operands(M, N, K, real, 31)
        step()
        y0, _, _ = fn_run(a, w, gy)
        knobs(bf16=True)
        step()
        y1, da1, dw1 = fn_run(a, w, gy)
        knobs()
        al = a.detach().clone().requires_grad_(True)
        wl = w.detach().clone().requires_grad_(True)
        torch.nn.functional.linear(al, wl).backward(gy)
        torch.cuda.synchronize()
        check(f"4 BF16 bwd: fwd = default fwd, dgrad / wgrad = torch linear backward  {M}x{N}x{K}",
              torch.equal(y0, y1) and torch.equal(da1, al.grad) and torch.equal(dw1, wl.grad),
              f"max|ddx| {(da1.float() - al.grad.float()).abs().max().item():.2e} "
              f"max|ddw| {(dw1.float() - wl.grad.float()).abs().max().item():.2e}")

    # ---------------------------------------------------------------- 5 all on; cost
    for (M, N, K, real) in SHAPES[: 2 if args.quick else 4]:
        a, w, gy = operands(M, N, K, real, 41)
        knobs(True, True, True)
        step()
        r = fn_run(a, w, gy)
        knobs(True, True, False)
        step()
        r2 = fn_run(a, w, gy)
        knobs()
        check(f"5 all knobs finite  {M}x{N}x{K}", all(bool(torch.isfinite(t.float()).all()) for t in r + r2))
        ms = {}
        for name, kk in (("off", {}), ("shrink", {"shrink": True}), ("shrink_torch", {"shrink": True, "impl": "torch"}),
                         ("sr", {"sr": True}), ("bf16bwd", {"bf16": True})):
            knobs(**kk)
            for _ in range(2):
                step()
                fn_run(a, w, gy)
            t0 = time.perf_counter()
            for _ in range(5):
                step()
                fn_run(a, w, gy)
            ms[name] = (time.perf_counter() - t0) / 5 * 1e3
        knobs()
        log(f"COST fwd+bwd {M}x{N}x{K}: " + "  ".join(f"{k} {v:.2f} ms ({(v / ms['off'] - 1) * 100:+.0f}%)"
                                                     for k, v in ms.items()))
    log("RESULT", "FAIL " + ", ".join(FAILS) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
