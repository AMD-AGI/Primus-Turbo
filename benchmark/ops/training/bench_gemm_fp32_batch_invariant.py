###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Batch-invariant FP32 GEMM benchmark: each precision of ``gemm(..., batch_invariant=True)``
against hipBLASLt (``torch.mm``, FP32 and BF16), on MoE router and dense shapes.

Targets for a float32-accurate mode (``ieee``, ``bf16x6``), per case:
  dense                 hipBLASLt FP32 time
  router, M >= 4096     ``ieee`` time / 1.5
  router, M < 4096      ``ieee`` time (latency bound: just not slower)
A case meets its target at no more than 1.03x the target time. Targets come from this run, or from
``--baseline`` (a CSV this script wrote), so a change is judged against unmodified numbers.

    python benchmark/ops/training/bench_gemm_fp32_batch_invariant.py [--modes ieee bf16x6 ...]
        [--kinds router dense] [-o out.csv] [--baseline base.csv]
"""

import argparse
import math

import pandas as pd
import torch
import triton
from tabulate import tabulate

from primus_turbo.pytorch.ops import gemm

ROUTERS = [  # (name, K = hidden, N = experts)
    ("deepseek-v3", 7168, 256),
    ("qwen3-235b-a22b", 4096, 128),
    ("gpt-oss-120b", 2880, 128),
    ("llama4-maverick", 5120, 128),
]
ROUTER_TOKENS = (1, 16, 64, 256, 1024, 4096, 16384)
DENSE = [("dense", 8192, 4096, 8192), ("square", 4096, 4096, 4096)]  # (name, M, K, N)
MODES = ["ieee", "bf16x6", "bf16x3", "bf16", "blas-fp32", "blas-bf16"]
FP32_ACCURATE = ("ieee", "bf16x6")
NOISE = 1.03


def cases(kinds):
    out = []
    if "router" in kinds:
        out += [("router", f"{name} M={m}", m, k, n) for name, k, n in ROUTERS for m in ROUTER_TOKENS]
    if "dense" in kinds:
        out += [("dense", f"{name} {m}x{k}x{n}", m, k, n) for name, m, k, n in DENSE]
    return out


def run_mode(mode, a, w):
    if mode == "blas-fp32":
        return lambda: torch.mm(a, w.t())
    if mode == "blas-bf16":
        a16, w16 = a.bfloat16(), w.bfloat16()
        return lambda: torch.mm(a16, w16.t())
    return lambda: gemm(a, w, trans_b=True, batch_invariant=True, precision=mode)


def fp32_class(c, a, w):
    """Median and max of |c - exact| / (|A| @ |B|) (float32 class: <= 3e-8 and <= 1e-6)."""
    ref = a.double() @ w.double().t()
    scale = a.double().abs() @ w.double().abs().t()
    err = (c.double() - ref).abs() / scale.clamp_min(torch.finfo(torch.float64).tiny)
    return float(err.median()) <= 3e-8 and float(err.max()) <= 1e-6


def target_us(kind, m, row, base):
    src = base if base is not None else row
    if kind == "dense":
        return src.get("blas-fp32_us")
    ieee = src.get("ieee_us")
    return None if ieee is None else (ieee / 1.5 if m >= 4096 else ieee)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    parser.add_argument("--kinds", nargs="+", default=["router", "dense"], choices=["router", "dense"])
    parser.add_argument("-o", "--output", help="CSV path")
    parser.add_argument("--baseline", help="CSV of an unmodified run: targets come from it")
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    base = pd.read_csv(args.baseline).set_index("case") if args.baseline else None
    print(f"{torch.cuda.get_device_name(0)}, triton {triton.__version__}")

    rows = []
    for kind, case, m, k, n in cases(args.kinds):
        g = torch.Generator().manual_seed(0)
        a = torch.randn(m, k, generator=g).cuda()
        w = (torch.randn(n, k, generator=g) * k**-0.5).cuda()
        row = {"case": case, "kind": kind, "M": m, "K": k, "N": n}
        for mode in args.modes:
            fn = run_mode(mode, a, w)
            us = triton.testing.do_bench(fn, warmup=25, rep=100) * 1e3
            row[f"{mode}_us"] = round(us, 1)
            if mode in FP32_ACCURATE:
                row[f"{mode}_check"] = fp32_class(fn(), a, w)
        for mode in ("ieee", "blas-fp32", "blas-bf16"):
            if f"{mode}_us" in row:
                row[f"{mode}_tflops"] = round(2 * m * k * n / (row[f"{mode}_us"] * 1e-6) / 1e12, 1)
        rows.append(row)
    df = pd.DataFrame(rows)

    verdicts = []
    for _, row in df.iterrows():
        b = base.loc[row["case"]].to_dict() if base is not None and row["case"] in base.index else None
        tgt = target_us(row["kind"], row["M"], row.to_dict(), b)
        for mode in FP32_ACCURATE:
            if f"{mode}_us" in row and tgt:
                ratio = row[f"{mode}_us"] / tgt
                df.loc[_, f"{mode}/target"] = round(ratio, 2)
                group = (
                    "dense"
                    if row["kind"] == "dense"
                    else ("router M>=4096" if row["M"] >= 4096 else "router M<4096")
                )
                verdicts.append((mode, group, ratio))
    print(tabulate(df, headers="keys", tablefmt="github", showindex=False))

    print("\ngeomean time / target (met at <= 1.03):")
    fixed = True
    for mode in FP32_ACCURATE:
        for group in ("dense", "router M>=4096", "router M<4096"):
            r = [x for md, gr, x in verdicts if md == mode and gr == group]
            if r:
                gm = math.exp(sum(math.log(x) for x in r) / len(r))
                met = sum(x <= NOISE for x in r)
                print(f"  {mode:7s} {group:15s} {gm:5.2f}  ({met}/{len(r)} cases met)")
                fixed &= all(x <= NOISE for x in r) or mode == "ieee"
    checks = [c for c in df.columns if c.endswith("_check")]
    ok = bool(df[checks].all().all()) if checks else True
    print(
        f"\naccuracy check: {'pass' if ok else 'FAIL'}; verdict: {'FIXED' if fixed and ok else 'NOT FIXED'} (bf16x6)"
    )
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
