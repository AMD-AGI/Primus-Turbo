###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""prof_analyze.py <trace dir> [N]: per rank, the comm stream's kernels of the alone loop (first N calls) and
the with-GEMM loop (next N): per call the post kernel's and the join kernels' durations, the call period, and
the GEMM kernel's duration and grid."""

import glob
import json
import statistics
import sys

D = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100


def med(v):
    return statistics.median(v) if v else float("nan")


for f in sorted(glob.glob(f"{D}/rank*.json")):
    ev = [e for e in json.load(open(f))["traceEvents"] if e.get("cat") == "kernel"]
    ev.sort(key=lambda e: e["ts"])
    post = [e for e in ev if "xfer_kernel" in e["name"] or "post_kernel" in e["name"]]
    join = [e for e in ev if "join_kernel" in e["name"]]
    gemm = [
        e
        for e in ev
        if e["name"].startswith("Cijk") or "gemm" in e["name"].lower() and "zero" not in e["name"]
    ]
    rccl = [e for e in ev if "ncclDevKernel" in e["name"] or "nccl" in e["name"].lower()]
    out = [f.split("/")[-1]]
    calls = post if post else rccl
    if len(calls) < 2 * N:
        print(out[0], f"only {len(calls)} comm kernels")
        continue
    for tag, cs in (("alone", calls[:N]), ("gemm", calls[N : 2 * N])):
        t0, t1 = cs[0]["ts"], cs[-1]["ts"] + cs[-1]["dur"]
        period = [(b["ts"] - a["ts"]) for a, b in zip(cs, cs[1:])]
        js = [e for e in join if t0 <= e["ts"] <= t1 + 1e4]
        jd = [e["dur"] for e in js]
        # per call: the last join's end - the post's start
        span = []
        for i, c in enumerate(cs):
            nxt = cs[i + 1]["ts"] if i + 1 < len(cs) else t1 + 1e4
            jj = [e for e in js if c["ts"] <= e["ts"] < nxt]
            if jj:
                span.append(max(e["ts"] + e["dur"] for e in jj) - c["ts"])
        gk = [e for e in gemm if t0 <= e["ts"] <= t1]
        out.append(
            f"{tag:>5}: post {med([c['dur'] for c in cs]):7.1f} us (p90 {sorted(c['dur'] for c in cs)[int(0.9 * len(cs))]:7.1f})"
            f"  join {med(jd):7.1f}  call span {med(span):7.1f}  period {med(period):7.1f}"
            + (
                f"  | gemm {med([e['dur'] for e in gk]):7.1f} us x{len(gk)} grid {gk[0]['args'].get('grid')} block {gk[0]['args'].get('block')}"
                if gk
                else ""
            )
        )
    print("\n  ".join(out))
