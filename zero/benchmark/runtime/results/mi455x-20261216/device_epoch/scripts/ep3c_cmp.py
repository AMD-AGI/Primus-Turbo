###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ep3c_cmp.py <dir>: new (device epoch) against base (HEAD) from ep3c_ab.sh, per point the median over rounds,
the ratio, and whether new's median lies within base's own range over rounds (* when not)."""

import glob
import json
import statistics as st
import sys

D = sys.argv[1]


def coll(t):
    pts = {}
    for f in sorted(glob.glob(f"{D}/coll_{t}_*.json")):
        for r in json.load(open(f))["rows"]:
            for p in ("push", "pull", "sym"):
                if p in r["us"]:
                    pts.setdefault((r["op"], p, r["send_mib"]), []).append(r["us"][p])
    return pts


def a2a(t):
    pts = {}
    for op in ("a2a_gemm", "gemm_a2a"):
        for f in sorted(glob.glob(f"{D}/{op}_{t}_*.log")):
            for line in open(f):
                if line.startswith("JSON "):
                    j = json.loads(line[5:])
                    for k in ("zero", "fcomm"):
                        pts.setdefault((op, j["model"], k), []).append(j[k])
    return pts


def mla(t):
    pts = {}
    for f in sorted(glob.glob(f"{D}/mla_{t}_*.log")):
        for line in open(f):
            w = line.split()
            if len(w) >= 10 and w[0] in ("deepseek-v3", "kimi-k2") and w[2] in ("ag", "rs"):
                name = f"{w[2]} {w[3]}"
                vals = [float(x) for x in w[7:]]
                for col, v in zip(("all", "gemm", "comm", "pair"), vals):
                    pts.setdefault((w[0], name, col), []).append(v)
    return pts


for name, fn in (
    ("collectives, us", coll),
    ("A2A collective GEMMs, us", a2a),
    ("AG/RS collective GEMMs, us", mla),
):
    h, m = fn("base"), fn("new")
    if not h or not m:
        continue
    print(f"== {name}: rounds base {len(next(iter(h.values())))}, new {len(next(iter(m.values())))}")
    ratios, outside = [], 0
    for k in sorted(h):
        if k not in m:
            continue
        hm, mm = st.median(h[k]), st.median(m[k])
        inside = min(h[k]) <= mm <= max(h[k])
        outside += not inside
        ratios.append(mm / hm)
        print(
            f"{str(k):48s} base {hm:9.1f} [{min(h[k]):8.1f},{max(h[k]):8.1f}]  new {mm:9.1f}  "
            f"{mm / hm - 1:+6.1%}{'' if inside else '  *'}"
        )
    print(
        f"-- {len(ratios)} points: median ratio {st.median(ratios) - 1:+.2%}, min {min(ratios) - 1:+.1%}, "
        f"max {max(ratios) - 1:+.1%}; outside base's range: {outside}"
    )
