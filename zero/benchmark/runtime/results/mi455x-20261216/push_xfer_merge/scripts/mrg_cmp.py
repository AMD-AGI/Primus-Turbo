###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""mrg_cmp.py <dir>: zmrg against zcpj from mrg_ab.sh, per point the median over rounds, the ratio, and
whether zmrg's median lies within HEAD's own range over rounds."""

import glob
import json
import statistics as st
import sys

D = sys.argv[1]


def coll(b):
    pts = {}
    for f in sorted(glob.glob(f"{D}/coll_{b}_*.json")):
        for r in json.load(open(f))["rows"]:
            for p in ("push", "pull", "sym"):
                if p in r["us"]:
                    pts.setdefault((r["op"], p, r["send_mib"]), []).append(r["us"][p])
    return pts


def gemm(b):
    pts = {}
    for op in ("a2a_gemm", "gemm_a2a"):
        for f in sorted(glob.glob(f"{D}/{op}_{b}_*.log")):
            for line in open(f):
                if line.startswith("JSON "):
                    j = json.loads(line[5:])
                    for k in ("zero", "fcomm"):
                        pts.setdefault((op, j["model"], k), []).append(j[k])
    return pts


for name, fn in (("collectives (Xfer), us", coll), ("A2A collective GEMMs (Push), us", gemm)):
    h, m = fn("zcpj"), fn("zmrg")
    if not h or not m:
        continue
    print(f"== {name}: rounds HEAD {len(next(iter(h.values())))}, merge {len(next(iter(m.values())))}")
    ratios, outside = [], 0
    for k in sorted(h):
        if k not in m:
            continue
        hm, mm = st.median(h[k]), st.median(m[k])
        inside = min(h[k]) <= mm <= max(h[k])
        outside += not inside
        ratios.append(mm / hm)
        print(
            f"{str(k):48s} head {hm:9.1f} [{min(h[k]):8.1f},{max(h[k]):8.1f}]  merge {mm:9.1f}  {mm / hm - 1:+6.1%}{'' if inside else '  *'}"
        )
    print(
        f"-- {len(ratios)} points: median ratio {st.median(ratios) - 1:+.2%}, min {min(ratios) - 1:+.1%}, "
        f"max {max(ratios) - 1:+.1%}; outside HEAD's range: {outside}"
    )
