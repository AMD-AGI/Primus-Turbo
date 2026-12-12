###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Per-kernel and per-op CU use from the traces of cu_ops.py.

CU·ms of a kernel = min(blocks, CUs) x its duration: the CUs it holds while it runs (a grid larger than the GPU
counts as the whole GPU). Per kernel: occurrences per step, the median duration over the profiled steps and
the ranks, its grid and CU·ms per layer. Kernels serving two ops (ZeroEP's wait in the dispatch and the
replay, DeepEP's dispatch_v2 in the dispatch and the combine backward, ...) go to the first op for the first
half of their occurrences in a step (the forward) and to the second for the rest (the backward).

    python cu_report.py trace/zeroep [--cus 256] [--json out.json]
"""

import argparse
import glob
import json
import os
import re
import statistics

OPS = ["dispatch", "combine", "combine bwd", "dispatch bwd"]
# kernel (short name) -> op of its forward occurrences, op of its backward occurrences
ROLES = {
    # ZeroEP
    "dispatch_kernel": ("dispatch", "dispatch"),
    "counts_kernel": ("dispatch", "dispatch"),
    "permuted_probs_kernel": ("dispatch", "dispatch"),
    "local_copy_kernel": ("dispatch", "combine bwd"),
    "wait_kernel": ("dispatch", "combine bwd"),
    "replay_kernel": ("combine bwd", "combine bwd"),
    "combine_kernel": ("combine", "dispatch bwd"),
    "combine_final_kernel": ("combine", "dispatch bwd"),
    "release_kernel": ("dispatch", "dispatch bwd"),
}
# DeepEP V2 and the permute kernels around it, matched by substring
DEEPEP = [
    ("cached_notify_dispatch", ("combine bwd", "combine bwd")),  # the combine backward's dispatch only
    ("notify_dispatch", ("dispatch", "dispatch")),
    ("dispatch_layout", ("dispatch", "dispatch")),
    ("permute_preprocessing", ("dispatch", "dispatch")),
    ("dispatch", ("dispatch", "combine bwd")),
    ("unpermute", ("combine", "dispatch bwd")),
    ("permute", ("dispatch", "combine bwd")),
    ("notify_combine", ("combine", "dispatch bwd")),
    ("combine", ("combine", "dispatch bwd")),
]


def short(name):
    """The kernel's function name, without namespaces, template and argument lists."""
    n = name.split(" [clone")[0].replace("(anonymous namespace)", "anon")
    n = re.sub(r"\(.*$", "", n)
    for _ in range(8):  # nested template argument lists, innermost first
        m = re.sub(r"<[^<>]*>", "", n)
        if m == n:
            break
        n = m
    n = n.split("::")[-1].strip()
    return n.replace("void ", "")


def roles(name):
    if name in ROLES:
        return ROLES[name]
    low = name.lower()
    for key, r in DEEPEP:
        if key in low:
            return r
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--cus", type=int, default=256)
    p.add_argument("--json")
    a = p.parse_args()
    ranks = []
    for path in sorted(glob.glob(os.path.join(a.trace, "rank*.json"))):
        with open(path) as f:
            ranks.append(json.load(f))
    steps, layers = ranks[0]["steps"], ranks[0]["layers"]
    # name -> list over ranks of [occurrence durations], grids
    per = {}
    for r in ranks:
        seen = {}
        for k in r["kernels"]:
            n = short(k["name"])
            d = per.setdefault(n, {"durs": [], "grids": [], "blocks": [], "count": [], "occ": []})
            i = seen.get(n, 0)
            seen[n] = i + 1
            d["durs"].append(k["us"])
            d["grids"].append(k["grid"])
            d["blocks"].append(k["block"])
            d["occ"].append(i)
        for n, c in seen.items():
            per[n]["count"].append(c)
    rows = []
    op_us = {o: 0.0 for o in OPS}
    op_cu = {o: 0.0 for o in OPS}
    other_cu = 0.0
    for n, d in per.items():
        per_step = statistics.median(d["count"]) / steps
        grid = int(statistics.median(d["grids"]))
        cu = min(grid, a.cus)
        us = statistics.median(d["durs"])
        # CU·ms per layer, from the mean over all occurrences of each rank (then averaged over ranks)
        cu_ms_layer = (
            sum(min(g, a.cus) * u for g, u in zip(d["grids"], d["durs"])) / 1e3 / len(ranks) / steps / layers
        )
        us_layer = sum(d["durs"]) / len(ranks) / steps / layers
        r = roles(n)
        rows.append((n, per_step, us, grid, statistics.median(d["blocks"]), cu, us_layer, cu_ms_layer, r))
        if r is None:
            other_cu += cu_ms_layer
            continue
        # split by occurrence within a step: first half forward, second half backward
        cnt = statistics.median(d["count"]) / steps
        for occ, g, u in zip(d["occ"], d["grids"], d["durs"]):
            o = r[0] if (occ % max(1, round(cnt))) < max(1, round(cnt)) / 2 or r[0] == r[1] else r[1]
            op_us[o] += u / len(ranks) / steps / layers
            op_cu[o] += min(g, a.cus) * u / 1e3 / len(ranks) / steps / layers
    rows.sort(key=lambda x: -x[7])
    print(f"{len(ranks)} ranks, {steps} steps, {layers} layers, {a.cus} CUs")
    print(
        f"{'kernel':42s} {'per step':>8s} {'med us':>8s} {'grid':>7s} {'block':>6s} {'CU':>4s} {'us/layer':>9s} {'CU*ms/layer':>11s}  op"
    )
    for n, ps, us, grid, block, cu, usl, cul, r in rows:
        tag = "" if r is None else (r[0] if r[0] == r[1] else f"{r[0]} / {r[1]}")
        print(
            f"{n[:42]:42s} {ps:8.1f} {us:8.1f} {grid:7d} {int(block):6d} {cu:4d} {usl:9.1f} {cul:11.2f}  {tag}"
        )
    print()
    for o in OPS:
        print(f"OP {o:13s} kernel time {op_us[o]:8.1f} us/layer  CU*ms {op_cu[o]:7.2f}/layer")
    tot_us, tot_cu = sum(op_us.values()), sum(op_cu.values())
    print(
        f"OP {'total':13s} kernel time {tot_us:8.1f} us/layer  CU*ms {tot_cu:7.2f}/layer  "
        f"(mean CUs while running {1e3 * tot_cu / max(tot_us, 1e-9):.0f}); other kernels {other_cu:.2f} CU*ms/layer"
    )
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"kernels": rows, "op_us": op_us, "op_cu": op_cu, "other_cu": other_cu}, f, indent=1)


if __name__ == "__main__":
    main()
