#!/usr/bin/env python3
"""prof_gemm.py STEP_DIR... [--labels ...] [--json OUT]: what runs next to the GEMM kernel in each
overlapped measure() block of the rocprofv3 traces inner.sh writes, split into iterations as
prof_summary.py does.

Per block, over the timed iterations x ranks: the GEMM kernel's duration overlapped (median, and the
share of iterations over 1.25x) against the same kernel (name and workgroup count) in the GEMM-only
iterations, its start after the release, the communication's span against the comm-only iterations
just before the block, and per communication op the count per iteration, workgroups, duration alone /
overlapped and the part inside the GEMM kernel's window. Iterations are split into normal and slow
(GEMM over 1.25x alone), with when the first communication CU kernel starts and ends against the GEMM
kernel. The timeline of the median iteration follows each block; --json also keeps the median normal
and the median slow one."""

import argparse
import collections
import glob
import json
import os
import statistics

from prof_summary import classify, iterations, load

med = statistics.median
SLOW = 1.25


def rank_ops(prefix):
    ops = []
    for r in load(prefix + "_kernel_trace.csv"):
        wg = 1
        for d in "XYZ":
            g, w = int(r[f"Grid_Size_{d}"]), max(int(r[f"Workgroup_Size_{d}"]), 1)
            wg *= -(-g // w)
        ops.append(
            dict(kind="k", name=r["Kernel_Name"], queue=r["Queue_Id"], wg=wg, t0=int(r["Start_Timestamp"]), t1=int(r["End_Timestamp"]))
        )
    mc = prefix + "_memory_copy_trace.csv"
    if os.path.exists(mc):
        for r in load(mc):
            d = r["Direction"].replace("MEMORY_COPY_", "").lower().replace("_to_", "2").replace("device", "d").replace("host", "h")
            peer = "" if r["Source_Agent_Id"] == r["Destination_Agent_Id"] else " peer"
            ops.append(dict(kind="c", name=f"sdma {d}{peer}", queue="sdma", wg=0, t0=int(r["Start_Timestamp"]), t1=int(r["End_Timestamp"])))
    return sorted(ops, key=lambda o: o["t0"])


def short(o):
    n = o["name"]
    if o["kind"] == "c":
        return n
    if classify(o) == "gemm":
        return "gemm"
    n = n.split("(")[0].removeprefix("void ")
    return n.removeprefix("__amd_rocclr_")[:48]


def inside(o, a, b):
    return max(0, min(o["t1"], b) - max(o["t0"], a))


def union_inside(ops, a, b):
    total, end = 0, a
    for o in sorted(ops, key=lambda o: o["t0"]):
        lo, hi = max(o["t0"], end), min(o["t1"], b)
        if hi > lo:
            total += hi - lo
            end = hi
    return total


def kernels(ops):
    return sorted((o["name"], o["wg"]) for o in ops)


def rank_blocks(ops, alone=10):
    """Overlapped iterations in run order, each with the last ``alone`` GEMM-only iterations that ran the
    same GEMM kernels (several sizes share one persistent kernel and grid, so this is the measurement
    run_pairs takes just before) and the last ``alone`` comm-only iterations."""
    gemm_alone, comm_alone, out = collections.deque(maxlen=alone), collections.deque(maxlen=alone), []
    for release, body in iterations(ops):
        g = [o for o in body if classify(o) == "gemm"]
        c = [o for o in body if classify(o) == "comm"]
        if g and not c:
            gemm_alone.append(g)
        elif c and not g:
            comm_alone.append(c)
        elif g and c:
            ref = [sum(o["t1"] - o["t0"] for o in a) for a in gemm_alone if kernels(a) == kernels(g)]
            out.append(
                dict(
                    release=release,
                    gemm=g,
                    comm=c,
                    comm_alone=list(comm_alone),
                    gemm_alone=med(ref) if ref else float("nan"),
                    g0=min(o["t0"] for o in g),
                    g1=max(o["t1"] for o in g),
                    gdur=sum(o["t1"] - o["t0"] for o in g),
                )
            )
    return out


def span(ops):
    return (max(o["t1"] for o in ops) - min(o["t0"] for o in ops)) / 1e3


def timeline(it, rank):
    rel = lambda t: round((t - it["release"]) / 1e3, 1)
    ops = sorted(it["gemm"] + it["comm"], key=lambda o: o["t0"])
    return dict(
        rank=rank,
        gemm_us=round(it["gdur"] / 1e3, 1),
        ops=[dict(t0=rel(o["t0"]), t1=rel(o["t1"]), queue=o["queue"], wg=o["wg"], name=short(o), kind=o["kind"]) for o in ops],
    )


def block_stats(rows):
    """rows: [(rank, iteration)] of one block."""
    its = [it for _, it in rows]
    us = lambda ns: ns / 1e3
    galone = med(us(it["gemm_alone"]) for it in its)
    per = collections.defaultdict(lambda: dict(n=0, wg=set(), dur=[], ins=[]))
    alone = collections.defaultdict(list)
    for it in its:
        for o in it["comm"]:
            p = per[short(o)]
            p["n"] += 1
            p["wg"].add(o["wg"])
            p["dur"].append(us(o["t1"] - o["t0"]))
            p["ins"].append(us(inside(o, it["g0"], it["g1"])))
        for c in it["comm_alone"]:
            for o in c:
                alone[short(o)].append(us(o["t1"] - o["t0"]))
    ops = [
        dict(
            name=name,
            n=p["n"] / len(its),
            wg=sorted(p["wg"]),
            alone=med(alone[name]) if alone[name] else None,
            ov=med(p["dur"]),
            in_gemm=sum(p["ins"]) / len(its),
        )
        for name, p in sorted(per.items(), key=lambda kv: -sum(kv[1]["ins"]))
    ]
    share = lambda kind: med(
        union_inside([o for o in it["comm"] if o["kind"] == kind], it["g0"], it["g1"]) / (it["g1"] - it["g0"]) for it in its
    )
    calone = [span(c) for it in its for c in it["comm_alone"]]
    by_dur = sorted(rows, key=lambda ri: ri[1]["gdur"])
    modes, timelines = {}, {"median": timeline(by_dur[len(by_dur) // 2][1], by_dur[len(by_dur) // 2][0])}
    for mode, keep in (("normal", lambda it: it["gdur"] <= SLOW * it["gemm_alone"]), ("slow", lambda it: it["gdur"] > SLOW * it["gemm_alone"])):
        sel = [(k, it) for k, it in by_dur if keep(it)]
        if not sel:
            continue
        first = lambda it: min((o for o in it["comm"] if o["kind"] == "k"), key=lambda o: o["t0"], default=None)
        firsts = [(it, first(it)) for _, it in sel if first(it)]
        modes[mode] = dict(
            n=len(sel),
            gemm=med(it["gdur"] / it["gemm_alone"] for _, it in sel),
            first_cu_kernel=short(firsts[0][1]) if firsts else None,
            gap_us=med((o["t0"] - it["g0"]) / 1e3 for it, o in firsts) if firsts else None,
            first_end=med((o["t1"] - it["g0"]) / it["gemm_alone"] for it, o in firsts) if firsts else None,
            tail=med((it["g1"] - o["t1"]) / it["gemm_alone"] for it, o in firsts) if firsts else None,
        )
        k, it = sel[len(sel) // 2]
        timelines[mode] = timeline(it, k)
    return dict(
        gemm_wg=sorted({o["wg"] for it in its for o in it["gemm"]}),
        gemm_alone=galone,
        gemm_ov=med(us(it["gdur"]) for it in its),
        gemm_ov_max=max(us(it["gdur"]) for it in its),
        slow_share=sum(it["gdur"] > SLOW * it["gemm_alone"] for it in its) / len(its),
        gemm_wake=med(us(it["g0"] - it["release"]) for it in its),
        comm_alone=med(calone) if calone else None,
        comm_ov=med(span(it["comm"]) for it in its),
        sdma_share=share("c"),
        cu_share=share("k"),
        ops=ops,
        modes=modes,
        timelines=timelines,
    )


def print_block(label, s, tail=4):
    print(f"\n  {label}")
    print(
        f"    gemm kernel ({'/'.join(map(str, s['gemm_wg']))} wg): alone {s['gemm_alone']:.0f} us, overlapped {s['gemm_ov']:.0f} us"
        f" ({s['gemm_ov'] / s['gemm_alone'] - 1:+.0%}, max {s['gemm_ov_max']:.0f}, {s['slow_share']:.0%} of iterations over {SLOW}x),"
        f" starts {s['gemm_wake']:.0f} us after the release"
    )
    ca = "—" if s["comm_alone"] is None else f"{s['comm_alone']:.0f}"
    print(f"    comm span: alone {ca} us, overlapped {s['comm_ov']:.0f} us")
    print(f"    {'comm op':30s} {'n/it':>5s} {'wg':>8s} {'alone us':>9s} {'ov us':>7s} {'in gemm us':>10s}")
    for o in s["ops"]:
        wg = "/".join(map(str, o["wg"])) if o["wg"] != [0] else "-"
        al = f"{'-':>9s}" if o["alone"] is None else f"{o['alone']:9.0f}"
        print(f"    {o['name']:30s} {o['n']:5.1f} {wg:>8s} {al} {o['ov']:7.0f} {o['in_gemm']:10.0f}")
    print(
        f"    share of the gemm kernel's window with an SDMA copy running {s['sdma_share']:.0%},"
        f" with a comm CU kernel running {s['cu_share']:.0%}"
    )
    for mode, m in s["modes"].items():
        if m["gap_us"] is None:
            continue
        print(
            f"    {mode:6s} {m['n']:3d} iterations: gemm {m['gemm']:.2f}x alone; first comm CU kernel ({m['first_cu_kernel']}) starts"
            f" {m['gap_us']:+.1f} us after the gemm kernel, ends at {m['first_end']:.2f}x alone, gemm ends {m['tail']:.2f}x alone later"
        )
    t = s["timelines"]["median"]
    gemm_end = max(o["t1"] for o in t["ops"] if o["name"] == "gemm")
    shown = sum(o["t0"] < gemm_end for o in t["ops"]) + tail
    print(f"    median iteration (rank {t['rank']}, us after the release, ops starting before the gemm kernel ends and {tail} more):")
    for o in t["ops"][:shown]:
        wg = f"{o['wg']} wg" if o["kind"] == "k" else ""
        print(f"      {o['t0']:8.1f} {o['t1']:8.1f}  q{o['queue']:5s} {wg:>8s}  {o['name']}")
    if len(t["ops"]) > shown:
        print(f"      ... {len(t['ops']) - shown} more ops, the last ending at {max(o['t1'] for o in t['ops']):.1f}")


def summarize(step_dir, block, skip, labels):
    prefixes = sorted({p[: -len("_kernel_trace.csv")] for p in glob.glob(f"{step_dir}/*_kernel_trace.csv")})
    ranks = [rank_blocks(rank_ops(p)) for p in prefixes]
    n = min(len(r) for r in ranks)
    print(f"\n######## {step_dir}: {len(prefixes)} ranks traced, {n} overlapped iterations each")
    out = []
    for b in range(-(-n // block)):
        rows = [(k, r[i]) for i in range(b * block + skip, min((b + 1) * block, n)) for k, r in enumerate(ranks)]
        label = labels[b] if b < len(labels) else str(b)
        s = block_stats(rows)
        print_block(label, s)
        out.append(dict(step=os.path.basename(os.path.normpath(step_dir)), label=label, **s))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+")
    parser.add_argument("--block", type=int, default=12)
    parser.add_argument("--skip", type=int, default=2, help="warmup iterations at the start of each block")
    parser.add_argument("--labels", nargs="*", default=[], help="one name per block, in run order, over all dirs")
    parser.add_argument("--json", help="write the blocks, with three timelines each, to this file")
    args = parser.parse_args()
    blocks = []
    for d in args.dirs:
        blocks += summarize(d, args.block, args.skip, args.labels[len(blocks) :])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(blocks, f, indent=1)
