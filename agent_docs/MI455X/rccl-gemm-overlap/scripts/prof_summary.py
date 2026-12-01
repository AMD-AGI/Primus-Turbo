#!/usr/bin/env python3
"""prof_summary.py STEP_DIR... [--labels ...]: how late the GEMM and communication streams wake up in
the knobs pairs, from the rocprofv3 CSV traces inner.sh writes (one <pid>_*.csv set per rank).

Every measure() iteration is a barrier (FillFunctor + all-reduce), a GPU sleep (spin_kernel) on the
main stream and an event recorded after it that the GEMM and comm streams wait on. The release is the
end of the first sleep after a barrier; the lead's sleep can stretch past it when its queue is time
sliced, so length does not tell the two apart. An iteration's ops end at the next barrier or, in the
last iteration of a measure(), at the copy of the medians to the device (a copyBuffer blit under
10 us; the measured copies move the whole buffer and take 20 us or more).

    gemm  Tensile / hipBLASLt kernels (Cijk*), plus the lead's short sleep on the same queue
    comm  RCCL kernels, rocclr blit / batchMemOp kernels and SDMA copies

Per side: ``wake`` is the start of its first op after the release, ``data`` (comm) the start of its
first RCCL kernel or SDMA copy, ``end`` the end of its last op. Iterations with both sides are grouped
in blocks of --block (warmup + iters) in the order measure() ran them; each value is the latest rank's,
then the median / max over the block."""

import argparse
import collections
import csv
import glob
import os
import statistics

BLIT = "__amd_rocclr_copyBuffer"


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def rank_ops(prefix):
    ops = [
        dict(kind="k", name=r["Kernel_Name"], queue=r.get("Queue_Id", "?"), t0=int(r["Start_Timestamp"]), t1=int(r["End_Timestamp"]))
        for r in load(prefix + "_kernel_trace.csv")
    ]
    mc = prefix + "_memory_copy_trace.csv"
    if os.path.exists(mc):
        ops += [
            dict(
                kind="c",
                name="copy " + r.get("Direction", ""),
                queue="sdma",
                t0=int(r["Start_Timestamp"]),
                t1=int(r["End_Timestamp"]),
            )
            for r in load(mc)
        ]
    return sorted(ops, key=lambda o: o["t0"])


def classify(o):
    n = o["name"]
    if o["kind"] == "c":
        return "comm"
    if "spin_kernel" in n:
        return "spin"
    if n.startswith("Cijk") or "gemm" in n.lower():
        return "gemm"
    if "nccl" in n or "rccl" in n.lower() or n.startswith(("__amd_rocclr_copyBuffer", "__amd_rocclr_batchMemOp")):
        return "comm"
    if "SdmaKernel" in n:  # mori: one workgroup driving the SDMA engines from the device
        return "comm"
    return "other"


def is_data(o):
    return o["kind"] == "c" or "ncclDevKernel" in o["name"] or "SdmaKernel" in o["name"]


def is_end(o, blit_ns=10_000):
    return "FillFunctor" in o["name"] or (o["name"] == BLIT and o["t1"] - o["t0"] < blit_ns)


def iterations(ops):
    spins, barrier = [], False
    for i, o in enumerate(ops):
        if "FillFunctor" in o["name"]:
            barrier = True
        elif barrier and classify(o) == "spin":
            spins.append(i)
            barrier = False
    for a, b in zip(spins, spins[1:] + [len(ops)]):
        body = ops[a + 1 : b]
        cut = next((i for i, o in enumerate(body) if is_end(o)), len(body))
        yield ops[a]["t1"], body[:cut]


def sides(release, body):
    """{side: dict(wake, data, end, queues)} in us after the release, per side present."""
    by = collections.defaultdict(list)
    for o in body:
        by[classify(o)].append(o)
    out = {}
    for side in ("gemm", "comm"):
        ops = by[side]
        if not ops:
            continue
        queues = {o["queue"] for o in ops}
        ops = ops + [s for s in by["spin"] if s["queue"] in queues]
        data = [o["t0"] for o in ops if is_data(o)] if side == "comm" else []
        out[side] = dict(
            wake=(min(o["t0"] for o in ops) - release) / 1e3,
            data=(min(data) - release) / 1e3 if data else float("nan"),
            end=(max(o["t1"] for o in ops) - release) / 1e3,
            queues=queues,
        )
    return out


def summarize(step_dir, block, labels, late_us=100):
    prefixes = sorted({p[: -len("_kernel_trace.csv")] for p in glob.glob(f"{step_dir}/*_kernel_trace.csv")})
    print(f"\n######## {step_dir}: {len(prefixes)} ranks traced")
    ranks = []
    for p in prefixes:
        ops = rank_ops(p)
        ranks.append([s for s in (sides(r, body) for r, body in iterations(ops)) if "gemm" in s and "comm" in s])
        queues = sorted({o["queue"] for o in ops if o["kind"] == "k"}, key=lambda q: (len(q), q))
        print(f"  {os.path.basename(p)}: {len(ops)} ops, kernel queues {queues}, {len(ranks[-1])} overlapped iterations")
    n = min(len(r) for r in ranks)
    hist = collections.Counter()
    med = statistics.median
    print(
        f"\n  wake / data / end: us after the release, latest rank, median (max) over the block;"
        f" late = side wake-ups over {late_us} us, of iterations x ranks"
    )
    print(f"  {'block':24s} {'gemm wake':>13s} {'comm wake':>13s} {'comm data':>13s} {'gemm end':>9s} {'comm end':>9s} {'late':>9s}  queues gemm | comm")
    for b in range(-(-n // block)):
        its = range(b * block, min((b + 1) * block, n))
        col = lambda side, key: [max(r[i][side][key] for r in ranks) for i in its]
        late, qg, qc = 0, set(), set()
        for i in its:
            for r in ranks:
                qg |= r[i]["gemm"]["queues"]
                qc |= r[i]["comm"]["queues"]
                for side in ("gemm", "comm"):
                    w = r[i][side]["wake"]
                    if w > late_us:
                        late += 1
                        hist[int(w // 50) * 50] += 1
        mm = lambda v: f"{med(v):6.0f} ({max(v):5.0f})"
        label = labels[b] if b < len(labels) else str(b)
        print(
            f"  {label:24s} {mm(col('gemm', 'wake'))} {mm(col('comm', 'wake'))} {mm(col('comm', 'data'))}"
            f" {med(col('gemm', 'end')):9.0f} {med(col('comm', 'end')):9.0f} {late:4d}/{2 * len(its) * len(ranks):<4d}"
            f"  {','.join(sorted(qg))} | {','.join(sorted(qc))}"
        )
    print(f"\n  late wake-ups, all ranks and sides, 50 us bins: " + ", ".join(f"{k}:{v}" for k, v in sorted(hist.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+")
    parser.add_argument("--block", type=int, default=12)
    parser.add_argument("--labels", nargs="*", default=[], help="one name per block, in run order")
    args = parser.parse_args()
    for d in args.dirs:
        summarize(d, args.block, args.labels)
