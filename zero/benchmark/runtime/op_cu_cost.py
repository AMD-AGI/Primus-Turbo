###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""E13: the compute-unit cost of whole Zero* collective GEMMs (zero/docs/runtime/03).

E05 measured only the SDMA payload. This counts every kernel an op launches (the GEMM, whose tiles
may spin on flags; the post, transfer and join kernels; reductions) from a kernel trace
(torch.profiler: rocprofv3 1.5.1 aborts at start under this torch), next to the same GEMM alone and
to RCCL on a second stream concurrent with a hipBLASLt GEMM (the CU-copy control; the summary
reports how much of RCCL actually overlapped the GEMM).

Variants: ``zero`` the op, ``zgemm`` its GEMM alone (``parts="gemm"``), ``hgemm`` the hipBLASLt GEMM
alone, ``rccl`` that GEMM with the op's collective on a second stream.

  run (one op and variant per job; every rank writes <dir>/<op>.<variant>/trace_rank<r>.json):
    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 op_cu_cost.py run --op <op> --variant <variant> \\
        --meta <dir>/<op>.<variant>
  summarize (one RESULT line per op and variant):
    python3 op_cu_cost.py summarize <dir>

Per iteration (the kernels between a GPU sleep's end and the next sleep): ``span_us`` first start to
last end; per kernel class, the summed duration and ``cu_us`` = duration x min(workgroups, CUs), an
upper bound that counts a one-workgroup kernel as one CU and a kernel without a recorded grid
(hipBLASLt) as every CU (``unknown_grid`` counts those). Medians over iterations; ``span_us`` the
maximum over ranks, the rest the mean. ``comm_cu_us`` = zero - zgemm (the waiting inside the GEMM
included); for rccl, the RCCL kernels' cu_us.
"""

import argparse
import glob
import json
import os
import statistics
import sys

WARMUP, ITERS = 5, 20
OPS = ("ag_gemm", "gemm_rs", "a2a_gemm", "gemm_a2a")
VARIANTS = ("zero", "zgemm", "hgemm", "rccl")
SLEEP_KERNEL = "spin_kernel"


def run(args):
    import torch
    import torch.distributed as dist
    from primus_zero.collective_gemm import (
        zero_a2a_gemm,
        zero_ag_gemm,
        zero_gemm_a2a,
        zero_gemm_rs,
    )

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    group = dist.group.WORLD
    cpu = dist.new_group(backend="gloo")
    R, M, N, K = group.size(), args.m, args.n, args.k

    def rnd(*shape):
        return (torch.randn(*shape, device="cuda") * 0.02).bfloat16()

    def empty(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, device="cuda")

    # (the Zero* op with parts, the hipBLASLt GEMM, the RCCL collective)
    if args.op == "ag_gemm":
        a, b, out, full, gathered = rnd(M, K), rnd(N, K), empty(R * M, N), rnd(R * M, K), empty(R * M, K)
        zero = lambda parts: zero_ag_gemm(a, b, group, out=out, parts=parts)
        gemm = lambda: torch.matmul(full, b.t(), out=out)
        comm = lambda: dist.all_gather_into_tensor(gathered, a, group=group)
    elif args.op == "gemm_rs":
        a, b, out, partial, reduced = rnd(R * M, K), rnd(N, K), empty(M, N), empty(R * M, N), empty(M, N)
        scattered = rnd(R * M, N)  # not the GEMM's output, so that the two can overlap
        zero = lambda parts: zero_gemm_rs(a, b, group, out=out, parts=parts)
        gemm = lambda: torch.matmul(a, b.t(), out=partial)
        comm = lambda: dist.reduce_scatter_tensor(reduced, scattered, group=group)
    elif args.op == "a2a_gemm":
        a, b, out, A, recv = rnd(R * M, K), rnd(N, R * K), empty(M, N), rnd(M, R * K), empty(R * M, K)
        zero = lambda parts: zero_a2a_gemm(a, b, group, out=out, parts=parts)
        gemm = lambda: torch.matmul(A, b.t(), out=out)
        comm = lambda: dist.all_to_all_single(recv, a, group=group)
    else:
        a, b, out, c, send = rnd(M, K), rnd(R * N, K), empty(R * M, N), empty(M, R * N), rnd(R * M, N)
        zero = lambda parts: zero_gemm_a2a(a, b, group, out=out, parts=parts)
        gemm = lambda: torch.matmul(a, b.t(), out=c)
        comm = lambda: dist.all_to_all_single(out, send, group=group)

    main, side = torch.cuda.current_stream(), torch.cuda.Stream()

    def rccl():
        side.wait_stream(main)
        with torch.cuda.stream(side):
            comm()
        gemm()
        main.wait_stream(side)

    fn = {
        "zero": lambda: zero("all"),
        "zgemm": lambda: zero("gemm"),
        "hgemm": gemm,
        "rccl": rccl,
    }[args.variant]

    def iteration():
        torch.cuda.synchronize()
        dist.barrier(group=cpu)
        torch.cuda._sleep(2_000_000)
        fn()

    for _ in range(WARMUP):
        iteration()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(ITERS):
            iteration()
        torch.cuda._sleep(1000)  # closes the last iteration
        torch.cuda.synchronize()
    os.makedirs(args.meta, exist_ok=True)
    prof.export_chrome_trace(os.path.join(args.meta, f"trace_rank{rank}.json"))
    if rank == 0:
        meta = dict(
            op=args.op,
            variant=args.variant,
            ranks=R,
            M=M,
            N=N,
            K=K,
            cus=torch.cuda.get_device_properties(0).multi_processor_count,
            iters=ITERS,
        )
        with open(os.path.join(args.meta, "meta.json"), "w") as f:
            json.dump(meta, f)
    dist.barrier(group=cpu)
    dist.destroy_process_group()


def kernel_class(name: str) -> str:
    n = name.lower()
    for key, cls in (
        ("post_kernel", "post"),
        ("xfer_kernel", "post"),
        ("join_kernel", "join"),
        ("nccl", "rccl"),
        ("rccl", "rccl"),
        ("dda::", "rccl"),  # torch's collectives on this stack: dda::common::dda*Fabric*
        ("gemm", "gemm"),
        ("cijk", "gemm"),
        ("reduce", "reduce"),
    ):
        if key in n:
            return cls
    return "other"


def kernels(path: str):
    """One rank's kernels from a chrome trace: (name, start_us, end_us, workgroups or None), by start."""
    out = []
    for e in json.load(open(path))["traceEvents"]:
        if e.get("cat") != "kernel":
            continue
        grid = (e.get("args") or {}).get("grid")
        wgs = None
        if grid:
            wgs = 1
            for g in grid:
                wgs *= max(1, int(g))
        out.append((e["name"], float(e["ts"]), float(e["ts"]) + float(e["dur"]), wgs))
    return sorted(out, key=lambda k: k[1])


def iterations(path: str, cus: int):
    """Per iteration of one rank's trace: (span_us, {class: (us, cu_us, count, unknown_grid)},
    {class: [(start, end)]})."""
    ks_all = kernels(path)
    sleeps = [k for k in ks_all if SLEEP_KERNEL in k[0]]
    out = []
    for i in range(len(sleeps) - 1):
        lo, hi = sleeps[i][2], sleeps[i + 1][1]
        ks = [k for k in ks_all if lo <= k[1] < hi and SLEEP_KERNEL not in k[0]]
        if not ks:
            continue
        span = max(k[2] for k in ks) - min(k[1] for k in ks)
        classes: dict = {}
        intervals: dict = {}
        for name, start, end, wgs in ks:
            cls = kernel_class(name)
            us = end - start
            t, c, n, u = classes.get(cls, (0.0, 0.0, 0, 0))
            classes[cls] = (
                t + us,
                c + us * (cus if wgs is None else min(wgs, cus)),
                n + 1,
                u + (wgs is None),
            )
            intervals.setdefault(cls, []).append((start, end))
        out.append((span, classes, intervals))
    return out


def overlap_fraction(a, b) -> float:
    """The fraction of the time covered by intervals ``a`` that intervals ``b`` also cover."""
    total = sum(e - s for s, e in a)
    both = sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)
    return both / total if total else 0.0


def summarize(args):
    results = {}
    for d in sorted(glob.glob(os.path.join(args.dir, "*.*"))):
        meta_path = os.path.join(d, "meta.json")
        if not os.path.exists(meta_path):
            continue
        meta = json.load(open(meta_path))
        traces = sorted(glob.glob(os.path.join(d, "trace_rank*.json")))
        spans, per_class, overlaps = [], {}, []
        for path in traces:
            its = iterations(path, meta["cus"])
            if not its:
                continue
            spans.append(statistics.median(s for s, _, _ in its))
            for cls in {c for _, cl, _ in its for c in cl}:
                vals = [cl.get(cls, (0, 0, 0, 0)) for _, cl, _ in its]
                per_class.setdefault(cls, []).append(
                    tuple(statistics.median(v[i] for v in vals) for i in range(4))
                )
            if meta["variant"] == "rccl":
                overlaps.append(
                    statistics.median(
                        overlap_fraction(iv.get("rccl", []), iv.get("gemm", [])) for _, _, iv in its
                    )
                )
        if not spans:
            print(f"NO_DATA {d}: {len(traces)} traces")
            continue
        res = dict(meta, traces=len(spans), span_us=round(max(spans), 1))
        for cls, vals in sorted(per_class.items()):
            res[f"{cls}_us"] = round(statistics.mean(v[0] for v in vals), 1)
            res[f"{cls}_cu_us"] = round(statistics.mean(v[1] for v in vals), 1)
            res[f"{cls}_kernels"] = statistics.mean(v[2] for v in vals)
            if any(v[3] for v in vals):
                res[f"{cls}_unknown_grid"] = statistics.mean(v[3] for v in vals)
        res["cu_us"] = round(sum(v for k, v in res.items() if k.endswith("_cu_us")), 1)
        if overlaps:
            res["rccl_overlap"] = round(statistics.mean(overlaps), 3)
        results[(meta["op"], meta["variant"])] = res
    for (op, variant), res in sorted(results.items()):
        if variant == "zero" and (op, "zgemm") in results:
            res["comm_cu_us"] = res["cu_us"] - results[(op, "zgemm")]["cu_us"]
        if variant == "rccl":
            res["comm_cu_us"] = res.get("rccl_cu_us", 0)
        print("RESULT " + json.dumps(res))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--op", choices=OPS, required=True)
    r.add_argument("--variant", choices=VARIANTS, required=True)
    r.add_argument("--meta", required=True, help="directory for meta.json (the trace directory)")
    r.add_argument("--m", type=int, default=4096, help="rows per rank")
    r.add_argument("--n", type=int, default=4096)
    r.add_argument("--k", type=int, default=4096)
    s = sub.add_parser("summarize")
    s.add_argument("dir")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        summarize(args)


if __name__ == "__main__":
    sys.exit(main())
