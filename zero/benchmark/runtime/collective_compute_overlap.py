###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* SDMA collectives and RCCL next to compute kernels: each component alone, then each collective
with each compute kernel at once on two streams, every component's rate as a share of its rate alone.

Collectives (a stream of their own): RCCL and Zero* all-gather (``--shard-mib`` in per rank), reduce-scatter
and all-to-all (R x that in); the Zero* AG and A2A by ``push`` (any ``out``, two hops through the bank) and
``sym`` (``out`` symmetric, one hop); the Zero* RS reduces on CUs. Compute (another stream): hipBLASLt bf16
GEMMs (``--gemms``) and an HBM-bound elementwise add (``--add-mib`` per operand).

Each component is a loop of calls that takes about ``--target-ms`` alone (the call count agreed over the
ranks). A pair is measured twice, once for each component, with the other's loop 1.5 times as long, so the
measured loop runs overlapped from its start to its end. Both streams wait for one event behind a GPU sleep
that covers the host's enqueueing. Rates: GEMM TFLOP/s, add GB/s (3 x the operand bytes), collectives busbw
as nccl-tests ((R - 1) / R of the AG out, of the RS / A2A in). Loop time: max over the ranks per iteration,
median over ``--iters``. Prints one ``ROW {json}`` per measurement.

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 zero/benchmark/runtime/collective_compute_overlap.py \
        [--shard-mib 64] [--target-ms 60] [--iters 10] [--json out.json]
"""

import argparse
import json
import math
import os
import statistics
import time

import torch
import torch.distributed as dist
from primus_zero.collective import (
    zero_all_gather,
    zero_all_to_all,
    zero_reduce_scatter,
    zero_symmetric_empty,
)

COMMS = [
    "rccl_ag",
    "zero_ag_push",
    "zero_ag_sym",
    "rccl_rs",
    "zero_rs",
    "rccl_a2a",
    "zero_a2a_push",
    "zero_a2a_sym",
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shard-mib", type=int, default=64, help="all-gather in per rank (RS / A2A: R x this)")
    p.add_argument("--gemms", nargs="+", default=["8192x8192x8192", "16384x7168x2048"], help="MxNxK")
    p.add_argument("--add-mib", type=int, default=256, help="bytes of each operand of the add (0: none)")
    p.add_argument("--comms", nargs="+", default=COMMS, choices=COMMS)
    p.add_argument("--target-ms", type=float, default=60.0)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--json")
    a = p.parse_args()

    dist.init_process_group("nccl")
    rank, R = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dev = torch.cuda.current_device()
    g = dist.group.WORLD
    bf16 = torch.bfloat16

    def rnd(n):
        return (torch.randn(n, device=dev) * 0.02).to(bf16)

    shard = a.shard_mib << 20
    n = shard // 2
    sym = zero_symmetric_empty((R * shard,), torch.uint8, g).view(bf16)
    ag_in, ag_out = rnd(n), torch.empty(R * n, dtype=bf16, device=dev)
    rs_in, rs_out = rnd(R * n), torch.empty(n, dtype=bf16, device=dev)
    a2a_in, a2a_out = rnd(R * n), torch.empty(R * n, dtype=bf16, device=dev)
    bus = (R - 1) * shard  # bytes per call of each collective (busbw convention)
    s_comm, s_comp = torch.cuda.Stream(), torch.cuda.Stream()
    C = {}  # name -> (call, stream, amount per call, unit)
    comm_fns = {
        "rccl_ag": lambda: dist.all_gather_into_tensor(ag_out, ag_in, group=g),
        "zero_ag_push": lambda: zero_all_gather(ag_in, g, out=ag_out, mode="push"),
        "zero_ag_sym": lambda: zero_all_gather(ag_in, g, out=sym),
        "rccl_rs": lambda: dist.reduce_scatter_tensor(rs_out, rs_in, group=g),
        "zero_rs": lambda: zero_reduce_scatter(rs_in, g, out=rs_out),
        "rccl_a2a": lambda: dist.all_to_all_single(a2a_out, a2a_in, group=g),
        "zero_a2a_push": lambda: zero_all_to_all(a2a_in, g, out=a2a_out, mode="push"),
        "zero_a2a_sym": lambda: zero_all_to_all(a2a_in, g, out=sym),
    }
    for name in a.comms:
        C[name] = (comm_fns[name], s_comm, bus, "GB/s")
    comps = []
    for spec in a.gemms:
        M, N, K = map(int, spec.split("x"))
        A, B, D = rnd(M * K).view(M, K), rnd(N * K).view(N, K), torch.empty(M, N, dtype=bf16, device=dev)
        name = f"gemm_{spec}"
        C[name] = (lambda A=A, B=B, D=D: torch.matmul(A, B.t(), out=D), s_comp, 2.0 * M * N * K, "TFLOP/s")
        comps.append(name)
    if a.add_mib:
        m = (a.add_mib << 20) // 2
        x, y, z = rnd(m), rnd(m), torch.empty(m, dtype=bf16, device=dev)
        C["add"] = (lambda: torch.add(x, y, out=z), s_comp, 3.0 * 2 * m, "GB/s")
        comps.append("add")

    def sync():
        torch.cuda.synchronize()
        dist.barrier(group=g, device_ids=[dev])

    def max_ranks(vals):
        t = torch.tensor(vals, device=dev, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=g)
        return t.tolist()

    # GPU sleep: ms per 1e7 cycles
    sync()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    torch.cuda._sleep(10_000_000)
    e1.record()
    torch.cuda.synchronize()
    sleep_ms_per_1e7 = max_ranks([e0.elapsed_time(e1)])[0]

    # calls per loop: target / time per call (alone, max over ranks), and host ms to enqueue one call
    calls, host_per_call = {}, {}
    for name, (fn, st, _, _) in C.items():
        with torch.cuda.stream(st):
            for _ in range(3):
                fn()
        sync()
        k = 5
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(st):
            h = time.perf_counter()
            e0.record(st)
            for _ in range(k):
                fn()
            e1.record(st)
            h = time.perf_counter() - h
        torch.cuda.synchronize()
        t_call, h_call = max_ranks([e0.elapsed_time(e1) / k, h * 1e3 / k])
        calls[name] = max(1, round(a.target_ms / t_call))
        host_per_call[name] = h_call

    def run(loops):
        """{name: loop ms} (median over iterations of the max over ranks) of the loops [(name, calls)]
        started together on their streams."""
        host_ms = sum(host_per_call[nm] * c for nm, c in loops)
        cycles = int(1e7 * (1.5 * host_ms + 2.0) / sleep_ms_per_1e7)
        times = []
        for it in range(a.warmup + a.iters):
            sync()
            start = torch.cuda.Event()
            torch.cuda._sleep(cycles)
            start.record()
            evs = []
            for nm, c in loops:
                fn, st, _, _ = C[nm]
                st.wait_event(start)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(st):
                    e0.record(st)
                    for _ in range(c):
                        fn()
                    e1.record(st)
                evs.append((e0, e1))
            torch.cuda.synchronize()
            t = max_ranks([e0.elapsed_time(e1) for e0, e1 in evs])
            if it >= a.warmup:
                times.append(t)
        return {nm: statistics.median(t[i] for t in times) for i, (nm, _) in enumerate(loops)}

    def rate(name, ms):
        _, _, amount, unit = C[name]
        return amount * calls[name] / (ms * 1e-3) / (1e12 if unit == "TFLOP/s" else 1e9)

    rows = []

    def emit(row):
        rows.append(row)
        if rank == 0:
            print("ROW " + json.dumps(row), flush=True)

    solo = {}
    for name in C:
        ms = run([(name, calls[name])])[name]
        solo[name] = rate(name, ms)
        emit(dict(kind="solo", name=name, calls=calls[name], ms=ms, rate=solo[name], unit=C[name][3]))
    for comm in a.comms:
        for comp in comps:
            row = dict(kind="pair", comm=comm, comp=comp)
            for meas, other, side in ((comm, comp, "comm_at_once"), (comp, comm, "comp_at_once")):
                ms = run([(meas, calls[meas]), (other, math.ceil(1.5 * calls[other]))])[meas]
                r = rate(meas, ms)
                row[side] = dict(ms=ms, rate=r, pct=100.0 * r / solo[meas])
            emit(row)

    if rank == 0:
        print(
            f"\nR={R}, collectives {a.shard_mib} MiB shard (busbw GB/s), loops ~{a.target_ms:.0f} ms alone, "
            f"median of {a.iters}; at once: rate (% of alone)"
        )
        print(
            f"{'collective':<14} {'alone':>7} | {'compute':<22} {'alone':>7} | {'collective':>15} {'compute':>15}"
        )
        for r in rows:
            if r["kind"] != "pair":
                continue
            cm, cp = r["comm_at_once"], r["comp_at_once"]
            print(
                f"{r['comm']:<14} {solo[r['comm']]:7.1f} | {r['comp']:<22} {solo[r['comp']]:7.1f} | "
                f"{cm['rate']:7.1f} ({cm['pct']:5.1f}%) {cp['rate']:7.1f} ({cp['pct']:5.1f}%)",
                flush=True,
            )
        if a.json:
            with open(a.json, "w") as f:
                json.dump(
                    dict(R=R, args=vars(a), calls=calls, host_ms_per_call=host_per_call, rows=rows),
                    f,
                    indent=1,
                )
    dist.barrier(group=g, device_ids=[dev])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
