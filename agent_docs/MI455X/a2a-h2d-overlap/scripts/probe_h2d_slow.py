###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""probe_h2d_slow.py: what slows rank 0's host <-> device copy while the GPUs exchange data.

The copy runs on rank 0 only. Each traffic pattern is a loop of --loops collectives long enough to cover
the copy, so the copy's duration under the pattern is its rate under that traffic.
  none    no traffic
  a2a     all-to-all over the 4 ranks, --comm-mb sent per rank (the default process group)
  a2a_new the same over a second 4-rank group (its own communicator and internal stream)
  others  all-to-all over ranks 1-3 only, the same bytes per peer; nothing touches rank 0
  in      ranks 1-3 each send rank 0 the a2a's per-peer chunk (rank 0 receives what an a2a brings in)
  out     rank 0 sends each of ranks 1-3 that chunk (what an a2a sends out)
--alloc torch pins with torch (pin_memory); thp registers 2 MB transparent-huge-page memory with
hipHostRegister.
"""

import argparse
import ctypes
import json
import os
import statistics
import time

import torch
import torch.distributed as dist

MB = 1 << 20


def loaded_lib(stem):
    with open("/proc/self/maps") as maps:
        for line in maps:
            if stem in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL(f"{stem}.so")


def anon_huge_kb():
    with open("/proc/self/smaps_rollup") as f:
        for line in f:
            if line.startswith("AnonHugePages:"):
                return int(line.split()[1])
    return -1


def thp_pinned(nbytes):
    """nbytes of 2 MB-aligned anonymous memory backed by transparent huge pages, registered with HIP."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    huge = 2 * MB
    raw = libc.mmap(None, nbytes + huge, 3, 0x22, -1, 0)  # PROT_READ|WRITE, MAP_PRIVATE|ANONYMOUS
    addr = (raw + huge - 1) // huge * huge
    if libc.madvise(addr, nbytes, 14):  # MADV_HUGEPAGE
        raise OSError(ctypes.get_errno(), "madvise")
    ctypes.memset(addr, 1, nbytes)
    hip = loaded_lib("libamdhip64")
    hip.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    if hip.hipHostRegister(addr, nbytes, 0):
        raise RuntimeError("hipHostRegister failed")
    return torch.frombuffer((ctypes.c_uint8 * nbytes).from_address(addr), dtype=torch.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--patterns", default="none,a2a,others,in,out")
    p.add_argument("--copy-mb", type=int, default=32)
    p.add_argument("--comm-mb", type=int, default=256)
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--alloc", default="torch,thp")
    p.add_argument("--dirs", default="h2d,d2h")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--tag", default="")
    p.add_argument("--copy-ranks", default="0", choices=("0", "all"))
    p.add_argument("--order", default="copy,comm", help="host issue order of the two sides")
    p.add_argument("--copy-prio", type=int, default=0, help="copy stream priority (-1 = high)")
    p.add_argument(
        "--streams-before", type=int, default=0, help="unused streams created before the copy stream"
    )
    p.add_argument("--out", default="")
    args = p.parse_args()

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.cuda.current_device()
    g123 = dist.new_group([1, 2, 3])
    g0123 = dist.new_group([0, 1, 2, 3])
    comm_stream = torch.cuda.Stream()
    spare = [torch.cuda.Stream() for _ in range(args.streams_before)]  # noqa: F841
    copy_stream = torch.cuda.Stream(priority=args.copy_prio)

    chunk = args.comm_mb * MB // world  # bytes per peer of the 4-rank all-to-all
    send = torch.zeros(args.comm_mb * MB, dtype=torch.uint8, device="cuda")
    recv = torch.empty(args.comm_mb * MB, dtype=torch.uint8, device="cuda")

    def p2p(ops):
        for req in dist.batch_isend_irecv(ops):
            req.wait()

    def traffic(pattern):
        """This rank's share of the pattern as a callable, or None when it takes no part."""
        if pattern == "a2a":
            one = lambda: dist.all_to_all_single(recv, send)  # noqa: E731
        elif pattern == "a2a_new":
            one = lambda: dist.all_to_all_single(recv, send, group=g0123)  # noqa: E731
        elif pattern == "others":
            if rank == 0:
                return None
            n = 3 * chunk
            one = lambda: dist.all_to_all_single(recv[:n], send[:n], group=g123)  # noqa: E731
        elif pattern == "in":
            if rank == 0:
                ops = lambda: [
                    dist.P2POp(dist.irecv, recv[i * chunk : (i + 1) * chunk], i) for i in (1, 2, 3)
                ]  # noqa: E731
            else:
                ops = lambda: [dist.P2POp(dist.isend, send[:chunk], 0)]  # noqa: E731
            one = lambda: p2p(ops())  # noqa: E731
        elif pattern == "out":
            if rank == 0:
                ops = lambda: [
                    dist.P2POp(dist.isend, send[i * chunk : (i + 1) * chunk], i) for i in (1, 2, 3)
                ]  # noqa: E731
            else:
                ops = lambda: [dist.P2POp(dist.irecv, recv[:chunk], 0)]  # noqa: E731
            one = lambda: p2p(ops())  # noqa: E731
        else:
            return None

        def loop():
            for _ in range(args.loops):
                one()

        return loop

    n = args.copy_mb * MB
    dev_dst = torch.empty(n, dtype=torch.uint8, device="cuda")
    dev_src = torch.ones(n, dtype=torch.uint8, device="cuda")
    hosts = {}
    huge_before = anon_huge_kb()
    for a in args.alloc.split(","):
        if a == "torch":
            hosts[a] = (
                torch.ones(n, dtype=torch.uint8).pin_memory(),
                torch.empty(n, dtype=torch.uint8).pin_memory(),
            )
        else:
            hosts[a] = (thp_pinned(n), thp_pinned(n))
    info = {
        "anon_huge_kb": anon_huge_kb() - huge_before,
        "pinned": {a: h[0].is_pinned() for a, h in hosts.items()},
    }

    def copy_fn(alloc, d):
        hsrc, hdst = hosts[alloc]
        if d == "h2d":
            return lambda: dev_dst.copy_(hsrc, non_blocking=True)
        return lambda: hdst.copy_(dev_src, non_blocking=True)

    sleep_us = 300
    start_e, end_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start_e.record()
    torch.cuda._sleep(10_000_000)
    end_e.record()
    torch.cuda.synchronize()
    cycles = int(sleep_us * 10_000_000 / (start_e.elapsed_time(end_e) * 1e3))

    def measure(copy, comm):
        """Per rank, medians over iterations of [copy offset, copy us, copy host issue us, comm offset, comm us,
        comm host issue us]; offsets from the releasing event, NaN where the side is absent."""
        main_s = torch.cuda.current_stream()
        fns = {"copy": (copy, copy_stream), "comm": (comm, comm_stream)}
        samples = []
        for it in range(args.warmup + args.iters):
            torch.cuda.synchronize()
            dist.barrier(device_ids=[dev])
            start = torch.cuda.Event(enable_timing=True)
            torch.cuda._sleep(cycles)
            start.record(main_s)
            marks, host = {}, {}
            for key in args.order.split(","):
                fn, stream = fns[key]
                if fn is None:
                    continue
                t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                h0 = time.perf_counter()
                stream.wait_event(start)
                with torch.cuda.stream(stream):
                    t0.record(stream)
                    fn()
                    t1.record(stream)
                main_s.wait_stream(stream)
                host[key] = (time.perf_counter() - h0) * 1e6
                marks[key] = (t0, t1)
            torch.cuda.synchronize()
            if it >= args.warmup:
                row = []
                for k in ("copy", "comm"):
                    if k in marks:
                        t0, t1 = marks[k]
                        row += [start.elapsed_time(t0) * 1e3, t0.elapsed_time(t1) * 1e3, host[k]]
                    else:
                        row += [float("nan")] * 3
                samples.append(row)
        med = torch.tensor([statistics.median(c) for c in zip(*samples)], device="cuda")
        out = [torch.empty_like(med) for _ in range(world)]
        dist.all_gather(out, med)
        return [o.tolist() for o in out]

    rows = []
    copies = lambda alloc, d: copy_fn(alloc, d) if args.copy_ranks == "all" or rank == 0 else None  # noqa: E731

    def fmt(r):
        return "-" if r != r else f"{r:7.0f}"

    for alloc in hosts:
        for d in args.dirs.split(","):
            alone = measure(copies(alloc, d), None)
            for pat in args.patterns.split(","):
                ca = measure(None, traffic(pat)) if pat != "none" else None
                res = measure(copies(alloc, d), traffic(pat))
                row = {
                    "tag": args.tag,
                    "alloc": alloc,
                    "dir": d,
                    "pattern": pat,
                    "order": args.order,
                    "copy_ranks": args.copy_ranks,
                    "alone": alone,
                    "comm_alone": ca,
                    "together": res,
                    **info,
                    "env": {
                        k: v for k, v in os.environ.items() if k.startswith(("HSA_", "NCCL_", "GPU_MAX"))
                    },
                }
                rows.append(row)
                if rank == 0:
                    line = [
                        f"{args.tag:8s} {alloc:5s} {d} {pat:6s} order={args.order} copy@{args.copy_ranks}"
                    ]
                    for r in range(world):
                        a, t = alone[r], res[r]
                        c = ca[r] if ca else [float("nan")] * 6
                        line.append(
                            f"  r{r}: copy alone {fmt(a[1])} | together copy off {fmt(t[0])} dur {fmt(t[1])} "
                            f"host {fmt(t[2])} | comm alone {fmt(c[4])} together off {fmt(t[3])} dur {fmt(t[4])} host {fmt(t[5])}"
                        )
                    print("\n".join(line), flush=True)
    if rank == 0:
        print("info:", info, flush=True)
        if args.out:
            with open(args.out, "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    dist.barrier(device_ids=[dev])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
