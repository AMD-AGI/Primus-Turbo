###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""E12: the standalone all-gather / all-to-all (two-hop push and pull paths) with more than 8 queues.

The P1 ops assert ``num_queues <= 8``: past 8 the receive queues (engines ``num_queues % 16`` ..) share
engines with the send queues (0 ..), and docs/collectives/DESIGN.md recorded ~2.8 ms per call there
(docs/runtime/04 R1: more than 16 active queues). Run on a P1 build with PYTHONOPTIMIZE=1 (asserts off)
to lift the limit without changing the op (the lanes registry refuses such a launch); one process per
``--num-queues`` so the queue pools of different settings never coexist (6 queues per engine).
Prints one ``RESULT {json}`` per (op, mode, size) with the per-iteration times (us, max over ranks),
after checking the output against RCCL. Each timed call is queued behind a GPU sleep of
``--sleep-cycles``; ``host_us`` is the host time of the call itself (max over ranks): a device time
tail with host_us beyond the sleep is the host's, not the engines'. ``rank_us`` are the device
times of each rank and ``queue_skew_us`` the spread of the wall-clock times the ranks queued their
sleeps at: a skew beyond the sleep makes the other ranks wait for the last one's sends.

    PYTHONOPTIMIZE=1 HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 \
        zero/benchmark/runtime/queue_limit.py --num-queues 16 [--sizes-mib 4 64 256] [--iters 30]
"""

import argparse
import functools
import json
import statistics
import time

import torch
import torch.distributed as dist
from primus_zero.collective import zero_all_gather, zero_all_to_all


def times_us(fn, group, warmup, iters, sleep_cycles, cpu_group=None, pre=None):
    """Per-iteration device and host times (us, max over ranks), and per rank: the device times,
    the wall-clock time the GPU sleep was queued at (s), the sleep's length (us) and the time of
    ``pre`` (us). With ``cpu_group`` the ranks line up on that (gloo) group instead of an RCCL
    barrier; ``pre`` runs between the sleep and the timed call."""
    out, host, queued, slept, pre_us = [], [], [], [], []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        if cpu_group is None:
            dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier(group=cpu_group)
        e0, p0, start, end = (torch.cuda.Event(enable_timing=True) for _ in range(4))
        q = time.time()
        e0.record()
        torch.cuda._sleep(sleep_cycles)
        p0.record()
        if pre is not None:
            pre()
        start.record()
        h0 = time.perf_counter()
        fn()
        h1 = time.perf_counter()
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            out.append(start.elapsed_time(end) * 1e3)
            host.append((h1 - h0) * 1e6)
            queued.append(q)
            slept.append(e0.elapsed_time(p0) * 1e3)
            pre_us.append(p0.elapsed_time(start) * 1e3)
    t = torch.tensor([out, host], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    mine = torch.tensor([out, queued, slept, pre_us], device="cuda", dtype=torch.float64)
    ranks = [torch.empty_like(mine) for _ in range(dist.get_world_size(group))]
    dist.all_gather(ranks, mine, group=group)
    return t[0].tolist(), t[1].tolist(), [r.tolist() for r in ranks]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-queues", type=int, required=True)
    p.add_argument("--sizes-mib", type=float, nargs="+", default=[4, 64, 256])
    p.add_argument("--modes", nargs="+", default=["push", "pull"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--sleep-cycles", type=int, default=2_000_000)
    p.add_argument("--barrier", choices=["rccl", "gloo"], default="rccl")
    p.add_argument(
        "--prewarm", action="store_true", help="an untimed 4 KiB call on the same queues before each"
    )
    p.add_argument(
        "--recv-first-engine",
        type=int,
        default=None,
        help="the receive queues' first engine instead of num_queues %% 16 (the P1-era pusher only)",
    )
    a = p.parse_args()
    dist.init_process_group("nccl")
    rank, R = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    group = dist.group.WORLD
    cpu_group = dist.new_group(backend="gloo") if a.barrier == "gloo" else None
    nq = a.num_queues
    recv_first = nq % 16
    if a.recv_first_engine is not None:
        from primus_zero.collective import pusher

        recv_first = a.recv_first_engine

        def recv_poster_get(self):
            if self._recv_poster is None:
                self._recv_poster = self._poster(
                    f"zero_collective_recv/{self.ws.group.group_name}", recv_first
                )
            return self._recv_poster

        pusher.ZeroPusher._recv_poster_get = recv_poster_get
    for op in ("ag", "a2a"):
        for mode in a.modes:
            for mib in a.sizes_mib:
                n = int(mib * 2**20) // 2 // (R * 1024) * (R * 1024)
                x = torch.randn(n, device="cuda", dtype=torch.bfloat16) + rank
                if op == "ag":
                    ref = torch.empty(R * n, device="cuda", dtype=x.dtype)
                    dist.all_gather_into_tensor(ref, x, group=group)
                    zero_op = zero_all_gather
                else:
                    ref = torch.empty_like(x)
                    dist.all_to_all_single(ref, x, group=group)
                    zero_op = zero_all_to_all
                fn = functools.partial(zero_op, x, group, num_queues=nq, mode=mode)

                ok = torch.equal(fn(), ref)
                okt = torch.tensor([int(ok)], device="cuda")
                dist.all_reduce(okt, op=dist.ReduceOp.MIN, group=group)
                pre = None
                if a.prewarm:
                    small = torch.randn(R * 1024, device="cuda", dtype=x.dtype)
                    pre = functools.partial(zero_op, small, group, num_queues=nq, mode=mode)
                t, host, ranks = times_us(fn, group, a.warmup, a.iters, a.sleep_cycles, cpu_group, pre)
                if rank == 0:
                    queued = list(zip(*(r[1] for r in ranks)))
                    s = sorted(t)
                    r = {
                        "exp": "queue_limit",
                        "op": op,
                        "mode": mode,
                        "num_queues": nq,
                        "send_engines": f"0..{nq - 1}",
                        "recv_first_engine": recv_first,
                        "mib_per_rank": mib,
                        "sleep_cycles": a.sleep_cycles,
                        "barrier": a.barrier,
                        "prewarm": a.prewarm,
                        "correct": bool(okt.item()),
                        "median_us": round(statistics.median(t), 1),
                        "p90_us": round(s[int(0.9 * (len(s) - 1))], 1),
                        "max_us": round(s[-1], 1),
                        "over_1ms": sum(v > 1000 for v in t),
                        "times_us": [round(v, 1) for v in t],
                        "host_us_median": round(statistics.median(host), 1),
                        "host_us_max": round(max(host), 1),
                        "host_us": [round(v, 1) for v in host],
                        "rank_us": [[round(v, 1) for v in r[0]] for r in ranks],
                        "sleep_us_median": round(statistics.median(ranks[0][2]), 1),
                        "pre_us": [round(max(r[3][i] for r in ranks), 1) for i in range(len(t))],
                        "queue_skew_us": [round((max(q) - min(q)) * 1e6, 1) for q in queued],
                        "last_queued_rank": [max(range(R), key=q.__getitem__) for q in queued],
                    }
                    print("RESULT " + json.dumps(r), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
