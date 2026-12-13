###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""E12: the standalone all-gather / all-to-all (two-hop push and pull paths) with more than 8 queues.

The ops assert ``num_queues <= 8``: past 8 the receive queues (engines ``num_queues % 16`` ..) share
engines with the send queues (0 ..), and docs/collectives/DESIGN.md recorded ~2.8 ms per call there.
Run with PYTHONOPTIMIZE=1 (asserts off) to lift the limit without changing the op; one process per
``--num-queues`` so the queue pools of different settings never coexist (6 queues per engine).
Prints one ``RESULT {json}`` per (op, mode, size) with the per-iteration times (us, max over ranks),
after checking the output against RCCL.

    PYTHONOPTIMIZE=1 HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 \
        zero/benchmark/runtime/queue_limit.py --num-queues 16 [--sizes-mib 4 64 256] [--iters 30]
"""

import argparse
import functools
import json
import statistics

import torch
import torch.distributed as dist
from primus_zero.collective import zero_all_gather, zero_all_to_all


def times_us(fn, group, warmup, iters):
    out = []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            out.append(start.elapsed_time(end) * 1e3)
    t = torch.tensor(out, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return t.tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-queues", type=int, required=True)
    p.add_argument("--sizes-mib", type=float, nargs="+", default=[4, 64, 256])
    p.add_argument("--modes", nargs="+", default=["push", "pull"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    a = p.parse_args()
    dist.init_process_group("nccl")
    rank, R = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    group = dist.group.WORLD
    nq = a.num_queues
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
                t = times_us(fn, group, a.warmup, a.iters)
                if rank == 0:
                    s = sorted(t)
                    r = {
                        "exp": "queue_limit",
                        "op": op,
                        "mode": mode,
                        "num_queues": nq,
                        "send_engines": f"0..{nq - 1}",
                        "recv_first_engine": nq % 16,
                        "mib_per_rank": mib,
                        "correct": bool(okt.item()),
                        "median_us": round(statistics.median(t), 1),
                        "p90_us": round(s[int(0.9 * (len(s) - 1))], 1),
                        "max_us": round(s[-1], 1),
                        "over_1ms": sum(v > 1000 for v in t),
                        "times_us": [round(v, 1) for v in t],
                    }
                    print("RESULT " + json.dumps(r), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
