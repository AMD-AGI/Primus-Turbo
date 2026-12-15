###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Lanes (docs/runtime/06 §3.2): ZeroEP and a Zero* all-gather issued together on two streams.

One iteration: on a stream of its own, ZeroEP dispatches, waits for and combines one MoE layer's
tokens (``--tokens`` per rank, ``--hidden``, ``--experts``, top-``--topk``, random routing); on the
current stream ``zero_all_gather`` moves ``--ag-mib`` MiB per rank. Three loops of ``--iters``
back-to-back iterations (EP alone, all-gather alone, both), so the copy engines never sit idle (no
start delay after idling, docs/runtime/04 R4). Prints one ``RESULT {json}`` per loop with the
per-iteration times (us, max over ranks) and, for ``both``, how many iterations took longer than
the two alone (median EP + median all-gather) by over 1 ms.

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 zero/benchmark/runtime/ep_collective_overlap.py
"""

import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist
from primus_zero.collective import zero_all_gather
from primus_zero.ep import ZeroEPPool


def loop(step, iters, warmup, group):
    """Per-iteration times (us, max over ranks) of ``iters`` back-to-back calls of ``step``."""
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    ev[0].record()
    for i in range(iters):
        step()
        ev[i + 1].record()
    torch.cuda.synchronize()
    t = torch.tensor([ev[i].elapsed_time(ev[i + 1]) * 1e3 for i in range(iters)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return t.tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--experts", type=int, default=128)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--ag-mib", type=float, default=64)
    p.add_argument("--ep-queues", type=int, default=None)
    p.add_argument("--ag-queues", type=int, default=None)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    dist.init_process_group("nccl")
    rank, R = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    group = dist.group.WORLD
    dev = torch.device("cuda", rank)

    g = torch.Generator(device="cpu").manual_seed(rank)
    x = torch.randn(a.tokens, a.hidden, generator=g).to(torch.bfloat16).to(dev)
    topk = torch.rand(a.tokens, a.experts, generator=g).topk(a.topk, dim=1).indices.to(dev)
    probs = torch.rand(a.tokens, a.topk, generator=g).to(dev)
    pool = ZeroEPPool(group, a.experts, a.topk, a.hidden, a.tokens, num_queues=a.ep_queues)
    n = int(a.ag_mib * 2**20) // 2
    y = torch.randn(n, device=dev, dtype=torch.bfloat16)
    side = torch.cuda.Stream()

    def ep():
        t = pool.dispatch(x, topk, probs)
        recv = pool.wait(t)
        out = pool.combine(recv.x, t)
        pool.release(t)
        return out

    def ag():
        return zero_all_gather(y, group, num_queues=a.ag_queues)

    def ep_alone():
        ep()

    def both():
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            ep()
        ag()
        torch.cuda.current_stream().wait_stream(side)

    want = torch.empty(R * n, device=dev, dtype=y.dtype)
    dist.all_gather_into_tensor(want, y, group=group)
    correct = bool(torch.equal(ag(), want))
    results = {}
    for name, step in (("ep", ep_alone), ("ag", ag), ("both", both)):
        results[name] = loop(step, a.iters, a.warmup, group)
    if pool.overflowed():
        raise RuntimeError("ep pool overflowed")
    if rank == 0:
        serial = statistics.median(results["ep"]) + statistics.median(results["ag"])
        for name, t in results.items():
            s = sorted(t)
            r = {
                "exp": "ep_collective_overlap",
                "tag": a.tag,
                "loop": name,
                "lanes": os.environ.get("PRIMUS_TURBO_ZERO_SDMA_LANES", ""),
                "ep_queues": pool.num_queues,
                "ag_queues": a.ag_queues,
                "tokens": a.tokens,
                "hidden": a.hidden,
                "experts": a.experts,
                "topk": a.topk,
                "ag_mib": a.ag_mib,
                "world": R,
                "ag_correct": correct,
                "median_us": round(statistics.median(t), 1),
                "p90_us": round(s[int(0.9 * (len(s) - 1))], 1),
                "p99_us": round(s[int(0.99 * (len(s) - 1))], 1),
                "max_us": round(s[-1], 1),
                "serial_us": round(serial, 1),
                "over_serial_1ms": sum(v > serial + 1000 for v in t) if name == "both" else None,
                "times_us": [round(v, 1) for v in t],
            }
            print("RESULT " + json.dumps(r), flush=True)
    pool.destroy()
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
