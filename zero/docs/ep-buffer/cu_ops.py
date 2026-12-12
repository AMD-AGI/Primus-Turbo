###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel trace of the EP ops of bench_ep_ops.py (the same layers, routing and dispatcher module), for the
CU accounting of the ZeroEP / DeepEP reports.

Runs --warmup steps, then --iters forward + backward steps under torch.profiler, and writes the GPU kernels
of the profiled steps to <out>/rank<r>.json: name, duration (µs), grid (blocks) and block (threads), in issue
order, plus the step count. cu_report.py turns them into per-kernel and per-op CU·ms.

    torchrun --nproc-per-node 8 cu_ops.py --dispatcher zeroep --tokens 8192 --out trace/zeroep
"""

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_moe_ep import make_dispatcher, router  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dispatcher", choices=["zeroep", "deepep"], required=True)
    p.add_argument("--deepep-cu", type=int, default=32)
    p.add_argument("--sync-free-stage", type=int, default=0)
    p.add_argument("--capacity-factor", type=float, default=1.5)
    p.add_argument("--queues", type=int, default=None)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--experts", type=int, default=128)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--group-topk", type=int, default=4)
    p.add_argument("--scaling", type=float, default=2.5)
    p.add_argument("--routing", choices=["group", "even"], default="group")
    p.add_argument("--hot-bias", type=float, default=0.0, help="router selection bias of rank 0's experts")
    p.add_argument(
        "--hot-experts",
        type=int,
        default=0,
        help="bias only the first n of rank 0's experts (0: all); this router's scores saturate, so a bias "
        "breaks ties: 1e-4 on 4 experts sends rank 0 about 1.23x the mean rows at EP8",
    )
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    group, rank, world = dist.group.WORLD, dist.get_rank(), dist.get_world_size()
    T, H, E = a.tokens, a.hidden, a.experts

    # As bench_ep_ops.py: per-layer routing on fixed random scores, h = h + combine(expert(dispatch(h))).
    routes = []
    for i in range(a.layers):
        g = torch.Generator(device=dev).manual_seed(7000 + 100 * i + rank)
        with torch.no_grad():
            xs = torch.randn(T, 64, generator=g, device=dev)
            wg = torch.randn(E, 64, generator=g, device=dev)
            bias = torch.zeros(E, device=dev)
            bias[: a.hot_experts or E // world] = a.hot_bias  # rank 0's experts, as bench_moe_ep.py
            routes.append(router(xs, wg, bias, a))
    g = torch.Generator(device="cpu").manual_seed(rank)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(dev).requires_grad_()
    grad = (torch.randn(T, H, generator=g) * 0.01).to(torch.bfloat16).to(dev)
    disps = [make_dispatcher(a, group, T) for _ in range(a.layers)]

    def step():
        h = x
        for (probs, idx), d in zip(routes, disps):
            recv, _, pp = d.token_dispatch(h, probs.detach().requires_grad_(), indices=idx)
            y = (recv.float() * pp.float().unsqueeze(1)).to(recv.dtype)
            h = h + d.token_combine(y)
        return h

    for _ in range(a.warmup):
        step().backward(grad)
        if a.dispatcher == "zeroep":
            from primus_turbo.zero import zero_ep_grow_capacity, zero_ep_overflow_check

            if zero_ep_overflow_check(group):
                zero_ep_grow_capacity()
    torch.cuda.synchronize()
    dist.barrier()

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(a.iters):
            step().backward(grad)
        torch.cuda.synchronize()
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, f"rank{rank}.trace.json")
    prof.export_chrome_trace(tmp)
    with open(tmp) as f:
        events = json.load(f)["traceEvents"]
    kernels = []
    for e in events:
        if e.get("ph") != "X" or e.get("cat") != "kernel":
            continue
        args = e.get("args", {})
        grid, block = args.get("grid", [0, 0, 0]), args.get("block", [0, 0, 0])
        kernels.append(
            {
                "name": e["name"],
                "ts": e["ts"],
                "us": e["dur"],
                "grid": grid[0] * grid[1] * grid[2],
                "block": block[0] * block[1] * block[2],
            }
        )
    kernels.sort(key=lambda k: k["ts"])
    with open(os.path.join(a.out, f"rank{rank}.json"), "w") as f:
        json.dump({"steps": a.iters, "layers": a.layers, "kernels": kernels, "args": vars(a)}, f)
    os.remove(tmp)
    if rank == 0:
        print(f"cu_ops: {len(kernels)} kernels of {a.iters} steps on rank 0 -> {a.out}", flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
