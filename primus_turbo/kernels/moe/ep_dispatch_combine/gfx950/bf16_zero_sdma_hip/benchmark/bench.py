###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of ep_dispatch_combine/gfx950/bf16_zero_sdma_hip, on the shapes and the timing of main's
benchmark/ops/training/bench_zero_ep_dispatch.py (cacd0a7a): per configuration, the time per iteration (median of
three repeats, each the max over ranks of the mean over the iterations) of

  dispatch serial            dispatch, wait (the expert-contiguous rows ready), release
  dispatch+combine serial    the same with the combine of the received rows back
  dispatch pipelined         dispatch e + 1 queued before the wait of e

There is no contract for ep_dispatch_combine yet, so ``python -m primus_turbo.kernels bench`` does not run this
file; run it with torchrun. ``--impl main`` times main's ``ZeroEPPool`` instead (the baseline: run it with main's
package on PYTHONPATH, in the same job as the Cell, on the same GPUs)::

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 benchmark/bench.py [--impl cell|main]
"""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist

KERNEL = "ep_dispatch_combine/gfx950/bf16_zero_sdma_hip"
# (tokens per rank, hidden, experts, topk): main's defaults; ranks are the job's.
SHAPES = [(1024, 7168, 256, 8), (2048, 7168, 256, 8), (4096, 7168, 256, 8)]


def timed(fn, iters, warmup, repeats=3):
    """Median over repeats of the per-iteration time (us), each repeat the max over ranks (main's ``timed``)."""
    for i in range(warmup):
        fn(i)
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for i in range(iters):
            fn(warmup + i)
        end.record()
        torch.cuda.synchronize()
        t = torch.tensor([start.elapsed_time(end) * 1e3 / iters], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        out.append(t.item())
    return sorted(out)[len(out) // 2]


def routing(rank, variant, T, E, K, device):
    """main's ``uniform`` routing: each token's top-k of uniform random scores."""
    g = torch.Generator(device="cpu").manual_seed(rank + 1000 * variant)
    probs, topk = torch.rand(T, E, generator=g).topk(K, dim=1)
    return topk.contiguous().to(device), probs.contiguous().to(device)


class _Cell:
    def __init__(self, group, T, H, E, K):
        from primus_turbo.kernels import _build

        self.ctx = _build.entry(KERNEL, "context")(group, experts=E, topk=K, hidden=H, max_tokens=T)
        self.release = self.ctx.release_transfers
        self.dispatch, self.wait, self.combine = self.ctx.dispatch, self.ctx.wait, self.ctx.combine

    def close(self):
        return self.ctx.release()


class _Main:
    def __init__(self, group, T, H, E, K):
        from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import ZeroEPPool

        self.ctx = ZeroEPPool(group, E, K, H, T, num_queues=1)
        self.release = self.ctx.release
        self.dispatch, self.wait, self.combine = self.ctx.dispatch, self.ctx.wait, self.ctx.combine

    def close(self):
        return self.ctx.destroy()


def bench(impl, group, T, H, E, K, iters, warmup, variants):
    rank, dev = group.rank(), torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device="cpu").manual_seed(rank)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
    routes = [routing(rank, v, T, E, K, dev) for v in range(variants)]
    ep = (_Cell if impl == "cell" else _Main)(group, T, H, E, K)
    n, held, results = len(routes), {}, {}

    def step(pipelined=True, combine=False):
        def fn(i):
            new = ep.dispatch(x, *routes[(i + pipelined) % n])
            t, held["t"] = (held["t"], new) if pipelined else (new, None)
            rr = ep.wait(t)
            if combine:
                ep.combine(rr.x, t)
            ep.release(t)

        return fn

    results["dispatch serial"] = timed(step(pipelined=False), iters, warmup)
    results["dispatch+combine serial"] = timed(step(pipelined=False, combine=True), iters, warmup)
    held["t"] = ep.dispatch(x, *routes[0])
    results["dispatch pipelined"] = timed(step(), iters, warmup)
    ep.wait(held["t"])
    ep.release(held.pop("t"))
    overflowed = ep.ctx.overflowed()
    ep.close()
    return results, overflowed


def _outside_tree():
    """(primus_turbo modules loaded, those loaded from outside the tree of primus_turbo itself): a baseline run with
    main's package on PYTHONPATH must take every module from that tree, not from another installed copy."""
    import sys

    import primus_turbo

    root = os.path.dirname(os.path.dirname(os.path.realpath(primus_turbo.__file__)))
    mods = {n: getattr(m, "__file__", None) for n, m in list(sys.modules.items()) if n.split(".")[0] == "primus_turbo"}
    outside = sorted(n for n, f in mods.items() if f and not os.path.realpath(f).startswith(root + os.sep))
    return root, len(mods), outside


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=("cell", "main"), default="cell")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--variants", type=int, default=1)
    args = p.parse_args()
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")  # envs: allow (ROCr's variable)
    local = int(os.environ["LOCAL_RANK"])  # envs: allow (torchrun's variable)
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local), timeout=timedelta(minutes=5))
    group = dist.group.WORLD
    with torch.no_grad():
        for T, H, E, K in SHAPES:
            results, overflowed = bench(args.impl, group, T, H, E, K, args.iters, args.warmup, args.variants)
            if group.rank() == 0:
                for name, us in results.items():
                    print(
                        f"{args.impl:4s} ranks={group.size()} tokens={T} hidden={H} experts={E} topk={K} "
                        f"{name:24s} {us:9.1f} us{' OVERFLOW' if overflowed else ''}",
                        flush=True,
                    )
    root, loaded, outside = _outside_tree()
    if group.rank() == 0:
        print(f"{args.impl}: {loaded} primus_turbo modules from {root}, {len(outside)} from elsewhere {outside[:5]}")
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
