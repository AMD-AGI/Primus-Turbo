###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MoE dispatch into the FC1 grouped GEMM: ZeroEP vs Turbo DeepEP + permute vs RCCL all-to-all.

    HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_ep_dispatch.py \
        [--tokens 1024 2048 4096] [--routing uniform router hot] [--variants 8]

Per configuration, per epoch (max over ranks, mean over iterations):
  dispatch          dispatch alone, until the expert-contiguous operand and group_lens are ready
  dispatch+gemm     dispatch, then the FC1 grouped GEMM on what arrived (one layer step)
  gemm              the grouped GEMM alone on the same operand (lower bound of dispatch+gemm)
ZeroEP "pipelined" queues dispatch e + 1 before the wait of e; "serial" runs them back to back, alone and
with the combine back. The pool's per-buffer and total memory are printed too. "deepep overlap" runs
dispatch e + 1 on a second stream beside the GEMM of e.

Routing (``--routing``, see ``make_routing``): ``uniform`` takes each token's top-k of uniform random
scores; ``router`` is a softmax top-k router over random logits plus a per-expert bias (skewed expert
load) with a capacity factor of 1.25 per expert and source rank (the routes past it are dropped, -1);
``hot`` sends 60% of the tokens to one expert. ``--variants n`` cycles n routings of the kind, one per
iteration (every path, the GEMM alone included); a ``hot`` variant moves the hot expert.
"""

import argparse
import math
import os

import torch
import torch.distributed as dist

import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.modules.moe.token_dispatcher import DeepEPTokenDispatcher
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import ZeroEPPool

ROUTINGS = ("uniform", "router", "hot")


def timed(fn, iters, warmup, repeats=3):
    """Median over repeats of the per-iteration time (us), each repeat the max over ranks."""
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


def make_routing(kind, rank, variant, num_tokens, num_experts, num_topk, device, capacity_factor=1.25):
    """One routing of `kind` for this rank: (topk_idx int64 [T, K] with -1 for a dropped route, probs fp32
    [T, K] with 0 there, and for DeepEP, which drops the zero-prob routes, the full fp32 [T, E] probs and
    topk_idx without the -1)."""
    T, E, K = num_tokens, num_experts, num_topk
    g = torch.Generator(device="cpu").manual_seed(rank + 1000 * variant)
    if kind == "uniform":
        probs, topk = torch.rand(T, E, generator=g).topk(K, dim=1)
    elif kind == "hot":
        scores = torch.rand(T, E, generator=g)
        hot = (37 * variant + 11) % E  # the same expert on every rank
        scores[torch.rand(T, generator=g) < 0.6, hot] = 2.0
        probs, topk = scores.topk(K, dim=1)
        probs = probs / probs.sum(1, keepdim=True)
    elif kind == "router":
        # Expert loads 0.26x .. 2.7x the mean; the capacity drops ~10% of the routes.
        bias = 0.2 * torch.randn(E, generator=torch.Generator(device="cpu").manual_seed(77 + variant))
        logits = torch.randn(T, E, generator=g) + bias
        probs, topk = logits.softmax(dim=1).topk(K, dim=1)
        probs = probs / probs.sum(1, keepdim=True)
        # Each expert keeps its highest-prob routes of this rank, up to the capacity.
        cap = math.ceil(capacity_factor * T * K / E)
        e, p = topk.flatten(), probs.flatten()
        order = torch.argsort(e.double() * 2 - p.double())
        start = torch.cumsum(torch.bincount(e, minlength=E), 0) - torch.bincount(e, minlength=E)
        keep = torch.empty_like(e, dtype=torch.bool)
        keep[order] = torch.arange(e.numel()) - start[e[order]] < cap
        probs = torch.where(keep, p, torch.zeros_like(p)).view(T, K)
        topk_kept = torch.where(keep, e, torch.full_like(e, -1)).view(T, K)
        full = torch.zeros(T, E).scatter(1, topk, probs)
        return topk_kept.to(device), probs.to(device), full.to(device), topk.to(device)
    else:
        raise ValueError(f"routing {kind}")
    topk = topk.contiguous().to(device)
    full = torch.zeros(T, E).scatter(1, topk.cpu(), probs)
    return topk, probs.contiguous().to(device), full.to(device), topk


def tokens(rank, num_tokens, hidden, device):
    g = torch.Generator(device="cpu").manual_seed(rank)
    return torch.randn(num_tokens, hidden, generator=g).to(torch.bfloat16).to(device)


class RcclDispatch:
    """Megatron-style all-to-all: sort rows by expert, exchange with host split sizes, regroup by expert."""

    def __init__(self, group, num_experts):
        self.group, self.world = group, group.size()
        self.E, self.El = num_experts, num_experts // group.size()

    def __call__(self, x, topk):
        rank, world, E, El = self.group.rank(), self.world, self.E, self.El
        flat = topk.flatten()
        order = torch.argsort(flat, stable=True)
        order = order[flat[order] >= 0]  # dropped routes (-1) sort first
        rows = x[order // topk.shape[1]]
        counts = torch.bincount(flat[order], minlength=E)
        all_counts = torch.empty(world, E, dtype=counts.dtype, device=x.device)
        dist.all_gather_into_tensor(all_counts, counts, group=self.group)
        c = all_counts.cpu()  # [src, expert]
        send = c[rank].view(world, El).sum(1).tolist()
        recv_c = c[:, rank * El : (rank + 1) * El]  # [src, local expert]
        recv = torch.empty(int(recv_c.sum()), x.shape[1], dtype=x.dtype, device=x.device)
        dist.all_to_all_single(recv, rows, recv_c.sum(1).tolist(), send, group=self.group)
        # [src][expert] -> [expert][src]
        keys = (
            torch.arange(El, device=x.device) * world + torch.arange(world, device=x.device)[:, None]
        ).flatten()
        row_key = torch.repeat_interleave(keys, recv_c.flatten().to(x.device), output_size=recv.shape[0])
        idx = torch.argsort(row_key, stable=True)
        return recv[idx], recv_c.sum(0).to(x.device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[1024, 2048, 4096])
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--experts", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--ffn", type=int, default=2048, help="expert intermediate size; FC1 N = 2 * ffn")
    p.add_argument("--queues", type=int, nargs="+", default=[16])
    p.add_argument("--routing", nargs="+", choices=ROUTINGS, default=["uniform"])
    p.add_argument("--variants", type=int, default=1, help="routings per kind, one per iteration in turn")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--skip", nargs="*", default=[], help="paths to skip: zeroep deepep rccl")
    args = p.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    bench = Bench(args, dist.group.WORLD, torch.device("cuda", local))
    with torch.no_grad():
        for T in args.tokens:
            x = tokens(bench.rank, T, args.hidden, bench.dev)
            for kind in args.routing:
                routes = [
                    make_routing(kind, bench.rank, v, T, args.experts, args.topk, bench.dev)
                    for v in range(args.variants)
                ]
                bench.tag = f"{kind:7s}"
                if "zeroep" not in args.skip:
                    for Q in args.queues:
                        bench.zeroep(T, Q, x, [(k, pr) for k, pr, _, _ in routes])
                if "deepep" not in args.skip:
                    bench.deepep(T, x, [(dk, full) for _, _, full, dk in routes])
                if "rccl" not in args.skip:
                    bench.rccl(T, x, [k for k, _, _, _ in routes])
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


class Bench:
    def __init__(self, args, group, dev):
        self.args, self.group, self.dev = args, group, dev
        self.rank, world = group.rank(), group.size()
        E, K, H = args.experts, args.topk, args.hidden
        self.tag = ""
        self.w = torch.randn(E // world, 2 * args.ffn, H, dtype=torch.bfloat16, device=dev) * 0.02
        # The capacity factor only makes DeepEP drop the zero-prob routes (the router's dropped ones).
        self.deepep_dispatcher = (
            DeepEPTokenDispatcher(E, K, group, expert_capacity_factor=1.0)
            if "deepep" not in args.skip
            else None
        )
        self.rccl_dispatch = RcclDispatch(group, E)

    def gemm(self, a, lens, offs=None):
        return turbo.ops.grouped_gemm(a, self.w, lens, offs, trans_b=True)

    def report(self, name, T, fn):
        us = timed(fn, self.args.iters, self.args.warmup)
        if self.rank == 0:
            print(f"T={T:5d} {self.tag} {name:34s} {us:9.1f} us", flush=True)

    def say(self, T, text):
        if self.rank == 0:
            print(f"T={T:5d} {self.tag} {text}", flush=True)

    def zeroep(self, T, Q, x, routes):
        a = self.args
        mib = 2**-20
        n = len(routes)
        pool = ZeroEPPool(self.group, a.experts, a.topk, a.hidden, max(a.tokens), num_queues=Q)
        exact = []
        for topk, probs in routes:
            t = pool.dispatch(x, topk, probs)
            r = pool.wait(t)
            exact.append((r.x.clone(), r.group_lens.clone(), r.group_offs.clone()))
            pool.release(t)
        torch.cuda.synchronize()
        mem = pool.memory()
        self.say(
            T,
            f"zeroep operand rows {int(exact[0][2][-1])} (staging capacity {pool.capacity}, worst case "
            f"{pool.worst_rows}; {mem['staging_buffer_bytes'] * mib:.1f} MiB per staging buffer, "
            f"{mem['routing_buffer_bytes'] * mib:.2f} MiB per routing buffer)",
        )
        held = {}

        def step(gemm, pipelined=True, combine=False):
            def fn(i):
                new = pool.dispatch(x, *routes[(i + pipelined) % n])
                t, held["t"] = (held["t"], new) if pipelined else (new, None)
                rr = pool.wait(t)
                if gemm:
                    self.gemm(rr.x, rr.group_lens, rr.group_offs)
                if combine:
                    pool.combine(rr.x, t)
                pool.release(t)

            return fn

        tag = f"zeroep q{Q}"
        self.report(f"{tag} dispatch serial", T, step(False, pipelined=False))
        self.report(f"{tag} dispatch+combine serial", T, step(False, pipelined=False, combine=True))
        held["t"] = pool.dispatch(x, *routes[0])
        self.report(f"{tag} dispatch pipelined", T, step(False))
        self.report(f"{tag} dispatch+gemm pipelined", T, step(True))
        pool.wait(held["t"])
        pool.release(held.pop("t"))
        if pool.overflowed():
            self.say(T, f"zeroep OVERFLOW at capacity {pool.capacity}: the numbers above are not valid")
        mem = pool.memory()
        self.say(
            T,
            f"zeroep pool memory per rank: {mem['total_bytes'] * mib:.0f} MiB ({mem['staging_buffers']} "
            f"staging buffers, {mem['combine_bytes'] * mib:.0f} MiB combine buffers)",
        )
        pool.destroy()
        if Q == a.queues[-1]:
            self.report("gemm alone (exact M)", T, lambda i: self.gemm(*exact[i % n]))

    def deepep(self, T, x, routes):
        dev = self.dev
        n = len(routes)

        def dd(i):
            topk, full = routes[i % n]
            return self.deepep_dispatcher.token_dispatch(x, full, indices=topk)

        a, tpe, _ = dd(0)
        tpe_dev = tpe.to(dev)
        self.say(T, f"deepep operand rows {a.shape[0]} (routed {int(tpe.sum())})")
        self.report("deepep+permute dispatch", T, dd)

        def dd_gemm(i):
            a, tpe, _ = dd(i)
            self.gemm(a, tpe.to(dev, non_blocking=True))

        self.report("deepep+permute dispatch+gemm", T, dd_gemm)
        side = torch.cuda.Stream()
        cur = {"a": a, "lens": tpe_dev}

        def dd_overlap(i):
            main = torch.cuda.current_stream()
            self.gemm(cur["a"], cur["lens"])
            cur["a"].record_stream(main)
            cur["lens"].record_stream(main)
            with torch.cuda.stream(side):
                a, tpe, _ = dd(i)
                cur["lens"] = tpe.to(dev, non_blocking=True)
            cur["a"] = a
            main.wait_stream(side)

        self.report("deepep+permute overlap", T, dd_overlap)
        self.report("gemm alone (deepep operand)", T, lambda i: self.gemm(a, tpe_dev))

    def rccl(self, T, x, routes):
        n = len(routes)
        self.report("rccl a2a+regroup dispatch", T, lambda i: self.rccl_dispatch(x, routes[i % n]))

        def rc_gemm(i):
            a, lens = self.rccl_dispatch(x, routes[i % n])
            self.gemm(a, lens)

        self.report("rccl a2a+regroup dispatch+gemm", T, rc_gemm)


if __name__ == "__main__":
    main()
