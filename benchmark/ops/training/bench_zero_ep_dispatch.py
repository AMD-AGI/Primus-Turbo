###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MoE dispatch into the FC1 grouped GEMM: ZeroEP vs Turbo DeepEP + permute vs RCCL all-to-all.

    torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_ep_dispatch.py [--tokens 1024 2048 4096]

Per configuration, per epoch (max over ranks, mean over iterations):
  dispatch          dispatch alone, until the expert-contiguous operand and group_lens are ready
  dispatch+gemm     dispatch, then the FC1 grouped GEMM on what arrived (one layer step)
  gemm              the grouped GEMM alone on the same operand (lower bound of dispatch+gemm)
ZeroEP pipelines consecutive epochs (dispatch e + 1 is queued before the GEMM of e); "zeroep serial" runs
them back to back. "(dedup)" is the training path (one row per token and receiving rank, expanded
there), alone and with the combine back; the pool's per-slot and total memory are printed too. "deepep overlap" runs dispatch e + 1 on a second stream beside the GEMM of e.
"""

import argparse
import os

import torch
import torch.distributed as dist

import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.modules.moe.token_dispatcher import DeepEPTokenDispatcher
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import ZeroEPPool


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


def routing(rank, num_tokens, num_experts, num_topk, hidden, device):
    g = torch.Generator(device="cpu").manual_seed(rank)
    x = torch.randn(num_tokens, hidden, generator=g).to(torch.bfloat16).to(device)
    scores = torch.rand(num_tokens, num_experts, generator=g).to(device)
    probs, topk = scores.topk(num_topk, dim=1)
    full = torch.zeros(num_tokens, num_experts, device=device).scatter(1, topk, probs)
    return x, topk.contiguous(), full


class RcclDispatch:
    """Megatron-style all-to-all: sort rows by expert, exchange with host split sizes, regroup by expert."""

    def __init__(self, group, num_experts):
        self.group, self.world = group, group.size()
        self.E, self.El = num_experts, num_experts // group.size()

    def __call__(self, x, topk):
        rank, world, E, El = self.group.rank(), self.world, self.E, self.El
        flat = topk.flatten()
        order = torch.argsort(flat, stable=True)
        rows = x[order // topk.shape[1]]
        counts = torch.bincount(flat, minlength=E)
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
            x, topk, probs = routing(bench.rank, T, args.experts, args.topk, args.hidden, bench.dev)
            if "zeroep" not in args.skip:
                for Q in args.queues:
                    bench.zeroep(T, Q, x, topk, probs.gather(1, topk).contiguous())
            if "deepep" not in args.skip:
                bench.deepep(T, x, topk, probs)
            if "rccl" not in args.skip:
                bench.rccl(T, x, topk)
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


class Bench:
    def __init__(self, args, group, dev):
        self.args, self.group, self.dev = args, group, dev
        self.rank, world = group.rank(), group.size()
        E, K, H = args.experts, args.topk, args.hidden
        self.w = torch.randn(E // world, 2 * args.ffn, H, dtype=torch.bfloat16, device=dev) * 0.02
        self.deepep_dispatcher = DeepEPTokenDispatcher(E, K, group) if "deepep" not in args.skip else None
        self.rccl_dispatch = RcclDispatch(group, E)

    def gemm(self, a, lens, offs=None):
        return turbo.ops.grouped_gemm(a, self.w, lens, offs, trans_b=True)

    def report(self, name, T, fn):
        us = timed(fn, self.args.iters, self.args.warmup)
        if self.rank == 0:
            print(f"T={T:5d} {name:34s} {us:9.1f} us", flush=True)

    def zeroep(self, T, Q, x, topk, probs):
        a = self.args
        mib = 2**-20
        pool = ZeroEPPool(self.group, a.experts, a.topk, a.hidden, max(a.tokens), num_queues=Q, combine=False)
        t = pool.dispatch(x, topk)
        r = pool.wait(t)
        torch.cuda.synchronize()
        M = int(r.group_offs[-1])
        lens, offs, a_exact = r.group_lens.clone(), r.group_offs.clone(), r.x[:M].clone()
        pool.release(t)
        if self.rank == 0:
            mem = pool.memory()
            print(
                f"T={T:5d} zeroep operand rows {M} (slot capacity {pool.capacity}, worst case {pool.worst_rows}; "
                f"{mem['payload_slot_bytes'] * mib:.1f} MiB per payload slot, "
                f"{mem['routing_slot_bytes'] * mib:.2f} MiB per routing slot)",
                flush=True,
            )
        # What a tighter capacity would give: rows of 1.1x the mean load per rank.
        cap = int(1.1 * T * a.topk)
        held = {}

        def step(rows, pipelined=True):
            def fn(i):
                new = pool.dispatch(x, topk)
                t, held["t"] = (held["t"], new) if pipelined else (new, None)
                rr = pool.wait(t)
                if rows is not None:
                    self.gemm(rr.x[:rows], rr.group_lens, rr.group_offs)
                pool.release(t)

            return fn

        tag = f"zeroep q{Q}"
        self.report(f"{tag} dispatch serial", T, step(None, pipelined=False))
        held["t"] = pool.dispatch(x, topk)
        self.report(f"{tag} dispatch pipelined", T, step(None))
        self.report(f"{tag} dispatch+gemm (exact M)", T, step(M))
        self.report(f"{tag} dispatch+gemm (whole slot)", T, step(pool.capacity))
        self.report(f"{tag} dispatch+gemm (cap 1.1x)", T, step(min(cap, pool.capacity)))
        pool.wait(held["t"])
        pool.release(held.pop("t"))
        total = pool.memory()["total_bytes"]
        pool.destroy()

        # The training path: one row per (token, receiving rank), expanded there, and the combine back.
        cpool = ZeroEPPool(self.group, a.experts, a.topk, a.hidden, max(a.tokens), num_queues=Q)

        def round_trip(combine):
            def fn(i):
                t = cpool.dispatch(x, topk, probs)
                rr = cpool.wait(t)
                if combine:
                    cpool.combine(rr.x, t)
                cpool.release(t)

            return fn

        self.report(f"{tag} dispatch (dedup)", T, round_trip(False))
        self.report(f"{tag} dispatch+combine (dedup)", T, round_trip(True))
        if self.rank == 0:
            mem = cpool.memory()
            print(
                f"T={T:5d} zeroep pool memory per rank: {total * mib:.0f} MiB dispatch-only, "
                f"{mem['total_bytes'] * mib:.0f} MiB with combine ({mem['payload_slots']} payload slots, "
                f"{mem['combine_bytes'] * mib:.0f} MiB combine buffers)",
                flush=True,
            )
        cpool.destroy()
        if Q == a.queues[-1]:
            self.report("gemm alone (exact M)", T, lambda i: self.gemm(a_exact, lens, offs))

    def deepep(self, T, x, topk, probs):
        dev = self.dev

        def dd(i):
            return self.deepep_dispatcher.token_dispatch(x, probs, indices=topk)

        a, tpe, _ = dd(0)
        tpe_dev = tpe.to(dev)
        if self.rank == 0:
            print(f"T={T:5d} deepep operand rows {a.shape[0]} (routed {int(tpe.sum())})", flush=True)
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
            with torch.cuda.stream(side):
                a, tpe, _ = dd(i)
                cur["lens"] = tpe.to(dev, non_blocking=True)
            cur["a"] = a
            main.wait_stream(side)

        self.report("deepep+permute overlap", T, dd_overlap)
        self.report("gemm alone (deepep operand)", T, lambda i: self.gemm(a, tpe_dev))

    def rccl(self, T, x, topk):
        self.report("rccl a2a+regroup dispatch", T, lambda i: self.rccl_dispatch(x, topk))

        def rc_gemm(i):
            a, lens = self.rccl_dispatch(x, topk)
            self.gemm(a, lens)

        self.report("rccl a2a+regroup dispatch+gemm", T, rc_gemm)


if __name__ == "__main__":
    main()
