###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dispatch and combine alone, ZeroEP against Turbo DeepEP, inside a multi-layer forward and backward.

Each of --layers layers is h = h + combine(expert(dispatch(h))) through the token dispatcher module
(DeepEP: dispatch + permute, unpermute + combine, as bench_moe_ep.py configures it; ZeroEP: rows land
expert-grouped, so the same module calls). The expert is y = recv * permuted_probs, untimed. Routing is
DeepSeek-V3 group-limited top-8 on fixed random scores (the same on every run). Holding each layer's
dispatch until its backward, as training does, keeps ZeroEP's buffer use realistic.

Timed with CUDA events around each op in the forward, and with identity autograd nodes recording
events in the backward:
  dispatch      token_dispatch forward (DeepEP: incl. permute and, at stage 0, the host sync)
  combine       token_combine forward
  combine bwd   the backward of token_combine (a dispatch of the output gradient; ZeroEP: replay)
  dispatch bwd  the backward of token_dispatch (a combine of the gradients)
Printed in µs per layer: median over iterations of the mean over layers, slowest rank per iteration.

    torchrun --nproc-per-node 4 bench_ep_ops.py --dispatcher zeroep --tokens 8192
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_moe_ep import make_dispatcher, router  # noqa: E402

OPS = ["dispatch", "combine", "combine bwd", "dispatch bwd"]


class Mark(torch.autograd.Function):
    """Identity; records fwd in the forward and bwd in the backward (either may be None)."""

    @staticmethod
    def forward(ctx, x, fwd, bwd):
        if fwd is not None:
            fwd.record()
        ctx.bwd = bwd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        if ctx.bwd is not None:
            ctx.bwd.record()
        return g, None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dispatcher", choices=["zeroep", "deepep"], required=True)
    p.add_argument("--deepep-cu", type=int, default=32)
    p.add_argument("--sync-free-stage", type=int, default=0)
    p.add_argument("--capacity-factor", type=float, default=1.5)
    p.add_argument(
        "--queues",
        type=int,
        default=None,
        help="ZeroEP SDMA queues (default: 16 on gfx1250, 1 per peer on gfx950)",
    )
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
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    a = p.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    group, rank, world = dist.group.WORLD, dist.get_rank(), dist.get_world_size()
    T, H, E = a.tokens, a.hidden, a.experts
    num_local = E // world

    routes = []
    for i in range(a.layers):
        g = torch.Generator(device=dev).manual_seed(7000 + 100 * i + rank)
        with torch.no_grad():
            xs = torch.randn(T, 64, generator=g, device=dev)
            wg = torch.randn(E, 64, generator=g, device=dev)
            bias = torch.zeros(E, device=dev)
            bias[: a.hot_experts or num_local] = a.hot_bias  # rank 0's experts, as bench_moe_ep.py
            probs, idx = router(xs, wg, bias, a)
        routes.append((probs, idx))
    ranks_per_token = torch.stack(
        [
            torch.zeros(T, world, device=dev, dtype=torch.bool)
            .scatter(1, idx // num_local, True)
            .sum(1)
            .float()
            .mean()
            for _, idx in routes
        ]
    ).mean()
    g = torch.Generator(device="cpu").manual_seed(rank)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(dev).requires_grad_()
    grad = (torch.randn(T, H, generator=g) * 0.01).to(torch.bfloat16).to(dev)
    disps = [make_dispatcher(a, group, T) for _ in range(a.layers)]

    def step(evs=None):
        h = x
        for i, ((probs, idx), d) in enumerate(zip(routes, disps)):
            e = evs[i] if evs is not None else [None] * 8
            # forward: e0 | dispatch | e1  expert  e2 | combine | e3
            # backward: e4 | combine bwd | e5  expert  e6 | dispatch bwd | e7
            hin = Mark.apply(h, e[0], e[7])
            recv, _, pp = d.token_dispatch(hin, probs.detach().requires_grad_(), indices=idx)
            recv = Mark.apply(recv, e[1], e[6])
            y = (recv.float() * pp.float().unsqueeze(1)).to(recv.dtype)
            y = Mark.apply(y, e[2], e[5])
            out = d.token_combine(y)
            out = Mark.apply(out, e[3], e[4])
            h = h + out
        return h

    for _ in range(a.warmup):
        step().backward(grad)
        if a.dispatcher == "zeroep":
            from primus_turbo.zero import zero_ep_grow_capacity, zero_ep_overflow_check

            if zero_ep_overflow_check(group):
                zero_ep_grow_capacity()
    torch.cuda.synchronize()
    dist.barrier()

    runs = []
    for _ in range(a.iters):
        evs = [[torch.cuda.Event(enable_timing=True) for _ in range(8)] for _ in range(a.layers)]
        step(evs).backward(grad)
        runs.append(evs)
    torch.cuda.synchronize()

    def us(e0, e1):
        return e0.elapsed_time(e1) * 1000.0

    # [iters, 4]: per op, mean over layers
    per = torch.tensor(
        [
            [sum(us(ev[s], ev[t]) for ev in evs) / a.layers for s, t in ((0, 1), (2, 3), (4, 5), (6, 7))]
            for evs in runs
        ],
        device=dev,
        dtype=torch.float64,
    )
    dist.all_reduce(per, op=dist.ReduceOp.MAX)
    med = per.median(dim=0).values.tolist()
    overflow = 0
    if a.dispatcher == "zeroep":
        from primus_turbo.zero import zero_ep_overflow_check

        overflow = int(zero_ep_overflow_check(group))
        label = f"zeroep cap{a.capacity_factor:g} q{a.queues or 'd'}"
    else:
        label = f"deepep cu{a.deepep_cu} stage{a.sync_free_stage}"
    if rank == 0:
        cells = "  ".join(f"{n} {v:7.1f}" for n, v in zip(OPS, med))
        print(
            f"OPS {label:22s} T={T} L={a.layers} EP{world}: {cells}  sum {sum(med):7.1f} us/layer  "
            f"ranks/token {ranks_per_token.item():.2f}  overflow {overflow}"
            + (f"  hot {a.hot_bias:g} x{a.hot_experts or num_local}" if a.hot_bias else ""),
            flush=True,
        )
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
