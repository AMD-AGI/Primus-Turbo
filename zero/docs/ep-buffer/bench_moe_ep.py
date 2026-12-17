###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MoE layers as Primus trains them, on ZeroEP or on Turbo DeepEP: time and device memory.

A stack of DeepSeek-V3-style MoE layers, each

    x = rms_norm(h);  h = h + shared_expert(x) + combine(experts(dispatch(x, router(x))))

with the fp32 router (sigmoid scores, top-4 of 8 expert groups, top-8 experts, scaling 2.5), the
token dispatcher module (DeepEPTokenDispatcher configured as Primus's PrimusTurboDeepEPTokenDispatcher
does, or ZeroEPTokenDispatcher), the routed experts on Turbo grouped GEMM (FC1, swiglu with the
permuted probs and a row mask of the routed rows, FC2) and a dense shared expert. One step is the
forward of every layer and the backward from the last; weight gradients accumulate across steps.

    torchrun --nproc-per-node 4 bench_moe_ep.py --dispatcher zeroep --tokens 8192
    torchrun --nproc-per-node 4 bench_moe_ep.py --dispatcher deepep --deepep-cu 64 --sync-free-stage 0

Printed per run (rank 0; times are the per-step median of the slowest rank, memory the max over ranks):
  step / fwd / bwd     ms per step and its forward and backward parts
  p90 / max            of the step times (the slowest rank of each step)
  device               device memory the run took on top of the weights and inputs (mem_get_info)
  outside torch        the part of it the torch allocator does not hold (DeepEP buffer, ZeroEP pool)
  torch peak           peak bytes the torch allocator handed out (activations, gradients, temporaries)
  rows                 rows the experts saw per layer (routed / allocated) on this rank
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.modules.moe.token_dispatcher import DeepEPTokenDispatcher
from primus_turbo.pytorch.ops.activation import swiglu_with_probs

GiB = 2**30


def router(x, wg, bias, a):
    """DeepSeek-V3 router: probs [T, E] (zero off the chosen experts) and the top-k expert indices.
    bias [E] shifts which experts are chosen (as DeepSeek-V3's expert score correction), not their probs."""
    T, E = x.shape[0], wg.shape[0]
    scores = torch.sigmoid(x.float() @ wg.t())
    if a.routing == "even":
        idx = torch.arange(T * a.topk, device=x.device).view(T, a.topk) % E
    else:
        sel = scores.detach() + bias
        g = sel.view(T, a.groups, E // a.groups)
        top_groups = g.topk(2, dim=-1).values.sum(-1).topk(a.group_topk, dim=-1).indices
        keep = torch.zeros(T, a.groups, device=x.device, dtype=torch.bool).scatter(1, top_groups, True)
        masked = sel.masked_fill(~keep.repeat_interleave(E // a.groups, dim=1), float("-inf"))
        idx = masked.topk(a.topk, dim=-1).indices
    w = scores.gather(1, idx)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * a.scaling
    probs = torch.zeros(T, E, device=x.device, dtype=torch.float32).scatter(1, idx, w)
    return probs, idx


class Layer:
    def __init__(self, a, rank, num_local, dev, i):
        H, E, F_, S = a.hidden, a.experts, a.ffn, a.shared_ffn
        shared = torch.Generator(device=dev).manual_seed(1000 + i)  # router, shared expert: every rank
        local = torch.Generator(device=dev).manual_seed(100000 + 1000 * i + rank)  # this rank's experts

        def p(gen, *shape, std=0.02, dtype=torch.bfloat16):
            return (torch.randn(*shape, generator=gen, device=dev) * std).to(dtype).requires_grad_()

        self.wg = p(shared, E, H, std=H**-0.5, dtype=torch.float32)
        self.norm = torch.ones(H, dtype=torch.bfloat16, device=dev, requires_grad=True)
        self.bias = torch.zeros(E, device=dev)
        self.bias[: E // a.world] = a.hot_bias  # rank 0's experts
        self.ws1 = p(shared, 2 * S, H) if S else None
        self.ws2 = p(shared, H, S) if S else None
        self.w1 = p(local, num_local, 2 * F_, H)
        self.w2 = p(local, num_local, H, F_)


def make_dispatcher(a, group, T):
    world = group.size()
    if a.dispatcher == "zeroep":
        from primus_turbo.zero import ZeroEPTokenDispatcher

        return ZeroEPTokenDispatcher(
            a.experts,
            a.topk,
            group,
            a.hidden,
            max_tokens=T,
            num_queues=a.queues,
            capacity_factor=a.capacity_factor,
        )
    # As PrimusTurboDeepEPTokenDispatcher (Primus primus_turbo.py) builds it for BF16 with Turbo
    # grouped GEMM, turbo_deepep_use_comm_stream = false.
    num_worst_tokens = T * world if a.sync_free_stage > 1 else 0
    permute_max_token_num = num_worst_tokens * a.topk if a.sync_free_stage > 2 else 0
    return DeepEPTokenDispatcher(
        num_experts=a.experts,
        router_topk=a.topk,
        ep_group=group,
        pad_multiple=0,
        permute_max_token_num=permute_max_token_num,
        deepep_use_comm_stream=False,
        deepep_num_use_cu=a.deepep_cu,
        deepep_num_worst_tokens=num_worst_tokens,
        deepep_use_cuda_num_tokens_per_expert=True,
        deepep_async_finish=True,
        deepep_allocate_on_comm_stream=True,
    )


def moe_layer(a, layer, disp, residual, stats, side=None):
    h = F.rms_norm(residual, (residual.shape[-1],), layer.norm, 1e-6)
    probs, idx = router(h, layer.wg, layer.bias, a)
    main = torch.cuda.current_stream()
    if side is not None:
        side.wait_stream(main)
    recv, tpe, pp = disp.token_dispatch(h, probs, indices=idx)
    if side is not None:
        # As Megatron's moe_shared_expert_overlap: shared FC1 beside the dispatch, FC2 beside the combine.
        with torch.cuda.stream(side):
            gate, up = (h @ layer.ws1.t()).chunk(2, dim=-1)
            act_s = F.silu(gate) * up
        main.wait_stream(side)
    lens = tpe.to(torch.int64)
    offs = F.pad(torch.cumsum(lens, 0), (1, 0))
    rows = recv.shape[0]
    row_mask = (torch.arange(rows, device=h.device) < offs[-1]).to(torch.int64)
    fc1 = turbo.ops.grouped_gemm(recv, layer.w1, lens, offs, trans_b=True)
    act = swiglu_with_probs(fc1, pp.float().contiguous(), row_mask)
    y = turbo.ops.grouped_gemm(act, layer.w2, lens, offs, trans_b=True)
    if side is not None:
        side.wait_stream(main)
    out = disp.token_combine(y)
    if stats is not None:
        stats.append((offs[-1], rows))
    if side is not None:
        with torch.cuda.stream(side):
            shared = act_s @ layer.ws2.t()
        main.wait_stream(side)
        h.record_stream(side)
        shared.record_stream(main)
        out = out + shared
    elif layer.ws1 is not None:
        gate, up = (h @ layer.ws1.t()).chunk(2, dim=-1)
        out = out + (F.silu(gate) * up) @ layer.ws2.t()
    return residual + out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dispatcher", choices=["zeroep", "deepep"], required=True)
    p.add_argument("--deepep-cu", type=int, default=32)
    p.add_argument("--sync-free-stage", type=int, default=0, help="Primus turbo_sync_free_moe_stage (DeepEP)")
    p.add_argument("--capacity-factor", type=float, default=1.5, help="ZeroEP staging buffer rows / mean")
    p.add_argument(
        "--queues",
        type=int,
        default=None,
        help="ZeroEP SDMA queues (default: 16 on gfx1250, 1 per peer on gfx950)",
    )
    p.add_argument("--tokens", type=int, default=8192, help="tokens per rank (seq_length * micro_batch_size)")
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--experts", type=int, default=128)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--group-topk", type=int, default=4)
    p.add_argument("--scaling", type=float, default=2.5)
    p.add_argument("--routing", choices=["group", "even"], default="group")
    p.add_argument("--hot-bias", type=float, default=0.0, help="router selection bias of rank 0's experts")
    p.add_argument("--ffn", type=int, default=2048)
    p.add_argument("--shared-ffn", type=int, default=2048, help="0: no shared expert")
    p.add_argument(
        "--shared-overlap",
        action="store_true",
        help="shared expert on a side stream beside dispatch / combine",
    )
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--print-steps", action="store_true", help="also print every step time (slowest rank)")
    a = p.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    group, rank, world = dist.group.WORLD, dist.get_rank(), dist.get_world_size()
    T, num_local = a.tokens, a.experts // world
    a.world = world

    layers = [Layer(a, rank, num_local, dev, i) for i in range(a.layers)]
    g = torch.Generator(device="cpu").manual_seed(rank)
    x = (torch.randn(T, a.hidden, generator=g) * 0.5).to(torch.bfloat16).to(dev).requires_grad_()
    grad = (torch.randn(T, a.hidden, generator=g) * 0.01).to(torch.bfloat16).to(dev)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    dist.barrier()
    free0 = torch.cuda.mem_get_info()[0]
    alloc0, reserved0 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()

    disps = [make_dispatcher(a, group, T) for _ in range(a.layers)]

    side = torch.cuda.Stream() if a.shared_overlap and a.shared_ffn else None

    def step(stats=None):
        h = x
        for layer, disp in zip(layers, disps):
            h = moe_layer(a, layer, disp, h, stats, side)
        return h

    skipped = 0
    for _ in range(a.warmup):
        step().backward(grad)
        if a.dispatcher == "zeroep":
            from primus_turbo.zero import zero_ep_grow_capacity, zero_ep_overflow_check

            # A training loop skips an overflowed step and grows the pool (zero_ep_overflow_check).
            if zero_ep_overflow_check(group):
                skipped += 1
                zero_ep_grow_capacity()
    torch.cuda.synchronize()
    dist.barrier()
    evs = []
    for _ in range(a.iters):
        e = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        e[0].record()
        out = step()
        e[1].record()
        out.backward(grad)
        e[2].record()
        evs.append(e)
    torch.cuda.synchronize()

    def worst(vals):
        t = torch.tensor(vals, device=dev, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)  # the slowest rank of each step
        return t

    fwd = float(worst([e[0].elapsed_time(e[1]) for e in evs]).median())
    bwd = float(worst([e[1].elapsed_time(e[2]) for e in evs]).median())
    steps = worst([e[0].elapsed_time(e[2]) for e in evs])
    tot, p90, worst_step = float(steps.median()), float(steps.quantile(0.9)), float(steps.max())

    stats = []
    with torch.no_grad():
        check = step(stats)
    torch.cuda.synchronize()
    routed = max(int(r) for r, _ in stats)
    allocated = max(n for _, n in stats)
    overflow = 0
    if a.dispatcher == "zeroep":
        from primus_turbo.zero import zero_ep_overflow_check

        overflow = int(zero_ep_overflow_check(group))
        pools = {id(d.pool): d.pool for d in disps}.values()
        comm = sum(pl.memory()["total_bytes"] for pl in pools)
        held = "+".join(f"{pl.memory()['staging_buffers']}x{pl.memory()['capacity_rows']}" for pl in pools)
    else:
        from primus_turbo.pytorch.kernels.moe import moe_dispatch_combine_impl as impl

        bufs = [
            b._buffer for b in impl._backend_instances.values() if getattr(b, "_buffer", None) is not None
        ]
        comm = sum(b.num_nvl_bytes + b.num_rdma_bytes for b in bufs)
        held = f"{len(bufs)} buffer"

    device = free0 - torch.cuda.mem_get_info()[0]
    reserved = torch.cuda.memory_reserved() - reserved0
    peak = torch.cuda.max_memory_allocated() - alloc0
    mem = torch.tensor(
        [device, device - reserved, peak, routed, allocated, comm], device=dev, dtype=torch.float64
    )
    dist.all_reduce(mem, op=dist.ReduceOp.MAX)
    csum = torch.tensor([check.float().abs().sum().item(), x.grad.float().norm().item()], device=dev)
    dist.all_reduce(csum)

    if a.dispatcher == "zeroep":
        label = f"zeroep cap{a.capacity_factor:g} q{a.queues or 'd'}"
    else:
        label = f"deepep cu{a.deepep_cu} stage{a.sync_free_stage}"
    if side is not None:
        label += " ovl"
    routing = a.routing + (f" hot{a.hot_bias:g}" if a.hot_bias else "")
    if rank == 0:
        d, outside, pk, r, n, c = mem.tolist()
        print(
            f"RESULT {label:24s} T={T} L={a.layers} EP{world} {routing}: "
            f"step {tot:7.2f} ms (fwd {fwd:6.2f} bwd {bwd:6.2f}; p90 {p90:7.2f} max {worst_step:7.2f})  "
            f"device {d / GiB:6.2f} GiB  outside torch {outside / GiB:6.2f} GiB (comm {c / GiB:5.2f}, {held})  "
            f"torch peak {pk / GiB:6.2f} GiB  rows {int(r)}/{int(n)} (max/mean {r / (T * a.topk):.2f})  "
            f"overflow {overflow} (warmup steps skipped {skipped})  "
            f"check {csum[0].item():.6e} {csum[1].item():.6e}",
            flush=True,
        )
        if a.print_steps:
            print("STEPS " + " ".join(f"{v:.2f}" for v in steps.tolist()), flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
