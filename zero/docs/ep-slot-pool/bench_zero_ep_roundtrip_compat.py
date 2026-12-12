###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP training path, timed the same way on the slot-pool API (ZeroEPPool) and on the a29349d6 API
(ZeroEPDispatcher), so the two commits compare at the same shapes.

    torchrun --nproc-per-node 4 bench_zero_ep_roundtrip_compat.py --tokens 4096 8192

Per token count (median over iterations, then the max over ranks):
  dispatch          zero_ep_dispatch under no_grad, until the rows and permuted probs are ready
  combine           zero_ep_combine of the received rows under no_grad
  fwd+bwd           zero_ep_dispatch -> y = rows * permuted_probs -> zero_ep_combine -> backward
  memory            device memory ZeroEP took (mem_get_info before creation vs after the runs)
"""

import argparse
import importlib
import os

import torch
import torch.distributed as dist

try:
    from primus_turbo.zero import ep as zed
except ImportError:  # trees before ZeroEP moved to primus_turbo.zero
    # The package re-exports the function zero_ep_dispatch, which shadows the module attribute.
    zed = importlib.import_module("primus_turbo.pytorch.ops.moe.zero_ep_dispatch")


def make(group, E, K, H, T, Q):
    if hasattr(zed, "ZeroEPPool"):
        return "pool", zed.ZeroEPPool(group, E, K, H, T, num_queues=Q)
    return "dispatcher", zed.ZeroEPDispatcher(group, E, K, H, T, num_queues=Q, combine=True)


def max_over_ranks(v):
    t = torch.tensor([v], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def median(xs):
    return sorted(xs)[len(xs) // 2]


def run(a, group, rank, T):
    E, K, H = a.experts, a.topk, a.hidden
    g = torch.Generator(device="cpu").manual_seed(rank)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16).cuda()
    scores = torch.rand(T, E, generator=g).cuda()
    probs, topk = scores.topk(K, dim=1)
    probs, topk = probs.contiguous(), topk.contiguous()
    grad = torch.randn(T, H, generator=g).to(torch.bfloat16).cuda()

    torch.cuda.synchronize()
    dist.barrier()
    free0 = torch.cuda.mem_get_info()[0]
    api, obj = make(group, E, K, H, T, a.queues)

    def phases():
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        with torch.no_grad():
            ev[0].record()
            recv_x, _, _, _, h = zed.zero_ep_dispatch(obj, x, topk, probs)
            ev[1].record()
            zed.zero_ep_combine(recv_x, h)
            ev[2].record()
        return ev

    def fwd_bwd():
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        xr, pr = x.detach().requires_grad_(), probs.detach().requires_grad_()
        ev[0].record()
        recv_x, pp, _, _, h = zed.zero_ep_dispatch(obj, xr, topk, pr)
        y = (recv_x.float() * pp[:, None]).to(torch.bfloat16)
        zed.zero_ep_combine(y, h).backward(grad)
        ev[1].record()
        return ev

    for _ in range(a.warmup):
        phases()
        fwd_bwd()
    torch.cuda.synchronize()
    dist.barrier()
    runs = [phases() for _ in range(a.iters)]
    torch.cuda.synchronize()
    disp = median([e[0].elapsed_time(e[1]) * 1e3 for e in runs])
    comb = median([e[1].elapsed_time(e[2]) * 1e3 for e in runs])
    dist.barrier()
    runs = [fwd_bwd() for _ in range(a.iters)]
    torch.cuda.synchronize()
    fb = median([e[0].elapsed_time(e[1]) * 1e3 for e in runs])
    used = free0 - torch.cuda.mem_get_info()[0]
    disp, comb, fb, used = (max_over_ranks(v) for v in (disp, comb, fb, used))
    if rank == 0:
        extra = ""
        if api == "pool":
            m = obj.memory()
            extra = f"  (capacity {m['capacity_rows']} rows, {m['payload_slots']} payload slots)"
        print(
            f"[{api}] T={T:5d} E={E} K={K} H={H} EP{dist.get_world_size()}: "
            f"dispatch {disp:7.1f} us  combine {comb:7.1f} us  fwd+bwd {fb:8.1f} us  "
            f"memory {used / 2**30:6.2f} GiB{extra}",
            flush=True,
        )
    obj.destroy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192])
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--experts", type=int, default=128)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--queues", type=int, default=16)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    a = p.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    group, rank = dist.group.WORLD, dist.get_rank()
    for T in a.tokens:
        run(a, group, rank, T)
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
