###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP dispatch and combine through the shared ``ZeroEPPool``.

The pytest entry launches this file under torchrun on one rank, on two ranks sharing GPU 0, and for
every world size the node has GPUs for. Ranks sharing a GPU (``--share-gpu``, gloo for the host
collectives) run only small shapes, so that every rank's waiting kernels fit on the GPU at once.

    pytest tests/pytorch/ops/test_zero_ep_dispatch.py
    torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_ep_dispatch.py
    torchrun --nproc_per_node 2 tests/pytorch/ops/test_zero_ep_dispatch.py --share-gpu
"""

import argparse
import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import (
    ZeroEPPool,
    zero_ep_arch,
    zero_ep_available,
    zero_ep_combine,
    zero_ep_dispatch,
    zero_ep_grow_capacity,
    zero_ep_overflow_check,
)

# On gfx1250 (MI455X) too.
pytestmark = pytest.mark.gfx1250

_max_queues = 8


def _queues(n):
    """gfx1250: n SDMA queues per pool, fewer when the ranks share GPU 0: 32 queues open on one GPU, 64 do
    not. gfx950: queues per peer link, ZERO_EP_TEST_QUEUES_PER_PEER (default 1): KFD gives each engine 8
    user queues for every process on the GPU."""
    if zero_ep_arch() == "gfx950":
        return int(os.environ.get("ZERO_EP_TEST_QUEUES_PER_PEER", "1"))
    return min(n, _max_queues)


def _tokens(rank, epoch, num_tokens, hidden, num_experts, num_topk, device):
    """x rows start with (rank, epoch, token // 128, token % 128): small integers, exact in bf16."""
    g = torch.Generator(device="cpu").manual_seed(1000 * epoch + rank)
    x = torch.randn(num_tokens, hidden, generator=g).to(torch.bfloat16)
    t = torch.arange(num_tokens)
    x[:, 0], x[:, 1], x[:, 2], x[:, 3] = rank, epoch, t // 128, t % 128
    scores = torch.rand(num_tokens, num_experts, generator=g)
    topk = scores.topk(num_topk, dim=1).indices
    topk[torch.rand(num_tokens, num_topk, generator=g) < 0.05] = -1
    return x.to(device), topk.to(device)


def _probs(rank, epoch, num_tokens, num_topk, device):
    g = torch.Generator().manual_seed(13 * epoch + rank)
    return torch.rand(num_tokens, num_topk, generator=g).to(device)


def _num_tokens(rank, epoch, world, max_tokens):
    """Random per (rank, epoch); one rank sends max_tokens, and rank 0 sends none at epoch 3."""
    n = int(torch.randint(0, max_tokens + 1, (1,), generator=torch.Generator().manual_seed(7 * epoch + rank)))
    if epoch % world == rank:
        n = max_tokens
    if epoch == 3 and rank == 0:
        n = 0
    return n


def _key(rows):
    r = rows[:, :4].float().long()
    return ((r[:, 0] * 1024 + r[:, 1]) * 128 + r[:, 2]) * 128 + r[:, 3]


def _rows_error(recv, xs, topks, rank, num_local):
    """None if recv holds exactly the rows every rank's (x, topk) sends to this rank's experts."""
    lens, offs = recv.group_lens.cpu(), recv.group_offs.cpu()
    if recv.x.shape[0] != int(offs[-1]):
        return f"{recv.x.shape[0]} rows returned, group_offs[-1] {int(offs[-1])}"
    got = recv.x.cpu()
    lo = rank * num_local
    for xl in range(num_local):
        want = torch.cat([x[(topk == lo + xl).any(dim=1)] for x, topk in zip(xs, topks)])
        if int(lens[xl]) != want.shape[0]:
            return f"expert {lo + xl}: {int(lens[xl])} rows, want {want.shape[0]}"
        block = got[int(offs[xl]) : int(offs[xl + 1])]
        # Sources are stacked in rank order inside an expert; the order within a source is free.
        if not torch.equal(block[:, 0], torch.sort(block[:, 0]).values):
            return f"expert {lo + xl}: sources out of order"
        if not torch.equal(block[torch.argsort(_key(block))], want[torch.argsort(_key(want))]):
            return f"expert {lo + xl}: rows differ"
    return None


def _combine_reference(x, topk, probs):
    """Expert e's output is (1 + e) * x, rounded to bf16 as the expert would store it."""
    scale = (topk + 1).clamp(min=0).float()
    y = (x.float()[:, None, :] * scale[:, :, None]).to(torch.bfloat16).float()
    w = torch.where(topk >= 0, probs, torch.zeros_like(probs))
    return (w[:, :, None] * y).sum(1), (w[:, :, None] * y).abs().sum(1)


def _scaled_rows(recv, lo, num_local):
    scale = torch.repeat_interleave(
        torch.arange(lo + 1, lo + num_local + 1, device=recv.x.device, dtype=torch.float32), recv.group_lens
    )
    return (recv.x.float() * scale[:, None]).to(torch.bfloat16)


def _combine_error(out, x, topk, probs):
    ref, bound = _combine_reference(x, topk, probs)
    if tuple(out.shape) != tuple(x.shape):
        return f"shape {tuple(out.shape)}, want {tuple(x.shape)}"
    err = (out.float() - ref).abs()
    # Two bf16 roundings of partial sums (per rank, then the total).
    bad = err > 2.1 * 2**-8 * bound + 1e-5
    if bad.any():
        return f"{int(bad.sum())} elements off, max err {float(err.max())}"
    if not bool((out[(topk < 0).all(dim=1)] == 0).all()):
        return "a token without experts is not zero"
    return None


class _Experts:
    """Expert e multiplies by (1 + e) / 100 and applies the prob, as Megatron's experts do."""

    def __init__(self, rank, num_local, device):
        self.scale = torch.arange(rank * num_local + 1, (rank + 1) * num_local + 1, device=device) * 0.01

    def __call__(self, recv_x, permuted_probs, group_lens):
        w = torch.repeat_interleave(self.scale.float(), group_lens)
        return (recv_x.float() * (w * permuted_probs)[:, None]).to(torch.bfloat16)


def _layer(pool, experts, x, topk, probs):
    recv_x, pp, lens, _, handle = zero_ep_dispatch(pool, x, topk, probs)
    return zero_ep_combine(experts(recv_x, pp, lens), handle)


def _reference_layer(x, topk, probs):
    c = torch.where(topk >= 0, (topk + 1).float() * 0.01, torch.zeros_like(probs))
    return x * (probs * c).sum(1, keepdim=True)


def _close(failures, tag, got, want, tol=1e-2):
    err, ref = float((got.float() - want).norm()), float(want.norm())
    if not err <= tol * ref + 1e-6:
        failures.append(f"{tag}: |err| {err} vs |ref| {ref}")


def _same_on_every_rank(group, failures, tag, value):
    gathered = [None] * group.size()
    dist.all_gather_object(gathered, value, group=group)
    if any(v != gathered[0] for v in gathered):
        failures.append(f"{tag}: ranks disagree: {gathered}")


def check_dispatch_in_flight(group, failures, E, K, H, max_tokens, epochs=7, ahead=3):
    """Dispatches up to ``ahead`` epochs before their wait, each holding a staging buffer until it;
    rows exact."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"dispatch E={E} K={K} H={H}"
    pool = ZeroEPPool(group, E, K, H, max_tokens, num_queues=_queues(8))
    num_local = E // world
    inputs = {}

    def post(e):
        inputs[e] = [_tokens(r, e, _num_tokens(r, e, world, max_tokens), H, E, K, dev) for r in range(world)]
        x, topk = inputs[e][rank]
        return pool.dispatch(x, topk, _probs(rank, e, x.shape[0], K, dev))

    held = {e: post(e) for e in range(1, ahead + 2)}
    for e in range(1, epochs + 1):
        recv = pool.wait(held[e])
        if recv.epoch != held[e].epoch:
            failures.append(f"{tag}: wait of epoch {e} got {recv.epoch}")
        torch.cuda.synchronize()
        err = _rows_error(
            recv, [x.cpu() for x, _ in inputs[e]], [t.cpu() for _, t in inputs[e]], rank, num_local
        )
        if err:
            failures.append(f"{tag} epoch {e}: {err}")
        pool.release(held.pop(e))
        del inputs[e]
        if e + ahead + 1 <= epochs:
            held[e + ahead + 1] = post(e + ahead + 1)
    stats = pool.memory()
    if stats["staging_buffers"] != 4 or stats["routing_buffers"] != 4 or not pool.idle():
        failures.append(
            f"{tag}: {ahead + 1} in flight should fit 4 staging and 4 routing buffers, got {stats}"
        )
    if pool.overflowed():
        failures.append(f"{tag}: overflowed at capacity {pool.capacity}")
    _same_on_every_rank(group, failures, f"{tag} memory", stats)
    pool.destroy()


def check_combine_in_flight(group, failures, E, K, H, max_tokens, epochs=6, ahead=2):
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"combine E={E} K={K} H={H}"
    pool = ZeroEPPool(group, E, K, H, max_tokens, num_queues=_queues(8))
    num_local = E // world
    lo = rank * num_local
    inputs = {}

    def post(e):
        x, topk = _tokens(rank, e, _num_tokens(rank, e, world, max_tokens), H, E, K, dev)
        inputs[e] = (x, topk, _probs(rank, e, x.shape[0], K, dev))
        return pool.dispatch(*inputs[e])

    held = {e: post(e) for e in range(1, ahead + 2)}
    for e in range(1, epochs + 1):
        t = held.pop(e)
        recv = pool.wait(t)
        out = pool.combine(_scaled_rows(recv, lo, num_local), t)
        pool.release(t)
        err = _combine_error(out, *inputs.pop(e))
        if err:
            failures.append(f"{tag} epoch {e}: {err}")
        if e + ahead + 1 <= epochs:
            held[e + ahead + 1] = post(e + ahead + 1)
    if pool.overflowed():
        failures.append(f"{tag}: overflowed at capacity {pool.capacity}")
    pool.destroy()


def check_replay_not_latest(group, failures, E, K, H, max_tokens):
    """Replay of a dispatch with a later dispatch in flight: its wait puts the rows where the dispatch's
    did, and the two routings combine independently."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"replay E={E} K={K} H={H}"
    pool = ZeroEPPool(group, E, K, H, max_tokens, num_queues=_queues(8))
    num_local = E // world
    lo = rank * num_local
    ins = []
    for e in (1, 2):
        x, topk = _tokens(rank, e, _num_tokens(rank, e, world, max_tokens), H, E, K, dev)
        ins.append((x, topk, _probs(rank, e, x.shape[0], K, dev)))
    a = pool.dispatch(*ins[0])
    b = pool.dispatch(*ins[1])
    ra = pool.replay(ins[0][0] * 2, a)
    if (a.buf, b.buf, ra.buf) != (0, 1, 2) or ra.routing is not a.routing:
        failures.append(f"{tag}: staging buffers {(a.buf, b.buf, ra.buf)}")
    recv_a, recv_b, recv_ra = pool.wait(a), pool.wait(b), pool.wait(ra)
    torch.cuda.synchronize()
    if not torch.equal(recv_ra.group_lens, recv_a.group_lens):
        failures.append(f"{tag}: replay lens {recv_ra.group_lens.tolist()} vs {recv_a.group_lens.tolist()}")
    elif not torch.equal(recv_ra.x, recv_a.x * 2):
        failures.append(f"{tag}: replay rows are not where the dispatch put them")
    for t, recv, inp, name in ((b, recv_b, ins[1], "later dispatch"), (ra, recv_ra, ins[0], "replay")):
        out = pool.combine(_scaled_rows(recv, lo, num_local), t)
        x, topk, probs = inp
        err = _combine_error(out, x * 2 if t is ra else x, topk, probs)
        if err:
            failures.append(f"{tag} {name}: {err}")
    pool.release(ra, b)
    if a.released or a.routing.refs != 1:
        failures.append(f"{tag}: the dispatch went with its replay")
    pool.release(a)
    if not pool.idle() or pool.overflowed():
        failures.append(f"{tag}: idle {pool.idle()} overflowed {pool.overflowed()}")
    pool.destroy()


def check_growth_and_reuse(group, failures, E, K, H, max_tokens):
    """The pool grows while dispatches are in flight, reuses the lowest free buffers with the next
    generation (staging buffers after the wait, routing buffers after the release), and resizes its
    staging buffers."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"growth E={E} K={K} H={H}"
    pool = ZeroEPPool(group, E, K, H, max_tokens, num_queues=_queues(8))
    num_local = E // world

    def inputs(epochs):
        return {
            e: [_tokens(r, e, _num_tokens(r, e, world, max_tokens), H, E, K, dev) for r in range(world)]
            for e in epochs
        }

    def most_rows(ins):
        """The most rows one epoch delivers to one rank."""
        return max(
            sum(int(((t >= g * num_local) & (t < (g + 1) * num_local)).sum()) for _, t in ins[e])
            for e in ins
            for g in range(world)
        )

    def run(epochs, first, ins=None):
        ins = ins or inputs(epochs)
        held = [
            pool.dispatch(*ins[e][rank], _probs(rank, e, ins[e][rank][0].shape[0], K, dev)) for e in epochs
        ]
        for e, t in zip(epochs, held):
            recv = pool.wait(t)
            torch.cuda.synchronize()
            err = _rows_error(
                recv, [x.cpu() for x, _ in ins[e]], [k.cpu() for _, k in ins[e]], rank, num_local
            )
            if err:
                failures.append(f"{tag} epoch {e} ({first}): {err}")
        return held

    held = run(range(1, 7), "6 in flight")
    mem = pool.memory()
    if (
        [t.buf for t in held] != list(range(6))
        or [t.routing.buf for t in held] != list(range(6))
        or mem["staging_buffers"] != 6
        or mem["routing_buffers"] != 8
    ):
        failures.append(f"{tag}: buffers {[(t.buf, t.routing.buf) for t in held]}, memory {mem}")
    pool.release(held[3], held[1])
    again = run(range(7, 9), "reuse")
    took = [((t.buf, t.gen), (t.routing.buf, t.routing.gen)) for t in again]
    if took != [((0, 2), (1, 2)), ((1, 2), (3, 2))]:
        failures.append(f"{tag}: reuse took (staging, routing) {took}")
    pool.release(*held, *again)
    if pool.overflowed():
        failures.append(f"{tag}: overflowed at capacity {pool.capacity}")
    # Exactly the rows the next epochs need: a full staging buffer is no overflow.
    old, ins = pool.capacity, inputs(range(9, 12))
    pool.resize_capacity(most_rows(ins))
    if pool.memory()["staging_buffers"] != 0 or pool.capacity == old:
        failures.append(f"{tag}: resize {old} -> {most_rows(ins)}: {pool.memory()}")
    pool.release(*run(range(9, 12), f"capacity {old} -> {pool.capacity}", ins))
    if pool.overflowed():
        failures.append(f"{tag}: overflowed at the exact capacity {pool.capacity}")
    pool.destroy()


def check_overflow(group, failures, E, K, H, max_tokens):
    """A dispatch over the capacity of any rank is dropped on every rank: zero rows, zero outputs and
    gradients, every rank's flag set; growing the capacity makes the same step correct."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"overflow E={E} K={K} H={H}"
    num_local = E // world
    experts = _Experts(rank, num_local, dev)
    n = max_tokens
    x, _ = _tokens(rank, 1, n, H, E, K, dev)
    probs = _probs(rank, 1, n, K, dev)
    if world > 1:
        # Every token to rank 0's experts: only rank 0 overflows.
        topk = (torch.arange(n * K, device=dev).view(n, K) % min(K, num_local)).contiguous()
        capacity = n * K
    else:
        _, topk = _tokens(rank, 1, n, H, E, K, dev)
        capacity = 16
    pool = ZeroEPPool(group, E, K, H, max_tokens, capacity=capacity, num_queues=_queues(4))
    if zero_ep_overflow_check(group):
        failures.append(f"{tag}: overflow before any dispatch")
    for attempt in range(8):
        xa, pa = x.clone().requires_grad_(), probs.clone().requires_grad_()
        out = _layer(pool, experts, xa, topk, pa)
        out.backward(torch.ones_like(out))
        local = pool.overflowed()
        overflowed = zero_ep_overflow_check(group)
        if local != overflowed:
            failures.append(f"{tag} attempt {attempt}: local flag {local}, group {overflowed}")
        if not overflowed:
            break
        for name, t in (("output", out), ("grad x", xa.grad), ("grad probs", pa.grad)):
            if not bool((t == 0).all()):
                failures.append(f"{tag} attempt {attempt}: overflowed {name} is not zero")
        if zero_ep_overflow_check(group):
            failures.append(f"{tag}: the check did not reset the flag")
        zero_ep_grow_capacity(4)
    else:
        failures.append(f"{tag}: still overflows at capacity {pool.capacity}")
    if attempt == 0:
        failures.append(f"{tag}: capacity {capacity} did not overflow")
    rx, rp = x.detach().float().requires_grad_(), probs.clone().requires_grad_()
    ref = _reference_layer(rx, topk, rp)
    ref.backward(torch.ones_like(ref))
    _close(failures, f"{tag} after growth: forward", out, ref.detach())
    _close(failures, f"{tag} after growth: grad x", xa.grad, rx.grad)
    if pool.capacity > pool.worst_rows:
        failures.append(f"{tag}: capacity {pool.capacity} above the worst case {pool.worst_rows}")
    pool.destroy()


def check_pipeline(group, failures, E, K, H, max_tokens, layers=3, microbatches=4, warmup=3):
    """Pipeline-parallel 1F1B: several micro-batches through several layers sharing one pool, each
    backward replaying routings with later micro-batches' routing buffers held; plus a no-grad forward."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"1F1B E={E} K={K} H={H}"
    pools = [ZeroEPPool.get(group, E, K, H, max_tokens, num_queues=_queues(8)) for _ in range(layers)]
    pool = pools[0]
    if any(p is not pool for p in pools):
        failures.append(f"{tag}: layers of one shape got different pools")
    experts = _Experts(rank, E // world, dev)
    state = {}

    def forward(mb):
        g = torch.Generator().manual_seed(100 * mb + rank)
        n = int(torch.randint(0, max_tokens + 1, (1,), generator=g))
        if mb == 1 and rank == 0:
            n = 0
        x, _ = _tokens(rank, mb, n, H, E, K, dev)
        topks = [_tokens(rank, 50 * (layer + 1) + mb, n, H, E, K, dev)[1] for layer in range(layers)]
        probs = [torch.rand(n, K, generator=g).to(dev).requires_grad_() for _ in range(layers)]
        grad = torch.randn(n, H, generator=g).to(torch.bfloat16).to(dev)
        x.requires_grad_()
        h = x
        for layer in range(layers):
            h = _layer(pools[layer], experts, h, topks[layer], probs[layer])
        state[mb] = (x, topks, probs, grad, h)

    def backward(mb):
        x, topks, probs, grad, out = state.pop(mb)
        out.backward(grad)
        rx = x.detach().float().requires_grad_()
        rp = [p.detach().clone().requires_grad_() for p in probs]
        h = rx
        for layer in range(layers):
            h = _reference_layer(h, topks[layer], rp[layer])
        h.backward(grad.float())
        _close(failures, f"{tag} mb {mb}: forward", out, h.detach())
        _close(failures, f"{tag} mb {mb}: grad x", x.grad, rx.grad)
        for layer in range(layers):
            _close(failures, f"{tag} mb {mb}: grad probs {layer}", probs[layer].grad, rp[layer].grad, 2e-2)

    def no_grad_forward():
        x, topk = _tokens(rank, 77, max_tokens // 2, H, E, K, dev)
        probs = _probs(rank, 77, x.shape[0], K, dev)
        with torch.no_grad():
            out = _layer(pool, experts, x, topk, probs)
        _close(failures, f"{tag} no-grad forward", out, _reference_layer(x.float(), topk, probs))

    for mb in range(warmup):
        forward(mb)
        if mb == 1:
            no_grad_forward()
    held = pool._live
    if held != warmup * layers:
        failures.append(f"{tag}: {held} transfers held after {warmup} forwards, want {warmup * layers}")
    for mb in range(microbatches):
        backward(mb)
        if mb + warmup < microbatches:
            forward(mb + warmup)
    if not pool.idle() or pool.overflowed():
        failures.append(f"{tag}: idle {pool.idle()} overflowed {pool.overflowed()} after the schedule")
    # every wait follows its dispatch or replay right away
    if pool.memory()["staging_buffers"] != 2:
        failures.append(f"{tag}: {pool.memory()['staging_buffers']} staging buffers, want 2")
    _same_on_every_rank(group, failures, f"{tag} memory", pool.memory())
    pool.destroy()


def check_misuse(group, failures):
    """Host-side checks raise on every rank alike, before any device work."""
    dev = torch.device("cuda", torch.cuda.current_device())
    E, K, H, T = 4 * group.size(), 2, 256, 64
    pool = ZeroEPPool(group, E, K, H, T, num_queues=_queues(4))
    x, topk = _tokens(group.rank(), 1, T, H, E, K, dev)
    probs = _probs(group.rank(), 1, T, K, dev)
    t = pool.dispatch(x, topk, probs)
    cases = [
        ("combine before wait", lambda: pool.combine(x, t)),
        ("replay with other T", lambda: pool.replay(x[:-1], t)),
        ("permuted_probs before wait", lambda: pool.permuted_probs(t)),
        ("resize while held", lambda: pool.resize_capacity(pool.capacity + 1)),
    ]
    recv = None
    for name, call in cases:
        try:
            call()
            failures.append(f"misuse: {name} did not raise")
        except (RuntimeError, ValueError):
            pass
    recv = pool.wait(t)
    for name, call in (
        ("second wait", lambda: pool.wait(t)),
        ("final without post", lambda: pool.combine_final(t)),
    ):
        try:
            call()
            failures.append(f"misuse: {name} did not raise")
        except RuntimeError:
            pass
    pool.combine_post(recv.x, t)
    try:
        pool.release(t)
        failures.append("misuse: release between combine_post and combine_final did not raise")
    except RuntimeError:
        pass
    pool.combine_final(t)
    pool.release(t)
    pool.release(t)  # a second release is a no-op
    try:
        pool.wait(t)
        failures.append("misuse: wait after release did not raise")
    except RuntimeError:
        pass
    if not pool.idle():
        failures.append(f"misuse: pool not idle ({pool._live} held)")
    pool.destroy()


def run_suite(share_gpu):
    group = dist.group.WORLD
    failures = []
    world = group.size()
    if share_gpu:
        shapes, max_tokens = [(8 * world, 4, 256), (16 * world, 8, 1000)], 256
    else:
        shapes, max_tokens = [(64, 8, 2048), (256, 8, 7168), (32, 4, 1000)], 1024
    shapes = [s for s in shapes if s[0] % world == 0]
    for E, K, H in shapes:
        check_dispatch_in_flight(group, failures, E, K, H, max_tokens)
        check_combine_in_flight(group, failures, E, K, H, max_tokens)
        check_replay_not_latest(group, failures, E, K, H, max_tokens)
        check_growth_and_reuse(group, failures, E, K, H, max_tokens)
        check_pipeline(group, failures, E, K, H, max_tokens // 2)
    check_overflow(group, failures, 8 * world, 4, 256, 128)
    check_misuse(group, failures)

    gathered = [None] * world
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print(
            "\n".join(all_failures)
            if all_failures
            else f"zero ep dispatch: all cases passed (n={world}{', one GPU' if share_gpu else ''})"
        )
    return not any(gathered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share-gpu", action="store_true", help="every rank on GPU 0, gloo host collectives")
    args = parser.parse_args()
    # ROCr's own SDMA copies would share the engines with the user-mode queues
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    torch.cuda.set_device(0 if args.share_gpu else int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("gloo" if args.share_gpu else "nccl", timeout=timedelta(minutes=5))
    ok = run_suite(args.share_gpu)
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL; skip the teardown so the exit code is
    # the suite's
    os._exit(0 if ok else 1)


def _torchrun(nproc, *extra):
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", __file__, *extra]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        "HSA_ENABLE_SDMA": "0",
    }
    return subprocess.run(cmd, cwd=repo_root, env=env, timeout=1800).returncode


_needs_zero_ep = pytest.mark.skipif(
    not (torch.cuda.is_available() and (is_gfx1250() or is_gfx950()) and zero_ep_available()),
    reason="ZeroEP needs a gfx1250 or gfx950 build",
)


@_needs_zero_ep
def test_zero_ep_dispatch_single_rank():
    assert _torchrun(1) == 0


@_needs_zero_ep
def test_zero_ep_dispatch_one_gpu():
    assert _torchrun(2, "--share-gpu") == 0


@pytest.mark.multigpu
@_needs_zero_ep
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_zero_ep_dispatch(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size) == 0


if __name__ == "__main__":
    main()
