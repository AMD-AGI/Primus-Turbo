###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests of ep_dispatch_combine/gfx1250/bf16_zero_sdma_hip: ZeroEP dispatch and combine through the Cell's entries.

The pytest entries launch this file under torchrun on 1, 2, 3 and 4 ranks (one GPU each). Checks, on every rank:

- the received rows and permuted probs against an independent reference built from torch.distributed
  (all_gather_into_tensor of the counts, all_to_all_single of the routed rows and probs, regrouped by expert), and
  the combine against the reverse all_to_all_single of the expert outputs, weighted and summed per token in fp32;
- the rows against every rank's inputs regenerated locally, with dispatches in flight (main's suite,
  tests/pytorch/ops/test_zero_ep_dispatch.py at cacd0a7a, adapted to the context);
- a layer forward and backward (dispatch, experts, combine; replay, combine with the permuted-prob gradients)
  against fp32 torch autograd, with several dispatches held as in a pipeline warm-up;
- buffer reuse and growth, capacity overflow and resize, misuse, the claimed bounds (tokens, hidden, experts,
  topk, ranks), refusals outside them, and the lifecycle (two contexts at once, release, a new context).

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 <this file> [--quick]
"""

import os
import subprocess
import sys
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

KERNEL = "ep_dispatch_combine/gfx1250/bf16_zero_sdma_hip"
_E = {}


def _entry(name):
    if not _E:
        from primus_turbo.kernels import _build

        _E.update({n: _build.entry(KERNEL, n) for n in ("context", "dispatch", "combine")})
    return _E[name]


def _ctx(group, E, K, H, T, **kw):
    return _entry("context")(group, experts=E, topk=K, hidden=H, max_tokens=T, **kw)


# ---- inputs (as main's test) ----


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


def _rows_error(recv_x, lens, offs, xs, topks, rank, num_local):
    """None if recv holds exactly the rows every rank's (x, topk) sends to this rank's experts."""
    lens, offs = lens.cpu(), offs.cpu()
    if recv_x.shape[0] != int(offs[-1]):
        return f"{recv_x.shape[0]} rows returned, group_offs[-1] {int(offs[-1])}"
    got = recv_x.cpu()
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


def _scaled_rows(recv_x, lens, lo, num_local):
    scale = torch.repeat_interleave(
        torch.arange(lo + 1, lo + num_local + 1, device=recv_x.device, dtype=torch.float32), lens
    )
    return (recv_x.float() * scale[:, None]).to(torch.bfloat16)


def _bound_error(out, ref, bound, empty):
    if tuple(out.shape) != tuple(ref.shape):
        return f"shape {tuple(out.shape)}, want {tuple(ref.shape)}"
    err = (out.float() - ref).abs()
    # Two bf16 roundings of partial sums (per rank, then the total).
    bad = err > 2.1 * 2**-8 * bound + 1e-5
    if bad.any():
        return f"{int(bad.sum())} elements off, max err {float(err.max())}"
    if not bool((out[empty] == 0).all()):
        return "a token without experts is not zero"
    return None


def _combine_error(out, x, topk, probs):
    ref, bound = _combine_reference(x, topk, probs)
    return _bound_error(out, ref, bound, (topk < 0).all(dim=1))


def _close(failures, tag, got, want, tol=1e-2):
    err, ref = float((got.float() - want).norm()), float(want.norm())
    if not err <= tol * ref + 1e-6:
        failures.append(f"{tag}: |err| {err} vs |ref| {ref}")


def _same_on_every_rank(group, failures, tag, value):
    gathered = [None] * group.size()
    dist.all_gather_object(gathered, value, group=group)
    if any(v != gathered[0] for v in gathered):
        failures.append(f"{tag}: ranks disagree: {gathered}")


def _expect_raise(failures, tag, call, kinds=(RuntimeError, ValueError)):
    try:
        call()
    except kinds:
        return
    except Exception as e:  # noqa: BLE001 - another kind is a failure too
        failures.append(f"{tag}: raised {type(e).__name__}: {e}")
        return
    failures.append(f"{tag}: did not raise")


# ---- the reference from torch.distributed ----


class _RcclReference:
    """Dispatch by all_to_all_single (rows sorted by expert, regrouped [expert][source]) and its reverse."""

    def __init__(self, group, num_experts, x, topk, probs):
        world, rank, K = group.size(), group.rank(), topk.shape[1]
        self.group, self.K, self.T = group, K, x.shape[0]
        El = num_experts // world
        flat = topk.flatten()
        order = torch.argsort(flat, stable=True)
        self.order = order[flat[order] >= 0]  # the (token, k) sent, by expert
        counts = torch.bincount(flat[self.order], minlength=num_experts)
        all_counts = torch.empty(world, num_experts, dtype=counts.dtype, device=x.device)
        dist.all_gather_into_tensor(all_counts, counts, group=group)
        c = all_counts.cpu()  # [src, expert]
        self.send = c[rank].view(world, El).sum(1).tolist()
        recv_c = c[:, rank * El : (rank + 1) * El]  # [src, local expert]
        self.recv = recv_c.sum(1).tolist()
        n = int(recv_c.sum())
        rows = torch.empty(n, x.shape[1], dtype=x.dtype, device=x.device)
        dist.all_to_all_single(rows, x[self.order // K].contiguous(), self.recv, self.send, group=group)
        p = torch.empty(n, dtype=probs.dtype, device=x.device)
        dist.all_to_all_single(p, probs.flatten()[self.order].contiguous(), self.recv, self.send, group=group)
        keys = (torch.arange(El) * world + torch.arange(world)[:, None]).flatten()
        row_key = torch.repeat_interleave(keys, recv_c.flatten()).to(x.device)
        self.idx = torch.argsort(row_key, stable=True)
        self.rows, self.probs = rows[self.idx], p[self.idx]  # [expert][src]
        self.lens = recv_c.sum(0).to(x.device)

    def combine(self, y, probs):
        """out[t] = sum over k of probs[t, k] * y[row of (t, k)] (fp32), y in the reference's row order."""
        back = torch.empty_like(y)
        back[self.idx] = y
        out_rows = torch.empty(len(self.order), y.shape[1], dtype=y.dtype, device=y.device)
        dist.all_to_all_single(out_rows, back.contiguous(), self.send, self.recv, group=self.group)
        w = probs.flatten()[self.order].float()
        out = torch.zeros(self.T, y.shape[1], dtype=torch.float32, device=y.device)
        bound = torch.zeros_like(out)
        out.index_add_(0, self.order // self.K, w[:, None] * out_rows.float())
        bound.index_add_(0, self.order // self.K, (w[:, None] * out_rows.float()).abs())
        return out, bound


def _sorted_by_row(rows, probs, lens):
    """rows and probs ordered by (local expert, row key): the received buffer up to the order inside a source."""
    block = torch.repeat_interleave(torch.arange(lens.numel(), device=rows.device), lens)
    order = torch.argsort((block * (1 << 30) + _key(rows)).cpu()).to(rows.device)
    return rows[order], probs[order]


def check_rccl_reference(group, failures, E, K, H, T, epochs=3):
    """Rows, permuted probs and combine against the all_to_all_single reference."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"rccl reference E={E} K={K} H={H} T={T}"
    ctx = _ctx(group, E, K, H, T)
    num_local = E // world
    lo = rank * num_local
    for e in range(1, epochs + 1):
        x, topk = _tokens(rank, 100 + e, _num_tokens(rank, e, world, T), H, E, K, dev)
        probs = _probs(rank, 100 + e, x.shape[0], K, dev)
        ref = _RcclReference(group, E, x, topk, probs)
        recv_x, pp, lens, offs, t = _entry("dispatch")(ctx, x, topk, probs)
        torch.cuda.synchronize()
        if not torch.equal(lens, ref.lens):
            failures.append(f"{tag} epoch {e}: group_lens {lens.tolist()} vs {ref.lens.tolist()}")
            ctx.release_transfers(t)
            continue
        if not torch.equal(offs, torch.cat([lens.new_zeros(1), lens.cumsum(0)])):
            failures.append(f"{tag} epoch {e}: group_offs {offs.tolist()} are not the prefix of the lens")
        got_rows, got_pp = _sorted_by_row(recv_x, pp, lens)
        want_rows, want_pp = _sorted_by_row(ref.rows, ref.probs, ref.lens)
        if not torch.equal(got_rows, want_rows):
            failures.append(f"{tag} epoch {e}: received rows differ from all_to_all_single's")
        elif not torch.equal(got_pp, want_pp):
            failures.append(f"{tag} epoch {e}: permuted probs differ from all_to_all_single's")
        y = _scaled_rows(recv_x, lens, lo, num_local)
        out = _entry("combine")(ctx, y, t)
        ref_out, bound = ref.combine(_scaled_rows(ref.rows, ref.lens, lo, num_local), probs)
        err = _bound_error(out, ref_out, bound, (topk < 0).all(dim=1))
        if err:
            failures.append(f"{tag} epoch {e} combine: {err}")
        ctx.release_transfers(t)
    if ctx.overflowed():
        failures.append(f"{tag}: overflowed at capacity {ctx.capacity}")
    ctx.release()


# ---- main's suite, on the context ----


def check_dispatch_in_flight(group, failures, E, K, H, max_tokens, epochs=7, ahead=3):
    """Dispatches up to ``ahead`` epochs before their wait, each holding a staging buffer until it; rows exact."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"dispatch E={E} K={K} H={H} T={max_tokens}"
    ctx = _ctx(group, E, K, H, max_tokens)
    num_local = E // world
    inputs = {}

    def post(e):
        inputs[e] = [_tokens(r, e, _num_tokens(r, e, world, max_tokens), H, E, K, dev) for r in range(world)]
        x, topk = inputs[e][rank]
        return ctx.dispatch(x, topk, _probs(rank, e, x.shape[0], K, dev))

    held = {e: post(e) for e in range(1, ahead + 2)}
    for e in range(1, epochs + 1):
        recv = ctx.wait(held[e])
        if recv.epoch != held[e].epoch:
            failures.append(f"{tag}: wait of epoch {e} got {recv.epoch}")
        torch.cuda.synchronize()
        err = _rows_error(
            recv.x,
            recv.group_lens,
            recv.group_offs,
            [x.cpu() for x, _ in inputs[e]],
            [t.cpu() for _, t in inputs[e]],
            rank,
            num_local,
        )
        if err:
            failures.append(f"{tag} epoch {e}: {err}")
        ctx.release_transfers(held.pop(e))
        del inputs[e]
        if e + ahead + 1 <= epochs:
            held[e + ahead + 1] = post(e + ahead + 1)
    stats = ctx.memory()
    if stats["staging_buffers"] != 4 or stats["routing_buffers"] != 4 or not ctx.idle():
        failures.append(f"{tag}: {ahead + 1} in flight should fit 4 staging and 4 routing buffers, got {stats}")
    if ctx.overflowed():
        failures.append(f"{tag}: overflowed at capacity {ctx.capacity}")
    _same_on_every_rank(group, failures, f"{tag} memory", stats)
    ctx.release()


def check_combine_in_flight(group, failures, E, K, H, max_tokens, epochs=6, ahead=2):
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"combine E={E} K={K} H={H} T={max_tokens}"
    ctx = _ctx(group, E, K, H, max_tokens)
    num_local = E // world
    lo = rank * num_local
    inputs = {}

    def post(e):
        x, topk = _tokens(rank, e, _num_tokens(rank, e, world, max_tokens), H, E, K, dev)
        inputs[e] = (x, topk, _probs(rank, e, x.shape[0], K, dev))
        return ctx.dispatch(*inputs[e])

    held = {e: post(e) for e in range(1, ahead + 2)}
    for e in range(1, epochs + 1):
        t = held.pop(e)
        recv = ctx.wait(t)
        out = ctx.combine(_scaled_rows(recv.x, recv.group_lens, lo, num_local), t)
        ctx.release_transfers(t)
        err = _combine_error(out, *inputs.pop(e))
        if err:
            failures.append(f"{tag} epoch {e}: {err}")
        if e + ahead + 1 <= epochs:
            held[e + ahead + 1] = post(e + ahead + 1)
    if ctx.overflowed():
        failures.append(f"{tag}: overflowed at capacity {ctx.capacity}")
    ctx.release()


def check_replay_not_latest(group, failures, E, K, H, max_tokens):
    """Replay of a dispatch with a later dispatch in flight: its wait puts the rows where the dispatch's did, and
    the two routings combine independently."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"replay E={E} K={K} H={H} T={max_tokens}"
    ctx = _ctx(group, E, K, H, max_tokens)
    num_local = E // world
    lo = rank * num_local
    ins = []
    for e in (1, 2):
        x, topk = _tokens(rank, e, _num_tokens(rank, e, world, max_tokens), H, E, K, dev)
        ins.append((x, topk, _probs(rank, e, x.shape[0], K, dev)))
    a = ctx.dispatch(*ins[0])
    b = ctx.dispatch(*ins[1])
    ra = ctx.replay(ins[0][0] * 2, a)
    if (a.buf, b.buf, ra.buf) != (0, 1, 2) or ra.routing is not a.routing:
        failures.append(f"{tag}: staging buffers {(a.buf, b.buf, ra.buf)}")
    recv_a, recv_b, recv_ra = ctx.wait(a), ctx.wait(b), ctx.wait(ra)
    torch.cuda.synchronize()
    if not torch.equal(recv_ra.group_lens, recv_a.group_lens):
        failures.append(f"{tag}: replay lens {recv_ra.group_lens.tolist()} vs {recv_a.group_lens.tolist()}")
    elif not torch.equal(recv_ra.x, recv_a.x * 2):
        failures.append(f"{tag}: replay rows are not where the dispatch put them")
    for t, recv, inp, name in ((b, recv_b, ins[1], "later dispatch"), (ra, recv_ra, ins[0], "replay")):
        out = ctx.combine(_scaled_rows(recv.x, recv.group_lens, lo, num_local), t)
        x, topk, probs = inp
        err = _combine_error(out, x * 2 if t is ra else x, topk, probs)
        if err:
            failures.append(f"{tag} {name}: {err}")
    ctx.release_transfers(ra, b)
    if a.released or a.routing.refs != 1:
        failures.append(f"{tag}: the dispatch went with its replay")
    ctx.release_transfers(a)
    if not ctx.idle() or ctx.overflowed():
        failures.append(f"{tag}: idle {ctx.idle()} overflowed {ctx.overflowed()}")
    ctx.release()


def check_growth_and_reuse(group, failures, E, K, H, max_tokens):
    """The context grows while dispatches are in flight, reuses the lowest free buffers with the next generation
    (staging buffers after the wait, routing buffers after the release), and resizes its staging buffers."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"growth E={E} K={K} H={H} T={max_tokens}"
    ctx = _ctx(group, E, K, H, max_tokens)
    num_local = E // world

    def inputs(epochs):
        return {
            e: [_tokens(r, e, _num_tokens(r, e, world, max_tokens), H, E, K, dev) for r in range(world)]
            for e in epochs
        }

    def most_rows(ins):
        return max(
            sum(int(((t >= g * num_local) & (t < (g + 1) * num_local)).sum()) for _, t in ins[e])
            for e in ins
            for g in range(world)
        )

    def run(epochs, first, ins=None):
        ins = ins or inputs(epochs)
        held = [ctx.dispatch(*ins[e][rank], _probs(rank, e, ins[e][rank][0].shape[0], K, dev)) for e in epochs]
        for e, t in zip(epochs, held):
            recv = ctx.wait(t)
            torch.cuda.synchronize()
            err = _rows_error(
                recv.x,
                recv.group_lens,
                recv.group_offs,
                [x.cpu() for x, _ in ins[e]],
                [k.cpu() for _, k in ins[e]],
                rank,
                num_local,
            )
            if err:
                failures.append(f"{tag} epoch {e} ({first}): {err}")
        return held

    held = run(range(1, 7), "6 in flight")
    mem = ctx.memory()
    if (
        [t.buf for t in held] != list(range(6))
        or [t.routing.buf for t in held] != list(range(6))
        or mem["staging_buffers"] != 6
        or mem["routing_buffers"] != 8
    ):
        failures.append(f"{tag}: buffers {[(t.buf, t.routing.buf) for t in held]}, memory {mem}")
    ctx.release_transfers(held[3], held[1])
    again = run(range(7, 9), "reuse")
    took = [((t.buf, t.gen), (t.routing.buf, t.routing.gen)) for t in again]
    if took != [((0, 2), (1, 2)), ((1, 2), (3, 2))]:
        failures.append(f"{tag}: reuse took (staging, routing) {took}")
    ctx.release_transfers(*held, *again)
    if ctx.overflowed():
        failures.append(f"{tag}: overflowed at capacity {ctx.capacity}")
    # exactly the rows the next epochs need: a full staging buffer is no overflow
    old, ins = ctx.capacity, inputs(range(9, 12))
    ctx.resize_capacity(most_rows(ins))
    if ctx.memory()["staging_buffers"] != 0 or ctx.capacity == old:
        failures.append(f"{tag}: resize {old} -> {most_rows(ins)}: {ctx.memory()}")
    ctx.release_transfers(*run(range(9, 12), f"capacity {old} -> {ctx.capacity}", ins))
    if ctx.overflowed():
        failures.append(f"{tag}: overflowed at the exact capacity {ctx.capacity}")
    ctx.release()


# ---- a layer forward and backward, as main's autograd ops run the protocol ----


class _Experts:
    """Expert e multiplies by (1 + e) / 100 and applies the prob, as Megatron's experts do."""

    def __init__(self, rank, num_local, device):
        self.scale = torch.arange(rank * num_local + 1, (rank + 1) * num_local + 1, device=device) * 0.01

    def forward(self, recv_x, pp, lens):
        w = torch.repeat_interleave(self.scale.float(), lens)
        return (recv_x.float() * (w * pp)[:, None]).to(torch.bfloat16)

    def backward(self, recv_x, pp, lens, grad_y):
        """(gradient of recv_x, gradient of pp) of forward."""
        w = torch.repeat_interleave(self.scale.float(), lens)
        g = grad_y.float()
        return (g * (w * pp)[:, None]).to(torch.bfloat16), (g * recv_x.float()).sum(1) * w


class _Layer:
    """dispatch -> experts -> combine (unweighted) and its backward: the replay of the output gradient, the
    experts' backward, the combine of the input gradients with the permuted-prob gradients, the release (the
    order of main's zero_ep_dispatch / zero_ep_combine autograd functions)."""

    def __init__(self, ctx, experts):
        self.ctx, self.experts = ctx, experts

    def forward(self, x, topk, probs):
        recv_x, pp, lens, _, t = _entry("dispatch")(self.ctx, x, topk, probs)
        self.saved = (recv_x, pp, lens, t)
        return _entry("combine")(self.ctx, self.experts.forward(recv_x, pp, lens), t, weighted=False)

    def backward(self, grad_out):
        recv_x, pp, lens, t = self.saved
        g = self.ctx.replay(grad_out.to(torch.bfloat16).contiguous(), t)
        grad_y = self.ctx.wait(g).x
        gx, gpp = self.experts.backward(recv_x, pp, lens, grad_y)
        grad_in, grad_probs = self.ctx.combine(
            gx.contiguous(), g, weighted=False, grad_permuted_probs=gpp.float().contiguous()
        )
        self.ctx.release_transfers(g, t)
        self.saved = None
        return grad_in, grad_probs


def _reference_layer(x, topk, probs):
    c = torch.where(topk >= 0, (topk + 1).float() * 0.01, torch.zeros_like(probs))
    return x * (probs * c).sum(1, keepdim=True)


def check_layers(group, failures, E, K, H, max_tokens, layers=2, microbatches=3):
    """Forwards of several micro-batches through several layers on one context, all held before any backward
    (a pipeline warm-up), then the backwards; against fp32 torch autograd."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"layers E={E} K={K} H={H} T={max_tokens}"
    ctx = _ctx(group, E, K, H, max_tokens)
    experts = _Experts(rank, E // world, dev)
    state = {}
    for mb in range(microbatches):
        g = torch.Generator().manual_seed(100 * mb + rank)
        n = int(torch.randint(0, max_tokens + 1, (1,), generator=g))
        if mb == 1 and rank == 0:
            n = 0
        x, _ = _tokens(rank, mb, n, H, E, K, dev)
        topks = [_tokens(rank, 50 * (layer + 1) + mb, n, H, E, K, dev)[1] for layer in range(layers)]
        probs = [torch.rand(n, K, generator=g).to(dev) for _ in range(layers)]
        grad = torch.randn(n, H, generator=g).to(torch.bfloat16).to(dev)
        chain, h = [], x
        for layer in range(layers):
            lay = _Layer(ctx, experts)
            h = lay.forward(h, topks[layer], probs[layer])
            chain.append(lay)
        state[mb] = (x, topks, probs, grad, h, chain)
    if ctx._live != microbatches * layers:
        failures.append(f"{tag}: {ctx._live} transfers held, want {microbatches * layers}")
    for mb in range(microbatches):
        x, topks, probs, grad, out, chain = state.pop(mb)
        g, grad_probs = grad, [None] * layers
        for layer in reversed(range(layers)):
            g, grad_probs[layer] = chain[layer].backward(g)
        rx = x.detach().float().requires_grad_()
        rp = [p.detach().clone().requires_grad_() for p in probs]
        h = rx
        for layer in range(layers):
            h = _reference_layer(h, topks[layer], rp[layer])
        h.backward(grad.float())
        _close(failures, f"{tag} mb {mb}: forward", out, h.detach())
        _close(failures, f"{tag} mb {mb}: grad x", g, rx.grad)
        for layer in range(layers):
            _close(failures, f"{tag} mb {mb}: grad probs {layer}", grad_probs[layer], rp[layer].grad, 2e-2)
    if not ctx.idle() or ctx.overflowed():
        failures.append(f"{tag}: idle {ctx.idle()} overflowed {ctx.overflowed()} after the schedule")
    ctx.release()


def check_overflow(group, failures, E, K, H, max_tokens):
    """A dispatch over the capacity of any rank is dropped on every rank: zero rows, zero outputs and gradients,
    every rank's flag set; a larger capacity makes the same step correct."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"overflow E={E} K={K} H={H}"
    num_local = E // world
    experts = _Experts(rank, num_local, dev)
    n = max_tokens
    x, _ = _tokens(rank, 1, n, H, E, K, dev)
    probs = _probs(rank, 1, n, K, dev)
    if world > 1:
        # every token to rank 0's experts: only rank 0 overflows
        topk = (torch.arange(n * K, device=dev).view(n, K) % min(K, num_local)).contiguous()
        capacity = n * K
    else:
        _, topk = _tokens(rank, 1, n, H, E, K, dev)
        capacity = 16
    ctx = _ctx(group, E, K, H, max_tokens, capacity=capacity)
    lay = _Layer(ctx, experts)
    out = lay.forward(x, topk, probs)
    gx, gp = lay.backward(torch.ones_like(out))
    if not ctx.overflowed():
        failures.append(f"{tag}: capacity {capacity} did not set this rank's overflow flag")
    for name, t in (("output", out), ("grad x", gx), ("grad probs", gp)):
        if not bool((t == 0).all()):
            failures.append(f"{tag}: overflowed {name} is not zero")
    ctx.reset_overflow()
    ctx.resize_capacity(ctx.worst_rows)
    out = lay.forward(x, topk, probs)
    gx, gp = lay.backward(torch.ones_like(out))
    if ctx.overflowed():
        failures.append(f"{tag}: still overflows at capacity {ctx.capacity}")
    rx, rp = x.detach().float().requires_grad_(), probs.clone().requires_grad_()
    ref = _reference_layer(rx, topk, rp)
    ref.backward(torch.ones_like(ref))
    _close(failures, f"{tag} after resize: forward", out, ref.detach())
    _close(failures, f"{tag} after resize: grad x", gx, rx.grad)
    _close(failures, f"{tag} after resize: grad probs", gp, rp.grad, 2e-2)
    ctx.release()


def check_misuse(group, failures):
    """Host-side checks raise on every rank alike, before any device work; refusals outside the claims."""
    world, dev = group.size(), torch.device("cuda", torch.cuda.current_device())
    rank = group.rank()
    E, K, H, T = 4 * world, 2, 256, 64
    ctx = _ctx(group, E, K, H, T)
    x, topk = _tokens(rank, 1, T, H, E, K, dev)
    probs = _probs(rank, 1, T, K, dev)
    t = ctx.dispatch(x, topk, probs)
    for name, call in (
        ("combine before wait", lambda: ctx.combine(x, t)),
        ("replay with other T", lambda: ctx.replay(x[:-1], t)),
        ("permuted_probs before wait", lambda: ctx.permuted_probs(t)),
        ("resize while held", lambda: ctx.resize_capacity(ctx.capacity + 1)),
    ):
        _expect_raise(failures, f"misuse: {name}", call)
    recv = ctx.wait(t)
    for name, call in (("second wait", lambda: ctx.wait(t)), ("final without post", lambda: ctx.combine_final(t))):
        _expect_raise(failures, f"misuse: {name}", call, (RuntimeError,))
    ctx.combine_post(recv.x, t)
    _expect_raise(
        failures, "misuse: release between combine_post and final", lambda: ctx.release_transfers(t), (RuntimeError,)
    )
    ctx.combine_final(t)
    ctx.release_transfers(t)
    ctx.release_transfers(t)  # a second release is a no-op
    _expect_raise(failures, "misuse: wait after release", lambda: ctx.wait(t), (RuntimeError,))
    # tensors the engine cannot take: ValueError, nothing enqueued
    x2, topk2 = _tokens(rank, 2, T + 1, H, E, K, dev)
    for name, call in (
        ("tokens above max_tokens", lambda: ctx.dispatch(x2, topk2, _probs(rank, 2, T + 1, K, dev))),
        ("fp16 x", lambda: ctx.dispatch(x.half(), topk, probs)),
        ("int32 topk", lambda: ctx.dispatch(x, topk.int(), probs)),
        ("bf16 probs", lambda: ctx.dispatch(x, topk, probs.bfloat16())),
        ("strided x", lambda: ctx.dispatch(torch.cat([x, x], 1)[:, ::2], topk, probs)),
        ("other hidden", lambda: ctx.dispatch(x[:, : H - 8].contiguous(), topk, probs)),
        ("other topk", lambda: ctx.dispatch(x, topk[:, :1].contiguous(), probs[:, :1].contiguous())),
    ):
        _expect_raise(failures, f"refuse: {name}", call, (ValueError,))
    if not ctx.idle():
        failures.append(f"misuse: context not idle ({ctx._live} held)")
    ctx.release()
    ctx.release()  # a second release does nothing
    _expect_raise(failures, "misuse: dispatch after release", lambda: ctx.dispatch(x, topk, probs), (RuntimeError,))
    # configurations outside the claims: refused before anything is allocated (no collective work)
    refused = [
        ("hidden not a multiple of 8", dict(hidden=H + 4)),
        ("hidden above 7168", dict(hidden=7176)),
        ("topk above 16", dict(topk=17, experts=32 * world)),
        ("experts above 1024", dict(experts=1028 if world != 3 else 1032)),
        ("max_tokens above 4096", dict(max_tokens=4097)),
        ("two queues per peer", dict(num_queues=2)),
        ("capacity 0", dict(capacity=0)),
    ]
    if world > 1:
        refused.append(("experts not a multiple of ranks", dict(experts=4 * world + 1)))
    for name, kw in refused:
        args = dict(experts=E, topk=K, hidden=H, max_tokens=T)
        args.update(kw)
        _expect_raise(failures, f"refuse context: {name}", lambda: _entry("context")(group, **args), (ValueError,))
    _expect_raise(
        failures, "refuse: dispatch on another object", lambda: _entry("dispatch")(object(), x, topk, probs), (ValueError,)
    )


def check_lifecycle(group, failures, E, K, H, T, calls=20):
    """Two contexts at once, each with its own buffers, interleaved on one stream; many calls; release; a new
    context of the same configuration afterwards."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"lifecycle E={E} K={K} H={H} T={T}"
    a, b = _ctx(group, E, K, H, T), _ctx(group, 2 * E, K, H // 2, T)
    for i in range(calls):
        for ctx, experts, h in ((a, E, H), (b, 2 * E, H // 2)):
            nl = experts // world
            x, topk = _tokens(rank, 200 + i, _num_tokens(rank, i + 1, world, T), h, experts, K, dev)
            probs = _probs(rank, 200 + i, x.shape[0], K, dev)
            recv_x, _, lens, _, t = _entry("dispatch")(ctx, x, topk, probs)
            out = _entry("combine")(ctx, _scaled_rows(recv_x, lens, rank * nl, nl), t)
            ctx.release_transfers(t)
            err = _combine_error(out, x, topk, probs)
            if err:
                failures.append(f"{tag} call {i} ({'a' if ctx is a else 'b'}): {err}")
    a.release()
    b.release()
    c = _ctx(group, E, K, H, T)
    nl = E // world
    x, topk = _tokens(rank, 300, T, H, E, K, dev)
    probs = _probs(rank, 300, T, K, dev)
    recv_x, _, lens, _, t = _entry("dispatch")(c, x, topk, probs)
    out = _entry("combine")(c, _scaled_rows(recv_x, lens, rank * nl, nl), t)
    c.release_transfers(t)
    err = _combine_error(out, x, topk, probs)
    if err:
        failures.append(f"{tag} after a new context: {err}")
    c.release()


# ---- the suite ----


def _shapes(world):
    """(E, K, H, T): main's shapes, the claimed bounds, and rows that are not a power of two."""
    shapes = [
        (64, 8, 2048, 1024),  # main's shapes
        (256, 8, 7168, 1024),
        (32, 4, 1000, 1024),
        (world, 1, 8, 1),  # lower bounds: one local expert, topk 1, 16-byte rows, one token
        (8 * world, 16 if 8 * world >= 16 else 8, 520, 4096),  # topk 16 (8 on one rank), 4096 tokens
        (1024 if 1024 % world == 0 else 1020, 8, 7168, 512),  # most experts, widest rows
        (3 * world, 3, 136, 333),
    ]
    return [s for s in shapes if s[0] % world == 0 and s[1] <= s[0]]


def run_suite(quick):
    group = dist.group.WORLD
    failures, ran = [], []
    world = group.size()
    shapes = _shapes(world)
    start = time.time()

    def run(check, *args):
        check(group, failures, *args)
        ran.append(check.__name__)

    for E, K, H, T in shapes:
        run(check_rccl_reference, E, K, H, T)
        run(check_combine_in_flight, E, K, H, T)
        if quick:
            continue
        run(check_dispatch_in_flight, E, K, H, T)
        run(check_replay_not_latest, E, K, H, T)
        if T >= 64:  # resizing to the rows of the next epochs needs a capacity other than the default
            run(check_growth_and_reuse, E, K, H, T)
        run(check_layers, E, K, H, max(1, T // 2))
    run(check_overflow, 8 * world, 4, 256, 128)
    check_misuse(group, failures)
    ran.append("check_misuse")
    run(check_lifecycle, 8 * world, 4, 512, 256)
    gathered = [None] * world
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print(f"{KERNEL}: {len(ran)} checks in {time.time() - start:.0f} s on {world} ranks, shapes (E, K, H, T) {shapes}")
        print("\n".join(all_failures) if all_failures else f"{KERNEL}: all cases passed (n={world})")
    return not any(gathered)


def main():
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")  # envs: allow (ROCr's variable)
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))  # envs: allow (torchrun's variable)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    ok = run_suite("--quick" in sys.argv)
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL; skip the teardown so the exit code is the suite's
    os._exit(0 if ok else 1)


def _torchrun(nproc):
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", os.path.abspath(__file__)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)), "HSA_ENABLE_SDMA": "0"}
    return subprocess.run(cmd, env=env, timeout=3600).returncode


def _runs_here():
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1250":
        return False
    from primus_turbo.kernels import _build, _cell

    return _build.available(_cell.by_id(KERNEL))


_needs = pytest.mark.skipif(not _runs_here(), reason=f"{KERNEL} needs a gfx1250 GPU and a build of the Cell")


@_needs
@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_zero_ep(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size) == 0


if __name__ == "__main__":
    main()
