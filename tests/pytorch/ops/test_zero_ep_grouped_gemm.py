###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP dispatch + grouped GEMM and grouped GEMM + combine (gfx1250), forward and backward, against an
fp32 reference MoE layer that holds every expert's weights.

The pytest entry launches this file under torchrun on one rank and for every world size the node has GPUs
for (not on ranks sharing a GPU: a grouped GEMM waiting for its rows would hold the CUs the other rank's
dispatch needs).

    pytest tests/pytorch/ops/test_zero_ep_grouped_gemm.py
    torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_ep_grouped_gemm.py
"""

import argparse
import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import (
    ZeroEPPool,
    zero_ep_available,
    zero_ep_overflow_check,
)
from primus_turbo.pytorch.ops.moe.zero_ep_grouped_gemm import (
    zero_ep_dispatch_grouped_gemm,
    zero_ep_grouped_gemm_combine,
)

pytestmark = pytest.mark.gfx1250

_TOL = 2e-2  # relative Frobenius error: h, a and y are rounded to bf16, the reference is fp32


def _swiglu(h):
    f = h.shape[1] // 2
    return F.silu(h[:, :f]) * h[:, f:]


def _routing(rank, seed, T, E, K, dev):
    g = torch.Generator().manual_seed(1000 * seed + rank)
    topk = torch.rand(T, E, generator=g).topk(K, dim=1).indices
    topk[torch.rand(T, K, generator=g) < 0.05] = -1
    probs = torch.rand(T, K, generator=g)
    return topk.to(dev), probs.to(dev)


def _tokens(rank, seed, T, H, dev):
    g = torch.Generator().manual_seed(7919 * seed + rank)
    return torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)


class _Weights:
    """The same full [E, ...] weights on every rank (bf16-rounded, fp32), and this rank's experts as bf16
    parameters in the layout of ``trans_b``."""

    def __init__(self, rank, world, E, H, Fh, trans_b, seed, dev):
        g = torch.Generator().manual_seed(seed)
        self.full1 = (torch.randn(E, 2 * Fh, H, generator=g) * H**-0.5).bfloat16().float().to(dev)
        self.full2 = (torch.randn(E, H, Fh, generator=g) * Fh**-0.5).bfloat16().float().to(dev)
        El = E // world
        lo = rank * El
        w1, w2 = self.full1[lo : lo + El], self.full2[lo : lo + El]
        if not trans_b:
            w1, w2 = w1.transpose(1, 2), w2.transpose(1, 2)
        self.w1 = w1.contiguous().bfloat16().requires_grad_()
        self.w2 = w2.contiguous().bfloat16().requires_grad_()
        self.trans_b, self.lo, self.El = trans_b, lo, El

    def local_grads(self, g1, g2):
        """This rank's slice of the reference weight gradients summed over ranks, in its layout."""
        out = []
        for g in (g1, g2):
            if dist.get_world_size() > 1:
                part = torch.empty(self.El, *g.shape[1:], dtype=g.dtype, device=g.device)
                dist.reduce_scatter_tensor(part, g.contiguous())
            else:
                part = g
            out.append(part if self.trans_b else part.transpose(1, 2))
        return out


def _moe(pool, w, x, topk, probs, weighted, chunks):
    h, pp, lens, offs, handle = zero_ep_dispatch_grouped_gemm(
        pool, x, topk, probs, w.w1, trans_b=w.trans_b, chunks=chunks
    )
    a = _swiglu(h.float())
    if not weighted:
        a = a * pp[:, None]
    out = zero_ep_grouped_gemm_combine(a.bfloat16(), w.w2, handle, trans_b=w.trans_b, weighted=weighted)
    return out, (h, pp, lens, offs)


def _reference(x, topk, probs, full1, full2, weighted):
    out = torch.zeros_like(x)
    for e in range(full1.shape[0]):
        t, k = (topk == e).nonzero(as_tuple=True)
        if t.numel() == 0:
            continue
        p = probs[t, k][:, None]
        a = _swiglu(x[t] @ full1[e].T)
        y = (a if weighted else a * p) @ full2[e].T
        out = out.index_add(0, t, y * p if weighted else y)
    return out


def _close(failures, tag, got, want, tol=_TOL):
    if got is None:
        failures.append(f"{tag}: no gradient")
        return
    err, ref = float((got.float() - want.float()).norm()), float(want.float().norm())
    if os.environ.get("ZERO_EP_TEST_VERBOSE") and dist.get_rank() == 0:
        print(f"{tag}: relative error {err / max(ref, 1e-30):.2e}", flush=True)
    if not err <= tol * ref + 1e-6:
        failures.append(f"{tag}: |err| {err:.4g} vs |ref| {ref:.4g}")


def _gather(t, T_max):
    """[world, T_max, ...] of every rank's t (padded)."""
    pad = torch.zeros(T_max, *t.shape[1:], dtype=t.dtype, device=t.device)
    pad[: t.shape[0]] = t
    out = torch.empty(dist.get_world_size(), *pad.shape, dtype=t.dtype, device=t.device)
    dist.all_gather_into_tensor(out, pad)
    return out


def _check_h(failures, tag, w, fwd, x, topk, probs, T_max):
    """h and permuted_probs row by row: within an expert the sources are stacked in rank order, and each
    row's prob (unique) tells which (token, k) it is."""
    h, pp, lens, offs = fwd
    world = dist.get_world_size()
    Ts = [None] * world
    dist.all_gather_object(Ts, x.shape[0])
    X, I, P = _gather(x, T_max), _gather(topk, T_max), _gather(probs.detach(), T_max)
    offs = offs.cpu()
    err = ref = 0.0
    for e in range(w.El):
        start = int(offs[e])
        for s in range(world):
            t, k = (I[s, : Ts[s]] == w.lo + e).nonzero(as_tuple=True)
            n = t.numel()
            got_pp, want_pp = pp[start : start + n], P[s, t, k]
            o1, o2 = torch.argsort(got_pp), torch.argsort(want_pp)
            if not torch.equal(got_pp[o1], want_pp[o2]):
                failures.append(f"{tag}: expert {w.lo + e} source {s}: rows or probs differ")
                return
            want = X[s, t[o2]].float() @ w.full1[w.lo + e].T
            err += float((h[start : start + n][o1].float() - want).norm() ** 2)
            ref += float(want.norm() ** 2)
            start += n
        if start != int(offs[e + 1]):
            failures.append(
                f"{tag}: expert {w.lo + e}: {int(offs[e + 1]) - int(offs[e])} rows, want {start - int(offs[e])}"
            )
            return
    if not err**0.5 <= _TOL * ref**0.5 + 1e-6:
        failures.append(f"{tag}: h |err| {err**0.5:.4g} vs |ref| {ref**0.5:.4g}")


def check_layer(group, pool, failures, E, K, H, Fh, max_tokens, weighted, trans_b, chunks, seed):
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"layer E={E} K={K} H={H} F={Fh} weighted={weighted} trans_b={trans_b} C={chunks}"
    T = max(0, max_tokens - 7 * rank)
    x = _tokens(rank, seed, T, H, dev).requires_grad_()
    topk, probs = _routing(rank, seed, T, E, K, dev)
    probs.requires_grad_()
    w = _Weights(rank, world, E, H, Fh, trans_b, seed, dev)
    gout = _tokens(rank, seed + 1, T, H, dev).float()

    out, fwd = _moe(pool, w, x, topk, probs, weighted, chunks)
    (out.float() * gout).sum().backward()
    _check_h(failures, tag, w, [t.detach() for t in fwd], x.detach(), topk, probs, max_tokens)

    rx = x.detach().float().requires_grad_()
    rp = probs.detach().clone().requires_grad_()
    f1, f2 = w.full1.clone().requires_grad_(), w.full2.clone().requires_grad_()
    ref = _reference(rx, topk, rp, f1, f2, weighted)
    (ref * gout).sum().backward()
    g1, g2 = w.local_grads(f1.grad, f2.grad)
    _close(failures, f"{tag}: forward", out, ref.detach())
    _close(failures, f"{tag}: grad x", x.grad, rx.grad)
    _close(failures, f"{tag}: grad probs", probs.grad, rp.grad)
    _close(failures, f"{tag}: grad w1", w.w1.grad, g1)
    _close(failures, f"{tag}: grad w2", w.w2.grad, g2)
    if not pool.idle():
        failures.append(f"{tag}: pool not idle after backward ({pool._live} held)")


def check_two_layers(group, pool, failures, E, K, H, Fh, max_tokens):
    """Two layers in flight on one pool (two routings held, the combines of each in order), then backward
    through both."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"two layers E={E} K={K} H={H} F={Fh}"
    T = max(0, max_tokens - 5 * rank)
    x = _tokens(rank, 11, T, H, dev).requires_grad_()
    r1, r2 = _routing(rank, 11, T, E, K, dev), _routing(rank, 12, T, E, K, dev)
    p1, p2 = r1[1].requires_grad_(), r2[1].requires_grad_()
    wa = _Weights(rank, world, E, H, Fh, True, 21, dev)
    wb = _Weights(rank, world, E, H, Fh, True, 22, dev)
    gout = _tokens(rank, 13, T, H, dev).float()

    y1, _ = _moe(pool, wa, x, r1[0], p1, False, 8)
    y2, _ = _moe(pool, wb, (y1 + x).bfloat16(), r2[0], p2, True, 8)
    (y2.float() * gout).sum().backward()

    rx = x.detach().float().requires_grad_()
    rp1, rp2 = p1.detach().clone().requires_grad_(), p2.detach().clone().requires_grad_()
    fa = [t.clone().requires_grad_() for t in (wa.full1, wa.full2)]
    fb = [t.clone().requires_grad_() for t in (wb.full1, wb.full2)]
    ry1 = _reference(rx, r1[0], rp1, *fa, False)
    ry2 = _reference(ry1 + rx, r2[0], rp2, *fb, True)
    (ry2 * gout).sum().backward()
    _close(failures, f"{tag}: forward", y2, ry2.detach(), 3e-2)
    _close(failures, f"{tag}: grad x", x.grad, rx.grad, 3e-2)
    _close(failures, f"{tag}: grad probs 1", p1.grad, rp1.grad, 3e-2)
    _close(failures, f"{tag}: grad probs 2", p2.grad, rp2.grad, 3e-2)
    for name, w, f in (("a", wa, fa), ("b", wb, fb)):
        g1, g2 = w.local_grads(f[0].grad, f[1].grad)
        _close(failures, f"{tag}: grad w1 {name}", w.w1.grad, g1, 3e-2)
        _close(failures, f"{tag}: grad w2 {name}", w.w2.grad, g2, 3e-2)
    if not pool.idle():
        failures.append(f"{tag}: pool not idle after backward ({pool._live} held)")


def check_no_grad(group, pool, failures, E, K, H, Fh, max_tokens):
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    T = max(0, max_tokens - 3 * rank)
    x = _tokens(rank, 31, T, H, dev)
    topk, probs = _routing(rank, 31, T, E, K, dev)
    w = _Weights(rank, world, E, H, Fh, True, 32, dev)
    for weighted in (False, True):
        tag = f"no_grad E={E} K={K} H={H} F={Fh} weighted={weighted}"
        with torch.no_grad():
            out, _ = _moe(pool, w, x, topk, probs, weighted, 8)
        ref = _reference(x.float(), topk, probs, w.full1, w.full2, weighted)
        _close(failures, tag, out, ref)
        if not pool.idle():
            failures.append(f"{tag}: pool not idle ({pool._live} held)")


def check_overflow(group, failures, E, K, H, Fh, max_tokens):
    """A dispatch over some rank's capacity sends nothing: zero output and gradients, flag set."""
    world, rank, dev = group.size(), group.rank(), torch.device("cuda", torch.cuda.current_device())
    tag = f"overflow E={E} K={K} H={H} F={Fh}"
    pool = ZeroEPPool(group, E, K, H, max_tokens, capacity=max(16, max_tokens // 4), num_queues=8)
    x = _tokens(rank, 41, max_tokens, H, dev).requires_grad_()
    topk, probs = _routing(rank, 41, max_tokens, E, K, dev)
    probs.requires_grad_()
    w = _Weights(rank, world, E, H, Fh, True, 42, dev)
    out, _ = _moe(pool, w, x, topk, probs, False, 8)
    out.float().sum().backward()
    if not zero_ep_overflow_check(group):
        failures.append(f"{tag}: capacity {pool.capacity} did not overflow")
    for name, t in (
        ("output", out),
        ("grad x", x.grad),
        ("grad probs", probs.grad),
        ("grad w1", w.w1.grad),
        ("grad w2", w.w2.grad),
    ):
        if t is None or not bool((t == 0).all()):
            failures.append(f"{tag}: overflowed {name} is not zero")
    if not pool.idle():
        failures.append(f"{tag}: pool not idle ({pool._live} held)")
    pool.destroy()


def run_suite():
    group = dist.group.WORLD
    failures = []
    world = group.size()
    shapes = [(8 * world, 4, 256, 256, 512), (16 * world, 8, 1024, 512, 256), (4 * world, 4, 7168, 512, 256)]
    for i, (E, K, H, Fh, max_tokens) in enumerate(shapes):
        pool = ZeroEPPool(group, E, K, H, max_tokens, num_queues=8)
        for weighted in (False, True):
            check_layer(
                group, pool, failures, E, K, H, Fh, max_tokens, weighted, True, 8, seed=E + H + weighted
            )
        if i == 1:
            check_layer(group, pool, failures, E, K, H, Fh, max_tokens, False, False, 8, seed=5)
            check_layer(group, pool, failures, E, K, H, Fh, max_tokens, True, True, 3, seed=6)
            check_two_layers(group, pool, failures, E, K, H, Fh, max_tokens)
            check_no_grad(group, pool, failures, E, K, H, Fh, max_tokens)
        pool.destroy()
    check_overflow(group, failures, 8 * world, 4, 256, 256, 256)

    gathered = [None] * world
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print(
            "\n".join(all_failures) if all_failures else f"zero ep grouped gemm: all cases passed (n={world})"
        )
    return not any(gathered)


def main():
    argparse.ArgumentParser().parse_args()
    # ROCr's own SDMA copies would share the engines with the user-mode queues
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    ok = run_suite()
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL; skip the teardown so the exit code is
    # the suite's
    os._exit(0 if ok else 1)


def _torchrun(nproc):
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", __file__]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        "HSA_ENABLE_SDMA": "0",
    }
    return subprocess.run(cmd, cwd=repo_root, env=env, timeout=1800).returncode


_needs_zero_ep = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250() and zero_ep_available()),
    reason="the ZeroEP grouped GEMMs need a gfx1250 build",
)


@_needs_zero_ep
def test_zero_ep_grouped_gemm_single_rank():
    assert _torchrun(1) == 0


@pytest.mark.multigpu
@_needs_zero_ep
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_zero_ep_grouped_gemm(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size) == 0


if __name__ == "__main__":
    main()
