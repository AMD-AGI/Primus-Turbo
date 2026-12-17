###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEPTokenDispatcher forward and backward through two layers sharing one ZeroEP pool.

Turbo's TokenDispatcher over ZeroEP; the ZeroEP op tests are tests/pytorch/ops/test_zero_ep_dispatch.py.

The pytest entry launches this file under torchrun on two ranks sharing GPU 0 and for every world
size the node has GPUs for (``--share-gpu``: every rank on GPU 0, gloo for the host collectives,
small shapes only).

    pytest tests/pytorch/modules/test_zero_ep_token_dispatcher.py
    torchrun --nproc_per_node 4 tests/pytorch/modules/test_zero_ep_token_dispatcher.py
    torchrun --nproc_per_node 2 tests/pytorch/modules/test_zero_ep_token_dispatcher.py --share-gpu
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
from primus_turbo.pytorch.modules import ZeroEPTokenDispatcher
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import (
    zero_ep_arch,
    zero_ep_available,
    zero_ep_grow_capacity,
    zero_ep_overflow_check,
)

# On gfx1250 (MI455X) too.
pytestmark = pytest.mark.gfx1250


def _routing(mode, num_tokens, num_experts, topk, gen, device):
    """Router-like inputs: probs [T, E] (zero off the chosen experts) plus routing_map or
    token_indices for the modes that pass them."""
    scores = torch.rand(num_tokens, num_experts, generator=gen)
    if mode == "token_indices":
        # Megatron's "even" balancing: consecutive experts per token.
        idx = torch.arange(num_tokens * topk).view(num_tokens, topk) % num_experts
    else:
        idx = scores.topk(topk, dim=1).indices
    probs = torch.zeros(num_tokens, num_experts).scatter(1, idx, torch.rand(num_tokens, topk, generator=gen))
    routing_map = probs > 0
    if mode == "routing_map" and num_tokens > 1:
        # A token with fewer experts than topk.
        routing_map[1, idx[1, : topk // 2]] = False
        probs[1, idx[1, : topk // 2]] = 0
    kw = {}
    if mode == "routing_map":
        kw["routing_map"] = routing_map.to(device)
    elif mode == "token_indices":
        kw["token_indices"] = idx.to(device)
    return probs.to(device), routing_map.to(device), kw


def _queues():
    """gfx1250: 8 SDMA queues per rank; gfx950: queues per peer link, ZERO_EP_TEST_QUEUES_PER_PEER (default
    1)."""
    if zero_ep_arch() == "gfx950":
        return int(os.environ.get("ZERO_EP_TEST_QUEUES_PER_PEER", "1"))
    return 8


class _Model:
    """MoE layers on ZeroEPTokenDispatcher, each with a two-matrix linear "shared expert" computed
    while the rows move: both halves while the tokens are dispatched ("dispatch"), or the first
    then and the second while the partials are combined ("split")."""

    def __init__(self, group, num_experts, topk, hidden, max_tokens, layers, shared, **kw):
        world, rank = group.size(), group.rank()
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.num_experts, self.hidden, self.shared = num_experts, hidden, shared
        self.layers = [
            ZeroEPTokenDispatcher(num_experts, topk, group, hidden, max_tokens, num_queues=_queues(), **kw)
            for _ in range(layers)
        ]
        self.num_local = num_experts // world
        self.scale = (
            torch.arange(rank * self.num_local + 1, (rank + 1) * self.num_local + 1, device=self.dev) * 0.01
        )
        self.shared_w = [
            [
                (
                    torch.randn(hidden, hidden, generator=torch.Generator().manual_seed(100 + 2 * i + j))
                    * hidden**-0.5
                )
                .to(self.dev)
                .requires_grad_()
                for j in range(2)
            ]
            for i in range(layers)
        ]

    def experts(self, x, tokens_per_expert, permuted_probs):
        # Megatron's contract: rows grouped by tokens_per_expert, probs applied by the expert,
        # trailing rows ignored.
        offs = torch.cumsum(tokens_per_expert, 0)
        e = torch.searchsorted(offs, torch.arange(x.shape[0], device=self.dev), right=True)
        w = torch.where(e < self.num_local, self.scale[e.clamp(max=self.num_local - 1)], 0.0)
        return (x.float() * (w * permuted_probs)[:, None]).to(torch.bfloat16)

    def moe(self, i, x, probs, kw):
        layer, (w1, w2) = self.layers[i], self.shared_w[i]
        h, p = layer._pre_dispatch(x, probs, **kw)
        layer._exec_dispatch_post(h, p)
        s = h.float() @ w1 if self.shared != "none" else None
        if self.shared == "dispatch":
            s = s @ w2
        h, p = layer._exec_dispatch_wait()
        h, tokens_per_expert, p = layer._post_dispatch(h, p)
        y = self.experts(h, tokens_per_expert, p)
        layer._exec_combine_post(layer._pre_combine(y))
        if self.shared == "split":
            s = s @ w2
        out = layer._post_combine(layer._exec_combine_final())
        return out if s is None else out + s.to(torch.bfloat16).view_as(out)

    def forward(self, x, routes):
        h = x
        for i, (probs, _, kw) in enumerate(routes):
            h = self.moe(i, h, probs, kw)
        return h

    def reference(self, x, routes, ws):
        w = torch.arange(1, self.num_experts + 1, device=self.dev) * 0.01
        h = x
        for i, (probs, routing_map, _) in enumerate(routes):
            shared = h @ ws[i][0] @ ws[i][1] if self.shared != "none" else 0
            h = h * (probs * routing_map * w).sum(1, keepdim=True) + shared
        return h


def _micro_batch(model, mode, mb, rank, max_tokens):
    gen = torch.Generator().manual_seed(10 * mb + rank)
    n = int(torch.randint(1, max_tokens + 1, (1,), generator=gen))
    if mb == 1 and rank == 0:
        n = 0
    x = torch.randn(n, model.hidden, generator=gen).to(torch.bfloat16).to(model.dev).requires_grad_()
    routes = [
        _routing(mode, n, model.num_experts, model.layers[0].router_topk, gen, model.dev)
        for _ in model.layers
    ]
    for probs, _, _ in routes:
        probs.requires_grad_()
    grad = torch.randn(n, model.hidden, generator=gen).to(torch.bfloat16).to(model.dev)
    return x, routes, grad


def _check(model, failures, tag, x, routes, grad, out, with_shared_grads):
    """Backward of out, then compare with the float reference: outputs, input / prob / shared-weight
    gradients. Shared-weight gradients accumulate over micro-batches, so only compare them when
    ``with_shared_grads`` (the first backward after clearing them)."""
    out.backward(grad)
    rx = x.detach().float().requires_grad_()
    rr = [(p.detach().clone().requires_grad_(), m, kw) for p, m, kw in routes]
    rw = [[w.detach().clone().requires_grad_() for w in ws] for ws in model.shared_w]
    ref = model.reference(rx, rr, rw)
    ref.backward(grad.float())
    checks = [("forward", out, ref.detach()), ("grad hidden", x.grad, rx.grad)]
    checks += [
        (f"grad probs {i}", p.grad, rp.grad) for i, ((p, _, _), (rp, _, _)) in enumerate(zip(routes, rr))
    ]
    if with_shared_grads and model.shared != "none" and x.shape[0]:
        checks += [
            (f"grad shared w{j + 1} {i}", model.shared_w[i][j].grad, rw[i][j].grad)
            for i in range(len(model.layers))
            for j in range(2)
        ]
    for name, got, want in checks:
        err, norm = float((got.float() - want).norm()), float(want.norm())
        if not err <= 2e-2 * norm + 1e-6:
            failures.append(f"{tag} {name}: |err| {err} vs {norm}")


def check_two_layers(group, failures, mode, shared, E, K, H, max_tokens):
    rank = group.rank()
    tag = f"two layers mode={mode} shared={shared}"
    model = _Model(group, E, K, H, max_tokens, 2, shared)
    if (
        model.layers[1].pool is not model.layers[0].pool
        or model.layers[0].dispatcher is not model.layers[0].pool
    ):
        failures.append(f"{tag}: the layers do not share one pool")
    for mb in range(3):
        for w in sum(model.shared_w, []):
            w.grad = None
        x, routes, grad = _micro_batch(model, mode, mb, rank, max_tokens)
        _check(model, failures, f"{tag} mb {mb}", x, routes, grad, model.forward(x, routes), True)
    pool = model.layers[0].pool
    if pool.overflowed() or not pool.idle():
        failures.append(f"{tag}: overflowed {pool.overflowed()} idle {pool.idle()}")
    pool.destroy()


def check_pipeline(group, failures, E, K, H, max_tokens, microbatches=4, warmup=2):
    """1F1B: forwards of later micro-batches before the backward of earlier ones. The pool keeps its
    two staging buffers with four dispatches in flight."""
    rank = group.rank()
    tag = "1F1B"
    model = _Model(group, E, K, H, max_tokens, 2, "split")
    for w in sum(model.shared_w, []):
        w.grad = None
    held = {}

    def forward(mb):
        x, routes, grad = _micro_batch(model, "topk", mb, rank, max_tokens)
        held[mb] = (x, routes, grad, model.forward(x, routes))

    for mb in range(warmup):
        forward(mb)
    for mb in range(microbatches):
        _check(model, failures, f"{tag} mb {mb}", *held.pop(mb), False)
        if mb + warmup < microbatches:
            forward(mb + warmup)
    pool = model.layers[0].pool
    if pool.overflowed() or not pool.idle():
        failures.append(f"{tag}: overflowed {pool.overflowed()} idle {pool.idle()}")
    if pool.memory()["staging_buffers"] != 2:
        failures.append(f"{tag}: {pool.memory()['staging_buffers']} staging buffers")
    pool.destroy()


def check_overflow_step(group, failures, E, K, H, max_tokens):
    """The training-loop protocol: a step whose dispatch overflowed is found by the collective check
    and skipped; the capacity grows and the step is redone correctly."""
    rank = group.rank()
    model = _Model(group, E, K, H, max_tokens, 2, "none", recv_rows=8)
    for attempt in range(8):
        x, routes, grad = _micro_batch(model, "topk", 0, rank, max_tokens)
        out = model.forward(x, routes)
        out.backward(grad)
        if not zero_ep_overflow_check(group):
            break
        zero_ep_grow_capacity(4)
    else:
        failures.append(f"overflow step: still overflows at capacity {model.layers[0].pool.capacity}")
    if attempt == 0:
        failures.append("overflow step: recv_rows=8 did not overflow")
    x, routes, grad = _micro_batch(model, "topk", 0, rank, max_tokens)
    _check(
        model,
        failures,
        f"overflow step after {attempt} growths",
        x,
        routes,
        grad,
        model.forward(x, routes),
        False,
    )
    model.layers[0].pool.destroy()


def run_suite(share_gpu):
    group = dist.group.WORLD
    failures = []
    world = group.size()
    E, K, H, T = (8 * world, 4, 256, 128) if share_gpu else (64, 8, 2048, 512)
    for mode in ("topk", "routing_map", "token_indices"):
        for shared in ("none", "dispatch", "split"):
            check_two_layers(group, failures, mode, shared, E, K, H, T)
    check_pipeline(group, failures, E, K, H, T)
    check_overflow_step(group, failures, E, K, H, T)

    gathered = [None] * world
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print(
            "\n".join(all_failures)
            if all_failures
            else f"zero ep token dispatcher: all cases passed (n={world}{', one GPU' if share_gpu else ''})"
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
def test_zero_ep_token_dispatcher_one_gpu():
    assert _torchrun(2, "--share-gpu") == 0


@pytest.mark.multigpu
@_needs_zero_ep
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_zero_ep_token_dispatcher(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size) == 0


if __name__ == "__main__":
    main()
