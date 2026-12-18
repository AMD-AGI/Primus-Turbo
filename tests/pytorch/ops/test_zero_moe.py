###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``zero_moe`` against a dense fp32 reference: the output and the gradients of x, the routing weights,
both expert weights and both biases, for the default activation, a ``GLUActivation`` with clamps, one
with tanh bounds and a callable; shapes off the GEMM tile grid, an expert no token goes to, tokens with
fewer than K experts, two calls in flight before either backward, and a forward under no_grad.

Every rank derives every rank's inputs from a seed, so the reference needs no communication: it runs
the whole group's layer on this rank and keeps this rank's share.

    pytest tests/pytorch/ops/test_zero_moe.py
    torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_moe.py
"""

import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import zero_ep_available

# On gfx1250 (MI455X) too.
pytestmark = pytest.mark.gfx1250

SNR_DB = 38.0  # bf16 GEMMs and bf16 rows on the wire against fp32


def _inputs(rank, T, H, I, E_local, K, world, seed):
    """Rank ``rank``'s tokens, routing, experts, biases and output gradient, on the current device."""
    g = torch.Generator(device="cpu").manual_seed(seed * 100 + rank)
    E = E_local * world
    x = torch.randn(T, H, generator=g)
    w1 = torch.randn(E_local, 2 * I, H, generator=g) * 2.0 / H**0.5
    w2 = torch.randn(E_local, H, I, generator=g) * 2.0 / I**0.5
    K = min(K, E)
    scores = torch.rand(T, E, generator=g)
    if E > K:
        scores[:, E - 1] = -1.0  # no token goes to the last expert
    wt, idx = torch.topk(scores.softmax(-1), K, dim=-1)
    if K > 1:
        idx[::7, K - 1] = -1  # some tokens have K - 1 experts
    b1 = torch.randn(E_local, 2 * I, generator=g) * 0.1
    b2 = torch.randn(E_local, H, generator=g) * 0.1
    gy = torch.randn(T, H, generator=g) * 1e-2
    return [t.cuda() for t in (x, idx, wt, w1, w2, b1, b2, gy)]


def _reference(inputs, rank, act_ref, bias):
    """The layer of the whole group in fp32; this rank's (y, dx, dwt, dw1, dw2[, db1, db2])."""
    leaves, loss, ys = [], 0.0, []
    w1 = torch.cat([i[3] for i in inputs]).float().requires_grad_()
    w2 = torch.cat([i[4] for i in inputs]).float().requires_grad_()
    b1 = torch.cat([i[5] for i in inputs]).requires_grad_()
    b2 = torch.cat([i[6] for i in inputs]).requires_grad_()
    for x, idx, wt, _, _, _, _, gy in inputs:
        # bf16 inputs, as the op gets them
        x = x.bfloat16().float().requires_grad_()
        wt = wt.clone().requires_grad_()
        y = torch.zeros_like(x)
        for k in range(idx.size(1)):
            e = idx[:, k].clamp_min(0)
            p = (wt[:, k] * (idx[:, k] >= 0)).unsqueeze(-1)
            fc1 = torch.einsum("th,tih->ti", x, w1.bfloat16().float()[e] + 0 * w1[e])
            if bias:
                fc1 = fc1 + b1[e]
            fc2 = torch.einsum("ti,thi->th", act_ref(fc1, p), w2.bfloat16().float()[e] + 0 * w2[e])
            if bias:
                fc2 = fc2 + b2[e] * p
            y = y + fc2
        loss = loss + (y * gy.bfloat16().float()).sum()
        leaves.append((x, wt))
        ys.append(y)
    loss.backward()
    E_local = inputs[0][3].size(0)
    mine = slice(rank * E_local, (rank + 1) * E_local)
    x, wt = leaves[rank]
    out = [ys[rank].detach(), x.grad, wt.grad, w1.grad[mine], w2.grad[mine]]
    return out + ([b1.grad[mine], b2.grad[mine]] if bias else [])


def _snr(got, ref):
    got, ref = got.float(), ref.float()
    noise = (got - ref).pow(2).sum()
    return float("inf") if noise == 0 else (10 * torch.log10(ref.pow(2).sum() / noise)).item()


def _acts():
    from primus_turbo.pytorch.ops.moe.zero_moe import GLUActivation

    def silu(f, p):
        g, u = f.chunk(2, -1)
        return F.silu(g) * u * p

    def oai(f, p):  # swigluoai: alpha 1.702, the gate clamped from above and up on both sides at 7, offset 1
        g, u = f.chunk(2, -1)
        g, u = g.clamp(max=7.0), u.clamp(-7.0, 7.0)
        return g * torch.sigmoid(1.702 * g) * (u + 1.0) * p

    def situ(f, p):
        g, u = f.chunk(2, -1)
        return 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * 25.0 * torch.tanh(u / 25.0) * p

    def gelu(f, p):
        g, u = f.float().chunk(2, -1)
        return (F.gelu(g) * u * p).to(f.dtype)

    return {
        "swiglu": (None, silu),
        "swigluoai": (GLUActivation.swigluoai(), oai),
        "situ": (GLUActivation.situ(4.0, 25.0), situ),
        "callable": (gelu, lambda f, p: gelu(f, p).float()),
    }


def run_suite():
    from primus_turbo.pytorch.ops.moe.zero_moe import zero_moe

    group = dist.group.WORLD
    world, rank = group.size(), group.rank()
    failures, cases = [], 0
    acts = _acts()
    shapes = [  # T, H, I, E_local, K
        (192, 256, 128, 2, 4),
        (200, 320, 96, 3, 3),  # off the 256 grid
        (64, 128, 64, 1, 2),  # one expert per rank
    ]
    names = ["y", "dx", "dtopk_weights", "dw1", "dw2", "dfc1_bias", "dfc2_bias"]
    seed = 0
    for T, H, I, E_local, K in shapes:
        for act_name, (act, act_ref) in acts.items():
            for bias in (False, True):
                if bias and act_name not in ("swiglu", "swigluoai"):
                    continue
                seed += 1
                inputs = [_inputs(r, T, H, I, E_local, K, world, seed) for r in range(world)]
                x, idx, wt, w1, w2, b1, b2, gy = inputs[rank]
                leaves = [x.bfloat16().requires_grad_(), wt.clone().requires_grad_()]
                leaves += [w1.bfloat16().requires_grad_(), w2.bfloat16().requires_grad_()]
                if bias:
                    leaves += [b1.clone().requires_grad_(), b2.clone().requires_grad_()]
                y = zero_moe(
                    group,
                    leaves[0],
                    idx,
                    leaves[1],
                    leaves[2],
                    leaves[3],
                    activation=act,
                    fc1_bias=leaves[4] if bias else None,
                    fc2_bias=leaves[5] if bias else None,
                    max_tokens=256,
                )
                y.backward(gy.bfloat16())
                got = [y.detach()] + [leaf.grad for leaf in leaves]
                ref = _reference(inputs, rank, act_ref, bias)
                tag = f"T={T} H={H} I={I} E_local={E_local} K={K} {act_name}{' bias' if bias else ''}"
                for n, a, b in zip(names, got, ref):
                    cases += 1
                    if a is None or a.shape != b.shape:
                        failures.append(f"{tag}: {n} missing or misshapen")
                    elif not _snr(a, b) >= SNR_DB:
                        failures.append(f"{tag}: {n} SNR {_snr(a, b):.1f} dB")

    # two layers in flight before either backward, then a forward under no_grad
    T, H, I, E_local, K = 128, 256, 128, 2, 4
    ins = [[_inputs(r, T, H, I, E_local, K, world, 900 + j) for r in range(world)] for j in range(2)]
    ls, ys = [], []
    for j in range(2):
        x, idx, wt, w1, w2, _, _, _ = ins[j][rank]
        leaf = [x.bfloat16().requires_grad_(), wt.clone().requires_grad_(), w1.bfloat16(), w2.bfloat16()]
        ys.append(zero_moe(group, leaf[0], idx, leaf[1], leaf[2], leaf[3], max_tokens=256))
        ls.append(leaf)
    for j in (0, 1):  # the first one first: not the order they were created in
        ys[j].backward(ins[j][rank][7].bfloat16())
    for j in range(2):
        ref = _reference(ins[j], rank, acts["swiglu"][1], False)
        for n, a, b in zip(names, [ys[j].detach(), ls[j][0].grad, ls[j][1].grad], ref):
            cases += 1
            if not _snr(a, b) >= SNR_DB:
                failures.append(f"two in flight, layer {j}: {n} SNR {_snr(a, b):.1f} dB")
    x, idx, wt, w1, w2, _, _, _ = ins[0][rank]
    with torch.no_grad():
        y = zero_moe(group, x.bfloat16(), idx, wt, w1.bfloat16(), w2.bfloat16(), max_tokens=256)
    cases += 1
    if not _snr(y, ys[0].detach()) >= 60.0:
        failures.append(
            f"no_grad forward differs from the forward with grad: {_snr(y, ys[0].detach()):.1f} dB"
        )

    gathered = [None] * world
    dist.all_gather_object(gathered, failures, group=group)
    if rank == 0:
        fails = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print("\n".join(fails) if fails else f"zero moe: all {cases} checks passed (n={world})", flush=True)
    return not any(gathered)


def main():
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    ok = run_suite()
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def _torchrun(nproc):
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", __file__]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        "HSA_ENABLE_SDMA": "0",
    }
    return subprocess.run(cmd, cwd=repo_root, env=env, timeout=1200).returncode


_needs_zero_ep = pytest.mark.skipif(
    not (torch.cuda.is_available() and zero_ep_available()),
    reason="zero_moe needs a build with ZeroEP for this GPU",
)


@_needs_zero_ep
def test_zero_moe_one_rank():
    assert _torchrun(1) == 0


@pytest.mark.multigpu
@_needs_zero_ep
@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
def test_zero_moe(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size) == 0


if __name__ == "__main__":
    main()
