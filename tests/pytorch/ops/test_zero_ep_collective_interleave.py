###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP and the Zero* collectives in one process, interleaved over the same SDMA engines: every round
posts an EP dispatch, runs zero_ag_gemm and zero_gemm_rs (on gfx1250 also zero_all_gather and
zero_reduce_scatter) while that epoch is in flight, then waits for it and combines. Both keep their own
queues, buffers and flags (the EP pool, the collective pusher and workspace); the case checks that
neither disturbs the other: every result against a reference, every round. On gfx1250 the second half
of the rounds runs EP on a stream of its own, concurrent with the collectives.

The pytest entry launches this file under torchrun for every world size the node has GPUs for.

    pytest tests/pytorch/ops/test_zero_ep_collective_interleave.py
    torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_ep_collective_interleave.py
"""

import contextlib
import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import available as zero_collective_available
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import ZeroEPPool, zero_ep_arch, zero_ep_available
from primus_turbo.pytorch.ops.zero_collective import zero_all_gather, zero_reduce_scatter
from primus_turbo.pytorch.ops.zero_collective_gemm import zero_ag_gemm, zero_gemm_rs

E, K, H, T = 32, 4, 1024, 256
M, N, KG = 512, 768, 1024


def _gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _ep_inputs(rank, rnd, dev):
    g = _gen(1000 * rnd + rank)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    topk = torch.rand(T, E, generator=g).topk(K, dim=1).indices
    probs = torch.rand(T, K, generator=g)
    return x.to(dev), topk.to(dev), probs.to(dev)


def _combine_error(out, x, topk, probs):
    """Expert e scales its rows by 1 + e; the combine sums the scaled rows weighted by probs."""
    y = (x.float()[:, None, :] * (topk + 1).float()[:, :, None]).to(torch.bfloat16).float()
    ref, bound = (probs[:, :, None] * y).sum(1), (probs[:, :, None] * y).abs().sum(1)
    err = (out.float() - ref).abs()
    bad = err > 2.1 * 2**-8 * bound + 1e-5
    return f"{int(bad.sum())} elements off, max err {float(err.max())}" if bad.any() else None


def _bf16(shape, seed, scale=1.0):
    return (torch.randn(*shape, generator=_gen(seed)) * scale).to(torch.bfloat16)


def _close(failures, tag, out, ref, slack=0.0):
    excess = (out.float() - ref).abs() - 1e-2 - 1e-2 * ref.abs() - slack
    if not torch.isfinite(out).all() or (excess > 0).any():
        failures.append(f"{tag}: {int((~(excess <= 0)).sum())} elements out of tolerance")


def run_round(group, failures, pool, rnd, dev, ep_stream=None):
    """``ep_stream``: EP runs there, the collectives on the current stream, at the same time."""
    world, rank = group.size(), group.rank()
    num_local = E // world
    tag = f"round {rnd}" + (" (ep on its own stream)" if ep_stream is not None else "")
    ep = torch.cuda.stream(ep_stream) if ep_stream is not None else contextlib.nullcontext()
    x, topk, probs = _ep_inputs(rank, rnd, dev)
    if ep_stream is not None:
        ep_stream.wait_stream(torch.cuda.current_stream())
    with ep:
        transfer = pool.dispatch(x, topk, probs)

    # with the EP epoch in flight: the collective GEMMs, and on gfx1250 the standalone collectives
    b = _bf16((N, KG), 7 * rnd + 1, KG**-0.5).to(dev)
    rows = [_bf16((M, KG), 100 * rnd + r) for r in range(world)]
    ag = zero_ag_gemm(rows[rank].to(dev), b, group)
    parts = [_bf16((world * M, KG), 200 * rnd + r) for r in range(world)]
    bs = [_bf16((N, KG), 300 * rnd + r, KG**-0.5) for r in range(world)]
    rs = zero_gemm_rs(parts[rank].to(dev), bs[rank].to(dev), group)
    gathered = reduced = None
    if is_gfx1250():
        xs = [torch.randn(M, 256, generator=_gen(400 * rnd + r)) for r in range(world)]
        ys = [torch.randn(world * M, 256, generator=_gen(500 * rnd + r)) for r in range(world)]
        gathered = zero_all_gather(xs[rank].to(dev), group)
        reduced = zero_reduce_scatter(ys[rank].to(dev), group)

    with ep:
        recv = pool.wait(transfer)
        lo = rank * num_local
        scale = torch.repeat_interleave(
            torch.arange(lo + 1, lo + num_local + 1, device=dev, dtype=torch.float32), recv.group_lens
        )
        out = pool.combine((recv.x.float() * scale[:, None]).to(torch.bfloat16), transfer)
        pool.release(transfer)
    torch.cuda.synchronize()

    err = _combine_error(out, x, topk, probs)
    if err:
        failures.append(f"{tag} ep combine: {err}")
    _close(failures, f"{tag} zero_ag_gemm", ag, torch.cat(rows).float().to(dev) @ b.float().t())
    rs_parts = [p[rank * M : (rank + 1) * M].float() @ q.float().t() for p, q in zip(parts, bs)]
    slack = sum(torch.ldexp(torch.ones_like(p), torch.frexp(p).exponent - 8) for p in rs_parts)
    _close(failures, f"{tag} zero_gemm_rs", rs, sum(rs_parts).to(dev), slack.to(dev))
    if gathered is not None:
        if not torch.equal(gathered.cpu(), torch.cat(xs)):
            failures.append(f"{tag} zero_all_gather: not bitwise equal to the gathered rows")
        want = sum(y[rank * M : (rank + 1) * M].double() for y in ys)
        if not torch.allclose(reduced.cpu().double(), want, rtol=1e-6, atol=1e-6):
            failures.append(f"{tag} zero_reduce_scatter: off the fp64 sum")


def run_suite(rounds=6):
    group = dist.group.WORLD
    dev = torch.device("cuda", torch.cuda.current_device())
    failures = []
    # gfx950: queues per peer link, one as in tests/ep
    pool = ZeroEPPool(group, E, K, H, T, num_queues=1 if zero_ep_arch() == "gfx950" else 8)
    for rnd in range(rounds):
        run_round(group, failures, pool, rnd, dev)
    if is_gfx1250():
        # EP and the collectives on queues of their own (registry leases): concurrent streams
        side = torch.cuda.Stream()
        for rnd in range(rounds, 2 * rounds):
            run_round(group, failures, pool, rnd, dev, ep_stream=side)
    if pool.overflowed():
        failures.append(f"ep pool overflowed at capacity {pool.capacity}")
    pool.destroy()

    gathered = [None] * group.size()
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print(
            "\n".join(all_failures)
            if all_failures
            else f"ep + collective interleave: passed (n={group.size()})"
        )
    return not any(gathered)


def main():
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


@pytest.mark.gfx1250
@pytest.mark.multigpu
@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and (is_gfx1250() or is_gfx950())
        and zero_ep_available()
        and zero_collective_available()
    ),
    reason="needs a build with Zero and a gfx1250 or gfx950 GPU",
)
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_zero_ep_collective_interleave(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size) == 0


if __name__ == "__main__":
    main()
