###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""zero_gemm_rs_group (several GEMM + reduce-scatters as one op: chained posts, the peer tiles of every op,
the weight gradients, then the own tiles) against fp32 references: the MLA dq / dkv pattern without and
(gfx950) with wgrads and three ops, every call over banks poisoned with bf16 NaN, then back-to-back calls
alternating with zero_gemm_rs without a host sync.

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_gemm_rs_group.py
"""

import os
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.kernels.zero.runtime import arch
from primus_turbo.pytorch.kernels.zero.workspace import _WORKSPACES
from primus_turbo.pytorch.ops.zero_collective_gemm import zero_gemm_rs, zero_gemm_rs_group

# zero_gemm_wgrad is gfx950 only
WGRAD = arch() == "gfx950"
from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import module as _module


def rnd(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def poison_banks():
    torch.cuda.synchronize()
    dist.barrier()
    for ws in _WORKSPACES.values():
        banks = ws.banks().view(torch.int16)
        banks.fill_(0x7FC0)
        assert banks.eq(0x7FC0).all().item()
    torch.cuda.synchronize()
    dist.barrier()


def reference(a, b):
    R, rank = dist.get_world_size(), dist.get_rank()
    M = a.shape[0] // R
    parts = [torch.empty_like(a) for _ in range(R)]
    dist.all_gather(parts, a)
    return sum(x[rank * M : (rank + 1) * M].float() @ b.float().t() for x in parts)


def err(x, ref):
    return ((x.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()


def make(rank, R, shapes, seed, with_wgrad):
    ops, wgrads = [], []
    for i, (M, N, K, Nw) in enumerate(shapes):
        a = rnd(R * M, K, seed=seed + 10 * i + rank, scale=0.5)
        b = rnd(N, K, seed=seed + 10 * i + 7, scale=K**-0.5)
        ops.append((a, b))
        wgrads.append(
            (
                a,
                rnd(R * M, Nw, seed=seed + 10 * i + 3 + rank),
                torch.empty(K, Nw, dtype=torch.bfloat16, device="cuda"),
            )
            if with_wgrad
            else None
        )
    return ops, wgrads


def check(ops, wgrads, outs, fails, tag):
    for i, ((a, b), wg, out) in enumerate(zip(ops, wgrads, outs)):
        e = err(out, reference(a, b))
        ew = err(wg[2], wg[0].float().t() @ wg[1].float()) if wg is not None else 0.0
        if not (e < 2e-2 and ew < 2e-2):
            fails.append(f"{tag} op {i}: out err {e:.3g}, dw err {ew:.3g}")


def main():
    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    g = dist.group.WORLD
    fails = []
    cases = [
        [(1024, 768, 1536, 512), (1024, 256, 2048, 256)],  # the MLA dq / dkv pattern
        [(512, 1000, 1024, 256), (1024, 512, 768, 512), (512, 256, 512, 768)],
    ]
    for it, shapes in enumerate(cases):
        for with_wgrad in (False, True) if WGRAD else (False,):
            for chunks in (None, 1, 2):
                poison_banks()
                ops, wgrads = make(rank, R, shapes, 100 * it + 7 * with_wgrad + (chunks or 0), with_wgrad)
                outs = zero_gemm_rs_group(ops, g, chunks=chunks, wgrads=wgrads)
                check(ops, wgrads, outs, fails, f"case {it} wgrad {with_wgrad} chunks {chunks}")
        if rank == 0:
            print(f"case {it}: {len(fails)} failures so far", flush=True)
    # back to back, no host sync: groups and single ops alternate over the banks, epochs and counters
    results = []
    for i in range(6):
        ops, wgrads = make(rank, R, cases[i % 2], 5000 + 10 * i, WGRAD and i % 3 == 0)
        results.append((ops, wgrads, zero_gemm_rs_group(ops, g, wgrads=wgrads)))
        single, _ = make(rank, R, [(1024, 512, 1024, 256)], 7000 + i, False)
        results.append((single, [None], [zero_gemm_rs(single[0][0], single[0][1], g)]))
    for i, (ops, wgrads, outs) in enumerate(results):
        check(ops, wgrads, outs, fails, f"back-to-back {i}")
    torch.cuda.synchronize()
    print(f"rank {rank}: {'OK' if not fails else fails}", flush=True)
    dist.barrier()
    sys.stdout.flush()
    os._exit(1 if fails else 0)


@pytest.mark.gfx1250
@pytest.mark.multigpu
@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and (is_gfx1250() or is_gfx950())
        and torch.cuda.device_count() >= 4
        and _module("collective_gemm") is not None
    ),
    reason="needs a build with Zero, 4 GPUs and gfx1250 or gfx950",
)
def test_zero_gemm_rs_group():
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=4", os.path.abspath(__file__)]
    env = {**os.environ, "HSA_ENABLE_SDMA": "0"}
    assert subprocess.run(cmd, env=env, timeout=1800).returncode == 0


if __name__ == "__main__":
    main()
