###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""zero_ag_gemm_group (several all-gather + GEMMs as one op, the later pushes chained behind the
earlier ones) against fp32 references: the MLA q / kv pattern and three ops, every call over banks
poisoned with bf16 NaN, then back-to-back calls alternating with zero_ag_gemm without a host sync.

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_ag_gemm_group.py
"""

import os
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import module as _module
from primus_turbo.pytorch.kernels.zero.workspace import _WORKSPACES
from primus_turbo.pytorch.ops.zero_collective_gemm import zero_ag_gemm, zero_ag_gemm_group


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


def reference(a, w):
    full = [torch.empty_like(a) for _ in range(dist.get_world_size())]
    dist.all_gather(full, a)
    return torch.cat(full).float() @ w.float().t()


def err(x, ref):
    return ((x.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()


def make(rank, shapes, seed):
    return [
        (rnd(M, K, seed=seed + 10 * i + rank), rnd(N, K, seed=seed + 10 * i + 7, scale=K**-0.5))
        for i, (M, N, K) in enumerate(shapes)
    ]


def main():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    g = dist.group.WORLD
    fails = []
    cases = [
        [(1024, 1536, 512), (1024, 1024, 1536)],  # kv then q (smaller first)
        [(2048, 512, 256), (2048, 768, 1024), (2048, 256, 576)],
        [(512, 1000, 1024)],
    ]
    for it, shapes in enumerate(cases):
        for chunks in (1, 2):
            if len(shapes) * chunks > 64 or any(M % (chunks * 256) for M, _, _ in shapes):
                continue
            poison_banks()
            ops = make(rank, shapes, seed=100 * it + chunks)
            outs = zero_ag_gemm_group(ops, g, chunks=chunks)
            for i, ((a, w), out) in enumerate(zip(ops, outs)):
                e = err(out, reference(a, w))
                if not e < 2e-2:
                    fails.append(f"case {it} chunks {chunks} op {i}: err {e:.3g}")
            if rank == 0:
                print(f"case {it} chunks {chunks}: ok so far ({len(fails)} failures)", flush=True)
    # back to back, no host sync: groups and single ops alternate over the banks and epochs
    results = []
    for i in range(6):
        ops = make(rank, cases[i % 2], seed=5000 + i)
        results.append((ops, zero_ag_gemm_group(ops, g)))
        a, w = make(rank, [(1024, 768, 512)], seed=6000 + i)[0]
        results.append(([(a, w)], [zero_ag_gemm(a, w, g)]))
    for i, (ops, outs) in enumerate(results):
        for (a, w), out in zip(ops, outs):
            e = err(out, reference(a, w))
            if not e < 2e-2:
                fails.append(f"back-to-back {i}: err {e:.3g}")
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
def test_zero_ag_gemm_group():
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=4", os.path.abspath(__file__)]
    env = {**os.environ, "HSA_ENABLE_SDMA": "0"}
    assert subprocess.run(cmd, env=env, timeout=1800).returncode == 0


if __name__ == "__main__":
    main()
