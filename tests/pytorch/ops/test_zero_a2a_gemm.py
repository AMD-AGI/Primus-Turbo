###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""zero_a2a_gemm / zero_gemm_a2a against an all_gather reference, several shapes and chunk counts (for
zero_a2a_gemm also uneven chunks and the staggered order), every call over banks poisoned with bf16 NaN,
then back-to-back calls of both ops without a host sync (banks, epochs and chunk counts alternate).

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_a2a_gemm.py
"""

import os
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import module as _module
from primus_turbo.pytorch.ops.zero_collective_gemm import zero_a2a_gemm, zero_gemm_a2a


def gather(x):
    out = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(out, x)
    return out


def err(x, ref):
    return ((x.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()


def poison_banks():
    """Both banks of every Zero* workspace filled with bf16 NaN, then read back (so the poisoned lines
    also sit clean in this GPU's caches when the copies land): a read of a bank row the copies have
    not written, or of a stale cache line, shows as NaN."""
    from primus_turbo.pytorch.kernels.zero.workspace import _WORKSPACES

    torch.cuda.synchronize()
    dist.barrier()
    for ws in _WORKSPACES.values():
        banks = ws.banks().view(torch.int16)
        banks.fill_(0x7FC0)
        assert banks.eq(0x7FC0).all().item()
    torch.cuda.synchronize()
    dist.barrier()


def main():
    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    g = dist.group.WORLD
    fails = []
    cases = [
        (1024, 512, 768, 1),
        (1024, 512, 768, 2),
        (2048, 1024, 1024, 4),
        (1024, 256, 512, 4),
        (1024, 512, 768, 2),
    ]
    for it, (M, K, N, chunks) in enumerate(cases):
        # a2a + GEMM: a [R*M, K] local, b [N, R*K]
        torch.manual_seed(100 + it * 10 + rank)
        a = torch.randn(R * M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(N, R * K, device="cuda", dtype=torch.bfloat16) / (R * K) ** 0.5
        poison_banks()
        y = zero_a2a_gemm(a, b, g, chunks=chunks)
        A = torch.cat([x[rank * M : (rank + 1) * M] for x in gather(a)], dim=1)
        e = err(y, A.float() @ b.float().T)
        if not e < 2e-2:
            fails.append(f"a2a_gemm case {it} {(M, K, N, chunks)} err {e:.3g}")
        # GEMM + a2a: a [M, K'] local, b [R*Nr, K'] the same on every rank; Nr not a multiple of 256
        Nr, K2 = N // 2 + 2 * it, 2 * K
        torch.manual_seed(200 + it * 10 + rank)
        a2 = torch.randn(M, K2, device="cuda", dtype=torch.bfloat16)
        torch.manual_seed(300 + it)
        b2 = torch.randn(R * Nr, K2, device="cuda", dtype=torch.bfloat16) / K2**0.5
        poison_banks()
        o = zero_gemm_a2a(a2, b2, g, chunks=chunks)
        ref = torch.cat([x.float() @ b2[rank * Nr : (rank + 1) * Nr].float().T for x in gather(a2)])
        e2 = err(o, ref)
        if not e2 < 2e-2:
            fails.append(f"gemm_a2a case {it} {(M, K2, Nr, chunks)} err {e2:.3g}")
        torch.cuda.synchronize()
        if rank == 0:
            print(f"case {it}: a2a_gemm err {e:.3g}, gemm_a2a err {e2:.3g}", flush=True)
    # zero_a2a_gemm alone: default plan, staggered (1 and 2 rounds of R - 1 pieces), uneven chunks
    P = max(1, R - 1)
    for it, (M, K, N, chunks, stagger) in enumerate(
        [
            (1024, 512, 768, None, None),
            (1536, 256, 512, P, True),
            (1536, 512, 768, 2 * P, True),
            (1280, 512, 768, 3, False),
        ]
    ):
        torch.manual_seed(400 + it * 10 + rank)
        a = torch.randn(R * M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(N, R * K, device="cuda", dtype=torch.bfloat16) / (R * K) ** 0.5
        poison_banks()
        y = zero_a2a_gemm(a, b, g, chunks=chunks, stagger=stagger)
        A = torch.cat([x[rank * M : (rank + 1) * M] for x in gather(a)], dim=1)
        e = err(y, A.float() @ b.float().T)
        if not e < 2e-2:
            fails.append(f"a2a_gemm plan {it} {(M, K, N, chunks, stagger)} err {e:.3g}")
        torch.cuda.synchronize()
        if rank == 0:
            print(f"a2a_gemm plan {it} {(M, K, N, chunks, stagger)}: err {e:.3g}", flush=True)
    # back-to-back without host sync, alternating the two ops (banks and epochs)
    M, K, N = 1024, 512, 768
    torch.manual_seed(7 + rank)
    a = torch.randn(R * M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(N, R * K, device="cuda", dtype=torch.bfloat16) / (R * K) ** 0.5
    a2 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(8)
    b2 = torch.randn(R * 384, K, device="cuda", dtype=torch.bfloat16) / K**0.5
    ys = [
        (zero_a2a_gemm(a, b, g, chunks=None if i % 2 else 2), zero_gemm_a2a(a2, b2, g, chunks=2))
        for i in range(6)
    ]
    A = torch.cat([x[rank * M : (rank + 1) * M] for x in gather(a)], dim=1)
    ref1 = A.float() @ b.float().T
    ref2 = torch.cat([x.float() @ b2[rank * 384 : (rank + 1) * 384].float().T for x in gather(a2)])
    for i, (y, o) in enumerate(ys):
        if not (err(y, ref1) < 2e-2 and err(o, ref2) < 2e-2):
            fails.append(f"back-to-back {i}: {err(y, ref1):.3g} {err(o, ref2):.3g}")
    torch.cuda.synchronize()
    print(f"rank {rank}: {'OK' if not fails else fails}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if fails else 0)


@pytest.mark.gfx1250
@pytest.mark.multigpu
@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and is_gfx1250()
        and torch.cuda.device_count() >= 4
        and _module("collective_gemm") is not None
    ),
    reason="needs a build with Zero, 4 GPUs and gfx1250",
)
def test_zero_a2a_gemm():
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=4", os.path.abspath(__file__)]
    env = {**os.environ, "HSA_ENABLE_SDMA": "0"}
    assert subprocess.run(cmd, env=env, timeout=1800).returncode == 0


if __name__ == "__main__":
    main()
