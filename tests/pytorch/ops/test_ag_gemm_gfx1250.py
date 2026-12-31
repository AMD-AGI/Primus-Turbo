###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 tensor-parallel all-gather + GEMM (``fused_collective_gemm.gfx1250``) against an fp32
reference.

Every rank rebuilds all ranks' rows from fixed seeds, fresh ones on every call, so a row read from a
bank before its producer wrote it this call (a stale row of the call two before) fails. Before the
poisoned calls both banks are filled with bf16 NaN. Outputs start as NaN, so an element the kernel
does not write fails.

The pytest entry launches this file under torchrun for every world size the node has GPUs for:

    pytest tests/pytorch/ops/test_ag_gemm_gfx1250.py
    torchrun --nproc_per_node 4 tests/pytorch/ops/test_ag_gemm_gfx1250.py [--quick]
"""

import argparse
import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.utils import is_gfx1250


def _randn(*shape, seed, scale=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=gen).mul_(scale).bfloat16()


def _close(out, ref, failures, tag):
    from tests.pytorch.test_utils import get_tolerances

    tol = get_tolerances(torch.bfloat16)
    diff = (out.float() - ref).abs()
    excess = diff - tol["atol"] - tol["rtol"] * ref.abs()
    if not torch.isfinite(out).all() or (excess > 0).any():
        i = excess.nan_to_num(float("inf")).argmax().item()
        failures.append(
            f"{tag}: max abs err {diff.max().item():.4g}, {(~(excess <= 0)).sum().item()} elements out of "
            f"tolerance, worst got {out.flatten()[i].item():.5g} expected {ref.flatten()[i].item():.5g}"
        )


def _poison_banks(group):
    from primus_turbo.flydsl.fused_collective_gemm.workspace import (
        _WORKSPACES,
        FLAG_BYTES,
    )

    torch.cuda.synchronize()
    dist.barrier(group=group)
    for ws in _WORKSPACES.values():
        banks = ws.symm_mem.get_buffer(ws.rank, (ws.bank_bytes,), torch.int16, storage_offset=FLAG_BYTES // 2)
        banks.fill_(0x7FC0)
    torch.cuda.synchronize()
    dist.barrier(group=group)


def _op(name):
    from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import ag_gemm_kernel

    return getattr(ag_gemm_kernel, f"ag_gemm_{name}")


def check_ag_gemm(group, failures, op, M, N, K, repeats=3, poison=False, seed=0, **kw):
    n, rank = group.size(), group.rank()
    tag = f"{op} M={M} N={N} K={K} {kw}{' poison' if poison else ''}"
    b = _randn(N, K, seed=seed * 7919 + 1, scale=K**-0.5)
    for it in range(repeats):
        rows = [_randn(M, K, seed=seed * 7919 + 100 * it + 10 + r) for r in range(n)]
        if poison:
            _poison_banks(group)
        out = torch.full((n * M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
        _op(op)(rows[rank], b, group, out=out, **kw)
        torch.cuda.synchronize()
        _close(out, torch.cat(rows).float() @ b.float().t(), failures, f"{tag} call {it}")


def check_back_to_back(group, failures, op, **kw):
    """Many calls without a host sync: both banks in flight."""
    M, N, K = 1024, 1024, 1024
    b = _randn(N, K, seed=5, scale=K**-0.5)
    n, rank = group.size(), group.rank()
    calls = [[_randn(M, K, seed=1000 + 10 * it + r) for r in range(n)] for it in range(8)]
    outs = [_op(op)(rows[rank], b, group, **kw) for rows in calls]
    torch.cuda.synchronize()
    for it, (rows, out) in enumerate(zip(calls, outs)):
        _close(out, torch.cat(rows).float() @ b.float().t(), failures, f"{op} {kw} back-to-back call {it}")


def run_suite(quick):
    group = dist.group.WORLD
    failures = []

    def check(op, **kw):
        check_ag_gemm(group, failures, op, **kw)

    # N not a multiple of tile_n; K with 64-wide k-tiles; one, two and eight chunks per peer
    check("sdma", M=1024, N=1000, K=1024)
    check("sdma", M=512, N=768, K=576, chunks=2)
    check("sdma", M=2048, N=512, K=2048, chunks=8)
    check("sdma", M=1024, N=2048, K=1024, chunks=1)
    # the first m-blocks pushed by compute units, the rest by the copy engines
    check("sdma", M=1024, N=1000, K=1024, head=1, chunks=3)
    check("sdma", M=2048, N=512, K=2048, head=4, chunks=2, num_push=5)
    check("sdma", M=512, N=768, K=576, head=1, chunks=1, split=2, seg_swizzle=0)
    # more pushing workgroups than pieces, one, and a count that does not divide the pieces; pieces in
    # parts (K=576: 1152 B rows, k-tiles of 64, so a smaller arena to push through)
    check("cu", M=1024, N=1000, K=1024)
    check("cu", M=512, N=768, K=576, num_push=1)
    check("cu", M=2048, N=512, K=2048, num_push=5)
    check("cu", M=1024, N=1000, K=1024, split=1, num_push=32)
    check("cu", M=512, N=768, K=576, split=4, num_push=5)
    if not quick:
        for op in ("sdma", "cu"):
            # the workspace regrows between shapes; a large call; banks poisoned before every call
            check(op, M=4096, N=4096, K=4096, repeats=2)
            check(op, M=1024, N=1536, K=2048, poison=True, repeats=4)
        check("sdma", M=2048, N=3072, K=1024, chunks=8, poison=True, repeats=4)
        check("cu", M=2048, N=3072, K=1024, num_push=7, poison=True, repeats=4)
        check("cu", M=2048, N=3072, K=1024, split=8, num_push=100, poison=True, repeats=4)
        check("sdma", M=2048, N=3072, K=1024, head=2, chunks=2, split=8, num_push=7, poison=True, repeats=4)
        check("sdma", M=4096, N=4096, K=4096, head=4, chunks=2, repeats=2)
        for op in ("sdma", "cu"):
            check_back_to_back(group, failures, op)
        check_back_to_back(group, failures, "sdma", head=1, chunks=1)

    gathered = [None] * group.size()
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print(
            "\n".join(all_failures)
            if all_failures
            else f"ag_gemm gfx1250: all cases passed (n={group.size()})"
        )
    return not any(gathered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    ok = run_suite(args.quick)
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL (it does with RCCL alone, 2 in 6 runs);
    # skip the teardown so the exit code is the suite's
    os._exit(0 if ok else 1)


@pytest.mark.multigpu
@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()),
    reason="the gfx1250 fused collective GEMM kernels need gfx1250",
)
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_ag_gemm_gfx1250(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={world_size}",
        __file__,
    ]
    # the host-issued copies of ag_gemm_sdma run on ROCr's own SDMA queues
    env = {**os.environ, "PYTHONPATH": repo_root, "HSA_ENABLE_SDMA": "1"}
    result = subprocess.run(cmd, cwd=repo_root, env=env, timeout=1800)
    assert result.returncode == 0


if __name__ == "__main__":
    main()
