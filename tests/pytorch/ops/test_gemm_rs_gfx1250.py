###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 GEMM + reduce-scatter (``fused_collective_gemm.gfx1250``) against an fp32 reference.

Every rank rebuilds all ranks' operands from fixed seeds, fresh ones on every call, so a partial read
from a bank before its producer wrote it this call (a stale one of the call two before) fails. The
op (like RCCL) reduces bf16 partials, so the tolerance allows one bf16 ulp of every partial on top of
the bf16 one. Before the poisoned calls both banks are filled with bf16 NaN. Outputs start as NaN, so an
element the kernel does not write fails.

The pytest entry launches this file under torchrun for every world size the node has GPUs for:

    pytest tests/pytorch/ops/test_gemm_rs_gfx1250.py
    torchrun --nproc_per_node 4 tests/pytorch/ops/test_gemm_rs_gfx1250.py [--quick]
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
from tests.pytorch.ops.test_ag_gemm_gfx1250 import _poison_banks, _randn
from tests.pytorch.test_utils import get_tolerances


def _op(name):
    from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import gemm_rs_kernel

    return getattr(gemm_rs_kernel, f"gemm_rs_{name}")


def _operands(n, M, N, K, seed):
    a = [_randn(n * M, K, seed=seed + 2 * r) for r in range(n)]
    b = [_randn(N, K, seed=seed + 2 * r + 1, scale=K**-0.5) for r in range(n)]
    return a, b


def _reference(a, b, rank, M):
    """The fp32 sum of the ranks' partials and its slack: one bf16 ulp per partial, as each is rounded
    to bf16 from an fp32 accumulation whose order differs from the reference's."""
    rows = slice(rank * M, (rank + 1) * M)
    parts = [ar[rows].float() @ br.float().t() for ar, br in zip(a, b)]
    slack = sum(torch.ldexp(torch.ones_like(p), torch.frexp(p).exponent - 8) for p in parts)
    return sum(parts), slack


def _close_rs(out, ref, slack, failures, tag):
    tol = get_tolerances(torch.bfloat16)
    diff = (out.float() - ref).abs()
    excess = diff - tol["atol"] - tol["rtol"] * ref.abs() - slack
    if not torch.isfinite(out).all() or (excess > 0).any():
        i = excess.nan_to_num(float("inf")).argmax().item()
        failures.append(
            f"{tag}: max abs err {diff.max().item():.4g}, {(~(excess <= 0)).sum().item()} elements out of "
            f"tolerance, worst got {out.flatten()[i].item():.5g} expected {ref.flatten()[i].item():.5g}"
        )


def check_gemm_rs(group, failures, op, M, N, K, repeats=3, poison=False, seed=0, **kw):
    n, rank = group.size(), group.rank()
    tag = f"{op} M={M} N={N} K={K} {kw}{' poison' if poison else ''}"
    for it in range(repeats):
        a, b = _operands(n, M, N, K, seed * 7919 + 100 * it + 10)
        if poison:
            _poison_banks(group)
        out = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
        _op(op)(a[rank], b[rank], group, out=out, **kw)
        torch.cuda.synchronize()
        _close_rs(out, *_reference(a, b, rank, M), failures, f"{tag} call {it}")


def check_back_to_back(group, failures, op):
    """Many calls without a host sync: both banks in flight."""
    M, N, K = 512, 1024, 1024
    n, rank = group.size(), group.rank()
    calls = [_operands(n, M, N, K, 1000 + 10 * it) for it in range(8)]
    outs = [_op(op)(a[rank], b[rank], group) for a, b in calls]
    torch.cuda.synchronize()
    for it, ((a, b), out) in enumerate(zip(calls, outs)):
        _close_rs(out, *_reference(a, b, rank, M), failures, f"{op} back-to-back call {it}")


def run_suite(quick):
    group = dist.group.WORLD
    failures = []

    def check(op, **kw):
        check_gemm_rs(group, failures, op, **kw)

    # N not a multiple of tile_n; K with 64-wide k-tiles; one, two and eight chunks
    check("sdma", M=1024, N=1000, K=1024)
    check("sdma", M=512, N=768, K=576, chunks=2)
    check("sdma", M=2048, N=512, K=2048, chunks=8)
    check("sdma", M=1024, N=2048, K=1024, chunks=1)
    check("cu", M=1024, N=1000, K=1024)
    check("cu", M=512, N=768, K=576)
    check("cu", M=2048, N=512, K=2048)
    if not quick:
        for op in ("sdma", "cu"):
            # the workspace regrows between shapes; a large call; banks poisoned before every call
            check(op, M=4096, N=4096, K=2048, repeats=2)
            check(op, M=1024, N=1536, K=2048, poison=True, repeats=4)
        check("sdma", M=2048, N=3072, K=1024, chunks=8, poison=True, repeats=4)
        # default chunks: four 2048-row chunks; M = 3 m-blocks falls back to one chunk
        check("sdma", M=8192, N=512, K=2048, repeats=2)
        check("sdma", M=768, N=512, K=2048, repeats=2)
        for op in ("sdma", "cu"):
            check_back_to_back(group, failures, op)

    gathered = [None] * group.size()
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print(
            "\n".join(all_failures)
            if all_failures
            else f"gemm_rs gfx1250: all cases passed (n={group.size()})"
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
def test_gemm_rs_gfx1250(world_size):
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
    result = subprocess.run(cmd, cwd=repo_root, env={**os.environ, "PYTHONPATH": repo_root}, timeout=1800)
    assert result.returncode == 0


if __name__ == "__main__":
    main()
