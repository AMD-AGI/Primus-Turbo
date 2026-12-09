###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 Zero* collective GEMMs (``fused_collective_gemm.gfx1250.zero_collective_gemm``), whose SDMA
pushes the GPU posts itself, against fp32 references with the checks of test_ag_gemm_gfx1250.py and
test_gemm_rs_gfx1250.py: fresh seeded rows on every call, NaN outputs, poisoned banks.

The pytest entry launches this file under torchrun for every world size the node has GPUs for, and
once with two ranks on GPU 0. Ranks sharing a GPU (``--share-gpu``, gloo for the host collectives)
only run shapes small enough that both ranks' launches are resident at once: a launch whose tiles
wait for a peer's pushes cannot hold every compute unit while the peer's poster waits for one.

    pytest tests/pytorch/ops/test_zero_collective_gemm_gfx1250.py
    torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_collective_gemm_gfx1250.py [--quick]
    torchrun --nproc_per_node 2 tests/pytorch/ops/test_zero_collective_gemm_gfx1250.py --share-gpu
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
from tests.pytorch.ops.test_ag_gemm_gfx1250 import _close, _poison_banks, _randn
from tests.pytorch.ops.test_gemm_rs_gfx1250 import _close_rs, _operands, _reference


def _ops():
    from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import zero_collective_gemm

    return zero_collective_gemm


def _ag_rows(n, M, K, seed):
    return [_randn(M, K, seed=seed + r) for r in range(n)]


def check_ag(group, failures, M, N, K, repeats=3, poison=False, seed=0, **kw):
    n, rank = group.size(), group.rank()
    tag = f"zero_ag_gemm M={M} N={N} K={K} {kw}{' poison' if poison else ''}"
    b = _randn(N, K, seed=seed * 7919 + 1, scale=K**-0.5)
    for it in range(repeats):
        rows = _ag_rows(n, M, K, seed * 7919 + 100 * it + 10)
        if poison:
            _poison_banks(group)
        out = torch.full((n * M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
        _ops().zero_ag_gemm(rows[rank], b, group, out=out, **kw)
        torch.cuda.synchronize()
        _close(out, torch.cat(rows).float() @ b.float().t(), failures, f"{tag} call {it}")


def check_rs(group, failures, M, N, K, repeats=3, poison=False, seed=0, **kw):
    n, rank = group.size(), group.rank()
    tag = f"zero_gemm_rs M={M} N={N} K={K} {kw}{' poison' if poison else ''}"
    for it in range(repeats):
        a, b = _operands(n, M, N, K, seed * 7919 + 100 * it + 10)
        if poison:
            _poison_banks(group)
        out = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
        _ops().zero_gemm_rs(a[rank], b[rank], group, out=out, **kw)
        torch.cuda.synchronize()
        _close_rs(out, *_reference(a, b, rank, M), failures, f"{tag} call {it}")


def check_back_to_back(group, failures, M=512, N=1024, K=1024, calls=8, sync_each=False, **kw):
    """AG and RS calls alternating: both banks in flight, each call's pushes gated on the previous
    call's copies in the same queues. ``sync_each`` (one GPU, two ranks) host-synchronizes between
    calls so one rank's spinning own-tiles cannot fill every CU before the peer's peer-tiles start."""
    n, rank = group.size(), group.rank()
    b = _randn(N, K, seed=5, scale=K**-0.5)
    work = []
    for it in range(calls):
        if it % 2 == 0:
            rows = _ag_rows(n, M, K, 1000 + 10 * it)
            work.append(("ag", rows, _ops().zero_ag_gemm(rows[rank], b, group, **kw)))
        else:
            a, bs = _operands(n, M, N, K, 1000 + 10 * it)
            work.append(("rs", (a, bs), _ops().zero_gemm_rs(a[rank], bs[rank], group, **kw)))
        if sync_each:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    for it, (op, operands, out) in enumerate(work):
        tag = f"back-to-back call {it} ({op}) {kw}"
        if op == "ag":
            _close(out, torch.cat(operands).float() @ b.float().t(), failures, tag)
        else:
            _close_rs(out, *_reference(*operands, rank, M), failures, tag)


def run_suite(quick, share_gpu):
    group = dist.group.WORLD
    failures = []

    def ag(**kw):
        check_ag(group, failures, **kw)

    def rs(**kw):
        check_rs(group, failures, **kw)

    # N not a multiple of tile_n; K with 64-wide k-tiles; one, two and eight chunks; one and three queues.
    # On one GPU the larger grids stay on the multi-GPU path: a launch whose own tiles spin on flags
    # can fill every CU before the peer's peer-tiles (which bump the copy counters) start.
    ag(M=1024, N=1000, K=1024)
    ag(M=512, N=768, K=576, chunks=2, num_queues=1)
    ag(M=1024, N=1000, K=1024, chunks=1, num_queues=3)
    rs(M=1024, N=1000, K=1024)
    rs(M=512, N=768, K=576, chunks=2, num_queues=1)
    rs(M=1024, N=1000, K=1024, chunks=1, num_queues=3)
    check_back_to_back(group, failures, sync_each=share_gpu)
    if not share_gpu:
        ag(M=2048, N=512, K=2048, chunks=8)
        rs(M=2048, N=512, K=2048, chunks=8)
        ag(M=1024, N=2048, K=1024, chunks=4)
        rs(M=1024, N=2048, K=1024, chunks=4)
    if not quick and not share_gpu:
        # the workspace regrows between shapes; large calls; banks poisoned before every call
        ag(M=4096, N=4096, K=4096, repeats=2)
        rs(M=4096, N=4096, K=2048, repeats=2)
        ag(M=1024, N=1536, K=2048, poison=True, repeats=4)
        rs(M=1024, N=1536, K=2048, poison=True, repeats=4)
        ag(M=2048, N=3072, K=1024, chunks=8, poison=True, repeats=4, num_queues=16)
        rs(M=2048, N=3072, K=1024, chunks=8, poison=True, repeats=4, num_queues=16)
        # default chunks: four 2048-row chunks; M = 3 m-blocks falls back to one chunk
        rs(M=8192, N=512, K=2048, repeats=2)
        rs(M=768, N=512, K=2048, repeats=2)
        check_back_to_back(group, failures, M=2048, N=2048, K=2048, calls=12, chunks=2)

    gathered = [None] * group.size()
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print(
            "\n".join(all_failures)
            if all_failures
            else f"zero collective gemm gfx1250: all cases passed (n={group.size()}{', one GPU' if share_gpu else ''})"
        )
    return not any(gathered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--share-gpu", action="store_true", help="every rank on GPU 0, gloo host collectives")
    args = parser.parse_args()
    # ROCr's own SDMA copies would share the engines with the user-mode queues
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    torch.cuda.set_device(0 if args.share_gpu else int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("gloo" if args.share_gpu else "nccl", timeout=timedelta(minutes=5))
    ok = run_suite(args.quick, args.share_gpu)
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL; skip the teardown so the exit code is
    # the suite's
    os._exit(0 if ok else 1)


def _torchrun(nproc, *extra):
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", __file__, *extra]
    env = {**os.environ, "PYTHONPATH": repo_root, "HSA_ENABLE_SDMA": "0"}
    return subprocess.run(cmd, cwd=repo_root, env=env, timeout=1800).returncode


_needs_zero = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()),
    reason="the Zero* collective GEMMs need gfx1250",
)


@_needs_zero
def test_zero_collective_gemm_gfx1250_one_gpu():
    assert _torchrun(2, "--share-gpu") == 0


@pytest.mark.multigpu
@_needs_zero
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_zero_collective_gemm_gfx1250(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size) == 0


if __name__ == "__main__":
    main()
