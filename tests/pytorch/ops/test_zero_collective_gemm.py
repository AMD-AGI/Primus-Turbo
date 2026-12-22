###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 / gfx950 Zero* collective GEMMs, whose SDMA pushes the GPU posts itself, against fp32 references
with the checks of tests/pytorch/ops/test_ag_gemm_gfx1250.py and test_gemm_rs_gfx1250.py: fresh seeded
rows on every call, NaN outputs, poisoned banks. ``--backend`` picks the GEMM: ``hip``
(``primus_turbo.pytorch.ops.zero_collective_gemm``), ``flydsl`` (``fused_collective_gemm.gfx1250.zero_collective_gemm``)
or ``mixed``, alternating the two call by call over their shared workspace and epochs (gfx950: ``hip``
only). The FlyDSL backend is Primus-Turbo's: its cases are Turbo integration cases, run only when
Primus-Turbo is installed.

The pytest entry launches this file under torchrun for every world size the node has GPUs for, and
with two ranks on GPU 0, once per backend. Ranks sharing a GPU (``--share-gpu``, gloo for the host
collectives) only run shapes small enough that both ranks' launches are resident at once: a launch
whose tiles wait for a peer's pushes cannot hold every compute unit while the peer's poster waits for
one.

    pytest tests/pytorch/ops/test_zero_collective_gemm.py
    torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_collective_gemm.py [--quick] [--backend hip]
    torchrun --nproc_per_node 2 tests/pytorch/ops/test_zero_collective_gemm.py --share-gpu
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import available as zero_collective_available

BACKENDS = ("hip", "flydsl", "mixed")
_BACKEND = "hip"
# bf16 tolerances of tests/pytorch/test_utils.get_tolerances
_RTOL = _ATOL = 1e-2


def _randn(*shape, seed, scale=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=gen).mul_(scale).bfloat16()


def _close(out, ref, failures, tag, slack=0.0):
    diff = (out.float() - ref).abs()
    excess = diff - _ATOL - _RTOL * ref.abs() - slack
    if not torch.isfinite(out).all() or (excess > 0).any():
        i = excess.nan_to_num(float("inf")).argmax().item()
        failures.append(
            f"{tag}: max abs err {diff.max().item():.4g}, {(~(excess <= 0)).sum().item()} elements out of "
            f"tolerance, worst got {out.flatten()[i].item():.5g} expected {ref.flatten()[i].item():.5g}"
        )


def _close_rs(out, ref, slack, failures, tag):
    _close(out, ref, failures, tag, slack)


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


def _ops(call=0):
    """The Zero* op module of the selected backend for the ``call``-th call of a case."""
    backend = _BACKEND if _BACKEND != "mixed" else ("hip", "flydsl")[call % 2]
    if backend == "hip":
        from primus_turbo.pytorch.ops import zero_collective_gemm as collective_gemm
    else:
        from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import zero_collective_gemm as collective_gemm
    return collective_gemm


def _poison_banks(group):
    """Both banks of every Zero* workspace (the backends share them) filled with bf16 NaN, then read
    back, so the poisoned lines also sit clean in this GPU's caches when the copies land."""
    from primus_turbo.pytorch.kernels.zero.workspace import _WORKSPACES

    torch.cuda.synchronize()
    dist.barrier(group=group)
    for ws in _WORKSPACES.values():
        banks = ws.banks().view(torch.int16)
        banks.fill_(0x7FC0)
        assert banks.eq(0x7FC0).all().item()
    torch.cuda.synchronize()
    dist.barrier(group=group)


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
        _ops(it).zero_ag_gemm(rows[rank], b, group, out=out, **kw)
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
        _ops(it).zero_gemm_rs(a[rank], b[rank], group, out=out, **kw)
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
        # mixed: each op on both backends, AG and RS alternating
        ops = _ops(it // 2)
        if it % 2 == 0:
            rows = _ag_rows(n, M, K, 1000 + 10 * it)
            work.append(("ag", rows, ops.zero_ag_gemm(rows[rank], b, group, **kw)))
        else:
            a, bs = _operands(n, M, N, K, 1000 + 10 * it)
            work.append(("rs", (a, bs), ops.zero_gemm_rs(a[rank], bs[rank], group, **kw)))
        if sync_each:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    for it, (op, operands, out) in enumerate(work):
        tag = f"back-to-back call {it} ({op}) {kw}"
        if op == "ag":
            _close(out, torch.cat(operands).float() @ b.float().t(), failures, tag)
        else:
            _close_rs(out, *_reference(*operands, rank, M), failures, tag)


def check_flag_alias(group, failures, op, rep=0, M=512, N=1024, K=1024):
    """Ranks out of step with the chunk count changing (three ranks or more). Rank 1 runs two calls
    ahead, pushes only, the second with two chunks after one, while rank 0 still waits in the first
    call for rank 2, which posts only once rank 0 has looked whether its GEMM finished. Were the
    flag of piece (src, c) at src * chunks + c, rank 1's flag (1, 0) of the two-chunk call would be
    rank 2's flag of the one-chunk call and release rank 0 before rank 2's rows are there."""
    n, rank = group.size(), group.rank()
    tag = f"flag alias {op} rep {rep}"
    store = dist.distributed_c10d._get_default_store()
    key = f"zero_flag_alias/{op}/{rep}"
    ops = _ops(rep)
    b = _randn(N, K, seed=7, scale=K**-0.5)
    rows = _ag_rows(n, M, K, 3000 + rep)
    a, bs = _operands(n, M, N, K, 4000 + rep)

    def call(chunks, parts):
        if op == "ag":
            return ops.zero_ag_gemm(rows[rank], b, group, chunks=chunks, parts=parts)
        return ops.zero_gemm_rs(a[rank], bs[rank], group, chunks=chunks, parts=parts)

    call(1, "all")
    _poison_banks(group)
    if rank == 0:
        out = call(1, "all")
        done = torch.cuda.Event()
        done.record()
        call(2, "comm")
        store.wait([f"{key}/ahead"])
        time.sleep(0.5)
        early = done.query()
        store.set(f"{key}/looked", "1")
        torch.cuda.synchronize()
        if early:
            failures.append(f"{tag}: the GEMM finished before rank 2 posted its pieces")
        # every rank's comm-only AG pushes its real rows; an RS peer's comm-only push sends an unwritten stage
        if op == "ag":
            _close(out, torch.cat(rows).float() @ b.float().t(), failures, tag)
    elif rank == 1:
        call(1, "comm")
        call(2, "comm")
        torch.cuda.synchronize()
        store.set(f"{key}/ahead", "1")
    else:
        if rank == 2:
            store.wait([f"{key}/looked"])
        call(1, "comm")
        call(2, "comm")
    torch.cuda.synchronize()
    dist.barrier(group=group)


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
    # back to two chunks after one: each chunk count's tile counters must still match their targets
    rs(M=512, N=768, K=576, chunks=2)
    check_back_to_back(group, failures, sync_each=share_gpu)
    if not share_gpu:
        ag(M=2048, N=512, K=2048, chunks=8)
        rs(M=2048, N=512, K=2048, chunks=8)
        ag(M=1024, N=2048, K=1024, chunks=4)
        rs(M=1024, N=2048, K=1024, chunks=4)
        if group.size() >= 3:
            for rep in range(2):
                check_flag_alias(group, failures, "ag", rep)
                check_flag_alias(group, failures, "rs", rep)
    if not quick and not share_gpu:
        # the workspace regrows between shapes; large calls; banks poisoned before every call
        ag(M=4096, N=4096, K=4096, repeats=2)
        rs(M=4096, N=4096, K=2048, repeats=2)
        ag(M=1024, N=1536, K=2048, poison=True, repeats=4)
        rs(M=1024, N=1536, K=2048, poison=True, repeats=4)
        ag(M=2048, N=3072, K=1024, chunks=8, poison=True, repeats=4, num_queues=5)
        rs(M=2048, N=3072, K=1024, chunks=8, poison=True, repeats=4, num_queues=5)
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
            else f"zero collective gemm gfx1250 ({_BACKEND}): all cases passed "
            f"(n={group.size()}{', one GPU' if share_gpu else ''})"
        )
    return not any(gathered)


def main():
    global _BACKEND
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--share-gpu", action="store_true", help="every rank on GPU 0, gloo host collectives")
    parser.add_argument("--backend", choices=BACKENDS, default="hip")
    args = parser.parse_args()
    _BACKEND = args.backend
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
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        "HSA_ENABLE_SDMA": "0",
    }
    return subprocess.run(cmd, cwd=repo_root, env=env, timeout=1800).returncode


_needs_zero = pytest.mark.skipif(
    not (torch.cuda.is_available() and (is_gfx1250() or is_gfx950()) and zero_collective_available()),
    reason="the Zero* collective GEMMs need a build with Zero and a gfx1250 or gfx950 GPU",
)
# the FlyDSL backend is gfx1250's and Primus-Turbo's
_HAS_FLYDSL = (
    torch.cuda.is_available() and is_gfx1250() and importlib.util.find_spec("primus_turbo") is not None
)
_BACKENDS_HERE = BACKENDS if _HAS_FLYDSL else ("hip",)

pytestmark = pytest.mark.gfx1250


@_needs_zero
@pytest.mark.parametrize("backend", _BACKENDS_HERE)
def test_zero_collective_gemm_one_gpu(backend):
    assert _torchrun(2, "--share-gpu", "--backend", backend) == 0


@pytest.mark.multigpu
@_needs_zero
@pytest.mark.parametrize("backend", _BACKENDS_HERE)
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_zero_collective_gemm(world_size, backend):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size, "--backend", backend) == 0


if __name__ == "__main__":
    main()
