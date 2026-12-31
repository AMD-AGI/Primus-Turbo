###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl on 2 to 4 ranks against a reference built from ``torch.distributed.all_gather_into_tensor`` and an fp32
``torch.matmul``; the context's life (several calls, two contexts interleaved, release); the refusals of ``run``
against ``supports``. The shapes are those of main's tests of the kernel.

    pytest --import-mode=importlib primus_turbo/kernels/fused_collective_gemm/all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl/tests

Needs gfx1250 GPUs (MI455X), torch and flydsl; skipped with the reason otherwise. Not run in the migration of this
Cell (no gfx1250 node was reachable).
"""

import os
import subprocess
import sys

import pytest

KERNEL = "all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl"
SHAPES = [(512, 768, 576), (1024, 1000, 1024), (2048, 512, 2048), (4096, 4096, 4096)]  # (m, n, k) per rank
REFUSED = [(511, 768, 576), (512, 768, 520), (512, 4104, 576), (8192, 768, 576)]


def _randn(*shape, seed, scale=1.0):
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _worker():
    import torch
    import torch.distributed as dist

    from primus_turbo import kernels
    from primus_turbo.kernels.fused_collective_gemm.all_gather_gemm.gfx1250.bf16_nt_sdma_flydsl.src import (
        entry,
    )

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    accepts = kernels._build.supports(kernels._cell.by_id(KERNEL))
    failures = []

    def call(ctx, m, n, k, seed):
        a = _randn(m, k, seed=seed + rank)
        b = _randn(n, k, seed=seed + 99, scale=0.02)
        out = torch.full((R * m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        entry.run(ctx, a, b, out)
        g = torch.empty(R * m, k, dtype=a.dtype, device=a.device)
        dist.all_gather_into_tensor(g, a, group=group)
        ref = g.float() @ b.float().t()
        diff = (out.float() - ref).abs()
        if not torch.isfinite(out.float()).all() or (diff > 2e-2 + 2e-2 * ref.abs()).any():
            failures.append(f"m={m} n={n} k={k} ranks={R}: max abs error {diff.max().item():.4g}")

    ctx = entry.context(group)
    for i, (m, n, k) in enumerate(SHAPES):
        assert accepts({"m": m, "n": n, "k": k, "ranks": R, "contiguous": True})
        for it in range(3):
            call(ctx, m, n, k, 1000 * i + 10 * it)
    other = entry.context(group)
    for it in range(3):
        call(other, *SHAPES[0], 50 + it)
        call(ctx, *SHAPES[1], 70 + it)
    other.release()
    for m, n, k in REFUSED:
        assert not accepts({"m": m, "n": n, "k": k, "ranks": R, "contiguous": True}), (m, n, k)
        with pytest.raises(ValueError):
            entry.run(ctx, torch.empty(m, k, dtype=torch.bfloat16, device="cuda"), torch.empty(n, k, dtype=torch.bfloat16, device="cuda"), torch.empty(R * m, n, dtype=torch.bfloat16, device="cuda"))
    ctx.release()
    with pytest.raises(ValueError):
        m, n, k = SHAPES[0]
        entry.run(ctx, torch.empty(m, k, dtype=torch.bfloat16, device="cuda"), torch.empty(n, k, dtype=torch.bfloat16, device="cuda"), torch.empty(R * m, n, dtype=torch.bfloat16, device="cuda"))
    torch.cuda.synchronize()
    gathered = [None] * R
    dist.all_gather_object(gathered, failures, group=group)
    if rank == 0:
        lines = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print("\n".join(lines) if lines else f"{KERNEL}: all cases passed on {R} ranks")
    dist.destroy_process_group()
    return not any(gathered)


def _gpus():
    import torch

    if not torch.cuda.is_available():
        return 0
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1250":
        return 0
    return torch.cuda.device_count()


@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_all_gather_gemm(ranks):
    pytest.importorskip("flydsl")
    if _gpus() < ranks:
        pytest.skip(f"needs {ranks} gfx1250 GPUs")
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ranks}", os.path.abspath(__file__)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    errors = [line for line in (run.stdout + run.stderr).splitlines() if "Error" in line or "rank " in line]
    assert run.returncode == 0 and "all cases passed" in run.stdout, "\n".join(errors[-40:])


if __name__ == "__main__":
    sys.exit(0 if _worker() else 1)
