###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of all_to_all_gemm/gfx950/bf16_cu_flydsl on 2, 3 and 4 ranks against a reference built from
``torch.distributed.all_to_all_single`` and an fp32 ``torch.matmul``; the context's life (several calls, a bank
regrowth, two contexts interleaved, release); the refusals of ``run`` against ``supports``.

    pytest --import-mode=importlib primus_turbo/kernels/fused_collective_gemm/all_to_all_gemm/gfx950/bf16_cu_flydsl/tests
    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/all_to_all_gemm/gfx950/bf16_cu_flydsl/tests/test_correctness.py

The pytest entry launches torchrun for every rank count the visible GPUs allow (2 to 4). Needs gfx950 GPUs,
torch and flydsl; skipped with the reason otherwise.
"""

import os
import subprocess
import sys

import pytest

KERNEL = "all_to_all_gemm/gfx950/bf16_cu_flydsl"
SHAPES = [  # (m, n, k) per rank
    (1, 264, 64),  # the low ends of the claimed range
    (300, 776, 64),  # m and n not multiples of a tile
    (129, 264, 128),
    (512, 1024, 1024),  # o_proj, 32 heads of 128 over 4 ranks, hidden 1024
    (2048, 4096, 1024),
    (16384, 8192, 8192),  # the high ends of the claimed range
]
REFUSED = [  # (m, n, k): outside the claims, ValueError and supports False
    (512, 1024, 32),  # k below 64
    (512, 1024, 96),  # k not a multiple of 64
    (512, 1028, 128),  # n not a multiple of 8
    (512, 256, 64),  # one column of tiles (main's a2a_gemm fails on it)
    (512, 8200, 128),  # n above the range
    (16385, 256, 64),  # m above the range
    (64, 512, 8256),  # k above the range
]


def _randn(*shape, seed, scale=1.0):
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _reference(a, b, group):
    """``all_to_all(a) @ b.T`` in fp32: rank s's rows [rank * m, (rank + 1) * m) side by side as A's columns."""
    import torch
    import torch.distributed as dist

    R = group.size()
    recv = torch.empty_like(a)
    dist.all_to_all_single(recv, a, group=group)
    m, k = a.shape[0] // R, a.shape[1]
    A = recv.view(R, m, k).transpose(0, 1).reshape(m, R * k)
    return A.float() @ b.float().t()


def _close(out, ref):
    diff = (out.float() - ref).abs()
    bad = ~(diff <= 2e-2 + 2e-2 * ref.abs())
    return bool(torch_isfinite(out)) and not bool(bad.any()), diff.max().item()


def torch_isfinite(t):
    import torch

    return torch.isfinite(t.float()).all().item()


def _worker():
    import torch
    import torch.distributed as dist

    from primus_turbo import kernels
    from primus_turbo.kernels.fused_collective_gemm.all_to_all_gemm.gfx950.bf16_cu_flydsl.src import entry

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    cell = kernels._cell.by_id(KERNEL)
    accepts = kernels._build.supports(cell)
    failures = []

    def call(ctx, m, n, k, seed):
        a = _randn(R * m, k, seed=seed + rank)
        b = _randn(n, R * k, seed=seed + 99, scale=0.02)
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        entry.run(ctx, a, b, out)
        ok, err = _close(out, _reference(a, b, group))
        if not ok:
            failures.append(f"m={m} n={n} k={k} ranks={R}: max abs error {err:.4g}")

    ctx = entry.context(group)
    for i, (m, n, k) in enumerate(SHAPES):
        assert accepts({"m": m, "n": n, "k": k, "ranks": R, "contiguous": True})
        for it in range(2):  # the second call of a shape takes the other bank
            call(ctx, m, n, k, 1000 * i + 10 * it)
    # two contexts on one group, interleaved; the first one's banks are past their first size
    other = entry.context(group, bank_bytes=1 << 20)
    for it in range(3):
        call(other, 300, 776, 64, 50 + it)
        call(ctx, 512, 1024, 1024, 70 + it)
    other.release()
    # refusals: ValueError from run, False from supports, nothing launched
    a = _randn(R * 64, 128, seed=1)
    for m, n, k in REFUSED:
        assert not accepts({"m": m, "n": n, "k": k, "ranks": R, "contiguous": True}), (m, n, k)
        x = torch.empty(R * m, k, dtype=torch.bfloat16, device="cuda")
        w = torch.empty(n, R * k, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        with pytest.raises(ValueError):
            entry.run(ctx, x, w, out)
    b = _randn(256, R * 128, seed=2)
    for bad in (
        (a.float(), b, torch.empty(64, 256, device="cuda")),  # not bf16
        (a[:, ::2], b, torch.empty(64, 256, dtype=torch.bfloat16, device="cuda")),  # not contiguous
        (a, b, torch.empty(64, 255, dtype=torch.bfloat16, device="cuda")),  # out of the wrong shape
        (a, b[:, : R * 64], torch.empty(64, 256, dtype=torch.bfloat16, device="cuda")),  # b of the wrong width
    ):
        with pytest.raises(ValueError):
            entry.run(ctx, *bad)
    ctx.release()
    with pytest.raises(ValueError):
        entry.run(ctx, a, b, torch.empty(64, 256, dtype=torch.bfloat16, device="cuda"))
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
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        return 0
    return torch.cuda.device_count()


@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_all_to_all_gemm(ranks):
    pytest.importorskip("flydsl")
    if _gpus() < ranks:
        pytest.skip(f"needs {ranks} gfx950 GPUs")
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ranks}", os.path.abspath(__file__)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    errors = [line for line in (run.stdout + run.stderr).splitlines() if "Error" in line or "rank " in line]
    assert run.returncode == 0 and "all cases passed" in run.stdout, "\n".join(errors[-40:])


if __name__ == "__main__":
    sys.exit(0 if _worker() else 1)
