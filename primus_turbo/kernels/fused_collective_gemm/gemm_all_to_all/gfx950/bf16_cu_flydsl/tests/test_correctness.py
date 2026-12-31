###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm_all_to_all/gfx950/bf16_cu_flydsl on 2, 3 and 4 ranks against a reference built from
``torch.distributed.all_gather_into_tensor`` and an fp32 ``torch.matmul``; the context's life (several calls, a bank
regrowth, two contexts interleaved, release); the refusals of ``run`` against ``supports``.

    pytest --import-mode=importlib primus_turbo/kernels/fused_collective_gemm/gemm_all_to_all/gfx950/bf16_cu_flydsl/tests
    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/gemm_all_to_all/gfx950/bf16_cu_flydsl/tests/test_correctness.py

The pytest entry launches torchrun for every rank count the visible GPUs allow (2 to 4). Needs gfx950 GPUs,
torch and flydsl; skipped with the reason otherwise.
"""

import os
import subprocess
import sys

import pytest

KERNEL = "gemm_all_to_all/gfx950/bf16_cu_flydsl"
SHAPES = [  # (m, n, k) per rank
    (1, 64, 128),  # the low ends of the claimed range
    (300, 320, 1024),  # m not a multiple of a tile, n of 128-column pieces; the last column tile 128, 192 or 256 wide
    (129, 128, 192),
    (512, 1024, 1024),  # QKV-like: 32 heads of 128 over the ranks
    (2048, 1536, 5120),
    (16384, 8192, 8192),  # the high ends of the claimed range
]
REFUSED = [  # (m, n, k): outside the claims, ValueError and supports False
    (512, 1024, 64),  # k below 128: one K step
    (512, 1024, 96),  # k not a multiple of 64
    (512, 1000, 128),  # n not a multiple of 64
    (512, 8256, 128),  # n above the range
    (16385, 256, 128),  # m above the range
    (64, 256, 8256),  # k above the range
]


def _randn(*shape, seed, scale=1.0):
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _reference(a, b, group):
    """``all_to_all(a @ b.T)`` in fp32: every rank's rows times this rank's column block of ``b``, rank-major."""
    import torch
    import torch.distributed as dist

    R, rank = group.size(), group.rank()
    a_all = torch.empty(R * a.shape[0], a.shape[1], dtype=a.dtype, device=a.device)
    dist.all_gather_into_tensor(a_all, a, group=group)
    n = b.shape[0] // R
    return a_all.float() @ b[rank * n : (rank + 1) * n].float().t()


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
    from primus_turbo.kernels.fused_collective_gemm.gemm_all_to_all.gfx950.bf16_cu_flydsl.src import entry

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    cell = kernels._cell.by_id(KERNEL)
    accepts = kernels._build.supports(cell)
    failures = []

    def call(ctx, m, n, k, seed):
        a = _randn(m, k, seed=seed + rank)
        b = _randn(R * n, k, seed=seed + 99, scale=0.02)
        out = torch.full((R * m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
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
        call(other, 300, 320, 1024, 50 + it)
        call(ctx, 512, 1024, 1024, 70 + it)
    other.release()
    # refusals: ValueError from run, False from supports, nothing launched
    a = _randn(64, 128, seed=1)
    # a last column tile of 64 columns (ranks * n % 256 == 64): main's tile writes it wrong
    for m, n, k in REFUSED + ([(300, 192, 1024), (64, 448, 128)] if R == 3 else []):
        assert not accepts({"m": m, "n": n, "k": k, "ranks": R, "contiguous": True}), (m, n, k)
        x = torch.empty(m, k, dtype=torch.bfloat16, device="cuda")
        w = torch.empty(R * n, k, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(R * m, n, dtype=torch.bfloat16, device="cuda")
        with pytest.raises(ValueError):
            entry.run(ctx, x, w, out)
    b = _randn(R * 256, 128, seed=2)
    for bad in (
        (a.float(), b, torch.empty(R * 64, 256, device="cuda")),  # not bf16
        (a[:, ::2], b[:, ::2], torch.empty(R * 64, 256, dtype=torch.bfloat16, device="cuda")),  # not contiguous
        (a, b, torch.empty(R * 64, 255, dtype=torch.bfloat16, device="cuda")),  # out of the wrong shape
        (a, b[:, :64], torch.empty(R * 64, 256, dtype=torch.bfloat16, device="cuda")),  # b of the wrong width
    ):
        with pytest.raises(ValueError):
            entry.run(ctx, *bad)
    ctx.release()
    with pytest.raises(ValueError):
        entry.run(ctx, a, b, torch.empty(R * 64, 256, dtype=torch.bfloat16, device="cuda"))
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
def test_gemm_all_to_all(ranks):
    pytest.importorskip("flydsl")
    if _gpus() < ranks:
        pytest.skip(f"needs {ranks} gfx950 GPUs")
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ranks}", os.path.abspath(__file__)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    errors = [line for line in (run.stdout + run.stderr).splitlines() if "Error" in line or "rank " in line]
    assert run.returncode == 0 and "all cases passed" in run.stdout, "\n".join(errors[-40:])


if __name__ == "__main__":
    sys.exit(0 if _worker() else 1)
