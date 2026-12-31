###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of mla_latent_all_gather_gemm/gfx950/bf16_cu_flydsl on 2, 3 and 4 ranks against a reference built
from ``torch.distributed.all_gather_into_tensor`` and fp32 ``torch.matmul``; the gathered latents compared
exactly; the context's life (several calls, a bank regrowth, two contexts interleaved, release); the refusals of
``run`` against ``supports``.

    pytest --import-mode=importlib primus_turbo/kernels/fused_collective_gemm/mla_latent_all_gather_gemm/gfx950/bf16_cu_flydsl/tests
    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/mla_latent_all_gather_gemm/gfx950/bf16_cu_flydsl/tests/test_correctness.py

The pytest entry launches torchrun for every rank count the visible GPUs allow (2 to 4). Needs gfx950 GPUs,
torch and flydsl; skipped with the reason otherwise.
"""

import os
import subprocess
import sys

import pytest

KERNEL = "mla_latent_all_gather_gemm/gfx950/bf16_cu_flydsl"
FIELDS = ("t", "cq", "ckv", "heads", "dn", "dr", "dv")
DSV3, SMALL, NARROW = (1536, 512, 128, 64, 128), (256, 128, 128, 64, 128), (256, 128, 64, 32, 64)
CASES = [  # (t, (cq, ckv, dn, dr, dv), heads, save the gathered latents)
    (1, DSV3, 64, True),  # the low end of t
    (300, DSV3, 32, True),  # t not a multiple of a sub-tile or an m-tile
    (512, DSV3, 18, False),  # heads not a power of two
    (300, DSV3, 16, True),  # the low end of heads
    (16384, DSV3, 64, True),  # the high ends of t and heads
    (300, SMALL, 2, True),
    (2048, SMALL, 2, False),
    (1, NARROW, 4, True),
    (2048, NARROW, 4, True),
]
REFUSED = [  # (t, widths, heads): outside the claims, ValueError and supports False
    (300, DSV3, 15),  # odd heads: k_nope columns do not fill 256-wide tiles
    (300, DSV3, 66),  # heads above the range
    (16385, DSV3, 16),  # t above the range
    (2049, SMALL, 2),
    (300, (1600, 512, 128, 64, 128), 16),  # an untested latent width
    (300, (256, 128, 128, 16, 128), 2),  # an untested k_pe width
]


def _randn(*shape, seed, scale=1.0):
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _close(out, ref):
    import torch

    diff = (out.float() - ref).abs()
    ok = torch.isfinite(out.float()).all().item() and not (diff > 2e-2 + 2e-2 * ref.abs()).any().item()
    return ok, diff.max().item()


def _worker():
    import torch
    import torch.distributed as dist

    from primus_turbo import kernels
    from primus_turbo.kernels.fused_collective_gemm.mla_latent_all_gather_gemm.gfx950.bf16_cu_flydsl.src import (
        entry,
    )

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    accepts = kernels._build.supports(kernels._cell.by_id(KERNEL))
    failures = []

    def gather(x):
        out = torch.empty(R * x.shape[0], x.shape[1], dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x, group=group)
        return out

    def call(ctx, t, widths, heads, save, seed):
        cq, ckv, dn, dr, dv = widths
        nan = float("nan")
        xq, xkv = _randn(t, cq, seed=seed + rank), _randn(t, ckv + dr, seed=seed + 50 + rank)
        wq = _randn(heads * (dn + dr), cq, seed=seed + 90 + rank, scale=0.02)
        wkv = _randn(heads * (dn + dv), ckv, seed=seed + 130 + rank, scale=0.02)
        q, k = (torch.full((R * t, heads, dn + dr), nan, dtype=torch.bfloat16, device="cuda") for _ in range(2))
        v = torch.full((R * t, heads, dv), nan, dtype=torch.bfloat16, device="cuda")
        lq = torch.full((R * t, cq), nan, dtype=torch.bfloat16, device="cuda") if save else None
        lc = torch.full((R * t, ckv), nan, dtype=torch.bfloat16, device="cuda") if save else None
        entry.run(ctx, xq, xkv, wq, wkv, q, k, v, lq, lc, dn=dn, dr=dr, dv=dv)
        gq, gkv = gather(xq), gather(xkv)
        gc, gpe = gkv[:, :ckv], gkv[:, ckv:]
        wk, wv = wkv[: heads * dn].float(), wkv[heads * dn :].float()
        k_ref = torch.cat(
            ((gc.float() @ wk.t()).view(R * t, heads, dn), gpe.float()[:, None].expand(R * t, heads, dr)), dim=-1
        )
        tag = f"t={t} widths={widths} heads={heads} save={save} ranks={R}"
        for name, out, ref in (
            ("q", q, (gq.float() @ wq.float().t()).view(R * t, heads, dn + dr)),
            ("k", k, k_ref),
            ("v", v, (gc.float() @ wv.t()).view(R * t, heads, dv)),
        ):
            ok, err = _close(out, ref)
            if not ok:
                failures.append(f"{tag}: {name} max abs error {err:.4g}")
        if save and not (torch.equal(lq, gq) and torch.equal(lc, gc)):
            failures.append(f"{tag}: the gathered latents differ")

    def request(t, widths, heads):
        cq, ckv, dn, dr, dv = widths
        return dict(t=t, cq=cq, ckv=ckv, heads=heads, dn=dn, dr=dr, dv=dv, ranks=R, contiguous=True)

    ctx = entry.context(group)
    for i, (t, widths, heads, save) in enumerate(CASES):
        assert accepts(request(t, widths, heads)), (t, widths, heads)
        for it in range(2):  # the second call of a shape takes the other bank
            call(ctx, t, widths, heads, save, 1000 * i + 10 * it)
    other = entry.context(group, bank_bytes=1 << 20)
    for it in range(3):
        call(other, 300, SMALL, 2, True, 50 + it)
        call(ctx, 300, DSV3, 32, True, 70 + it)
    other.release()
    for t, widths, heads in REFUSED:
        assert not accepts(request(t, widths, heads)), (t, widths, heads)
        cq, ckv, dn, dr, dv = widths
        e = lambda *s: torch.empty(*s, dtype=torch.bfloat16, device="cuda")  # noqa: E731
        with pytest.raises(ValueError):
            entry.run(
                ctx, e(t, cq), e(t, ckv + dr), e(heads * (dn + dr), cq), e(heads * (dn + dv), ckv),
                e(R * t, heads, dn + dr), e(R * t, heads, dn + dr), e(R * t, heads, dv), dn=dn, dr=dr, dv=dv,
            )
    cq, ckv, dn, dr, dv = SMALL
    e = lambda *s: torch.empty(*s, dtype=torch.bfloat16, device="cuda")  # noqa: E731
    good = [e(64, cq), e(64, ckv + dr), e(2 * (dn + dr), cq), e(2 * (dn + dv), ckv)]
    good += [e(R * 64, 2, dn + dr), e(R * 64, 2, dn + dr), e(R * 64, 2, dv)]
    for i, bad in enumerate(
        (
            good[0].float(),  # not bf16
            e(64, 2 * cq)[:, ::2],  # not contiguous
            e(65, cq),  # rows that do not agree
        )
    ):
        with pytest.raises(ValueError):
            entry.run(ctx, bad, *good[1:], dn=dn, dr=dr, dv=dv)
    with pytest.raises(ValueError):  # lq without lc
        entry.run(ctx, *good, e(R * 64, cq), None, dn=dn, dr=dr, dv=dv)
    with pytest.raises(ValueError):  # an output over an input
        entry.run(ctx, *good[:4], good[4], good[4], good[6], dn=dn, dr=dr, dv=dv)
    ctx.release()
    with pytest.raises(ValueError):
        entry.run(ctx, *good, dn=dn, dr=dr, dv=dv)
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
def test_mla_latent_all_gather_gemm(ranks):
    pytest.importorskip("flydsl")
    if _gpus() < ranks:
        pytest.skip(f"needs {ranks} gfx950 GPUs")
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ranks}", os.path.abspath(__file__)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    errors = [line for line in (run.stdout + run.stderr).splitlines() if "Error" in line or "rank " in line]
    assert run.returncode == 0 and "all cases passed" in run.stdout, "\n".join(errors[-40:])


if __name__ == "__main__":
    sys.exit(0 if _worker() else 1)
