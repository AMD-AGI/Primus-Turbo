###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of mla_latent_gemm_reduce_scatter/gfx950/bf16_cu_flydsl on 2, 3 and 4 ranks against a reference
built from fp32 ``torch.matmul`` of the partials (rounded to bf16, as the kernel sends them) and
``torch.distributed.all_reduce``; the context's life (several calls, a bank regrowth, two contexts interleaved,
release); the refusals of ``run`` against ``supports``.

    pytest --import-mode=importlib primus_turbo/kernels/fused_collective_gemm/mla_latent_gemm_reduce_scatter/gfx950/bf16_cu_flydsl/tests
    torchrun --nproc_per_node 4 primus_turbo/kernels/fused_collective_gemm/mla_latent_gemm_reduce_scatter/gfx950/bf16_cu_flydsl/tests/test_correctness.py

The pytest entry launches torchrun for every rank count the visible GPUs allow (2 to 4). Needs gfx950 GPUs,
torch and flydsl; skipped with the reason otherwise.
"""

import os
import subprocess
import sys

import pytest

KERNEL = "mla_latent_gemm_reduce_scatter/gfx950/bf16_cu_flydsl"
DSV3, SMALL, NARROW = (1536, 512, 128, 64, 128), (256, 256, 128, 64, 128), (256, 256, 32, 32, 32)
CASES = [  # (t, (cq, ckv, dn, dr, dv), heads)
    (1, DSV3, 64),  # the low end of t
    (300, DSV3, 32),  # t not a multiple of a tile
    (512, DSV3, 17),  # odd heads
    (300, DSV3, 16),  # the low end of heads
    (16384, DSV3, 64),  # the high ends of t and heads
    (300, SMALL, 4),
    (2048, SMALL, 4),
    (1, NARROW, 8),
    (2048, NARROW, 8),
]
REFUSED = [  # (t, widths, heads): outside the claims, ValueError and supports False
    (300, DSV3, 15),  # heads below the range
    (300, DSV3, 65),  # heads above the range
    (16385, DSV3, 16),  # t above the range
    (2049, SMALL, 4),
    (300, (1792, 512, 128, 64, 128), 16),  # an untested latent width
    (300, (256, 256, 128, 64, 128), 8),  # untested heads of the small widths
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


def _weights(heads, cq, ckv, dn, dr, dv, seed):
    """This rank's ``Wq`` [heads * (dn + dr), cq], ``Wkv`` [heads, dn + dv, ckv] and the operands made of them:
    ``Wq^T``, ``B'^T`` (every head's ``Wk_nope`` over an identity block, as main's MLA op builds it) and ``Wv^T``."""
    import torch

    nk = heads * (dn + dr)
    wq = _randn(nk, cq, seed=seed, scale=nk**-0.5)
    wkv = _randn(heads, dn + dv, ckv, seed=seed + 1, scale=(heads * (dn + dv)) ** -0.5)
    wk_t = torch.zeros(ckv + dr, heads, dn + dr, dtype=torch.bfloat16, device="cuda")
    wk_t[:ckv, :, :dn] = wkv[:, :dn].permute(2, 0, 1)
    wk_t[ckv:, :, dn:] = torch.eye(dr, dtype=torch.bfloat16, device="cuda")[:, None, :]
    wv_t = wkv[:, dn:].permute(2, 0, 1).reshape(ckv, heads * dv).contiguous()
    return wq.t().contiguous(), wk_t.view(ckv + dr, nk), wv_t


def _worker():
    import torch
    import torch.distributed as dist

    from primus_turbo import kernels
    from primus_turbo.kernels.fused_collective_gemm.mla_latent_gemm_reduce_scatter.gfx950.bf16_cu_flydsl.src import (
        entry,
    )

    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    group = dist.group.WORLD
    accepts = kernels._build.supports(kernels._cell.by_id(KERNEL))
    failures = []

    def call(ctx, t, widths, heads, seed):
        cq, ckv, dn, dr, dv = widths
        nk = heads * (dn + dr)
        wq_t, wk_t, wv_t = _weights(heads, cq, ckv, dn, dr, dv, seed=seed + 7 * rank)
        gq = _randn(R * t, nk, seed=seed + 100 * rank + 1, scale=0.1)
        gk = _randn(R * t, nk, seed=seed + 100 * rank + 2, scale=0.1)
        gv = _randn(R * t, heads * dv, seed=seed + 100 * rank + 3, scale=0.1)
        dq = torch.full((t, cq), float("nan"), dtype=torch.bfloat16, device="cuda")
        dkv = torch.full((t, ckv + dr), float("nan"), dtype=torch.bfloat16, device="cuda")
        entry.run(ctx, gq, gk, gv, wq_t, wk_t, wv_t, dq, dkv, dn=dn, dr=dr, dv=dv)
        partial = torch.cat(
            (
                gq.float() @ wq_t.float().t(),
                gk.float() @ wk_t[:ckv].float().t() + gv.float() @ wv_t.float().t(),
                gk.view(R * t, heads, dn + dr)[..., dn:].float().sum(dim=1),
            ),
            dim=1,
        )
        partial = partial.bfloat16().float()
        dist.all_reduce(partial, group=group)
        mine = partial[rank * t : (rank + 1) * t]
        tag = f"t={t} widths={widths} heads={heads} ranks={R}"
        for name, out, ref in (("d_q_latent", dq, mine[:, :cq]), ("d_kv_latent", dkv, mine[:, cq:])):
            ok, err = _close(out, ref)
            if not ok:
                failures.append(f"{tag}: {name} max abs error {err:.4g}")

    def request(t, widths, heads):
        cq, ckv, dn, dr, dv = widths
        return dict(t=t, cq=cq, ckv=ckv, heads=heads, dn=dn, dr=dr, dv=dv, ranks=R, contiguous=True)

    ctx = entry.context(group)
    for i, (t, widths, heads) in enumerate(CASES):
        assert accepts(request(t, widths, heads)), (t, widths, heads)
        for it in range(2):  # the second call of a shape takes the other bank
            call(ctx, t, widths, heads, 1000 * i + 10 * it)
    other = entry.context(group, bank_bytes=1 << 20)
    for it in range(3):
        call(other, 300, SMALL, 4, 50 + it)
        call(ctx, 300, DSV3, 32, 70 + it)
    other.release()
    e = lambda *s: torch.empty(*s, dtype=torch.bfloat16, device="cuda")  # noqa: E731

    def operands(t, widths, heads):
        cq, ckv, dn, dr, dv = widths
        nk = heads * (dn + dr)
        return [e(R * t, nk), e(R * t, nk), e(R * t, heads * dv), e(cq, nk), e(ckv + dr, nk), e(ckv, heads * dv)] + [
            e(t, cq),
            e(t, ckv + dr),
        ]

    for t, widths, heads in REFUSED:
        assert not accepts(request(t, widths, heads)), (t, widths, heads)
        cq, ckv, dn, dr, dv = widths
        with pytest.raises(ValueError):
            entry.run(ctx, *operands(t, widths, heads), dn=dn, dr=dr, dv=dv)
    cq, ckv, dn, dr, dv = SMALL
    good = operands(64, SMALL, 4)
    for i, bad in ((0, good[0].float()), (2, e(R * 64, 2 * 4 * dv)[:, ::2]), (6, e(65, cq))):
        args = list(good)
        args[i] = bad
        with pytest.raises(ValueError):  # not bf16, not contiguous, rows that do not agree
            entry.run(ctx, *args, dn=dn, dr=dr, dv=dv)
    with pytest.raises(ValueError):  # an output over an input
        entry.run(ctx, *good[:7], good[0].view(-1)[: 64 * (ckv + dr)].view(64, ckv + dr), dn=dn, dr=dr, dv=dv)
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
def test_mla_latent_gemm_reduce_scatter(ranks):
    pytest.importorskip("flydsl")
    if _gpus() < ranks:
        pytest.skip(f"needs {ranks} gfx950 GPUs")
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ranks}", os.path.abspath(__file__)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    errors = [line for line in (run.stdout + run.stderr).splitlines() if "Error" in line or "rank " in line]
    assert run.returncode == 0 and "all cases passed" in run.stdout, "\n".join(errors[-40:])


if __name__ == "__main__":
    sys.exit(0 if _worker() else 1)
