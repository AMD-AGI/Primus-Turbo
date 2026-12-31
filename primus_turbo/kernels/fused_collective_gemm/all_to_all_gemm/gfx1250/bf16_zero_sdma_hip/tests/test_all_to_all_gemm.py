###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of all_to_all_gemm/gfx1250/bf16_zero_sdma_hip on 2 and 4 GPUs against torch.distributed.all_to_all_single + torch.matmul (fp32),
with production's checks (tests/pytorch/ops/test_zero_collective_gemm.py at cacd0a7a): fresh seeded rows on every
call, NaN outputs, poisoned banks; the range bounds, shapes that are not tile multiples, the context's lifecycle and
the calls it refuses.

    HSA_ENABLE_SDMA=0 python -m primus_turbo.kernels test all_to_all_gemm/gfx1250/bf16_zero_sdma_hip     # launches torchrun itself
    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 <this file> [--quick]

Needs gfx950 GPUs (2 or 4 visible) and the Cell's build; skipped with the reason otherwise.
"""

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

KERNEL = "all_to_all_gemm/gfx1250/bf16_zero_sdma_hip"
ARCH = "gfx1250"
RTOL = ATOL = 1e-2  # production's bf16 tolerances (tests/pytorch/test_utils.get_tolerances)


def _gpus():
    if not torch.cuda.is_available():
        return 0, None
    return torch.cuda.device_count(), torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


@pytest.mark.parametrize("ranks", [2, 4])
def test_on_ranks(ranks):
    count, arch = _gpus()
    if arch != ARCH:
        pytest.skip(f"needs {ARCH} GPUs, not {arch}")
    if count < ranks:
        pytest.skip(f"needs {ranks} visible GPUs, has {count}")
    env = dict(os.environ, HSA_ENABLE_SDMA="0")  # envs: allow
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ranks}"]
    cmd += [os.path.abspath(__file__)]
    run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    tail = (run.stdout + run.stderr)[-6000:]
    assert run.returncode == 0 and "ALL PASSED" in run.stdout, tail


# ---- the cases, run on every rank under torchrun ----


def _randn(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=g).mul_(scale).bfloat16()


def _close(out, ref, failures, tag):
    diff = (out.float() - ref).abs()
    excess = diff - ATOL - RTOL * ref.abs()
    if not torch.isfinite(out).all() or (excess > 0).any():
        failures.append(
            f"{tag}: max abs err {diff.max().item():.4g}, {(~(excess <= 0)).sum().item()} out of tolerance"
        )


def _poison(ctx):
    """Both banks of the context's workspace filled with bf16 NaN (production's _poison_banks)."""
    import torch.distributed as dist

    torch.cuda.synchronize()
    dist.barrier(group=ctx.group)
    if ctx._workspace is not None:
        banks = ctx._workspace.banks().view(torch.int16)
        banks.fill_(0x7FC0)
    torch.cuda.synchronize()
    dist.barrier(group=ctx.group)


def check(run, ctx, failures, m, n, k, repeats=3, poison=False, seed=0, **kw):
    """Against all_to_all_single of a's row blocks, the received blocks side by side as A, then A @ b.T in fp32."""
    import torch.distributed as dist

    group = ctx.group
    R, rank = group.size(), group.rank()
    tag = f"m={m} n={n} k={k} {kw}{' poison' if poison else ''} R={R}"
    b = _randn(n, R * k, seed=seed * 7919 + 1, scale=(R * k) ** -0.5)
    for it in range(repeats):
        a = _randn(R * m, k, seed=seed * 7919 + 100 * it + 10 + rank)
        if poison:
            _poison(ctx)
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        run(ctx, a, b, out, **kw)
        recv = torch.empty_like(a)
        dist.all_to_all_single(recv, a, group=group)
        A = recv.view(R, m, k).permute(1, 0, 2).reshape(m, R * k)
        torch.cuda.synchronize()
        _close(out, A.float() @ b.float().t(), failures, f"{tag} call {it}")


def refusals(run, ctx, failures):
    R = ctx.group.size()
    a, b = _randn(R * 512, 64, seed=1), _randn(256, R * 64, seed=2)
    out = torch.zeros(512, 256, dtype=torch.bfloat16, device="cuda")
    cases = {
        "m not a multiple of 256": (_randn(R * 128, 64, seed=3), b, out[:128], {}),
        "chunks above the row blocks": (a, b, out, {"chunks": 3}),
        "rows of a not a multiple of the ranks": (_randn(R * 512 + 1, 64, seed=3), b, out, {}),
        "an odd n": (
            a,
            _randn(255, R * 64, seed=4),
            torch.zeros(512, 255, dtype=torch.bfloat16, device="cuda"),
            {},
        ),
        "k not a multiple of 64": (_randn(R * 512, 32, seed=5), _randn(256, R * 32, seed=6), out, {}),
        "chunks 0": (a, b, out, {"chunks": 0}),
        "fp16 operands": (a.half(), b.half(), out.half(), {}),
        "an out of another shape": (a, b, out[:, :128], {}),
        "an out that is not contiguous": (
            a,
            b,
            torch.zeros(256, 512, dtype=torch.bfloat16, device="cuda").t(),
            {},
        ),
        "an out on the CPU": (a, b, out.cpu(), {}),
        "columns of b that do not agree": (a, _randn(256, R * 128, seed=7), out, {}),
    }
    for what, (x, y, o, kw) in cases.items():
        try:
            run(ctx, x, y, o, **kw)
            failures.append(f"accepted {what}")
        except ValueError:
            pass
    torch.cuda.synchronize()


def suite(quick):
    import torch.distributed as dist

    from primus_turbo import kernels

    context, run = kernels.entry(KERNEL, "context"), kernels.entry(KERNEL, "run")
    group = dist.group.WORLD
    failures = []
    ctx = context(group)
    # n not a multiple of the 256-wide tile; production's default chunks (staggered where it pays), one, two,
    # three (uneven: 4 row blocks in 3 pieces) and eight
    check(run, ctx, failures, 1024, 1000, 1024)
    check(run, ctx, failures, 512, 768, 576)
    check(run, ctx, failures, 1024, 1000, 1024, chunks=1)
    check(run, ctx, failures, 1024, 1000, 512, chunks=3)
    check(run, ctx, failures, 2048, 512, 2048, chunks=8, poison=True)
    check(run, ctx, failures, 1024, 1024, 128)  # small n * k: production staggers above two ranks
    # the bounds of the claim: m 256 .. 8192, n 2 .. 16384, k 64 .. 4096 (per rank)
    check(run, ctx, failures, 256, 2, 64, repeats=2)
    check(run, ctx, failures, 256, 16384, 64, repeats=1)
    check(run, ctx, failures, 256, 2, 4096, repeats=1)
    if not quick:
        check(run, ctx, failures, 8192, 16384, 4096, repeats=1)
        check(run, ctx, failures, 8192, 2, 64, repeats=1)
        # production's benchmark operands: Llama-3.1 8B Ulysses o_proj over 32768 tokens on 4 ranks
        check(
            run,
            ctx,
            failures,
            32768 // ctx.group.size(),
            4096,
            4096 // ctx.group.size(),
            repeats=1,
            poison=True,
        )
    # back to a small shape on the grown heap
    check(run, ctx, failures, 512, 768, 576, poison=True)
    refusals(run, ctx, failures)
    # a second context of the group beside the first, the calls alternating, then both released
    other = context(group, num_queues=3)
    check(run, other, failures, 1024, 1000, 1024, repeats=1)
    check(run, ctx, failures, 1024, 1000, 1024, repeats=1)
    check(run, other, failures, 512, 768, 576, repeats=1, poison=True)
    other.release()
    ctx.release()
    try:
        run(
            ctx,
            *(
                _randn(ctx.group.size() * 512, 64, seed=1),
                _randn(256, ctx.group.size() * 64, seed=2),
                torch.zeros(512, 256, dtype=torch.bfloat16, device="cuda"),
            ),
        )
        failures.append("a released context took a call")
    except ValueError:
        pass
    # a new context after the release
    ctx = context(group)
    check(run, ctx, failures, 512, 768, 576, repeats=2)
    ctx.release()
    return failures


def main():
    import torch.distributed as dist

    quick = "--quick" in sys.argv
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])  # envs: allow
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    failures = suite(quick)
    everyone = [None] * dist.get_world_size()
    dist.all_gather_object(everyone, failures)
    dist.barrier()
    if rank == 0:
        bad = [f"rank {r}: {f}" for r, fs in enumerate(everyone) for f in fs]
        print("\n".join(bad) if bad else f"{KERNEL}: {dist.get_world_size()} ranks: ALL PASSED", flush=True)
    dist.destroy_process_group()
    sys.exit(1 if any(everyone) else 0)


if __name__ == "__main__":
    main()
