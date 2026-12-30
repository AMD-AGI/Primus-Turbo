###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm_all_to_all/gfx1250/bf16_zero_sdma_hip on 2 and 4 GPUs against torch.matmul (fp32) + torch.distributed.all_to_all_single,
with production's checks (tests/pytorch/ops/test_zero_collective_gemm.py at cacd0a7a): fresh seeded rows on every
call, NaN outputs, poisoned banks; the range bounds, shapes that are not tile multiples, the context's lifecycle and
the calls it refuses.

    HSA_ENABLE_SDMA=0 python -m primus_turbo.kernels test gemm_all_to_all/gfx1250/bf16_zero_sdma_hip     # launches torchrun itself
    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 <this file> [--quick]

Needs gfx950 GPUs (2 or 4 visible) and the Cell's build; skipped with the reason otherwise.
"""

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

KERNEL = "gemm_all_to_all/gfx1250/bf16_zero_sdma_hip"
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
    """Against a @ b.T in fp32 on every rank, its column blocks exchanged with all_to_all_single."""
    import torch.distributed as dist

    group = ctx.group
    R, rank = group.size(), group.rank()
    tag = f"m={m} n={n} k={k} {kw}{' poison' if poison else ''} R={R}"
    for it in range(repeats):
        a = _randn(m, k, seed=seed * 7919 + 100 * it + 10 + 2 * rank)
        b = _randn(R * n, k, seed=seed * 7919 + 100 * it + 11 + 2 * rank, scale=k**-0.5)
        if poison:
            _poison(ctx)
        out = torch.full((R * m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        run(ctx, a, b, out, **kw)
        c = (a.float() @ b.float().t()).view(m, R, n).permute(1, 0, 2).contiguous()
        recv = torch.empty_like(c)
        dist.all_to_all_single(recv, c, group=group)
        torch.cuda.synchronize()
        _close(out, recv.view(R * m, n), failures, f"{tag} call {it}")


def refusals(run, ctx, failures):
    R = ctx.group.size()
    a, b = _randn(512, 64, seed=1), _randn(R * 256, 64, seed=2)
    out = torch.zeros(R * 512, 256, dtype=torch.bfloat16, device="cuda")
    cases = {
        "m not a multiple of 256": (_randn(128, 64, seed=3), b, out[: R * 128], {}),
        "m not a multiple of 4 * 256 with chunks 4": (a, b, out, {"chunks": 4}),
        "rows of b not a multiple of the ranks": (a, _randn(R * 256 + 2, 64, seed=3), out, {}),
        "an odd n": (
            a,
            _randn(R * 255, 64, seed=4),
            torch.zeros(R * 512, 255, dtype=torch.bfloat16, device="cuda"),
            {},
        ),
        "k not a multiple of 8": (_randn(512, 60, seed=5), _randn(R * 256, 60, seed=6), out, {}),
        "chunks 0": (a, b, out, {"chunks": 0}),
        "chunks 65": (a, b, out, {"chunks": 65}),
        "fp16 operands": (a.half(), b.half(), out.half(), {}),
        "an out of another shape": (a, b, out[:, :128], {}),
        "an out that is not contiguous": (
            a,
            b,
            torch.zeros(256, R * 512, dtype=torch.bfloat16, device="cuda").t(),
            {},
        ),
        "an out on the CPU": (a, b, out.cpu(), {}),
        "k of b that does not agree": (a, _randn(R * 256, 128, seed=7), out, {}),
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
    # n not a multiple of the 256-wide tile, k of 64-wide k steps; production's default chunks (8 on gfx950, fewer
    # where m has fewer whole tiles), one, two and eight
    check(run, ctx, failures, 1024, 1000, 1024)
    check(run, ctx, failures, 512, 768, 576, chunks=2)
    check(run, ctx, failures, 1024, 1000, 1024, chunks=1)
    check(run, ctx, failures, 2048, 512, 2048, chunks=8, poison=True)
    # the bounds of the claim: m 256 .. 8192, n 2 .. 8192 (per rank), k 8 .. 16384
    check(run, ctx, failures, 256, 2, 8, repeats=2)
    check(run, ctx, failures, 256, 8192, 8, repeats=1)
    check(run, ctx, failures, 256, 2, 16384, repeats=1)
    if not quick:
        check(run, ctx, failures, 8192, 8192, 16384, repeats=1)
        check(run, ctx, failures, 8192, 2, 8, repeats=1)
        # production's benchmark operands: Llama-3.1 8B Ulysses fwd QKV over 32768 tokens on 4 ranks
        check(
            run,
            ctx,
            failures,
            32768 // ctx.group.size(),
            6144 // ctx.group.size(),
            4096,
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
                _randn(512, 64, seed=1),
                _randn(ctx.group.size() * 256, 64, seed=2),
                torch.zeros(ctx.group.size() * 512, 256, dtype=torch.bfloat16, device="cuda"),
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
