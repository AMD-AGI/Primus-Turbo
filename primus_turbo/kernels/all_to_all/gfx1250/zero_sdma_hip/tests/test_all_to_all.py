###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of all_to_all/gfx1250/zero_sdma_hip on 2 and 4 GPUs with production's checks (tests/pytorch/ops/test_zero_collectives.py at
cacd0a7a): bitwise against the blocks every rank was given and against RCCL; every path, the dtypes, poisoned banks, the context's lifecycle and the calls it refuses.

    HSA_ENABLE_SDMA=0 python -m primus_turbo.kernels test all_to_all/gfx1250/zero_sdma_hip     # launches torchrun itself
    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 <this file>

Needs gfx1250 GPUs (2 or 4 visible) and the Cell's build; skipped with the reason otherwise. Not run when the Cell
was migrated (no gfx1250 node was reachable).
"""

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

KERNEL = "all_to_all/gfx1250/zero_sdma_hip"
ARCH = "gfx1250"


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


def _data(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=g)
    return torch.randn(shape, device="cuda", generator=g).to(dtype)


def _poison(ctx, extra=()):
    """Both banks of the context's workspace and ``extra`` filled with NaN bytes (production's _poison)."""
    import torch.distributed as dist

    torch.cuda.synchronize()
    dist.barrier(group=ctx.group)
    banks = [ctx._workspace.banks()] if ctx._workspace is not None else []
    for t in banks + [e.view(torch.uint8) for e in extra]:
        t.view(torch.uint8).fill_(0xFF)
    torch.cuda.synchronize()
    dist.barrier(group=ctx.group)


def check(run, ctx, failures, rows, cols, dtype, path, seed, poison=False, **kw):
    """Bitwise against the rows every rank was given (all ranks' inputs regenerated from their seeds) and against
    RCCL. ``path``: ``push``, ``pull`` (two hops through the banks) or ``sym`` (out in a symmetric buffer)."""
    import torch.distributed as dist

    R, rank = ctx.group.size(), ctx.group.rank()
    shape = (R * rows, cols)
    xs = [_data(shape, dtype, seed + r) for r in range(R)]
    ref = torch.cat([xs[src][rank * rows : (rank + 1) * rows] for src in range(R)])
    tag = f"{rows}x{cols} {dtype} {path} {kw}{' poison' if poison else ''} R={R}"
    out = ctx.symmetric_empty(ref.shape, dtype) if path == "sym" else torch.empty_like(ref)
    if poison:
        _poison(ctx, () if path != "sym" else (out,))
    run(ctx, xs[rank], out, mode=None if path == "sym" else path, **kw)
    torch.cuda.synchronize()
    if not torch.equal(out.view(torch.uint8), ref.view(torch.uint8)):
        failures.append(f"{tag}: differs from the reference")
    if dtype != torch.uint8:
        r = torch.empty_like(ref)
        dist.all_to_all_single(r, xs[rank], group=ctx.group)
        if not torch.equal(out, r):
            failures.append(f"{tag}: differs from RCCL")


def cases(run, ctx, failures):
    bf, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
    seed = iter(range(1000, 100000, 17))
    for path in ("push", "pull", "sym"):
        check(run, ctx, failures, 1, 7, u8, path, next(seed))
        check(run, ctx, failures, 1, 1, bf, path, next(seed))
        check(run, ctx, failures, 3, 333, u8, path, next(seed), chunks=4)
        check(run, ctx, failures, 1000, 1000, f32, path, next(seed), chunks=7)
        check(run, ctx, failures, 1024, 2048, bf, path, next(seed), chunks=2, poison=True)
        check(run, ctx, failures, 2048, 1536, bf, path, next(seed), poison=True)
        check(run, ctx, failures, 4096, 4096, f32, path, next(seed))


def refusals(run, ctx, failures):
    R = ctx.group.size()
    x = _data((R * 64, 64), torch.bfloat16, 1)
    out = torch.empty(R * 64, 64, dtype=torch.bfloat16, device="cuda")
    for what, args, kw in (
        ("an out of another dtype", (x, out.float()), {}),
        ("an out of other rows", (x, out[:-1]), {}),
        ("an out of other columns", (x, out[:, :32]), {}),
        ("an out that is not contiguous", (x, torch.empty(64, R * 64, dtype=x.dtype, device="cuda").t()), {}),
        ("an fp16 x", (x.half(), out.half()), {}),
        ("chunks 0", (x, out), {"chunks": 0}),
        ("chunks 65", (x, out), {"chunks": 65}),
        ("a mode that is none", (x, out), {"mode": "sideways"}),
    ):
        try:
            run(ctx, *args, **kw)
            failures.append(f"accepted {what}")
        except ValueError:
            pass


def suite():
    import torch.distributed as dist

    from primus_turbo import kernels

    context, run = kernels.entry(KERNEL, "context"), kernels.entry(KERNEL, "run")
    group = dist.group.WORLD
    failures = []
    ctx = context(group)
    cases(run, ctx, failures)
    refusals(run, ctx, failures)
    # a second context beside the first, a small bank cap (several segments per call), then both released
    other = context(group, num_queues=3, bank_cap=1 << 20)
    cases(run, other, failures)
    other.release()
    ctx.release()
    ctx = context(group)  # a new context after the release
    cases(run, ctx, failures)
    ctx.release()
    return failures


def main():
    import torch.distributed as dist

    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])  # envs: allow
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    failures = suite()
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
