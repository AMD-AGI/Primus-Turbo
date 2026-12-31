###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* ops with their weight gradient in the op (``wgrad=``, gfx950): zero_gemm_rs and zero_gemm_a2a
with ``dw = wa.T @ wb``, zero_a2a_gemm with ``dw = A.T @ x`` (A the exchanged operand), against fp32
references, every call over banks poisoned with bf16 NaN, then back-to-back calls without a host sync.

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_collective_gemm_wgrad.py
"""

import os
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.zero.runtime import module as _module
from primus_turbo.pytorch.kernels.zero.workspace import _WORKSPACES
from primus_turbo.pytorch.ops.zero_collective_gemm import zero_a2a_gemm, zero_gemm_a2a, zero_gemm_rs


def gather(x):
    out = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(out, x)
    return out


def err(x, ref):
    return ((x.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()


def rnd(*shape, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * 0.5).bfloat16()


def poison_banks():
    torch.cuda.synchronize()
    dist.barrier()
    for ws in _WORKSPACES.values():
        banks = ws.banks().view(torch.int16)
        banks.fill_(0x7FC0)
        assert banks.eq(0x7FC0).all().item()
    torch.cuda.synchronize()
    dist.barrier()


def case_rs(rank, R, M, N, K, Nw, seed):
    """zero_gemm_rs with dw = a.T @ wb (the MLA latent dgrad + wgrad pattern)."""
    a = rnd(R * M, K, seed=seed + rank)
    b = rnd(N, K, seed=seed + 100) * (K**-0.5)
    wb = rnd(R * M, Nw, seed=seed + 200 + rank)
    dw = torch.empty(K, Nw, dtype=torch.bfloat16, device="cuda")
    out = zero_gemm_rs(a, b, dist.group.WORLD, wgrad=(a, wb, dw))
    ref = sum(x[rank * M : (rank + 1) * M].float() for x in gather(a.float() @ b.float().t()))
    return out, ref, dw, a.float().t() @ wb.float()


def case_gemm_a2a(rank, R, M, N, K, Nw, seed):
    """zero_gemm_a2a with dw = a.T @ wb (bwd o_proj: dW_o = dY^T @ O)."""
    a = rnd(M, K, seed=seed + rank)
    b = rnd(R * N, K, seed=seed + 100) * (K**-0.5)
    wb = rnd(M, Nw, seed=seed + 200 + rank)
    dw = torch.empty(K, Nw, dtype=torch.bfloat16, device="cuda")
    out = zero_gemm_a2a(a, b, dist.group.WORLD, wgrad=(a, wb, dw))
    ref = torch.cat([x.float() @ b[rank * N : (rank + 1) * N].float().t() for x in gather(a)])
    return out, ref, dw, a.float().t() @ wb.float()


def case_a2a_gemm(rank, R, M, N, K, Nw, seed):
    """zero_a2a_gemm with dw = A.T @ x (bwd QKV: dW_qkv = [dQ dK dV]^T @ x)."""
    a = rnd(R * M, K, seed=seed + rank)
    b = rnd(N, R * K, seed=seed + 100) * ((R * K) ** -0.5)
    x = rnd(M, Nw, seed=seed + 200 + rank)
    dw = torch.empty(R * K, Nw, dtype=torch.bfloat16, device="cuda")
    out = zero_a2a_gemm(a, b, dist.group.WORLD, wgrad=(x, dw))
    A = torch.cat([y[rank * M : (rank + 1) * M] for y in gather(a)], dim=1).float()
    return out, A @ b.float().t(), dw, A.t() @ x.float()


def main():
    rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    fails = []
    cases = [
        (case_rs, 1024, 768, 1536, 512),
        (case_rs, 2048, 512, 2048, 256),
        (case_gemm_a2a, 1024, 384, 1024, 768),
        (case_gemm_a2a, 2048, 512, 512, 1536),
        (case_a2a_gemm, 1024, 768, 512, 512),
        (case_a2a_gemm, 2048, 512, 256, 1024),
    ]
    for it, (case, M, N, K, Nw) in enumerate(cases):
        for rep in range(2):
            poison_banks()
            out, ref, dw, dw_ref = case(rank, R, M, N, K, Nw, seed=1000 * it + 10 * rep)
            e, ew = err(out, ref), err(dw, dw_ref)
            if not (e < 2e-2 and ew < 2e-2):
                fails.append(f"{case.__name__} {(M, N, K, Nw)} rep {rep}: out err {e:.3g}, dw err {ew:.3g}")
            if rank == 0:
                print(
                    f"{case.__name__} {(M, N, K, Nw)} rep {rep}: out err {e:.3g}, dw err {ew:.3g}", flush=True
                )
    # back to back, no host sync: the three ops alternate over the banks and epochs
    results = []
    for i in range(6):
        case, M, N, K, Nw = cases[2 * (i % 3)]
        results.append(case(rank, R, M, N, K, Nw, seed=50000 + i))
    for i, (out, ref, dw, dw_ref) in enumerate(results):
        if not (err(out, ref) < 2e-2 and err(dw, dw_ref) < 2e-2):
            fails.append(f"back-to-back {i}: {err(out, ref):.3g} {err(dw, dw_ref):.3g}")
    torch.cuda.synchronize()
    print(f"rank {rank}: {'OK' if not fails else fails}", flush=True)
    dist.barrier()
    sys.stdout.flush()
    os._exit(1 if fails else 0)


@pytest.mark.gfx1250
@pytest.mark.multigpu
@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and is_gfx950()
        and torch.cuda.device_count() >= 4
        and _module("collective_gemm") is not None
    ),
    reason="the in-op weight gradients are gfx950's; needs a build with Zero and 4 GPUs",
)
def test_zero_collective_gemm_wgrad():
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=4", os.path.abspath(__file__)]
    env = {**os.environ, "HSA_ENABLE_SDMA": "0"}
    assert subprocess.run(cmd, env=env, timeout=1800).returncode == 0


if __name__ == "__main__":
    main()
