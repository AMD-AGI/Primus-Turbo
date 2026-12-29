###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Bias-free BF16 expert layer for the forward benchmark only."""

import os
from contextlib import contextmanager
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton

import primus_turbo.pytorch as pt


@contextmanager
def isolated_compile():
    # This is an opt-in, single-process-per-GPU benchmark. Cached gfx1250
    # executables from a different scheduling mode must not be reused.
    if (
        os.environ.get("TRITON_HIP_USE_EXPERT_SCHEDULING") != "0"
        or triton.knobs.amd.use_expert_scheduling is not False
    ):
        raise RuntimeError("Set TRITON_HIP_USE_EXPERT_SCHEDULING=0 before starting the expert benchmark")
    with TemporaryDirectory(prefix="v2-experts-") as path, triton.knobs.cache.scope():
        triton.knobs.cache.dir = path
        yield


class ExpertMLP:
    """Use the same local weights and input rows for all communication paths."""

    def __init__(self, mode, seed, experts, hidden, inner=2048):
        self.mode = mode
        self.rank = dist.get_rank()
        self.local = experts // dist.get_world_size()
        gen = torch.Generator(device="cuda").manual_seed(seed + self.rank)

        def matrix(m, n):
            return torch.empty(self.local, m, n, device="cuda", dtype=torch.bfloat16).normal_(
                0, m**-0.5, generator=gen
            )

        self.up = matrix(hidden, 2 * inner)
        self.down = matrix(inner, hidden)

    def __call__(self, dispatched):
        x, counts, p = dispatched
        if not len(x):
            return x
        lens = counts.to(device=x.device, dtype=torch.long)
        offsets = torch.cat([lens.new_zeros(1), lens.cumsum(0)])
        uv = pt.ops.grouped_gemm(x, self.up, lens, offsets)
        if self.mode == "fused":
            # With no down-projection bias, the scalar weight commutes with
            # that projection in real arithmetic. BF16 rounding can differ.
            h = pt.ops.swiglu_with_probs(uv, p, None)
            return pt.ops.grouped_gemm(h, self.down, lens, offsets)
        gate, up = uv.chunk(2, dim=1)
        z = pt.ops.grouped_gemm(F.silu(gate) * up, self.down, lens, offsets)
        return (z.float() * p[:, None]).bfloat16()

    def reference(self, sample, gather):
        # Use source indices and one PyTorch matmul per expert, independent of
        # the row ordering, metadata and grouped GEMM under test.
        x, idx, w, _ = sample
        xa, ia, wa = map(gather, (x, idx, w))
        local = ia - self.rank * self.local
        rows, slots = ((local >= 0) & (local < self.local)).nonzero(as_tuple=True)
        ids, order = local[rows, slots].sort()
        rows, slots = rows[order], slots[order]
        counts = torch.bincount(ids, minlength=self.local).tolist()
        out = torch.zeros_like(xa, dtype=torch.float)
        offset = 0
        for e, n in enumerate(counts):
            if n:
                i = rows[offset : offset + n]
                j = slots[offset : offset + n]
                offset += n
                gate, up = (xa[i] @ self.up[e]).chunk(2, dim=1)
                z = (F.silu(gate) * up) @ self.down[e]
                out.index_add_(0, i, (z.float() * wa[i, j, None]).bfloat16().float())
        dist.all_reduce(out)
        return out.chunk(dist.get_world_size())[self.rank].clone()
