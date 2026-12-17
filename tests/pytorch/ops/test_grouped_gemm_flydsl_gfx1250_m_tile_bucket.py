###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""M tile count bucketing of the FlyDSL bf16 grouped GEMM NT / NN launches on gfx1250.

The M tile count is a compile-time constant of the NT / NN launches. MoE routing gives a
different row total on almost every call, so the exact bound ``ceil(M / tile_m) + G``
compiled a new kernel per call; ``m_tile_bucket`` rounds it up so nearby totals share
one kernel. The extra tiles decode as dead (m_rows = 0).

* The rule tests are pure host.
* The numeric tests need a gfx1250 card: the bucketed launch must be bitwise identical to
  the exact bound, and a sweep of nearby totals must compile fewer NT kernels.
"""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx1250

pytest.importorskip("flydsl", reason="the FlyDSL gfx1250 grouped GEMM lives behind flydsl")

from primus_turbo.flydsl.grouped_gemm import (  # noqa: E402
    grouped_gemm_bf16_kernel_gfx1250 as gg,
)

needs_gfx1250 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()), reason="needs a gfx1250 (MI455X) GPU"
)

_G, _N, _K = 32, 1024, 512


def test_bucket_bounds():
    for m in range(1, 1 << 15):
        b = gg.m_tile_bucket(m)
        assert m <= b <= m + m // 8, (m, b)
        assert b == m if m < 16 else b % (1 << (m.bit_length() - 4)) == 0


def test_bucket_is_monotonic_and_idempotent():
    prev = 0
    for m in range(1, 1 << 15):
        b = gg.m_tile_bucket(m)
        assert b >= prev
        assert gg.m_tile_bucket(b) == b
        prev = b


def test_at_most_nine_buckets_per_octave():
    for k in range(4, 15):
        values = {gg.m_tile_bucket(m) for m in range(1 << k, 1 << (k + 1))}
        assert len(values) <= 9, (k, sorted(values))


def _offs(total: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(_G, generator=g) ** 2 + 0.05
    lens = torch.distributions.Multinomial(total, w / w.sum()).sample().to(torch.int64)
    return torch.cat([torch.zeros(1, dtype=torch.int64), lens.cumsum(0)]).cuda()


def _run(total: int, seed: int, ops=("nt", "nn")):
    torch.manual_seed(seed)
    a = torch.randn(total, _K, device="cuda").bfloat16()
    b = (torch.randn(_G, _N, _K, device="cuda") * 0.05).bfloat16()
    dy = torch.randn(total, _N, device="cuda").bfloat16()
    offs = _offs(total, seed)
    y = gg.grouped_gemm_bf16_nt_flydsl_kernel(a, b, offs) if "nt" in ops else None
    dx = gg.grouped_gemm_bf16_nn_flydsl_kernel(dy, b, offs) if "nn" in ops else None
    torch.cuda.synchronize()
    return y, dx


@needs_gfx1250
@pytest.mark.parametrize("total", [8300, 8700, 9473])
def test_bucketed_launch_is_bitwise_identical_to_exact_bound(total, monkeypatch):
    y, dx = _run(total, seed=total)
    monkeypatch.setattr(gg, "m_tile_bucket", lambda m: m)
    y_exact, dx_exact = _run(total, seed=total)
    assert torch.equal(y.view(torch.int16), y_exact.view(torch.int16))
    assert torch.equal(dx.view(torch.int16), dx_exact.view(torch.int16))


@needs_gfx1250
@pytest.mark.parametrize("op, first", [("nt", 16384), ("nn", 24576)])
def test_nearby_totals_compile_fewer_kernels(op, first, monkeypatch):
    # NT and NN share one compile cache; each op gets its own totals so neither reuses the other's entries.
    totals = range(first, first + 4096, 256)

    def compiles():
        before = len(gg._NT_COMPILED)
        for i, total in enumerate(totals):
            _run(total + 1, seed=i, ops=(op,))
        return len(gg._NT_COMPILED) - before

    bucketed = compiles()
    monkeypatch.setattr(gg, "m_tile_bucket", lambda m: m)
    exact = compiles()
    assert bucketed < exact, (bucketed, exact)
