###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx950 FlyDSL bf16 grouped GEMM forward and dgrad compile one kernel for every routed row count.

MoE routing changes the row count on almost every call. When the M tile count was a compile-time
constant, a run with several expert ranks compiled new kernels at every step.
"""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950

pytest.importorskip("flydsl", reason="the FlyDSL grouped GEMM lives behind flydsl")

from primus_turbo.flydsl.grouped_gemm import (  # noqa: E402
    grouped_gemm_bf16_kernel as gg,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="needs a gfx950 (MI355X) GPU"
)

_G = 32


def _snr(ref: torch.Tensor, x: torch.Tensor) -> float:
    return float(10 * torch.log10(ref.pow(2).sum() / (ref - x.float()).pow(2).sum()))


@pytest.mark.parametrize("cap_cu", [0, 64])
@pytest.mark.parametrize("n, k", [(1024, 512), (4096, 4096)])
def test_one_kernel_for_every_row_count(n, k, cap_cu):
    before = len(gg._COMPILED_GROUPED_NT_CACHE), len(gg._COMPILED_GROUPED_NN_CACHE)
    b = (torch.randn(_G, n, k, device="cuda") * 0.05).bfloat16()
    for total in (1, 255, 2048, 8300, 9473, 16384, 16700, 40000):
        torch.manual_seed(total)
        w = torch.rand(_G) ** 2 + 0.05
        w[0] = w[-1] = 0  # experts without rows
        lens = torch.distributions.Multinomial(total, w / w.sum()).sample().to(torch.int64)
        offs = torch.cat([torch.zeros(1, dtype=torch.int64), lens.cumsum(0)])
        rows = list(zip(offs.tolist(), offs.tolist()[1:]))
        a = torch.randn(total, k, device="cuda").bfloat16()
        dy = torch.randn(total, n, device="cuda").bfloat16()
        y = gg.grouped_gemm_bf16_nt_flydsl_kernel(a, b, offs.cuda(), cap_cu=cap_cu)
        dx = gg.grouped_gemm_bf16_nn_flydsl_kernel(dy, b, offs.cuda(), cap_cu=cap_cu)
        y_ref = torch.cat([a[s:e].float() @ b[g].float().T for g, (s, e) in enumerate(rows)])
        dx_ref = torch.cat([dy[s:e].float() @ b[g].float() for g, (s, e) in enumerate(rows)])
        assert _snr(y_ref, y) > 50 and _snr(dx_ref, dx) > 50, total
    assert len(gg._COMPILED_GROUPED_NT_CACHE) - before[0] <= 1
    assert len(gg._COMPILED_GROUPED_NN_CACHE) - before[1] <= 1
