###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``shared_group_offs``: the grouped GEMMs of an expert MLP (fc1, fc2, their dgrads) over one ``group_lens`` compute
its offsets once and share their tile tables, with bitwise the same outputs and gradients."""

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.grouped_gemm import grouped_gemm_utils as gu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")


def _mlp(x, w1, w2, group_lens):
    h = turbo.ops.grouped_gemm(x, w1, group_lens, trans_b=True)
    return turbo.ops.grouped_gemm(h, w2, group_lens, trans_b=True)


@pytest.fixture(params=["default", "flydsl"])
def backend(request):
    if request.param == "flydsl":
        if not is_gfx1250():
            pytest.skip("the FlyDSL grouped GEMM (its tile tables) runs on gfx1250")
        GlobalBackendManager.set_grouped_gemm_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    yield request.param
    GlobalBackendManager.reset()


@pytest.mark.parametrize("lens", [[96, 0, 160, 32], [256, 256, 256, 256]])
def test_shared_offs_same_results(lens, backend):
    g = torch.Generator(device="cuda").manual_seed(0)
    G, K, N = len(lens), 256, 512
    group_lens = torch.tensor(lens, dtype=torch.int64, device="cuda")
    x0 = torch.randn(sum(lens), K, device="cuda", generator=g).bfloat16()
    w1 = (torch.randn(G, N, K, device="cuda", generator=g) * K**-0.5).bfloat16().requires_grad_()
    w2 = (torch.randn(G, K, N, device="cuda", generator=g) * N**-0.5).bfloat16().requires_grad_()
    go = torch.randn(sum(lens), K, device="cuda", generator=g).bfloat16()

    def run(shared):
        x = x0.clone().requires_grad_()
        w1.grad = w2.grad = None
        if shared:
            with turbo.ops.shared_group_offs(group_lens):
                y = _mlp(x, w1, w2, group_lens)
            assert not hasattr(group_lens, gu._SHARED_OFFS)
        else:
            y = _mlp(x, w1, w2, group_lens)
        y.backward(go)
        return y.detach(), x.grad, w1.grad, w2.grad

    ref, got = run(False), run(True)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)


def test_offsets_computed_once_inside_the_block():
    group_lens = torch.tensor([3, 0, 5], dtype=torch.int64, device="cuda")
    with turbo.ops.shared_group_offs(group_lens):
        a = gu.group_offs_from_lens(group_lens)
        assert gu.group_offs_from_lens(group_lens) is a
        group_lens.add_(1)  # an in-place write: new offsets
        b = gu.group_offs_from_lens(group_lens)
        assert b is not a and b.tolist() == [0, 4, 6, 12]
    assert gu.group_offs_from_lens(group_lens) is not b
    assert a.tolist() == [0, 3, 3, 8]
