###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Grouped GEMM with one local expert (Mixtral 8x7B at EP8: 8 experts over 8 ranks), at the expert GEMM shapes of
that recipe (hidden 4096, ffn_hidden_size 14336, SwiGLU fc1 of 2 x 14336), forward and backward, for the token counts
real routing hands an expert, including none at all."""

import pytest
import torch

from primus_turbo.pytorch.ops import grouped_gemm
from tests.pytorch.test_utils import get_tolerances

HIDDEN = 4096
FFN_HIDDEN = 14336


@pytest.mark.parametrize("num_tokens", [24576, 23977, 1, 0])
@pytest.mark.parametrize("k,n", [(HIDDEN, 2 * FFN_HIDDEN), (FFN_HIDDEN, HIDDEN)], ids=["fc1", "fc2"])
@pytest.mark.parametrize("trans_b", [True, False])
def test_grouped_gemm_single_expert(num_tokens, k, n, trans_b):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(num_tokens + k)
    a = (torch.randn(num_tokens, k, device=device, dtype=dtype) * 0.1).requires_grad_()
    b_shape = (1, n, k) if trans_b else (1, k, n)
    b = (torch.randn(b_shape, device=device, dtype=dtype) * 0.1).requires_grad_()
    group_lens = torch.tensor([num_tokens], dtype=torch.int64, device=device)

    out = grouped_gemm(a, b, group_lens, trans_b=trans_b)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    a_ref = a.detach().float().requires_grad_()
    b_ref = b.detach().float().requires_grad_()
    w = b_ref[0].t() if trans_b else b_ref[0]
    out_ref = a_ref @ w
    out_ref.backward(grad_out.float())

    assert out.shape == (num_tokens, n)
    torch.testing.assert_close(out.float(), out_ref, **get_tolerances(dtype))
    torch.testing.assert_close(a.grad.float(), a_ref.grad, **get_tolerances(dtype))
    # the weight gradient sums over the tokens: compare relative to its scale
    scale = b_ref.grad.abs().max().clamp_min(1.0)
    torch.testing.assert_close(b.grad.float() / scale, b_ref.grad / scale, **get_tolerances(dtype))
