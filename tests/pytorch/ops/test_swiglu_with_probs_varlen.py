###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""SwiGLU-with-probs at Mixtral 8x7B's expert shapes (ffn_hidden_size 14336, EP8 top-2, micro batch 3 x 4096
tokens: about 24576 dispatched tokens per expert), forward and backward, with the token count changing from call to
call as it does under real routing. The kernels take the token count as a runtime argument, so a new count must not
compile a new kernel."""

import pytest
import torch
import torch.nn.functional as F

from primus_turbo.pytorch.ops.activation import swiglu_with_probs
from primus_turbo.triton.activation.swiglu_kernel import (
    swiglu_bwd_kernel,
    swiglu_fwd_kernel,
    swiglu_with_mask_bwd_kernel,
    swiglu_with_mask_fwd_kernel,
)
from tests.pytorch.test_utils import get_tolerances

FFN_HIDDEN = 14336
# rows of the dispatched buffer, and the tokens routed into it on successive calls
NUM_TOKENS = [24576, 23977, 26011, 24577]


def swiglu_with_probs_ref(x: torch.Tensor, probs: torch.Tensor):
    gate, up = torch.chunk(x.float(), 2, dim=-1)
    return (F.silu(gate) * up * probs.float()).to(x.dtype)


def _num_compiled(kernel):
    caches = getattr(kernel, "device_caches", None)
    if caches is not None:
        return sum(len(c[0]) for c in caches.values())
    cache = getattr(kernel, "cache", None)
    if cache is not None:
        return sum(len(c) for c in cache.values())
    return None


def _run(num_tokens, with_mask, dtype=torch.bfloat16):
    device = "cuda"
    torch.manual_seed(num_tokens)
    # under sync-free MoE the buffer is sized for the worst case and row_mask marks the rows tokens landed in
    rows = num_tokens + 512 if with_mask else num_tokens
    x = torch.randn(rows, 2 * FFN_HIDDEN, device=device, dtype=dtype, requires_grad=True)
    probs = torch.rand(rows, device=device, dtype=torch.float32, requires_grad=True)
    row_mask = None
    if with_mask:
        row_mask = torch.zeros(rows, device=device, dtype=torch.int64)
        row_mask[:num_tokens] = 1

    out = swiglu_with_probs(x, probs, row_mask)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    n = num_tokens
    x_ref = x.detach()[:n].clone().requires_grad_()
    probs_ref = probs.detach()[:n].unsqueeze(-1).clone().requires_grad_()
    out_ref = swiglu_with_probs_ref(x_ref, probs_ref)
    out_ref.backward(grad_out[:n])

    torch.testing.assert_close(out[:n], out_ref, **get_tolerances(dtype))
    torch.testing.assert_close(x.grad[:n], x_ref.grad, **get_tolerances(dtype))
    torch.testing.assert_close(probs.grad[:n], probs_ref.grad.view(-1), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("with_mask", [True, False])
def test_swiglu_with_probs_mixtral_varlen(with_mask):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    kernels = (
        (swiglu_with_mask_fwd_kernel, swiglu_with_mask_bwd_kernel)
        if with_mask
        else (swiglu_fwd_kernel, swiglu_bwd_kernel)
    )
    _run(NUM_TOKENS[0], with_mask)
    compiled = [_num_compiled(k) for k in kernels]
    for n in NUM_TOKENS[1:]:
        _run(n, with_mask)
    if None not in compiled:
        assert [_num_compiled(k) for k in kernels] == compiled, "a new token count compiled a new kernel"
