###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch
import torch.nn.functional as F

from primus_turbo.pytorch.ops.activation import gelu_tanh_backward_bias
from tests.pytorch.test_utils import compute_snr


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


def _reference(grad, h):
    grad_h = torch.ops.aten.gelu_backward(grad.float(), h.float(), approximate="tanh")
    return grad_h, grad_h.sum(0)


@pytest.mark.parametrize("m,n", [(256, 512), (1000, 1536), (4096, 3072), (77, 130)])
def test_matches_gelu_backward_and_its_column_sums(m, n):
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
    h = torch.randn((m, n), device="cuda", generator=gen).to(torch.bfloat16)
    grad = torch.randn((m, n), device="cuda", generator=gen).to(torch.bfloat16)
    grad_h, grad_bias = gelu_tanh_backward_bias(grad, h)
    ref_h, ref_bias = _reference(grad, h)
    assert grad_h.shape == h.shape and grad_h.dtype == torch.bfloat16
    assert grad_bias.shape == (n,)
    assert compute_snr(ref_h, grad_h.float()) > 35.0
    assert compute_snr(ref_bias, grad_bias.float()) > 35.0


def test_matches_the_autograd_bias_gradient():
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn((512, 256), device="cuda", generator=gen).to(torch.bfloat16)
    w = torch.randn((768, 256), device="cuda", generator=gen).to(torch.bfloat16) * 0.05
    b = torch.zeros(768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h = F.linear(x, w, b)
    grad = torch.randn_like(h)
    F.gelu(h, approximate="tanh").backward(grad)
    _, grad_bias = gelu_tanh_backward_bias(grad, h.detach())
    assert compute_snr(b.grad.float(), grad_bias.float()) > 30.0


def test_grad_may_be_a_column_slice():
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(2)
    wide = torch.randn((512, 1024), device="cuda", generator=gen).to(torch.bfloat16)
    grad = wide[:, 256:768]
    h = torch.randn((512, 512), device="cuda", generator=gen).to(torch.bfloat16)
    grad_h, grad_bias = gelu_tanh_backward_bias(grad, h)
    ref_h, ref_bias = _reference(grad, h)
    assert compute_snr(ref_h, grad_h.float()) > 35.0
    assert compute_snr(ref_bias, grad_bias.float()) > 35.0


@pytest.mark.parametrize("layout", ["transposed", "column_slice"])
def test_h_may_be_non_contiguous(layout):
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(4)
    m, n = 384, 512
    grad = torch.randn((m, n), device="cuda", generator=gen).to(torch.bfloat16)
    if layout == "transposed":
        h = torch.randn((n, m), device="cuda", generator=gen).to(torch.bfloat16).t()
    else:
        h = torch.randn((m, 2 * n), device="cuda", generator=gen).to(torch.bfloat16)[:, n:]
    assert not h.is_contiguous()
    grad_h, grad_bias = gelu_tanh_backward_bias(grad, h)
    want_h, want_bias = gelu_tanh_backward_bias(grad, h.contiguous())
    assert torch.equal(grad_h, want_h) and torch.equal(grad_bias, want_bias)
    ref_h, ref_bias = _reference(grad, h)
    assert compute_snr(ref_h, grad_h.float()) > 35.0
    assert compute_snr(ref_bias, grad_bias.float()) > 35.0


def test_is_deterministic():
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(3)
    h = torch.randn((2048, 1536), device="cuda", generator=gen).to(torch.bfloat16)
    grad = torch.randn((2048, 1536), device="cuda", generator=gen).to(torch.bfloat16)
    first = gelu_tanh_backward_bias(grad, h)
    second = gelu_tanh_backward_bias(grad, h)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])


@pytest.mark.parametrize(
    "grad_shape,h_shape,dtype",
    [
        ((4, 8), (4, 9), torch.bfloat16),
        ((4, 8, 2), (4, 8, 2), torch.bfloat16),
        ((4, 8), (4, 8), torch.float32),
    ],
)
def test_rejects_bad_inputs(grad_shape, h_shape, dtype):
    grad = torch.zeros(grad_shape, dtype=dtype)
    h = torch.zeros(h_shape, dtype=dtype)
    with pytest.raises(ValueError):
        gelu_tanh_backward_bias(grad, h)


def test_cpu_tensors_are_rejected():
    grad = torch.zeros((4, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        gelu_tanh_backward_bias(grad, grad.clone())
