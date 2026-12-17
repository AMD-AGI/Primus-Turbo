###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx942 GQA head-dim-64 attention backward with bf16 atomics (PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32=0), which runs
aiter's assembly kernel, against the PyTorch reference and against the CK backward it replaces, at GPT-OSS-20B's
attention shapes (64 query heads, 8 key/value heads, head dim 64, causal), in the sbhd layout Megatron hands
Primus-Turbo and in bshd."""

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.utils import is_gfx942
from primus_turbo.pytorch.kernels.attention import attention_aiter_impl
from primus_turbo.pytorch.ops import flash_attn_func
from tests.pytorch.ref.attention_ref import attention_vanilla_forward_pytorch_ref_impl
from tests.pytorch.test_utils import compute_snr

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx942()), reason="the gfx942 assembly backward"
)

HEADS_Q, HEADS_KV, HEAD_DIM = 64, 8, 64


def _tensor(batch, seq, heads, layout):
    if layout == "sbhd":
        return torch.randn((seq, batch, heads, HEAD_DIM), device="cuda", dtype=torch.bfloat16).permute(
            1, 0, 2, 3
        )
    return torch.randn((batch, seq, heads, HEAD_DIM), device="cuda", dtype=torch.bfloat16)


def _grads(q, k, v, dout, causal, atomic_fp32, monkeypatch):
    monkeypatch.setenv("PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32", "1" if atomic_fp32 else "0")
    envs.reset_cache("PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32")
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    out = flash_attn_func(q, k, v, causal=causal, softmax_scale=HEAD_DIM**-0.5)
    out.backward(dout)
    return out.detach(), q.grad, k.grad, v.grad


@pytest.mark.parametrize("layout", ["sbhd", "bshd"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("batch,seq", [(1, 4096), (2, 1024)])
def test_gfx942_gqa_hd64_bf16_atomic_backward(layout, causal, batch, seq, monkeypatch):
    torch.manual_seed(1234)
    q = _tensor(batch, seq, HEADS_Q, layout)
    k = _tensor(batch, seq, HEADS_KV, layout)
    v = _tensor(batch, seq, HEADS_KV, layout)
    dout = torch.randn((batch, seq, HEADS_Q, HEAD_DIM), device="cuda", dtype=torch.bfloat16)

    calls = []
    routed = attention_aiter_impl._gfx942_gqa_hd64_bf16_atomic_backward
    monkeypatch.setattr(
        attention_aiter_impl,
        "_gfx942_gqa_hd64_bf16_atomic_backward",
        lambda *args: calls.append(args) or routed(*args),
    )
    out, dq, dk, dv = _grads(q, k, v, dout, causal, False, monkeypatch)
    assert calls, "the bf16-atomic backward did not take the assembly path"
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape

    qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
    out_ref = attention_vanilla_forward_pytorch_ref_impl(
        qr, kr, vr, HEAD_DIM**-0.5, causal, qkv_format="bshd"
    )
    out_ref.backward(dout.float())
    assert compute_snr(out_ref, out) > 30
    for name, ref, got in (("dq", qr.grad, dq), ("dk", kr.grad, dk), ("dv", vr.grad, dv)):
        assert compute_snr(ref, got) > 25, f"{name}: SNR {compute_snr(ref, got)}"

    # the fp32-atomic backward, which this problem runs on CK, gives the same gradients
    calls.clear()
    _, dq_ck, dk_ck, dv_ck = _grads(q, k, v, dout, causal, True, monkeypatch)
    assert not calls
    for name, ref, got in (("dq", dq_ck, dq), ("dk", dk_ck, dk), ("dv", dv_ck, dv)):
        assert compute_snr(ref, got) > 25, f"{name}: SNR {compute_snr(ref, got)}"
