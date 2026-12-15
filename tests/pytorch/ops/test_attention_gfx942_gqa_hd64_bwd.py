###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx942 GQA head-dim-64 attention backward with bf16 atomics (PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32=0), which runs
aiter's assembly kernel, against the PyTorch reference and against the CK backward it replaces, at GPT-OSS-20B's
attention shapes (64 query heads, 8 key/value heads, head dim 64, causal), in the sbhd layout Megatron hands
Primus-Turbo and in bshd; and its strided variant (PRIMUS_TURBO_ATTN_GFX942_GQA_BWD_STRIDED=1): against the
default on gfx942, and its routing with a stand-in for aiter's kernel (no aiter kernel runs)."""

import sys
import types

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.utils import is_gfx942
from primus_turbo.pytorch.kernels.attention import attention_aiter_impl
from primus_turbo.pytorch.ops import flash_attn_func
from tests.pytorch.ref.attention_ref import attention_vanilla_forward_pytorch_ref_impl
from tests.pytorch.test_utils import compute_snr

gfx942_only = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx942()), reason="the gfx942 assembly backward"
)
STRIDED = "PRIMUS_TURBO_ATTN_GFX942_GQA_BWD_STRIDED"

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


@gfx942_only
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


@gfx942_only
@pytest.mark.parametrize("layout", ["sbhd", "bshd"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("batch,seq", [(1, 4096), (2, 1024)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("heads_q,heads_kv", [(HEADS_Q, HEADS_KV), (16, 4)])
def test_gfx942_gqa_hd64_strided_backward_matches_default(
    layout, causal, batch, seq, dtype, heads_q, heads_kv, monkeypatch
):
    """The strided backward gives the default's dk and dv bit for bit; dq only differs in the order of
    its atomic adds."""
    torch.manual_seed(1234)

    def tensor(heads):
        shape = (seq, batch, heads, HEAD_DIM) if layout == "sbhd" else (batch, seq, heads, HEAD_DIM)
        t = torch.randn(shape, device="cuda", dtype=dtype)
        return t.permute(1, 0, 2, 3) if layout == "sbhd" else t

    q, k, v, dout = tensor(heads_q), tensor(heads_kv), tensor(heads_kv), tensor(heads_q)

    fits = []
    check = attention_aiter_impl._gfx942_gqa_hd64_strided_call_fits
    monkeypatch.setattr(
        attention_aiter_impl,
        "_gfx942_gqa_hd64_strided_call_fits",
        lambda *args: fits.append(check(*args)) or fits[-1],
    )
    grads = {}
    for strided in (False, True):
        monkeypatch.setenv(STRIDED, "1" if strided else "0")
        envs.reset_cache(STRIDED)
        grads[strided] = _grads(q, k, v, dout, causal, False, monkeypatch)
    assert fits == [True], "the strided backward did not run in place"
    (out, dq, dk, dv), (out_s, dq_s, dk_s, dv_s) = grads[False], grads[True]
    assert torch.equal(out, out_s)
    assert torch.equal(dk, dk_s) and torch.equal(dv, dv_s)
    torch.testing.assert_close(dq_s, dq, atol=2e-2, rtol=2e-2)
    assert compute_snr(dq, dq_s) > 40, f"dq: SNR {compute_snr(dq, dq_s)}"


# The strided call's routing, with a stand-in for aiter's fmha_v3_bwd (no aiter kernel runs).
B, S, HQ, HK, D = 2, 128, 8, 2, 64


def _sbhd(heads):
    """A [b, s, h, d] view of [s, b, h, d] storage, as Megatron hands Primus-Turbo its tensors."""
    return torch.randn(S, B, heads, D).permute(1, 0, 2, 3)


@pytest.fixture
def fake_fmha(monkeypatch):
    calls = []

    def fmha_v3_bwd(dout, q, k, v, out, lse, *args):
        dq, dk, dv = args[8], args[9], args[10]
        calls.append(dict(dout=dout, q=q, k=k, v=v, out=out, dq=dq, dk=dk, dv=dv))
        dq.add_(1.0)
        dk.fill_(2.0)
        dv.fill_(3.0)

    mha = types.ModuleType("aiter.ops.mha")
    mha.fmha_v3_bwd = fmha_v3_bwd
    monkeypatch.setitem(sys.modules, "aiter", types.ModuleType("aiter"))
    monkeypatch.setitem(sys.modules, "aiter.ops", types.ModuleType("aiter.ops"))
    monkeypatch.setitem(sys.modules, "aiter.ops.mha", mha)
    return calls


def _sbhd_args(dq_init=5.0):
    q, out, dout = _sbhd(HQ), _sbhd(HQ), _sbhd(HQ)
    k, v = _sbhd(HK), _sbhd(HK)
    dq = torch.full_like(q, dq_init)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    return [dout, q, k, v, out, torch.empty(B, HQ, S), dq, dk, dv, 0.125, True, 1, None]


def _expect_written(dq, dk, dv):
    # dq is zeroed before the kernel accumulates into it.
    assert torch.equal(dq, torch.ones_like(dq))
    assert torch.equal(dk, torch.full_like(dk, 2.0)) and torch.equal(dv, torch.full_like(dv, 3.0))


def test_strided_backward_passes_views_in_place(fake_fmha, monkeypatch):
    monkeypatch.setenv(STRIDED, "1")
    args = _sbhd_args()
    dout, q, k, v, out, _, dq, dk, dv = args[:9]

    attention_aiter_impl._gfx942_gqa_hd64_bf16_atomic_backward(*args)

    (call,) = fake_fmha
    for name, tensor in dict(dout=dout, q=q, out=out, dq=dq, dk=dk, dv=dv).items():
        assert call[name] is tensor, name
    assert call["k"].is_contiguous() and call["v"].is_contiguous()
    assert torch.equal(call["k"], k) and torch.equal(call["v"], v)
    _expect_written(dq, dk, dv)


@pytest.mark.parametrize("contiguous", [None, "dout", "dq", "dv"])
@pytest.mark.parametrize("strided_env", ["0", "1"])
def test_backward_copies_unless_strided_call_fits(fake_fmha, monkeypatch, contiguous, strided_env):
    """The default, and a strided call whose strides do not fit, run on contiguous copies."""
    if strided_env == "1" and contiguous is None:
        pytest.skip("this call fits: see test_strided_backward_passes_views_in_place")
    monkeypatch.setenv(STRIDED, strided_env)
    args = _sbhd_args()
    if contiguous is not None:
        index = {"dout": 0, "dq": 6, "dv": 8}[contiguous]
        args[index] = args[index].contiguous()
    dq, dk, dv = args[6:9]

    attention_aiter_impl._gfx942_gqa_hd64_bf16_atomic_backward(*args)

    (call,) = fake_fmha
    for name in ("dout", "q", "k", "v", "out", "dq"):
        assert call[name].is_contiguous(), name
    assert call["q"] is not args[1] and call["dq"] is not dq
    _expect_written(dq, dk, dv)


def _fit_args():
    q, out, dout = _sbhd(HQ), _sbhd(HQ), _sbhd(HQ)
    dq = torch.empty(S, B, HQ, D).permute(1, 0, 2, 3)
    dk, dv = (torch.empty(S, B, HK, D).permute(1, 0, 2, 3) for _ in range(2))
    return dict(dout=dout, q=q, out=out, dq=dq, dk=dk, dv=dv)


@pytest.mark.parametrize(
    "change",
    [
        "out_bshd",  # out in another layout than q
        "q_bshd",
        "dk_bshd",  # dk in another layout than dv
        "last_stride",  # q, out, dout, dq without a unit last stride
        "dq_is_q",  # dq aliases an input
        "dq_expanded",  # a zero stride in dq
        "dv_shares_dk",  # dk and dv in one storage
    ],
)
def test_strided_call_fits_declines(change):
    args = _fit_args()
    assert attention_aiter_impl._gfx942_gqa_hd64_strided_call_fits(**args)
    if change == "out_bshd":
        args["out"] = args["out"].contiguous()
    elif change == "q_bshd":
        args["q"] = args["q"].contiguous()
    elif change == "dk_bshd":
        args["dk"] = args["dk"].contiguous()
    elif change == "last_stride":
        for name in ("q", "out", "dout", "dq"):
            args[name] = torch.empty(B, S, HQ, 2 * D)[..., ::2]
    elif change == "dq_is_q":
        args["dq"] = args["q"]
    elif change == "dq_expanded":
        args["dq"] = torch.empty(1, S, HQ, D).expand(B, S, HQ, D)
        for name in ("q", "out", "dout"):  # the same strides as dq, in their own memory
            args[name] = torch.empty_strided((B, S, HQ, D), args["dq"].stride())
    elif change == "dv_shares_dk":
        both = torch.empty(2, S, B, HK, D).permute(0, 2, 1, 3, 4)
        args["dk"], args["dv"] = both[0], both[1]
    assert not attention_aiter_impl._gfx942_gqa_hd64_strided_call_fits(**args)
