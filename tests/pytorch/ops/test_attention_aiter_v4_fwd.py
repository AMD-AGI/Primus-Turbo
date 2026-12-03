###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""PRIMUS_TURBO_ATTN_V4_BF16_FWD: the AITER backend's bf16 self-attention forward on aiter's v4 kernel."""

import sys
import types
import warnings

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.attention import attention_aiter_impl as impl
from primus_turbo.pytorch.ops import flash_attn_func
from tests.pytorch.test_utils import compute_snr


def _reset_v4_state():
    impl._V4_STATE["warned"] = False
    impl._V4_STATE["entry"] = impl._UNSET


@pytest.fixture
def v4_on(monkeypatch):
    """The switch on, a fresh v4 lookup, and the arch check passed so that the host-only tests need no GPU."""
    envs.set_env("PRIMUS_TURBO_ATTN_V4_BF16_FWD", "1")
    _reset_v4_state()
    monkeypatch.setattr(impl, "_v4_arch_supported", lambda: True)
    yield
    envs.set_env("PRIMUS_TURBO_ATTN_V4_BF16_FWD", None)
    _reset_v4_state()


def _call(
    sq=1024, skv=1024, heads=4, heads_kv=4, head_dim=128, dtype=torch.bfloat16, device="cpu", **overrides
):
    kw = dict(
        q=torch.empty(2, sq, heads, head_dim, dtype=dtype, device=device),
        k=torch.empty(2, skv, heads_kv, head_dim, dtype=dtype, device=device),
        v=torch.empty(2, skv, heads_kv, head_dim, dtype=dtype, device=device),
        dropout_p=0.0,
        causal=False,
        window_size_left=-1,
        window_size_right=-1,
        bias=None,
        alibi_slopes=None,
        return_softmax=False,
        sink=None,
        qkv_format="bshd",
    )
    kw.update(overrides)
    return kw


def test_off_by_default():
    envs.set_env("PRIMUS_TURBO_ATTN_V4_BF16_FWD", None)
    assert not impl._v4_forward_eligible(**_call())


@pytest.mark.parametrize("heads_kv", [4, 2, 1], ids=["mha", "gqa-2", "gqa-4"])
def test_long_non_causal_bf16_self_attention_is_eligible(v4_on, heads_kv):
    assert impl._v4_forward_eligible(**_call(heads_kv=heads_kv))


@pytest.mark.parametrize(
    "overrides",
    [
        dict(skv=512),  # cross-attention
        dict(sq=512, skv=512),  # too short to gain
        dict(dtype=torch.float16),
        dict(head_dim=64),  # v4 takes head dim 128 only
        dict(heads=6, heads_kv=2),  # GQA ratio not a power of two
        dict(heads=32, heads_kv=1),  # GQA ratio above 16
        dict(causal=True),
        dict(dropout_p=0.1),
        dict(window_size_left=128),
        dict(bias=torch.empty(1)),
        dict(alibi_slopes=torch.empty(4)),
        dict(sink=torch.empty(4)),
        dict(return_softmax=True),
        dict(qkv_format="sbhd"),
    ],
)
def test_other_calls_keep_the_default_forward(v4_on, overrides):
    assert not impl._v4_forward_eligible(**_call(**overrides))


def test_other_gpus_keep_the_default_forward(v4_on, monkeypatch):
    monkeypatch.setattr(impl, "_v4_arch_supported", lambda: False)
    assert not impl._v4_forward_eligible(**_call())


def _count_v4_warnings(caught):
    return sum("PRIMUS_TURBO_ATTN_V4_BF16_FWD" in str(w.message) for w in caught)


def test_an_aiter_without_v4_falls_back_with_one_warning(v4_on, monkeypatch):
    monkeypatch.setitem(sys.modules, "aiter.ops.mha_v4", None)
    q = torch.empty(1, 1024, 1, 128, dtype=torch.bfloat16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert impl._v4_forward(q, q, q, None) is None
        assert impl._v4_forward(q, q, q, None) is None
    assert _count_v4_warnings(caught) == 1
    # The failed lookup is remembered rather than retried at every forward.
    assert impl._V4_STATE["entry"] is None


def test_a_call_v4_rejects_falls_back_with_one_warning(v4_on, monkeypatch):
    calls = []

    def rejecting_mha_v4(*args, **kwargs):
        calls.append(kwargs)
        raise NotImplementedError("not on this GPU")

    fake = types.ModuleType("aiter.ops.mha_v4")
    fake.AttentionFormat = types.SimpleNamespace(BF16=2)
    fake.mha_v4 = rejecting_mha_v4
    monkeypatch.setitem(sys.modules, "aiter.ops.mha_v4", fake)
    q = torch.empty(1, 1024, 1, 128, dtype=torch.bfloat16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert impl._v4_forward(q, q, q, 0.125) is None
        assert impl._v4_forward(q, q, q, 0.125) is None
    assert _count_v4_warnings(caught) == 1
    assert len(calls) == 2 and all(c["return_lse"] and c["softmax_scale"] == 0.125 for c in calls)


def test_v4_result_matches_the_ops_fake(v4_on, monkeypatch):
    """The v4 path of execute returns the shapes, dtypes and devices the custom op's fake promises."""
    kw = _call(sq=1024, skv=1024, heads=8, heads_kv=2)
    b, s, h, d = kw["q"].shape
    out = torch.empty(b, s, h, d, dtype=torch.bfloat16)
    lse = torch.empty(b, h, s, dtype=torch.float32)
    monkeypatch.setattr(impl, "_v4_forward", lambda q, k, v, softmax_scale: (out, lse))
    args = dict(kw, softmax_scale=d**-0.5, return_lse=True, max_seqlen_q=s, max_seqlen_k=s)

    got = impl.AttnFwdAiterBackend.execute(**args)
    fake = impl._attention_aiter_forward_impl_fake(**args)

    assert got[0] is out and got[1] is lse
    for name, a, f in zip(("out", "softmax_lse", "S_dmask", "rng_state"), got, fake):
        assert (a.shape, a.dtype, a.device) == (f.shape, f.dtype, f.device), name


def _has_v4():
    if not (torch.cuda.is_available() and is_gfx950()):
        return False
    try:
        import aiter.ops.mha_v4  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _has_v4(), reason="needs a gfx950 GPU and aiter with aiter.ops.mha_v4")
@pytest.mark.parametrize(
    ("seqlen_q", "seqlen_kv", "heads_kv"),
    [
        pytest.param(2048, 2048, 8, id="self"),
        pytest.param(1100, 1100, 8, id="self-length-not-a-tile-multiple"),
        pytest.param(2048, 2048, 2, id="self-gqa"),
        pytest.param(2048, 512, 8, id="cross"),
    ],
)
def test_v4_forward_matches_the_default_forward(seqlen_q, seqlen_kv, heads_kv, monkeypatch):
    """Output and gradients against the default forward; cross-attention stays on it, bit for bit."""
    torch.manual_seed(0)
    b, h, d = 2, 8, 128
    q = torch.randn(b, seqlen_q, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, seqlen_kv, heads_kv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, seqlen_kv, heads_kv, d, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn(b, seqlen_q, h, d, device="cuda", dtype=torch.bfloat16)

    v4_results = []
    v4_forward = impl._v4_forward

    def spy(*args, **kwargs):
        result = v4_forward(*args, **kwargs)
        v4_results.append(result)
        return result

    monkeypatch.setattr(impl, "_v4_forward", spy)
    _reset_v4_state()

    def run(v4):
        envs.set_env("PRIMUS_TURBO_ATTN_V4_BF16_FWD", "1" if v4 else None)
        qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))
        GlobalBackendManager.set_attn_backend(BackendType.AITER, PrecisionType.BF16_FP16_FP32)
        try:
            out = flash_attn_func(qq, kk, vv, causal=False)
            out.backward(dout)
        finally:
            GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
            envs.set_env("PRIMUS_TURBO_ATTN_V4_BF16_FWD", None)
        torch.cuda.synchronize()
        return out.detach(), qq.grad, kk.grad, vv.grad

    ref, new = run(False), run(True)
    if seqlen_kv != seqlen_q:
        assert v4_results == [], "cross-attention must not reach the v4 forward"
    else:
        # The v4 kernel ran: neither a missing entry nor a rejection fell back to the default forward.
        assert len(v4_results) == 1 and v4_results[0] is not None, "the v4 forward fell back"
        assert not impl._V4_STATE["warned"]
    for name, a, c in zip(("out", "dq", "dk", "dv"), ref, new):
        assert torch.isfinite(c).all(), name
        if seqlen_kv != seqlen_q:
            assert torch.equal(a, c), f"{name}: cross-attention must keep the default forward"
        else:
            assert compute_snr(a, c) > 40, f"{name}: {compute_snr(a, c):.2f}"
    _reset_v4_state()
