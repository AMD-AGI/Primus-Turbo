###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Opt-in AITER MHA v4 bf16 forward (``AttentionConfig.v4_bf16_fwd``).

Layout of this file:

* host-only tests (no GPU kernel launch): the fallback decisions of ``_mha_v4_reject_reason``, the
  allow-list of aiter's ``fwd_hd128_bf16.co`` objects, the self-test state machine, and the custom-op fake impl. They
  run on any machine.
* GPU tests (gfx950 and an AITER that ships ``mha_v4_packed``): gate off is the v3 path bit for bit,
  gate on agrees with v3 on forward / LSE / backward, strided V, every fallback branch, and
  ``torch.compile``. They need an allow-listed object (aiter >= v0.1.28, or the process started with
  ``AITER_META_DIR`` pointing at a tree that holds one); with the known-racy object of aiter <= v0.1.27 the one
  GPU test that runs checks that the gate refuses it and the v3 forward is used, bit for bit.

Run:  pytest tests/pytorch/ops/test_attention_aiter_v4_fwd.py -v
"""

import hashlib
from dataclasses import replace

import pytest
import torch

from primus_turbo.pytorch.core.attention_config import (
    AttentionConfig,
    attention_config_override,
    get_attention_config,
    set_attention_config,
)
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.attention import attention_aiter_impl as impl
from primus_turbo.pytorch.ops import flash_attn_func

BF16 = torch.bfloat16


def _aiter_has_v4():
    try:
        from aiter.ops import mha_v4

        return hasattr(mha_v4, "mha_v4_packed")
    except Exception:  # noqa: BLE001
        return False


def _installed_object_sha1():
    """sha1 of the fwd_hd128_bf16.co the installed aiter loads, or None when it cannot be read."""
    try:
        with open(impl._v4_object_path(), "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()
    except Exception:  # noqa: BLE001
        return None


def _gpu_v4_ready():
    return torch.cuda.is_available() and is_gfx950() and _aiter_has_v4()


def _gpu_v4_object_good():
    return _gpu_v4_ready() and _installed_object_sha1() in impl._V4_OBJECT_SHA1_GOOD


def _gpu_v4_object_racy():
    return _gpu_v4_ready() and _installed_object_sha1() in impl._V4_OBJECT_SHA1_RACY


# the kernel tests need an object on the allow-list (aiter >= v0.1.28, or an AITER_META_DIR that holds one)
requires_v4 = pytest.mark.skipif(
    not _gpu_v4_object_good(),
    reason="needs gfx950 and aiter with mha_v4_packed and a known-good fwd_hd128_bf16.co",
)
requires_racy_object = pytest.mark.skipif(
    not _gpu_v4_object_racy(),
    reason="needs gfx950 and aiter with the known-racy fwd_hd128_bf16.co (aiter <= v0.1.27)",
)
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_v4_state(monkeypatch):
    """Self-test result and the cached aiter entry points are process-global: start every test clean."""
    monkeypatch.setattr(impl, "_MHA_V4_SELFTEST", None)
    monkeypatch.setattr(impl, "_MHA_V4_OBJECT", {})
    # the kernel tests below use short and cross shapes: take every Skv unless a test sets the knob itself
    with attention_config_override(AttentionConfig(v4_min_seq_kv=0)):
        yield


def _set_gate(monkeypatch, on):
    set_attention_config(replace(get_attention_config(), v4_bf16_fwd=on))


def _set_min_skv(monkeypatch, value):
    set_attention_config(replace(get_attention_config(), v4_min_seq_kv=value))


def _reject(q, k, v, **over):
    """Call ``_mha_v4_reject_reason`` with the defaults of the supported case."""
    kw = dict(
        dropout_p=0.0,
        causal=False,
        window_size_left=-1,
        window_size_right=-1,
        bias=None,
        alibi_slopes=None,
        return_lse=True,
        return_softmax=False,
        sink=None,
        qkv_format="bshd",
        out=None,
    )
    kw.update(over)
    if kw["out"] is None:
        kw["out"] = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    return impl._mha_v4_reject_reason(q, k, v, **kw)


def _cpu_qkv(b=1, s=64, h=2, d=128, dtype=BF16, sk=None):
    sk = s if sk is None else sk
    return (
        torch.empty((b, s, h, d), dtype=dtype),
        torch.empty((b, sk, h, d), dtype=dtype),
        torch.empty((b, sk, h, d), dtype=dtype),
    )


# ---------------------------------------------------------------------------------------------
# host-only: fallback branches of the gate
# ---------------------------------------------------------------------------------------------


def test_reject_reason_accepts_supported_case():
    q, k, v = _cpu_qkv()
    assert _reject(q, k, v) is None


def test_reject_reason_accepts_strided_v_column_view():
    # v is a column view of a packed [B, S, 3, H, D] buffer (the Wan layout): the supported case.
    b, s, h, d = 2, 96, 2, 128
    qkv = torch.empty((b, s, 3, h, d), dtype=BF16)
    q = torch.empty((b, s, h, d), dtype=BF16)
    assert _reject(q, qkv[:, :, 1], qkv[:, :, 2]) is None


@pytest.mark.parametrize(
    "over",
    [
        {"causal": True},
        {"dropout_p": 0.1},
        {"return_softmax": True},
        {"return_lse": False},
        {"window_size_left": 8},
        {"window_size_right": 8},
        {"bias": object()},
        {"alibi_slopes": object()},
        {"sink": object()},
        {"qkv_format": "sbhd"},
        {"qkv_format": "bhsd"},
    ],
    ids=lambda o: next(iter(o)) + "=" + str(next(iter(o.values())))[:6],
)
def test_reject_reason_feature_fallbacks(over):
    q, k, v = _cpu_qkv()
    assert _reject(q, k, v, **over) is not None


def test_reject_reason_window_covering_all_keys_is_not_a_window():
    q, k, v = _cpu_qkv()
    assert _reject(q, k, v, window_size_left=k.size(1), window_size_right=k.size(1)) is None


def test_reject_reason_gqa():
    q = torch.empty((1, 64, 4, 128), dtype=BF16)
    k = torch.empty((1, 64, 2, 128), dtype=BF16)
    assert _reject(q, k, k.clone()) is not None


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_reject_reason_non_bf16(dtype):
    q, k, v = _cpu_qkv(dtype=dtype)
    assert _reject(q, k, v) is not None


@pytest.mark.parametrize("d", [64, 192])
def test_reject_reason_non_hd128(d):
    q, k, v = _cpu_qkv(d=d)
    assert _reject(q, k, v) is not None


def test_reject_reason_empty_and_noncontiguous_q():
    q, k, v = _cpu_qkv(s=0)
    assert _reject(q, k, v) is not None
    q, k, v = _cpu_qkv()
    assert _reject(q.transpose(1, 2).contiguous().transpose(1, 2), k, v) is not None  # q not contiguous


def test_reject_reason_misaligned_pointer():
    q, k, v = _cpu_qkv()
    flat = torch.empty(k.numel() + 8, dtype=BF16)
    k_off = flat[1 : 1 + k.numel()].view_as(k)  # 2-byte storage offset: data_ptr % 16 != 0
    assert k_off.data_ptr() % 16 != 0
    assert "alignment" in _reject(q, k_off, v)


def test_reject_reason_stride_not_multiple_of_8_elements():
    q, k, v = _cpu_qkv(b=1, s=64, h=2)
    flat = torch.empty(1 * 64 * (2 * 128 + 4) + 16, dtype=BF16)
    k_odd = flat.as_strided((1, 64, 2, 128), (64 * 260, 260, 128, 1))  # seq stride 260 = 4 mod 8
    assert "alignment" in _reject(q, k_odd, v)


def test_reject_reason_byte_stride_ge_4gib():
    # meta tensors: no memory is allocated, only strides matter. K batch stride 2**32 elements = 8 GiB.
    q = torch.empty((2, 64, 2, 128), dtype=BF16, device="meta")
    k = torch.empty_strided((2, 64, 2, 128), (2**32, 256, 128, 1), dtype=BF16, device="meta")
    assert "4 GiB" in _reject(q, k, k, out=torch.empty_like(q))
    # 2**30 elements = 2 GiB per batch: fits
    k_ok = torch.empty_strided((2, 64, 2, 128), (2**30, 256, 128, 1), dtype=BF16, device="meta")
    assert _reject(q, k_ok, k_ok, out=torch.empty_like(q)) is None


def test_reject_reason_q_tile_stride_ge_4gib():
    # contiguous Q whose 256-row tile stride (256 * stride(1) * 2 B) exceeds 32 bits
    h = 65536
    q = torch.empty((1, 2, h, 128), dtype=BF16, device="meta")
    assert "tile stride" in _reject(q, q, q, out=torch.empty_like(q))


# ---------------------------------------------------------------------------------------------
# host-only: gate state machine (self-test, arch, backend log)
# ---------------------------------------------------------------------------------------------


def _gate(q, k, v, out=None, **over):
    kw = dict(dropout_p=0.0, causal=False, wl=-1, wr=-1, return_softmax=False)
    kw.update(over)
    return impl._can_use_mha_v4_bf16(
        q, k, v, kw["dropout_p"], kw["causal"], kw["wl"], kw["wr"], None, None, True,
        kw["return_softmax"], None, "bshd", q if out is None else out,
    )  # fmt: skip


def test_gate_off_never_touches_v4(monkeypatch):
    _set_gate(monkeypatch, False)
    monkeypatch.setattr(
        impl.logger, "info", lambda *a, **k: pytest.fail("the default (gate off) path must be silent")
    )
    monkeypatch.setattr(
        impl.logger, "warning", lambda *a, **k: pytest.fail("the default (gate off) path must be silent")
    )
    monkeypatch.setattr(impl, "_mha_v4_selftest", lambda d: pytest.fail("self-test must not run"))
    q, k, v = _cpu_qkv()
    assert _gate(q, k, v) is False


def test_gate_non_cuda_tensor_falls_back(monkeypatch):
    _set_gate(monkeypatch, True)
    q, k, v = _cpu_qkv()
    assert _gate(q, k, v) is False


@pytest.mark.parametrize("failure", ["bad_result", "raises"])
def test_selftest_failure_disables_gate_and_logs_once(monkeypatch, failure):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []

    def selftest(device):
        calls.append(device)
        if failure == "raises":
            raise RuntimeError("no .co for this arch")
        return False, "max|dLSE|=1.5 vs v3"

    messages = []
    monkeypatch.setattr(impl, "_mha_v4_selftest", selftest)
    monkeypatch.setattr(impl.logger, "warning", lambda msg, **kw: messages.append((msg, kw)))
    assert impl._mha_v4_ready("cuda:0") is False
    assert impl._mha_v4_ready("cuda:0") is False
    assert len(calls) == 1  # cached: the self-test never reruns
    assert len(messages) == 1 and "self-test failed" in messages[0][0] and messages[0][1].get("once") is True


def test_selftest_success_is_cached(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []
    monkeypatch.setattr(impl, "_mha_v4_selftest", lambda d: (calls.append(d), (True, ""))[1])
    assert impl._mha_v4_ready("cuda:0") is True
    assert impl._mha_v4_ready("cuda:0") is True
    assert len(calls) == 1


def test_selftest_is_deferred_during_stream_capture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(impl, "_mha_v4_selftest", lambda d: pytest.fail("must not sync during capture"))
    assert impl._mha_v4_ready("cuda:0") is False
    assert impl._MHA_V4_SELFTEST is None  # not cached as a failure: the next eager call tests


# ---------------------------------------------------------------------------------------------
# host-only: custom-op fake impl (metadata Dynamo / AOT see)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sq,sk", [(1000, 1000), (1088, 512), (64, 77)])
def test_fake_impl_shape_stride(sq, sk):
    b, h = 2, 3
    q = torch.empty((b, sq, h, 128), dtype=BF16, device="meta")
    k = torch.empty((b, sk, h, 128), dtype=BF16, device="meta")
    out, lse, s_dmask, rng = impl._attention_aiter_forward_impl_fake(
        q, k, k, 0.0, 128**-0.5, False, -1, -1, None, None, True, False
    )
    assert out.shape == (b, sq, h, 128) and out.stride() == (sq * h * 128, h * 128, 128, 1)
    assert lse.shape == (b, h, sq) and lse.dtype == torch.float32 and lse.is_contiguous()
    assert s_dmask.shape == (0,) and s_dmask.dtype == BF16
    assert rng.shape == (2,) and rng.dtype == torch.int64


# ---------------------------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------------------------


def _rand_qkv(b, sq, sk, h, packed_v, seed=0):
    """bf16 q [b, sq, h, 128] contiguous; k, v either separate or column views of a packed buffer."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*s):
        return torch.randn(s, dtype=BF16, device="cuda", generator=g)

    q = rnd(b, sq, h, 128)
    if packed_v:
        kv = rnd(b, sk, 2, h, 128)
        return q, kv[:, :, 0], kv[:, :, 1]
    return q, rnd(b, sk, h, 128), rnd(b, sk, h, 128)


def _forward_op(q, k, v):
    return impl.attention_aiter_forward_impl(
        q, k, v, 0.0, q.size(-1) ** -0.5, False, -1, -1, None, None, True, False
    )


def _v3_reference(q, k, v):
    out = torch.empty_like(q)
    _, lse, _, _ = impl._get_aiter_attn_kernels()["flash_attn_forward"](
        q, k, v, 0.0, q.size(-1) ** -0.5, False, -1, -1, 0, None, None, None, None, None, True, False, out=out
    )
    return out, lse


def _count_v4_calls(monkeypatch):
    n = [0]
    real = impl._mha_v4_bf16_forward

    def wrapped(*a, **kw):
        n[0] += 1
        return real(*a, **kw)

    monkeypatch.setattr(impl, "_mha_v4_bf16_forward", wrapped)
    return n


def _relerr(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def _fwd_bwd(q, k, v, dout):
    """flash_attn_func on the AITER backend: (out, lse, dq, dk, dv)."""
    q, k, v = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    previous = GlobalBackendManager._attn_backend
    GlobalBackendManager._attn_backend = None if previous is None else dict(previous)
    GlobalBackendManager.set_attn_backend(BackendType.AITER, PrecisionType.BF16_FP16_FP32)
    try:
        out, lse = flash_attn_func(q, k, v, softmax_scale=q.size(-1) ** -0.5, causal=False, return_lse=True)
        out.backward(dout)
    finally:
        GlobalBackendManager._attn_backend = previous
    return out.detach(), lse.detach(), q.grad, k.grad, v.grad


# ---------------------------------------------------------------------------------------------
# GPU: correctness
# ---------------------------------------------------------------------------------------------


@requires_v4
@pytest.mark.parametrize("packed_v", [False, True], ids=["contig", "strided_v"])
def test_gate_off_is_v3_bit_identical(monkeypatch, packed_v):
    _set_gate(monkeypatch, False)
    n = _count_v4_calls(monkeypatch)
    q, k, v = _rand_qkv(1, 1000, 1000, 2, packed_v)
    out, lse, _, _ = _forward_op(q, k, v)
    ref_out, ref_lse = _v3_reference(q, k, v)
    assert n[0] == 0
    assert torch.equal(out, ref_out) and torch.equal(lse, ref_lse)


@requires_v4
@pytest.mark.parametrize(
    "sq,sk",
    [(1000, 1000), (1024, 1024), (1088, 1088), (1000, 512), (1088, 77), (1000, 257), (256, 64 * 5 + 1)],
    ids=lambda x: str(x),
)
@pytest.mark.parametrize("packed_v", [False, True], ids=["contig", "strided_v"])
def test_gate_on_forward_lse_match_v3(monkeypatch, sq, sk, packed_v):
    q, k, v = _rand_qkv(2, sq, sk, 2, packed_v)
    ref_out, ref_lse = _v3_reference(q, k, v)
    _set_gate(monkeypatch, True)
    _forward_op(q, k, v)  # warm up: runs the self-test
    n = _count_v4_calls(monkeypatch)
    out, lse, s_dmask, rng = _forward_op(q, k, v)
    assert n[0] == 1, "the v4 path was not taken"
    assert out.shape == q.shape and out.is_contiguous()
    assert lse.shape == (2, 2, sq) and lse.dtype == torch.float32 and lse.is_contiguous()
    assert s_dmask.shape == (0,)
    assert torch.equal(rng.cpu(), torch.zeros(2, dtype=torch.int64))
    assert (out.float() - ref_out.float()).abs().max().item() < 2e-2
    assert (lse - ref_lse).abs().max().item() < 5e-2
    assert _relerr(out, ref_out) < 1e-2


@requires_v4
def test_strided_v_correct_for_every_batch_head_position(monkeypatch):
    """v as a column view of a packed [B, S, 15360]-style buffer: every (b, h, s) must be read at its own
    address. Compare per (b, h) against fp32 attention, so a wrong stride shows up in the head it hits."""
    b, s, h = 2, 1000, 4
    g = torch.Generator(device="cuda").manual_seed(3)
    packed = torch.randn((b, s, 3 * h * 128), dtype=BF16, device="cuda", generator=g)  # [B, S, 3*H*D]
    q = packed[..., : h * 128].reshape(b, s, h, 128).contiguous()
    k = packed[..., h * 128 : 2 * h * 128].view(b, s, h, 128)
    v = packed[..., 2 * h * 128 :].view(b, s, h, 128)
    assert not v.is_contiguous() and v.stride(-1) == 1
    _set_gate(monkeypatch, True)
    _forward_op(q, k, v)
    n = _count_v4_calls(monkeypatch)
    out, lse, _, _ = _forward_op(q, k, v)
    assert n[0] == 1
    qf, kf, vf = (x.float().permute(0, 2, 1, 3) for x in (q, k, v))  # [B, H, S, D]
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * 128**-0.5
    ref_lse = torch.logsumexp(scores, dim=-1)
    ref = torch.matmul(torch.softmax(scores, dim=-1), vf).permute(0, 2, 1, 3)
    for bi in range(b):
        for hi in range(h):
            assert _relerr(out[bi, :, hi], ref[bi, :, hi]) < 1.5e-2, (bi, hi)
            assert (lse[bi, hi] - ref_lse[bi, hi]).abs().max().item() < 5e-2, (bi, hi)
    # sequence positions: the tail rows of the last partial tile
    assert _relerr(out[:, -40:], ref[:, -40:]) < 1.5e-2


@requires_v4
@pytest.mark.parametrize("sq,sk", [(1000, 1000), (1024, 1024), (1088, 1088), (1000, 512)])
def test_gate_on_backward_matches_v3(monkeypatch, sq, sk):
    q, k, v = _rand_qkv(1, sq, sk, 2, packed_v=True)
    dout = torch.randn(q.shape, dtype=BF16, device="cuda")
    _set_gate(monkeypatch, False)
    ref = _fwd_bwd(q, k, v, dout)
    _set_gate(monkeypatch, True)
    _fwd_bwd(q, k, v, dout)  # warm up (self-test)
    n = _count_v4_calls(monkeypatch)
    got = _fwd_bwd(q, k, v, dout)
    assert n[0] == 1, "the v4 path was not taken"
    # out / lse: bf16 noise; dq / dk / dv: v3 backward on a 4e-3-nat different LSE plus bf16 atomics
    assert _relerr(got[0], ref[0]) < 1e-2
    assert (got[1] - ref[1]).abs().max().item() < 5e-2
    for name, a, b_ in zip(("dq", "dk", "dv"), got[2:], ref[2:]):
        assert _relerr(a, b_) < 2e-2, name


@requires_v4
def test_deterministic_two_calls_bitwise_equal(monkeypatch):
    _set_gate(monkeypatch, True)
    q, k, v = _rand_qkv(1, 1088, 1088, 2, packed_v=True)
    o1, l1, _, _ = _forward_op(q, k, v)
    o2, l2, _, _ = _forward_op(q, k, v)
    assert torch.equal(o1, o2) and torch.equal(l1, l2)


# ---------------------------------------------------------------------------------------------
# GPU: fallbacks taken at the op level (the v4 entry must not be called, results are v3's)
# ---------------------------------------------------------------------------------------------


def _fallback_cases():
    return {
        "causal": dict(causal=True),
        "dropout": dict(dropout_p=0.1),
        "gqa": dict(h_kv=1),
        "fp16": dict(dtype=torch.float16),
        "hd64": dict(d=64),
        "window": dict(window=(16, 16)),
        "misaligned_ptr": dict(misaligned=True),
        "odd_stride": dict(odd_stride=True),
    }


@requires_v4
@pytest.mark.parametrize("case", list(_fallback_cases()))
def test_gate_on_fallback_branches_use_v3(monkeypatch, case):
    cfg = _fallback_cases()[case]
    d, dtype = cfg.get("d", 128), cfg.get("dtype", BF16)
    h, h_kv, s = 2, cfg.get("h_kv", 2), 256
    g = torch.Generator(device="cuda").manual_seed(5)
    q = torch.randn((1, s, h, d), dtype=dtype, device="cuda", generator=g)
    k = torch.randn((1, s, h_kv, d), dtype=dtype, device="cuda", generator=g)
    v = torch.randn((1, s, h_kv, d), dtype=dtype, device="cuda", generator=g)
    if cfg.get("misaligned"):
        flat = torch.randn(k.numel() + 8, dtype=BF16, device="cuda", generator=g)
        k = flat[1 : 1 + k.numel()].view_as(k)
        v = k.clone()
    if cfg.get("odd_stride"):
        flat = torch.randn(s * (h * d + 4) + 16, dtype=BF16, device="cuda", generator=g)
        k = flat.as_strided((1, s, h, d), (s * (h * d + 4), h * d + 4, d, 1))
        v = k.clone()
    _set_gate(monkeypatch, True)
    n = _count_v4_calls(monkeypatch)
    wl, wr = cfg.get("window", (-1, -1))
    dp, causal = cfg.get("dropout_p", 0.0), cfg.get("causal", False)
    out_buf = torch.empty_like(q)
    taken = _gate(q, k, v, out_buf, dropout_p=dp, causal=causal, wl=wl, wr=wr, return_softmax=dp > 0)
    assert taken is False, f"{case}: the gate must refuse"
    if case in ("misaligned_ptr", "odd_stride"):
        return  # the refusal is the contract; v3 itself may or may not accept such views
    out, lse, _, _ = impl.attention_aiter_forward_impl(
        q, k, v, dp, d**-0.5, causal, wl, wr, None, None, True, dp > 0
    )
    assert n[0] == 0, f"{case}: the v4 path must not be taken"
    assert out.shape == q.shape and torch.isfinite(out.float()).all()


@requires_cuda
def test_gate_on_non_gfx950_falls_back_without_raising(monkeypatch):
    _set_gate(monkeypatch, True)
    monkeypatch.setattr(impl, "_get_device_compute_capability", lambda device: (9, 4))
    monkeypatch.setattr(impl, "_mha_v4_selftest", lambda d: pytest.fail("self-test must not run off gfx950"))
    q = torch.randn((1, 128, 2, 128), dtype=BF16, device="cuda")
    assert _gate(q, q, q) is False


@requires_v4
def test_gate_on_failed_selftest_falls_back_to_v3(monkeypatch):
    _set_gate(monkeypatch, True)
    monkeypatch.setattr(impl, "_mha_v4_selftest", lambda d: (False, "forced"))
    n = _count_v4_calls(monkeypatch)
    q, k, v = _rand_qkv(1, 256, 256, 2, packed_v=False)
    out, lse, _, _ = _forward_op(q, k, v)
    ref_out, ref_lse = _v3_reference(q, k, v)
    assert n[0] == 0 and torch.equal(out, ref_out) and torch.equal(lse, ref_lse)


@requires_v4
def test_real_selftest_passes_on_this_machine():
    ok, why = impl._mha_v4_selftest(torch.device("cuda", torch.cuda.current_device()))
    assert ok, why


# ---------------------------------------------------------------------------------------------
# GPU: torch.compile
# ---------------------------------------------------------------------------------------------


@requires_v4
def test_torch_compile_no_graph_breaks(monkeypatch):
    _set_gate(monkeypatch, True)
    q, k, v = _rand_qkv(1, 1000, 1000, 2, packed_v=True)
    _forward_op(q, k, v)  # warm up (self-test) outside the compiled region

    def fn(q, k, v):
        out, lse, _, _ = _forward_op(q, k, v)
        return out, lse

    torch._dynamo.reset()
    try:
        explanation = torch._dynamo.explain(fn)(q, k, v)
        assert explanation.graph_break_count == 0, explanation.break_reasons
        compiled = torch.compile(fn, fullgraph=False)
        c_out, c_lse = compiled(q, k, v)
    finally:
        torch._dynamo.reset()
    e_out, e_lse = fn(q, k, v)
    assert torch.equal(c_out, e_out) and torch.equal(c_lse, e_lse)
    assert c_out.stride() == e_out.stride() and c_lse.shape == e_lse.shape


# ---------------------------------------------------------------------------------------------
# self-attention only: Skv < v4_min_seq_kv (default 1024) stays on v3
# ---------------------------------------------------------------------------------------------


def test_min_skv_default_is_1024(monkeypatch):
    assert AttentionConfig().v4_min_seq_kv == 1024


@pytest.mark.parametrize("sk,expect", [(512, True), (1000, True), (1023, True), (1024, False), (1088, False)])
def test_reject_reason_min_skv_boundary(monkeypatch, sk, expect):
    _set_min_skv(monkeypatch, 1024)
    q, k, v = _cpu_qkv(s=1088, sk=sk)
    why = _reject(q, k, v)
    assert (why == "cross-attention Skv < v4_min_seq_kv") is expect
    assert expect or why is None


def test_reject_reason_min_skv_zero_takes_cross(monkeypatch):
    _set_min_skv(monkeypatch, 0)
    q, k, v = _cpu_qkv(s=1088, sk=512)
    assert _reject(q, k, v) is None


@requires_v4
def test_gate_logs_min_skv_reason(monkeypatch):
    _set_gate(monkeypatch, True)
    _set_min_skv(monkeypatch, 1024)
    msgs = []
    monkeypatch.setattr(impl.logger, "info", lambda m, **kw: msgs.append((m, kw)))
    q, k, v = _rand_qkv(1, 1088, 512, 2, packed_v=False)
    assert _gate(q, k, v) is False
    assert (
        len(msgs) == 1
        and "cross-attention Skv < v4_min_seq_kv" in msgs[0][0]
        and msgs[0][1] == {"once": True}
    )


@requires_v4
def test_min_skv_cross_attention_falls_back_bit_identical(monkeypatch):
    q, k, v = _rand_qkv(1, 1088, 512, 2, packed_v=True)
    _set_gate(monkeypatch, False)
    off_out, off_lse, _, _ = _forward_op(q, k, v)
    _set_gate(monkeypatch, True)
    _set_min_skv(monkeypatch, 1024)
    _forward_op(q, k, v)
    n = _count_v4_calls(monkeypatch)
    out, lse, _, _ = _forward_op(q, k, v)
    assert n[0] == 0
    assert torch.equal(out, off_out) and torch.equal(lse, off_lse)


@requires_v4
def test_min_skv_zero_reenables_cross_attention(monkeypatch):
    q, k, v = _rand_qkv(1, 1088, 512, 2, packed_v=True)
    _set_gate(monkeypatch, True)
    _set_min_skv(monkeypatch, 0)
    _forward_op(q, k, v)
    n = _count_v4_calls(monkeypatch)
    _forward_op(q, k, v)
    assert n[0] == 1


@requires_v4
@pytest.mark.parametrize("sk,expect_v4", [(1000, False), (1024, True), (1088, True)])
def test_min_skv_boundary_takes_v4_from_1024(monkeypatch, sk, expect_v4):
    q, k, v = _rand_qkv(1, sk, sk, 2, packed_v=True)
    _set_gate(monkeypatch, True)
    _set_min_skv(monkeypatch, 1024)
    _forward_op(q, k, v)
    n = _count_v4_calls(monkeypatch)
    _forward_op(q, k, v)
    assert n[0] == int(expect_v4)


# ---------------------------------------------------------------------------------------------
# allow-list of aiter's fwd_hd128_bf16.co (host only)
# ---------------------------------------------------------------------------------------------

_GOOD_SHA1 = "d5477fe7829620ab364f4bf0ec39299e376f13bc"  # aiter v0.1.28 to v0.1.30
_GOOD_SHA1_V0_1_31 = "0832f3247cc9a5182323b030b5bafced54198082"  # aiter v0.1.31
_RACY_SHA1 = "c527bf4fb6a578e86bed5c71d56d64abdae16487"  # aiter v0.1.24.post1 .. v0.1.27


def test_allow_list_constants():
    assert impl._V4_OBJECT_SHA1_GOOD == frozenset({_GOOD_SHA1, _GOOD_SHA1_V0_1_31})
    assert _RACY_SHA1 in impl._V4_OBJECT_SHA1_RACY
    assert not impl._V4_OBJECT_SHA1_GOOD & impl._V4_OBJECT_SHA1_RACY


def test_object_verdict_by_sha1():
    assert impl._v4_object_sha1_verdict(_GOOD_SHA1) == (True, "")
    assert impl._v4_object_sha1_verdict(_GOOD_SHA1_V0_1_31) == (True, "")
    ok, why = impl._v4_object_sha1_verdict(_RACY_SHA1)
    assert not ok and "race" in why and _RACY_SHA1[:8] in why
    ok, why = impl._v4_object_sha1_verdict("0" * 40)
    assert not ok and "not on the list" in why


def _object_file(tmp_path, monkeypatch, content=b"v4 object", good=False, racy=False):
    """A stand-in object on disk; the allow-list (or the racy set) is pointed at its sha1."""
    f = tmp_path / "fwd_hd128_bf16.co"
    f.write_bytes(content)
    sha1 = hashlib.sha1(content).hexdigest()
    monkeypatch.setattr(impl, "_V4_OBJECT_SHA1_GOOD", frozenset({sha1}) if good else frozenset())
    monkeypatch.setattr(impl, "_V4_OBJECT_SHA1_RACY", frozenset({sha1}) if racy else frozenset())
    monkeypatch.setattr(impl, "_v4_object_path", lambda: str(f))
    return f


def _warnings(monkeypatch):
    msgs = []
    # logger.warning(fmt, *args) is also called by other code (the one-time aiter version check): accept %-style args
    monkeypatch.setattr(
        impl.logger, "warning", lambda msg, *a, **kw: msgs.append(((msg % a) if a else msg, kw))
    )
    return msgs


def test_object_ok_allow_listed_object_passes_silently(tmp_path, monkeypatch):
    _object_file(tmp_path, monkeypatch, good=True)
    msgs = _warnings(monkeypatch)
    assert impl._mha_v4_object_ok() is True and impl._mha_v4_object_ok() is True
    assert msgs == []


@pytest.mark.parametrize("racy", [False, True], ids=["unknown", "racy"])
def test_object_ok_refuses_with_one_warning(tmp_path, monkeypatch, racy):
    _object_file(tmp_path, monkeypatch, racy=racy)
    msgs = _warnings(monkeypatch)
    assert impl._mha_v4_object_ok() is False
    assert impl._mha_v4_object_ok() is False
    assert len(msgs) == 1 and msgs[0][1].get("once") is True
    assert "using v3" in msgs[0][0] and ("race" in msgs[0][0]) is racy


def test_object_ok_hashes_the_file_once(tmp_path, monkeypatch):
    f = _object_file(tmp_path, monkeypatch, good=True)
    assert impl._mha_v4_object_ok() is True
    f.write_bytes(b"changed after the first check")  # the verdict is cached per path for the process
    assert impl._mha_v4_object_ok() is True


def test_object_ok_follows_the_object_path(tmp_path, monkeypatch):
    f = _object_file(tmp_path, monkeypatch, good=True)
    _warnings(monkeypatch)
    assert impl._mha_v4_object_ok() is True
    other = tmp_path / "other.co"
    other.write_bytes(b"another object")
    monkeypatch.setattr(impl, "_v4_object_path", lambda: str(other))
    assert (
        impl._mha_v4_object_ok() is False
    )  # a different object (e.g. another AITER_META_DIR) is judged on its own sha1
    monkeypatch.setattr(impl, "_v4_object_path", lambda: str(f))
    assert impl._mha_v4_object_ok() is True


def test_object_ok_refuses_a_missing_file_and_a_path_lookup_error(tmp_path, monkeypatch):
    msgs = _warnings(monkeypatch)
    monkeypatch.setattr(impl, "_v4_object_path", lambda: str(tmp_path / "absent.co"))
    assert impl._mha_v4_object_ok() is False
    assert "cannot read" in msgs[-1][0]

    def no_aiter():
        raise ImportError("no aiter")

    monkeypatch.setattr(impl, "_v4_object_path", no_aiter)
    assert impl._mha_v4_object_ok() is False
    assert "cannot locate" in msgs[-1][0] and len(msgs) == 2


def test_gate_refuses_before_the_selftest_when_the_object_is_not_allow_listed(tmp_path, monkeypatch):
    """The racy object must never be launched, not even by the self-test: the allow-list comes first."""
    import types

    _object_file(tmp_path, monkeypatch, racy=True)
    _set_gate(monkeypatch, True)
    msgs = _warnings(monkeypatch)
    infos = []
    monkeypatch.setattr(impl.logger, "info", lambda m, **kw: infos.append(m))
    monkeypatch.setattr(impl, "_mha_v4_arch_ok", lambda device: True)
    monkeypatch.setattr(
        impl, "_mha_v4_selftest", lambda d: pytest.fail("self-test must not launch the object")
    )
    monkeypatch.setattr(impl, "_mha_v4_bf16_forward", lambda *a, **k: pytest.fail("v4 must not run"))
    q = types.SimpleNamespace(is_cuda=True, device="cuda:0")
    for _ in range(2):
        assert _gate(q, q, q) is False
    assert len(msgs) == 1 and "race" in msgs[0][0]  # one warning for any number of calls
    assert all("not allow-listed" in m for m in infos)


def test_gate_off_does_not_look_at_the_object(monkeypatch):
    _set_gate(monkeypatch, False)
    monkeypatch.setattr(
        impl, "_v4_object_path", lambda: pytest.fail("the object must not be read with the gate off")
    )
    q, k, v = _cpu_qkv()
    assert _gate(q, k, v) is False


def test_gate_reads_no_environment_variable():
    import inspect
    import re

    src = inspect.getsource(impl)
    assert not re.search(r"os\.environ|getenv|common\.envs|envs\.", src)


# ---------------------------------------------------------------------------------------------
# GPU: the installed object is the racy one (aiter <= v0.1.27, e.g. Turbo's current pin): refuse, run v3
# ---------------------------------------------------------------------------------------------


@requires_racy_object
@pytest.mark.parametrize("packed_v", [False, True], ids=["contig", "strided_v"])
def test_racy_object_is_refused_and_v3_runs_bitwise(monkeypatch, packed_v):
    _set_gate(monkeypatch, True)
    msgs = _warnings(monkeypatch)
    n = _count_v4_calls(monkeypatch)
    monkeypatch.setattr(
        impl, "_mha_v4_selftest", lambda d: pytest.fail("the racy object must not be launched")
    )
    q, k, v = _rand_qkv(1, 1088, 1088, 2, packed_v)
    out, lse, _, _ = _forward_op(q, k, v)
    out2, lse2, _, _ = _forward_op(q, k, v)
    ref_out, ref_lse = _v3_reference(q, k, v)
    assert n[0] == 0
    assert torch.equal(out, ref_out) and torch.equal(lse, ref_lse)
    assert torch.equal(out2, ref_out) and torch.equal(lse2, ref_lse)
    race_msgs = [
        m for m in msgs if "race" in m[0]
    ]  # other one-time warnings (aiter version check) may precede it
    assert len(race_msgs) == 1


@requires_v4
def test_installed_object_is_on_the_allow_list():
    assert impl._mha_v4_object_ok() is True


# ---------------------------------------------------------------------------------------------
# allow-list upkeep (host only; runs wherever aiter is installed, never skips on a new object)
# ---------------------------------------------------------------------------------------------


def _aiter_version():
    from importlib import metadata

    from packaging.version import Version

    for name in ("amd-aiter", "aiter"):
        try:
            return Version(metadata.version(name))
        except (metadata.PackageNotFoundError, ValueError):
            continue
    return None


def test_installed_aiter_object_is_known():
    """An aiter bump that ships a v4 object this list has not seen fails HERE (CI), instead of silently turning the gate off:
    the object of aiter >= 0.1.28 must be on the good list, and no installed object may be unknown. aiter missing: nothing to check."""
    version = _aiter_version()
    if version is None:
        return
    try:
        path = impl._v4_object_path()
        with open(path, "rb") as f:
            sha1 = hashlib.sha1(f.read()).hexdigest()
    except Exception:  # noqa: BLE001 - no gfx950 object in this install: nothing to check
        return
    known = impl._V4_OBJECT_SHA1_GOOD | impl._V4_OBJECT_SHA1_RACY
    assert sha1 in known, (
        f"aiter {version} ships an unknown fwd_hd128_bf16.co ({sha1}): check it and add it to the allow-list"
    )
    if version >= _v0_1_28():
        assert sha1 in impl._V4_OBJECT_SHA1_GOOD, (
            f"aiter {version} should ship the race-free object, got {sha1}"
        )


def _v0_1_28():
    from packaging.version import Version

    return Version("0.1.28")
