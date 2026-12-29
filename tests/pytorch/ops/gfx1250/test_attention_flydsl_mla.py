###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL attention on gfx1250 (MI455X) at the DeepSeek-V3 MLA head dims (qk 192, v 128).

The gate, routing, launch and tracing tests patch the arch probe and use meta or CPU tensors, so
they run anywhere. The numeric tests need a gfx1250 card; their fp32 reference runs on the CPU.
"""

import contextlib
import sys

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.attention import (
    attention_flydsl_gfx1250_mla_impl as mla_impl,
)
from primus_turbo.pytorch.kernels.attention import attention_impl
from primus_turbo.pytorch.kernels.attention.attention_impl import (
    FlashAttnDenseDispatcher,
    resolve_flash_attn_backend,
)
from primus_turbo.pytorch.ops import flash_attn_func
from primus_turbo.pytorch.ops.attention import flash_attn_interface
from tests.pytorch.ops.attention_helper import pinned_backend_takes
from tests.pytorch.test_utils import compute_snr

_KERNELS = "primus_turbo.flydsl.attention.gfx1250.mla"
# Taken when pytest imports this module, before any test runs.
_KERNEL_MODULES_AT_IMPORT = sorted(m for m in sys.modules if m == _KERNELS or m.startswith(_KERNELS + "."))

needs_gfx1250 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()), reason="needs a gfx1250 (MI455X) GPU"
)

D_QK, D_V = 192, 128
MLA_SCALE = 0.1352337788608801  # DeepSeek-V3: yarn mscale**2 / sqrt(192)
_QKV_DIMS = (("q", D_QK), ("k", D_QK), ("v", D_V))


def _meta(b=1, sq=256, skv=256, h=2, hkv=None, d_qk=D_QK, d_v=D_V, dtype=torch.bfloat16, layout="bshd"):
    """[b, s, h, d]-shaped meta q, k, v whose bytes are in ``layout`` order."""

    def make(s, heads, d):
        if layout == "sbhd":
            return torch.empty(s, b, heads, d, dtype=dtype, device="meta").transpose(0, 1)
        if layout == "bhsd":
            return torch.empty(b, heads, s, d, dtype=dtype, device="meta").transpose(1, 2)
        return torch.empty(b, s, heads, d, dtype=dtype, device="meta")

    hkv = h if hkv is None else hkv
    return make(sq, h, d_qk), make(skv, hkv, d_qk), make(skv, hkv, d_v)


@pytest.fixture(autouse=True)
def _flydsl_backward(monkeypatch):
    """These tests cover the FlyDSL kernels: an exported PRIMUS_TURBO_MLA_BWD_IMPL=hk must not route the backward to
    the HipKittens kernels (test_attention_hipkittens_mla covers those)."""
    monkeypatch.delenv("PRIMUS_TURBO_MLA_BWD_IMPL", raising=False)
    envs.reset_cache("PRIMUS_TURBO_MLA_BWD_IMPL")


def _on_gfx1250(monkeypatch):
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: True)
    monkeypatch.setattr(flash_attn_interface, "is_gfx1250", lambda: True)


def _gate(monkeypatch, q, k, v, **kwargs):
    _on_gfx1250(monkeypatch)
    return attention_impl.DenseAttnFwdFlydslBackend.can_handle(q, k=k, v=v, **{"causal": True, **kwargs})


def _resolve_kwargs(q, k, v, qkv_format="bshd"):
    return dict(q=q, k=k, v=v, causal=True, window_size=(-1, -1), qkv_format=qkv_format, needs_backward=True)


@contextlib.contextmanager
def _pinned_flydsl():
    """Pin FLYDSL, so a refusal raises instead of running another backend."""
    GlobalBackendManager.set_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        yield
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)


def _reference(q, k, v, dout, scale):
    """fp32 attention, lse and gradients on the CPU: MHA, bottom-right causal, [b, s, h, d]."""
    with torch.enable_grad():
        q, k, v = (t.detach().cpu().float().requires_grad_() for t in (q, k, v))
        sq, skv = q.shape[1], k.shape[1]
        s = torch.einsum("bqhd,bkhd->bhqk", q, k) * scale
        s = s.masked_fill(torch.ones(sq, skv, dtype=torch.bool).triu(skv - sq + 1), float("-inf"))
        lse = torch.logsumexp(s, -1)
        out = torch.einsum("bhqk,bkhd->bqhd", s.softmax(-1), v)
        out.backward(dout.cpu().float())
    return out.detach(), lse.detach(), q.grad, k.grad, v.grad


def _reference_by_heads(q, k, v, dout, scale, heads=4):
    """_reference in chunks of heads: one 4096 x 4096 fp32 score matrix is 64 MiB per head."""
    parts = [
        _reference(*(t[:, :, i : i + heads] for t in (q, k, v, dout)), scale)
        for i in range(0, q.shape[2], heads)
    ]
    return tuple(torch.cat([p[j] for p in parts], dim=1 if j == 1 else 2) for j in range(5))


def _inputs(b, sq, skv, h, layout="sbhd", seed=0):
    """bf16 CPU q, k, v, dout, [b, s, h, d]-shaped with bytes in ``layout`` order."""
    g = torch.Generator().manual_seed(seed)

    def make(s, d):
        if layout == "sbhd":
            return torch.randn(s, b, h, d, generator=g).to(torch.bfloat16).transpose(0, 1)
        if layout == "bhsd":
            return torch.randn(b, h, s, d, generator=g).to(torch.bfloat16).transpose(1, 2)
        return torch.randn(b, s, h, d, generator=g).to(torch.bfloat16)

    return make(sq, D_QK), make(skv, D_QK), make(skv, D_V), make(sq, D_V)


# ---------------------------------------------------------------------------
# Gate and dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["bshd", "sbhd", "bhsd"])
@pytest.mark.parametrize(
    ("dims", "kwargs"),
    [
        pytest.param((2, 4096, 4096, 128), {"softmax_scale": MLA_SCALE}, id="dsv3_b2"),
        pytest.param((1, 4096, 4096, 128), {"softmax_scale": MLA_SCALE}, id="dsv3_b1"),
        pytest.param((1, 32768, 32768, 128), {"softmax_scale": MLA_SCALE}, id="dsv3_s32768"),
        pytest.param((1, 32768, 32768, 170), {}, id="k_just_under_2gib"),
        pytest.param((1, 256, 512, 2), {}, id="sq_lt_skv"),
        pytest.param((1, 64, 64, 1), {"window_size": (-1, 0)}, id="smallest_causal_as_window"),
        pytest.param((1, 64, 64, 58254), {}, id="s64_padded_k_just_under_4gib"),
    ],
)
def test_gate_accepts(monkeypatch, dims, kwargs, layout):
    q, k, v = _meta(*dims, layout=layout)
    assert _gate(monkeypatch, q, k, v, qkv_format=layout, **kwargs) is True


@pytest.mark.parametrize(
    ("tensors", "kwargs"),
    [
        pytest.param({"dtype": torch.float16}, {}, id="fp16"),
        pytest.param({"d_v": 192}, {}, id="v_192"),
        # Head dims 64, 96 and 128 belong to the other gfx1250 family (test_attention_flydsl_mha.py); 80 to neither.
        pytest.param({"d_qk": 80, "d_v": 80}, {}, id="head_dim_80"),
        pytest.param({"hkv": 1}, {}, id="gqa"),
        pytest.param({"sq": 96, "skv": 96}, {}, id="sq_not_multiple_of_64"),
        pytest.param({"skv": 288}, {}, id="skv_not_multiple_of_64"),
        pytest.param({"sq": 512}, {}, id="sq_gt_skv"),
        pytest.param({"sq": 32768, "skv": 32768, "h": 171}, {}, id="k_over_2gib"),
        pytest.param({"b": 2, "sq": 32768, "skv": 32768, "h": 128}, {}, id="dsv3_b2_s32768"),
        # seqlen_kv 64: k_dkdv pads k to 192 rows, three times its size (under 2 GiB here)
        pytest.param({"sq": 64, "skv": 64, "h": 58255}, {}, id="s64_padded_k_over_4gib"),
        pytest.param({"b": 456, "sq": 64, "skv": 64, "h": 128}, {}, id="s64_padded_k_over_4gib_b456"),
        pytest.param({"b": 512, "sq": 64, "skv": 64, "h": 128}, {}, id="batch_times_heads_65536"),
        pytest.param({"b": 0}, {}, id="empty_batch"),
        pytest.param({"h": 0}, {}, id="no_heads"),
        pytest.param({}, {"causal": False}, id="non_causal"),
        pytest.param({}, {"causal": False, "window_size": (-1, 0)}, id="window_without_causal"),
        pytest.param({}, {"window_size": (128, 0)}, id="sliding_window"),
        pytest.param({}, {"window_size": (-1, 64)}, id="right_window"),
        pytest.param({}, {"softmax_scale": True}, id="bool_scale"),
        pytest.param({}, {"softmax_scale": torch.tensor(0.1)}, id="tensor_scale"),
        pytest.param({}, {"dropout_p": 0.1}, id="dropout"),
        pytest.param({}, {"bias": torch.empty(1)}, id="bias"),
        pytest.param({}, {"alibi_slopes": torch.empty(2)}, id="alibi"),
        pytest.param({}, {"sink": torch.empty(2)}, id="sink"),
        pytest.param({}, {"return_softmax": True}, id="return_softmax"),
    ],
)
def test_gate_refuses(monkeypatch, tensors, kwargs):
    q, k, v = _meta(**tensors)
    assert _gate(monkeypatch, q, k, v, **kwargs) is False


@pytest.mark.parametrize(
    ("b", "s", "h", "accepted"),
    [
        (2, 4096, 128, True),
        (2, 32768, 128, False),
        (3, 128, 14563, True),  # k just under 2 GiB
        (3, 128, 14564, False),
        (2, 64, 29127, True),  # k padded to 192 rows just under 4 GiB
        (2, 64, 29128, False),
        (512, 64, 128, False),
    ],
)
def test_gate_verdict_depends_on_batch_times_heads(b, s, h, accepted):
    """b > 1 SBHD storage reaches the kernels as [1, s, b * h, d]. The gate judges the op's shape and the backward's
    entry the kernels': they give one verdict because every size rule is on batch * heads."""
    from primus_turbo.flydsl.attention.gfx1250.mla import bwd

    assert (bwd.shape_unsupported_reason(b, s, s, h) is None) == accepted
    assert (bwd.shape_unsupported_reason(1, s, s, b * h) is None) == accepted


def test_gate_keeps_batch_times_heads_in_the_16_bit_grid():
    """batch * heads is a dimension of the kernels' launch grids, which are 16-bit there: a launch of 65536 runs no
    workgroup and reports nothing. The rule is the first size rule, whatever the others allow."""
    from primus_turbo.flydsl.attention.gfx1250.mla import bwd

    for dims in ((1, 64, 64, 65536), (256, 64, 64, 256), (65536, 64, 64, 1), (1, 4096, 4096, 65536)):
        assert "under 65536" in bwd.shape_unsupported_reason(*dims), dims
    assert "under 65536" not in bwd.shape_unsupported_reason(1, 64, 64, 65535)  # (k padded to 192 rows)


def test_gate_refuses_mismatched_tensors(monkeypatch):
    q, k, v = _meta()
    _, k2, v2 = _meta(b=2)
    assert _gate(monkeypatch, q, k2, v2) is False  # batch
    assert _gate(monkeypatch, q, k, _meta(skv=512)[2]) is False  # v seqlen != k seqlen
    assert _gate(monkeypatch, q, k.to(torch.float16), v) is False  # mixed dtypes
    assert _gate(monkeypatch, q[0], k[0], v[0]) is False  # 3-D
    assert _gate(monkeypatch, q, torch.empty(k.shape, dtype=k.dtype), v) is False  # device
    assert _gate(monkeypatch, q, None, v) is False and _gate(monkeypatch, q, k, None) is False


@pytest.mark.parametrize(
    "dims",
    [
        pytest.param((2, 4096, 4096, 128), id="dsv3_b2"),
        pytest.param((1, 32768, 32768, 128), id="dsv3_s32768"),
    ],
)
@pytest.mark.parametrize("layout", ["bshd", "sbhd"])
def test_unpinned_mla_call_resolves_to_flydsl(monkeypatch, layout, dims):
    _on_gfx1250(monkeypatch)
    q, k, v = _meta(*dims, layout=layout)
    assert resolve_flash_attn_backend(False, None, **_resolve_kwargs(q, k, v, layout)) == BackendType.FLYDSL


@pytest.mark.parametrize(
    "tensors",
    [pytest.param({"sq": 96, "skv": 96}, id="sq_96"), pytest.param({"d_qk": 80, "d_v": 80}, id="hd80")],
)
def test_pinned_flydsl_refuses_instead_of_falling_back(monkeypatch, tensors):
    _on_gfx1250(monkeypatch)
    q, k, v = _meta(**tensors)
    assert pinned_backend_takes(BackendType.FLYDSL, **_resolve_kwargs(q, k, v)) is False


@pytest.mark.parametrize(
    ("tensors", "kwargs"),
    [
        pytest.param({}, {"dropout_p": 0.1}, id="dropout"),
        pytest.param({}, {"window_size": (128, 0)}, id="sliding_window"),
        pytest.param({}, {"window_size": (-1, 64)}, id="right_window"),
        pytest.param({}, {"return_attn_probs": True}, id="return_attn_probs"),
        pytest.param({}, {"softmax_scale": True}, id="bool_scale"),
        pytest.param({"d_qk": 80, "d_v": 80}, {}, id="hd80"),
        pytest.param({"skv": 288}, {}, id="skv_not_multiple_of_64"),
    ],
)
def test_flash_attn_func_refuses_without_the_gate(monkeypatch, tensors, kwargs):
    """FlashAttnFunc.apply is reachable without the gate, so its gfx1250 branch checks again."""
    _on_gfx1250(monkeypatch)
    monkeypatch.setattr(flash_attn_interface, "resolve_flash_attn_backend", lambda **kw: BackendType.FLYDSL)
    q, k, v = _meta(**tensors)
    with pytest.raises(ValueError, match="gfx1250 flydsl attention"):
        flash_attn_func(q, k, v, **{"causal": True, **kwargs})


def test_flash_attn_func_refuses_mixed_devices_without_the_gate(monkeypatch):
    """A launch must never see another device's pointers, so apply() checks the devices too."""
    _on_gfx1250(monkeypatch)
    monkeypatch.setattr(flash_attn_interface, "resolve_flash_attn_backend", lambda **kw: BackendType.FLYDSL)
    q, k, v = _meta()
    with pytest.raises(ValueError, match="gfx1250 flydsl attention: q/k/v must be on one device"):
        flash_attn_func(torch.empty(q.shape, dtype=q.dtype), k, v, causal=True)


@pytest.mark.parametrize(
    ("entry", "change", "match"),
    [
        pytest.param("fwd", {"causal": False}, "causal attention only", id="fwd_non_causal"),
        pytest.param(
            "fwd", {"k": torch.empty(1, 256, 2, D_QK, dtype=torch.bfloat16)}, "one device", id="fwd_devices"
        ),
        pytest.param("fwd", {"b": 0}, "must be positive", id="fwd_empty_batch"),
        pytest.param(
            "fwd",
            {
                "k": torch.empty(1, 288, 2, D_QK, dtype=torch.bfloat16, device="meta"),
                "v": torch.empty(1, 288, 2, D_V, dtype=torch.bfloat16, device="meta"),
            },
            "multiples of 64",
            id="fwd_skv_not_multiple_of_64",
        ),
        pytest.param(
            "fwd",
            {
                name: torch.empty(1, 65536, 128, d, dtype=torch.bfloat16, device="meta")
                for name, d in _QKV_DIMS
            },
            "under 2 GiB",
            id="fwd_out_2gib",
        ),
        pytest.param(
            "fwd",
            {
                name: torch.empty(1, 64, 65536, d, dtype=torch.bfloat16, device="meta")
                for name, d in _QKV_DIMS
            },
            "under 65536",
            id="fwd_heads_16_bit_grid",
        ),
        pytest.param(
            "fwd",
            {
                name: torch.empty(65536, 64, 1, d, dtype=torch.bfloat16, device="meta")
                for name, d in _QKV_DIMS
            },
            "under 65536",
            id="fwd_batch_16_bit_grid",
        ),
        pytest.param("bwd", {"causal": False}, "causal attention only", id="bwd_non_causal"),
        pytest.param("bwd", {"lse": torch.empty(1, 2, 256)}, "one device", id="bwd_devices"),
        pytest.param("bwd", {"b": 0}, "must be positive", id="bwd_empty_batch"),
        pytest.param(
            "bwd", {"lse": torch.empty(1, 256, 2, device="meta")}, "do not match", id="bwd_lse_layout"
        ),
        pytest.param(
            "bwd", {"dout": torch.empty(1, 256, 2, D_V, device="meta")}, "dout must be", id="bwd_fp32_dout"
        ),
        pytest.param(
            "bwd",
            {
                **{
                    name: torch.empty(1, 64, 58255, d, dtype=torch.bfloat16, device="meta")
                    for name, d in (*_QKV_DIMS, ("dout", D_V), ("out", D_V))
                },
                "lse": torch.empty(1, 58255, 64, device="meta"),
            },
            "under 4 GiB",
            id="bwd_s64_padded_k_4gib",
        ),
    ],
)
def test_kernel_entries_raise_value_error(entry, change, match):
    """The kernel package's entries refuse what their kernels cannot run with ValueError, which
    python -O keeps, before anything is allocated or launched."""
    from primus_turbo.flydsl.attention.gfx1250.mla import bwd, fwd

    change = dict(change)
    b, causal = change.pop("b", 1), change.pop("causal", True)
    q, k, v = _meta(b)
    out = torch.empty(b, 256, 2, D_V, dtype=torch.bfloat16, device="meta")
    args = dict(dout=out, q=q, k=k, v=v, out=out, lse=torch.empty(b, 2, 256, device="meta"))
    args.update(change)
    with pytest.raises(ValueError, match=match):
        if entry == "fwd":
            fwd.flash_attn_mla_fwd(args["q"], args["k"], args["v"], MLA_SCALE, causal=causal)
        else:
            bwd.flash_attn_mla_bwd(**args, softmax_scale=MLA_SCALE, causal=causal)


@pytest.mark.parametrize("layout", ["bshd", "sbhd"])
def test_gfx1250_mla_code_is_not_consulted_on_gfx950(monkeypatch, layout):
    """On gfx950 the gfx1250 MLA gate and kernels are never consulted: MLA head dims go to the
    gfx950 MLA FlyDSL kernels in either byte order, and head dim 128 still goes to the gfx950
    FlyDSL kernels in SBHD storage only."""

    def forbidden(*args, **kwargs):
        raise AssertionError("gfx1250 MLA code consulted on gfx950")

    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: False)
    monkeypatch.setattr(attention_impl, "get_device_compute_capability", lambda: (9, 5))
    monkeypatch.setattr(attention_impl, "flydsl_gfx1250_mla_unsupported_reason", forbidden)
    monkeypatch.setattr(mla_impl, "_bwd", forbidden)
    q, k, v = _meta(2, 4096, 4096, 128, layout=layout)
    assert resolve_flash_attn_backend(False, None, **_resolve_kwargs(q, k, v, layout)) == BackendType.FLYDSL
    q, k, v = _meta(2, 4096, 4096, 128, d_qk=128, d_v=128, layout=layout)
    got = resolve_flash_attn_backend(False, None, **_resolve_kwargs(q, k, v, layout))
    assert got == (BackendType.FLYDSL if layout == "sbhd" else BackendType.AITER)


def test_gfx950_flydsl_kernels_are_not_offered_to_gfx1250(monkeypatch):
    """gfx1250's capability compares greater than gfx950's; the gfx950 gate tests for equality."""
    monkeypatch.setattr(attention_impl, "get_device_compute_capability", lambda: (12, 5))
    q, k, _ = (t.reshape(-1, 2, 128) for t in _meta(2, 256, 256, 2, d_qk=128, d_v=128))
    cu = torch.tensor([0, 256, 512], dtype=torch.int32)
    varlen = attention_impl.VarlenAttnFwdFlydslBackend
    assert varlen.can_handle(q, k=k, cu_seqlens_q=cu, cu_seqlens_k=cu, causal=True) is False


def test_autotune_key_tells_eligibility_apart():
    """A tune-cache hit replays a backend without can_handle, so what FlyDSL's gate reads is keyed."""
    make_key = FlashAttnDenseDispatcher.make_key
    q, k, v = _meta(2, 4096, 4096, 128)
    base = dict(q=q, k=k, v=v, causal=True, window_size=(-1, -1), qkv_format="bshd")
    _, k_long, v_long = _meta(2, 4096, 8192, 128)
    variants = [
        dict(base, v=_meta(2, 4096, 4096, 128, d_v=192)[2]),
        dict(base, k=k_long, v=v_long),
        dict(base, dropout_p=0.1),
        dict(base, bias=torch.empty(1)),
        dict(base, alibi_slopes=torch.empty(128)),
    ]
    assert make_key(**base) == make_key(**dict(base, **dict(zip("qkv", _meta(2, 4096, 4096, 128)))))
    assert all(make_key(**kwargs) != make_key(**base) for kwargs in variants)


def test_execute_runs_the_mla_forward(monkeypatch):
    """DenseAttnFwdFlydslBackend.execute, the autotune path, runs the MLA forward on gfx1250."""
    _on_gfx1250(monkeypatch)
    monkeypatch.setattr(mla_impl, "_forward_op", mla_impl._forward_op_fake)
    q, k, v = _meta(2, 256, 256, 4, layout="sbhd")
    backend = attention_impl.DenseAttnFwdFlydslBackend
    out, lse = backend.execute(q, k, v, MLA_SCALE, True, (-1, -1))
    assert out.shape == (2, 256, 4, D_V) and lse.shape == (2, 4, 256)
    assert backend.execute(q, k, v, MLA_SCALE, True, (-1, -1), return_lse=False).shape == out.shape


@pytest.mark.parametrize("scale", [None, MLA_SCALE])
@pytest.mark.parametrize("layout", ["sbhd", "bshd", "bhsd"])
def test_flash_attn_func_runs_the_mla_kernels(monkeypatch, layout, scale):
    """b > 1 SBHD storage reaches the kernels folded to [1, s, b*h, d] and BSHD storage as it is,
    both without a copy; other byte orders are copied. Results come back [b, s, h, d] (SBHD views
    when folded), the default scale is 192**-0.5, and the gfx950 kernels are never reached. The
    kernels are replaced by the CPU reference on the kernel layout."""
    _on_gfx1250(monkeypatch)
    calls = []

    def fwd(q, k, v, softmax_scale, causal):
        calls.append(("fwd", tuple(q.shape), q.is_contiguous(), q.data_ptr(), softmax_scale, causal))
        out, lse, *_ = _reference(q, k, v, torch.zeros(*q.shape[:3], D_V), softmax_scale)
        return out.to(q.dtype).contiguous(), lse.contiguous()  # as the kernels return them

    def bwd(dout, q, k, v, out, lse, softmax_scale, causal):
        calls.append(
            ("bwd", tuple(dout.shape), dout.is_contiguous(), dout.data_ptr(), tuple(lse.shape), softmax_scale)
        )
        return tuple(g.to(q.dtype).contiguous() for g in _reference(q, k, v, dout, softmax_scale)[2:])

    def forbidden(*args, **kwargs):
        raise AssertionError("gfx950 FlyDSL kernels reached on gfx1250")

    monkeypatch.setattr(mla_impl, "_forward_op", fwd)
    monkeypatch.setattr(mla_impl, "_backward_op", bwd)
    monkeypatch.setattr(flash_attn_interface, "flash_attn_sbhd_flydsl_forward_impl", forbidden)
    monkeypatch.setattr(flash_attn_interface, "flash_attn_sbhd_flydsl_backward_impl", forbidden)

    b, s, h = 2, 128, 4
    q, k, v, dout = _inputs(b, s, s, h, layout=layout)
    for t in (q, k, v):
        t.requires_grad_()
    with _pinned_flydsl():
        out, lse = flash_attn_func(q, k, v, softmax_scale=scale, causal=True, return_lse=True)
    out.backward(dout)

    used = D_QK**-0.5 if scale is None else scale
    fold = layout == "sbhd"
    kshape = (1, s, b * h) if fold else (b, s, h)
    q_ptr, dout_ptr = calls[0][3], calls[1][3]
    assert calls == [
        ("fwd", kshape + (D_QK,), True, q_ptr, used, True),
        ("bwd", kshape + (D_V,), True, dout_ptr, (kshape[0], kshape[2], s), used),
    ]
    copied = layout == "bhsd"
    assert (q_ptr == q.data_ptr(), dout_ptr == dout.data_ptr()) == (not copied, not copied)
    for x in (out, q.grad, k.grad, v.grad):
        assert x.transpose(0, 1).is_contiguous() == fold
    ref = _reference(q, k, v, dout, used)
    for name, x, r in zip(("out", "lse", "dq", "dk", "dv"), (out, lse, q.grad, k.grad, v.grad), ref):
        assert x.shape == r.shape and compute_snr(r, x.detach()) > 40, name


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("layout", ["sbhd", "bshd"])
def test_torch_compile_traces_the_custom_ops(monkeypatch, layout, dynamic):
    """torch.compile(fullgraph=True) on meta tensors: the forward and backward graphs each hold one
    MLA custom op, and its fake impls give the eager shapes, dtypes and strides."""
    from functorch.compile import make_boxed_func
    from torch._dynamo.backends.common import aot_autograd

    _on_gfx1250(monkeypatch)
    seen = {"fw": [], "bw": []}

    def record(kind):
        def compiler(gm, example_inputs):
            seen[kind] += [str(n.target) for n in gm.graph.nodes if str(n.target).startswith("primus_turbo.")]
            return make_boxed_func(gm.forward)

        return compiler

    b, s, h = 2, 256, 4
    q, k, v = (t.requires_grad_() for t in _meta(b, s, s, h, layout=layout))
    backend = aot_autograd(fw_compiler=record("fw"), bw_compiler=record("bw"))

    @torch.compile(fullgraph=True, dynamic=dynamic, backend=backend)
    def fn(q, k, v):
        return flash_attn_func(q, k, v, softmax_scale=MLA_SCALE, causal=True, return_lse=True)

    torch._dynamo.reset()
    try:
        with _pinned_flydsl():
            out, lse = fn(q, k, v)
            (out.float().sum() + lse.sum()).backward()
    finally:
        torch._dynamo.reset()
    assert seen == {
        "fw": ["primus_turbo.flash_attn_flydsl_gfx1250_mla_forward.default"],
        "bw": ["primus_turbo.flash_attn_flydsl_gfx1250_mla_backward.default"],
    }
    assert out.shape == (b, s, h, D_V) and out.dtype == torch.bfloat16
    assert lse.shape == (b, h, s) and lse.dtype == torch.float32
    for x in (out, q.grad, k.grad, v.grad):
        assert x.transpose(0, 1).is_contiguous() == (layout == "sbhd")


def test_importing_primus_turbo_does_not_import_the_kernels():
    assert _KERNEL_MODULES_AT_IMPORT == []


# ---------------------------------------------------------------------------
# Numerics (gfx1250)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _nan_filled_outputs():
    """Buffers the kernels' host code allocates start as NaN, so an element no launch writes fails
    the isfinite check instead of passing on what an earlier test left in the same block."""

    def nan(alloc):
        def fn(*args, **kwargs):
            t = alloc(*args, **kwargs)
            return t.fill_(float("nan")) if t.is_floating_point() else t

        return fn

    with pytest.MonkeyPatch.context() as mp:
        for owner, name in ((torch, "empty"), (torch, "empty_like"), (torch.Tensor, "new_empty")):
            mp.setattr(owner, name, nan(getattr(owner, name)))
        yield


def _run(q, k, v, dout, scale=MLA_SCALE, attn=flash_attn_func):
    """Pinned FLYDSL forward and backward on the card; returns out, lse, dq, dk, dv."""
    q, k, v = (t.cuda().requires_grad_() for t in (q, k, v))
    dout = dout.cuda()
    with _pinned_flydsl(), _nan_filled_outputs():
        out, lse = attn(q, k, v, softmax_scale=scale, causal=True, return_lse=True)
        out.backward(dout)
    return out, lse, q.grad, k.grad, v.grad


def _check(got, ref):
    for name, x, r in zip(("out", "lse", "dq", "dk", "dv"), got, ref):
        x = x.detach().float().cpu()
        assert x.shape == r.shape and torch.isfinite(x).all(), name
        snr, floor = compute_snr(r, x), (100.0 if name == "lse" else 48.0)
        assert snr >= floor, f"{name}: {snr:.1f} dB < {floor} dB"


@needs_gfx1250
@pytest.mark.parametrize(
    ("dims", "layout", "scale"),
    [
        pytest.param((2, 128, 128, 128), "bshd", MLA_SCALE, id="head_groups"),
        pytest.param((2, 256, 256, 4), "sbhd", MLA_SCALE, id="b2_sbhd_folded"),
        pytest.param((2, 192, 448, 2), "sbhd", MLA_SCALE, id="b2_sbhd_folded_sq_lt_skv"),
        pytest.param((2, 128, 384, 2), "bshd", MLA_SCALE, id="b2_bshd_sq_lt_skv"),
        pytest.param((2, 256, 256, 2), "bhsd", MLA_SCALE, id="b2_bhsd_copied"),
        pytest.param((1, 64, 128, 2), "sbhd", MLA_SCALE, id="sq64_skv128"),
        pytest.param((2, 64, 64, 3), "sbhd", MLA_SCALE, id="b2_s64_one_third_of_a_kv_block"),
        pytest.param((1, 320, 576, 2), "bshd", MLA_SCALE, id="sq320_skv576_partial_dq_head_tile"),
        pytest.param((2, 576, 576, 2), "sbhd", MLA_SCALE, id="b2_s576_main_and_head_tiles"),
        pytest.param((1, 256, 256, 2), "bshd", None, id="default_scale"),
    ],
)
def test_matches_reference(dims, layout, scale):
    """The dQ head tiles start below query 0 at seqlen_q 64, 128, 192 (sq % 384 of 64, 128, 192) and 320; s576
    has a 384-query tile and one head tile. At seqlen_kv 64 two thirds of k_dkdv's one kv block are rows past the
    sequence (idle: nothing of theirs is read or stored)."""
    q, k, v, dout = _inputs(*dims, layout=layout)
    ref = _reference(q, k, v, dout, D_QK**-0.5 if scale is None else scale)
    _check(_run(q, k, v, dout, scale), ref)


@needs_gfx1250
def test_production_dispatch_matches_reference(monkeypatch):
    """(1, 4096, 4096, 16) takes the DeepSeek-V3 dispatch: grouped longest-first forward blocks and the
    backward's k_dkdv / k_dqds (q_off 256, XCD head remap) on all heads at once. The backward in four head chunks
    on two streams gives the same bits."""
    from primus_turbo.flydsl.attention.gfx1250.mla import bwd

    q, k, v, dout = _inputs(1, 4096, 4096, 16, layout="bshd")
    got = _run(q, k, v, dout)
    _check(got, _reference_by_heads(q, k, v, dout, MLA_SCALE))
    per_head = bwd.ds_scratch_bytes(1, 4096, 4096, 1)
    monkeypatch.setenv("PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", str(-(-per_head * 4 * 2 // (1 << 20))))
    envs.reset_cache("PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB")
    assert bwd.ds_chunkings(1, 4096, 4096, 16, envs.PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB << 20)[0][:2] == (4, 2)
    assert all(torch.equal(a, b) for a, b in zip(got, _run(q, k, v, dout)))


@needs_gfx1250
def test_folded_equals_unfolded_and_is_deterministic():
    """Folding the batch into the heads relabels work without changing arithmetic, and a repeated
    call is bitwise identical."""
    q, k, v, dout = _inputs(2, 256, 256, 4, layout="sbhd")
    folded = _run(q, k, v, dout)
    again = _run(q, k, v, dout)
    unfolded = _run(*(t.contiguous() for t in (q, k, v, dout)))
    for a, b, c in zip(folded, again, unfolded):
        assert torch.equal(a, b) and torch.equal(a, c)


@needs_gfx1250
def test_torch_compile_fullgraph():
    """The compiled path on the card traces the custom ops and equals eager bitwise."""
    q, k, v, dout = _inputs(2, 256, 256, 4, layout="sbhd")
    eager = _run(q, k, v, dout)
    torch._dynamo.reset()
    try:
        got = _run(q, k, v, dout, attn=torch.compile(flash_attn_func, fullgraph=True, backend="aot_eager"))
    finally:
        torch._dynamo.reset()
    _check(got, _reference(q, k, v, dout, MLA_SCALE))
    for a, b in zip(got, eager):
        assert torch.equal(a, b)


@needs_gfx1250
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param((1, 4096, 4096, 32), id="two_blocks_per_cu"),
        pytest.param((1, 4096, 4096, 256), id="dsv3_b2_folded"),
        pytest.param((2, 8192, 8192, 16), id="b2_two_q_groups"),
    ],
)
def test_persistent_forward_equals_one_block_per_workgroup(monkeypatch, dims):
    """The persistent forward (one workgroup per CU on the static schedule, the TDM ring running on across a
    workgroup's blocks) gives the bits of one workgroup per q block. NaN-filled outputs expose a block no workgroup
    took."""
    from primus_turbo.flydsl.attention.gfx1250.mla import fwd

    b, sq, skv, h = dims
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (
        torch.randn(b, s, h, d, device="cuda", generator=g).to(torch.bfloat16)
        for s, d in ((sq, D_QK), (skv, D_QK), (skv, D_V))
    )
    assert fwd.launch_grid(q, k)[0], "not a persistent shape"
    with _nan_filled_outputs():
        got = fwd.flash_attn_mla_fwd(q, k, v, MLA_SCALE)
        monkeypatch.setattr(fwd, "PERSIST", False)
        ref = fwd.flash_attn_mla_fwd(q, k, v, MLA_SCALE)
    torch.cuda.synchronize()
    for name, x, r in zip(("out", "lse"), got, ref):
        assert torch.isfinite(x).all(), name
        assert torch.equal(x, r), name


@needs_gfx1250
@pytest.mark.parametrize(
    ("dims", "heads"),
    [
        pytest.param((1, 32768, 32768, 128), 16, id="dsv3_s32768"),
        pytest.param((1, 4096, 4096, 1360), 170, id="q_and_k_just_under_2gib"),
        pytest.param((1, 512, 32768, 170), 34, id="k_just_under_2gib_sq_lt_skv"),
        pytest.param((1, 64, 64, 58254), 9709, id="s64_padded_k_just_under_4gib"),
    ],
)
def test_largest_sizes_equal_head_slices(dims, heads):
    """Up to the 2 GiB of q and k the kernels' 32-bit byte offsets allow, the forward and the backward give the bits
    of the same problem run ``heads`` heads at a time, each slice far below that. NaN-filled outputs expose an element
    no launch wrote. At seqlen_kv 64 the bound is k_dkdv's padded kv block: the dK stores of its 128 idle rows reach
    just under 4 GiB, where the range check must still drop them."""
    from primus_turbo.flydsl.attention.gfx1250.mla import bwd, fwd

    b, sq, skv, h = dims
    assert bwd.shape_unsupported_reason(b, sq, skv, h) is None
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, dout = (
        torch.randn(b, s, h, d, device="cuda", generator=g).to(torch.bfloat16)
        for s, d in ((sq, D_QK), (skv, D_QK), (skv, D_V), (sq, D_V))
    )

    def run(q, k, v, dout):
        with _nan_filled_outputs():
            out, lse = fwd.flash_attn_mla_fwd(q, k, v, MLA_SCALE)
            return (out, lse, *bwd.flash_attn_mla_bwd(dout, q, k, v, out, lse, MLA_SCALE, True))

    whole = run(q, k, v, dout)
    for h0 in range(0, h, heads):
        part = run(*(t[:, :, h0 : h0 + heads].contiguous() for t in (q, k, v, dout)))
        torch.cuda.synchronize()
        for name, x, r in zip(("out", "lse", "dq", "dk", "dv"), whole, part):
            x = x[:, h0 : h0 + heads] if name == "lse" else x[:, :, h0 : h0 + heads]
            assert torch.isfinite(r).all() and torch.equal(x, r), (name, h0)


@needs_gfx1250
def test_persistent_forward_under_cuda_graphs():
    """Two graphs captured on torch's shared capture stream, the second replayed first, give the eager bits (the
    persistent schedule is static: a launch keeps no state on the device)."""
    from primus_turbo.flydsl.attention.gfx1250.mla import fwd

    q, k, v = (t.cuda() for t in _inputs(1, 4096, 4096, 32, layout="bshd")[:3])
    assert fwd.launch_grid(q, k)[0], "not a persistent shape"
    eager = fwd.flash_attn_mla_fwd(q, k, v, MLA_SCALE)
    graphs, outs = [], []
    for _ in range(2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs.append(fwd.flash_attn_mla_fwd(q, k, v, MLA_SCALE))
        graphs.append(graph)
    for graph, got in zip(graphs[::-1], outs[::-1]):
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(got, eager))
