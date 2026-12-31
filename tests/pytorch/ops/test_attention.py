###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import math
import os
import subprocess
import sys
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.pytorch.kernels.attention import attention_gluon_impl, attention_impl
from primus_turbo.pytorch.kernels.attention.attention_impl import (
    resolve_flash_attn_backend,
)
from primus_turbo.pytorch.kernels.attention.attention_triton_impl import (
    F8_FWD_MAX,
    attention_triton_backward_impl,
    attention_triton_forward_impl,
)
from primus_turbo.pytorch.kernels.attention.sparse_mla_impl import (
    SparseMlaBwdDispatcher,
    SparseMlaFwdDispatcher,
)
from primus_turbo.pytorch.ops import flash_attn_fp8_func, flash_attn_func, sparse_mla_func
from primus_turbo.pytorch.ops.attention import flash_attn_interface
from primus_turbo.pytorch.ops.attention.attention_utils import (
    _infer_qkv_format,
    block_scaling_node,
)
from primus_turbo.triton.attention.sparse_mla import (
    sparse_mla_bwd_triton,
    sparse_mla_fwd_triton,
)
from tests.pytorch.ops.attention_helper import pinned_backend_takes

# Pytest discovers the imported fixtures in this test module.
from tests.pytorch.ops.gluon_helper import (  # noqa: F401
    _GLUON_CORRECTNESS_CASES,
    WORKERS,
    _fake_gluon_raw,
    _fake_public_gluon_launcher,
    _fake_public_gluon_tensors,
    _gfx950_device_for_test,
    _gluon_attention_fp32_reference,
    _gluon_cuda_device,
    _gluon_tensors,
    _GluonTensor,
    _has_gfx950,
    _make_gluon_runtime_inputs,
    _mock_gfx950_properties,
    _pinned_gluon_backend,
    _require_exact_gfx950,
    _resolve_gluon,
    _run_worker,
)
from tests.pytorch.ref.attention_ref import (
    AttnConfig,
    attention_vanilla_forward_pytorch_ref_impl,
    attention_with_sink_ref_impl,
)
from tests.pytorch.test_utils import compute_snr


def test_gluon_resolve_unpinned_uses_aiter_before_gluon(mock_gfx950_properties, monkeypatch):
    # FlyDSL imports this helper into attention_impl. Keep this dispatcher-only
    # test independent of the process's current CUDA device and its cached props.
    monkeypatch.setattr(attention_impl, "get_device_compute_capability", lambda: (9, 5))
    q, k, v = _gluon_tensors()

    # Noncausal calls are valid Gluon input but intentionally ineligible for FlyDSL.
    assert (
        resolve_flash_attn_backend(
            varlen=False,
            user_backend=None,
            q=q,
            k=k,
            v=v,
            causal=False,
        )
        == BackendType.AITER
    )


@pytest.mark.parametrize(("storage", "qkv_format"), [("bshd", "bshd"), ("bhsd", "bhsd")])
def test_gluon_resolve_pinned_accepts_supported_input(storage, qkv_format, mock_gfx950_properties):
    q, k, v = _gluon_tensors(storage=storage)

    assert _resolve_gluon(q, k, v, causal=False, qkv_format=qkv_format) == BackendType.GLUON


@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("non_cuda", lambda: _gluon_tensors(device=None)),
        ("non_gfx950", lambda: _gluon_tensors()),
        (
            "mixed_devices",
            lambda: (
                _GluonTensor((2, 3, 8, 64)),
                _GluonTensor((2, 4, 2, 64), device="cuda:1"),
                _GluonTensor((2, 4, 2, 64)),
            ),
        ),
        (
            "mixed_dtype",
            lambda: (
                _GluonTensor((2, 3, 8, 64)),
                _GluonTensor((2, 4, 2, 64), dtype=torch.bfloat16),
                _GluonTensor((2, 4, 2, 64)),
            ),
        ),
        ("unsupported_dtype", lambda: _gluon_tensors(dtype=torch.float32)),
        (
            "kv_shape_mismatch",
            lambda: (
                _GluonTensor((2, 3, 8, 64)),
                _GluonTensor((2, 4, 2, 64)),
                _GluonTensor((2, 5, 2, 64)),
            ),
        ),
        (
            "zero_dimension",
            lambda: _gluon_tensors(q_shape=(0, 3, 8, 64), kv_shape=(0, 4, 2, 64)),
        ),
        (
            "head_dim_over_limit",
            lambda: _gluon_tensors(q_shape=(2, 3, 8, 257), kv_shape=(2, 4, 2, 257)),
        ),
        (
            "invalid_gqa",
            lambda: _gluon_tensors(q_shape=(2, 3, 7, 64), kv_shape=(2, 4, 2, 64)),
        ),
        ("sbhd", lambda: _gluon_tensors(storage="sbhd")),
        ("noncontiguous", lambda: _gluon_tensors(storage="noncontiguous")),
    ],
)
def test_gluon_eligibility_refuses_invalid_tensor_contract(name, build, mock_gfx950_properties, monkeypatch):
    q, k, v = build()
    if name == "non_gfx950":
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
        )

    with pytest.raises(ValueError, match="cannot handle the given inputs"):
        _resolve_gluon(q, k, v, causal=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dropout_p": 0.1},
        {"softmax_scale": "not-a-real-scalar"},
        {"bias": object()},
        {"alibi_slopes": object()},
        {"sink": object()},
        {"window_size": (1, -1)},
        {"return_softmax": True},
        pytest.param({"causal": True}, id="causal-sq-gt-skv"),
        {"needs_backward": True},
    ],
)
def test_gluon_eligibility_refuses_unsupported_call_features(kwargs, mock_gfx950_properties):
    q, k, v = _gluon_tensors(q_shape=(2, 5, 8, 64), kv_shape=(2, 4, 2, 64))
    kwargs.setdefault("causal", False)

    with pytest.raises(ValueError, match="cannot handle the given inputs"):
        _resolve_gluon(q, k, v, **kwargs)


@pytest.mark.parametrize(("storage", "qkv_format"), [("bshd", "bshd"), ("bhsd", "bhsd")])
@pytest.mark.parametrize("softmax_scale", [None, 128**-0.5])
def test_gluon_resolve_accepts_backward_inside_the_backward_envelope(
    storage, qkv_format, softmax_scale, mock_gfx950_properties, monkeypatch
):
    monkeypatch.setattr(attention_gluon_impl, "_gluon_backward_compiler_unsupported_reason", lambda: None)
    q, k, v = _gluon_tensors(q_shape=(2, 512, 8, 128), kv_shape=(2, 512, 2, 128), storage=storage)

    assert (
        _resolve_gluon(
            q, k, v, causal=True, qkv_format=qkv_format, softmax_scale=softmax_scale, needs_backward=True
        )
        == BackendType.GLUON
    )


@pytest.mark.parametrize(
    ("q_shape", "kv_shape", "kwargs", "compiler_reason"),
    [
        pytest.param((2, 512, 8, 64), (2, 512, 2, 64), {}, None, id="head-dim-64"),
        pytest.param((2, 512, 8, 192), (2, 512, 8, 192), {}, None, id="head-dim-192-with-v-192"),
        pytest.param((2, 512, 8, 128), (2, 768, 2, 128), {}, None, id="cross-attention"),
        pytest.param((2, 384, 8, 128), (2, 384, 2, 128), {}, None, id="seqlen-not-multiple-of-256"),
        pytest.param((2, 128, 8, 128), (2, 128, 2, 128), {}, None, id="seqlen-below-256"),
        pytest.param((2, 512, 8, 128), (2, 512, 2, 128), {"softmax_scale": 0.125}, None, id="scale"),
        pytest.param(
            (2, 512, 8, 128), (2, 512, 2, 128), {"softmax_scale": float("nan")}, None, id="nan-scale"
        ),
        pytest.param((2, 512, 8, 128), (2, 512, 2, 128), {"deterministic": True}, None, id="deterministic"),
        pytest.param((1, 131072, 128, 128), (1, 131072, 128, 128), {}, None, id="batch-entry-over-2gib"),
        pytest.param((2, 512, 8, 128), (2, 512, 2, 128), {}, "no llvm_cl_opts", id="compiler"),
    ],
)
def test_gluon_resolve_refuses_backward_outside_the_backward_envelope(
    q_shape, kv_shape, kwargs, compiler_reason, mock_gfx950_properties, monkeypatch
):
    monkeypatch.setattr(
        attention_gluon_impl, "_gluon_backward_compiler_unsupported_reason", lambda: compiler_reason
    )
    q, k, v = _gluon_tensors(q_shape=q_shape, kv_shape=kv_shape)

    # The same call without gradients stays a Gluon forward.
    assert _resolve_gluon(q, k, v, causal=False, **kwargs) == BackendType.GLUON
    with pytest.raises(ValueError, match="cannot handle the given inputs"):
        _resolve_gluon(q, k, v, causal=False, needs_backward=True, **kwargs)


def _gluon_qk192_tensors(*, num_heads_kv=8, seqlen=512, head_dim_v=128, **kwargs):
    return (
        _GluonTensor((2, seqlen, 8, 192), **kwargs),
        _GluonTensor((2, seqlen, num_heads_kv, 192), **kwargs),
        _GluonTensor((2, seqlen, num_heads_kv, head_dim_v), **kwargs),
    )


@pytest.mark.parametrize(("storage", "qkv_format"), [("bshd", "bshd"), ("bhsd", "bhsd")])
@pytest.mark.parametrize("needs_backward", [False, True])
def test_gluon_resolve_accepts_qk192_v128(
    storage, qkv_format, needs_backward, mock_gfx950_properties, monkeypatch
):
    monkeypatch.setattr(attention_gluon_impl, "_gluon_backward_compiler_unsupported_reason", lambda: None)
    q, k, v = _gluon_qk192_tensors(storage=storage)

    assert (
        _resolve_gluon(q, k, v, causal=True, qkv_format=qkv_format, needs_backward=needs_backward)
        == BackendType.GLUON
    )


@pytest.mark.parametrize(
    ("tensor_kwargs", "kwargs", "forward_ok"),
    [
        pytest.param({"num_heads_kv": 2}, {}, True, id="fewer-kv-heads"),
        pytest.param({"seqlen": 384}, {}, True, id="seqlen-not-multiple-of-256"),
        pytest.param({}, {"softmax_scale": 128**-0.5}, True, id="scale-of-the-v-head-dim"),
        pytest.param({"head_dim_v": 64}, {}, True, id="v-head-dim-64"),
        pytest.param({"head_dim_v": 256}, {}, False, id="v-wider-than-qk"),
    ],
)
def test_gluon_resolve_refuses_qk192_backward_outside_the_envelope(
    tensor_kwargs, kwargs, forward_ok, mock_gfx950_properties, monkeypatch
):
    monkeypatch.setattr(attention_gluon_impl, "_gluon_backward_compiler_unsupported_reason", lambda: None)
    q, k, v = _gluon_qk192_tensors(**tensor_kwargs)

    if forward_ok:
        assert _resolve_gluon(q, k, v, causal=False, **kwargs) == BackendType.GLUON
    else:
        with pytest.raises(ValueError, match="cannot handle the given inputs"):
            _resolve_gluon(q, k, v, causal=False, **kwargs)
    with pytest.raises(ValueError, match="cannot handle the given inputs"):
        _resolve_gluon(q, k, v, causal=False, needs_backward=True, **kwargs)


@pytest.mark.parametrize("qkv_format", ["bshd", "bhsd"])
@pytest.mark.parametrize(
    ("head_dim", "head_dim_v", "causal"),
    [
        # Read in place: the Q/K head dim does not fill the kernel's power-of-two block.
        pytest.param(192, 128, True, id="192-128-causal"),
        pytest.param(192, 128, False, id="192-128-noncausal"),
        pytest.param(160, 64, False, id="160-64-noncausal"),
        # Zero-padded: the Q/K head dim fills the block.
        pytest.param(128, 64, True, id="128-64-causal"),
        pytest.param(64, 48, False, id="64-48-noncausal"),
    ],
)
def test_gluon_forward_with_a_narrower_v_gfx950(qkv_format, head_dim, head_dim_v, causal):
    device = _gfx950_device_for_test()
    generator = torch.Generator(device=device).manual_seed(20261207)
    batch, seqlen, num_heads = 2, 1024, 16

    def make(dim):
        if qkv_format == "bshd":
            shape = (batch, seqlen, num_heads, dim)
            return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
        shape = (batch, num_heads, seqlen, dim)
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator).transpose(1, 2)

    q, k, v = make(head_dim), make(head_dim), make(head_dim_v)
    _require_exact_gfx950(q)
    with torch.no_grad():
        output_ref, lse_ref = _gluon_attention_fp32_reference(q, k, v, None, causal)
        with _pinned_gluon_backend():
            output, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    torch.cuda.synchronize(device)

    assert output.shape == v.shape and output.stride() == v.stride()
    assert compute_snr(output_ref, output) > 40.0
    torch.testing.assert_close(lse, lse_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("dtype", "storage", "causal", "expected"),
    [
        pytest.param(torch.bfloat16, "bshd", True, "flydsl", id="bf16-bshd-causal"),
        pytest.param(torch.bfloat16, "bshd", False, "aiter", id="bf16-bshd-noncausal"),
        pytest.param(torch.bfloat16, "bhsd", True, "aiter", id="bf16-bhsd-causal"),
        pytest.param(torch.float16, "bshd", True, "gluon", id="fp16-bshd-causal"),
    ],
)
def test_gluon_qk192_v128_picks_the_forward_kernel_by_input(dtype, storage, causal, expected, monkeypatch):
    calls = []

    def flydsl_forward(q, k, v, softmax_scale=None):
        calls.append("flydsl")
        return torch.empty((2, 256, 4, 128), dtype=dtype), torch.empty((2 * 256, 4))

    def aiter_forward(**kwargs):
        calls.append("aiter")
        return torch.empty((2, 256, 4, 128), dtype=dtype), torch.empty((2, 4, 256)), None, None

    def gluon_forward(q, k, v, **kwargs):
        calls.append("gluon")
        return torch.empty((2, 256, 4, 128), dtype=dtype), torch.empty((2, 4, 256))

    monkeypatch.setattr(
        flash_attn_interface, "flash_attn_flydsl_gfx950_mla_forward_bshd_impl", flydsl_forward
    )
    monkeypatch.setattr(flash_attn_interface, "attention_aiter_forward_impl", aiter_forward)
    monkeypatch.setattr(flash_attn_interface, "flash_attn_gluon_forward_impl", gluon_forward)
    monkeypatch.setattr(flash_attn_interface, "_GLUON_BORROWED_FORWARD", {})

    def make(head_dim):
        if storage == "bshd":
            return torch.empty((2, 256, 4, head_dim), dtype=dtype)
        return torch.empty((2, 4, 256, head_dim), dtype=dtype).transpose(1, 2)

    out, lse = flash_attn_interface._gluon_forward(make(192), make(192), make(128), None, causal, storage)

    assert calls == [expected]
    assert out.shape == (2, 256, 4, 128)
    assert lse.shape == (2, 4, 256)


def test_gluon_qk192_v128_falls_back_when_the_flydsl_forward_cannot_load(monkeypatch):
    calls = []

    def flydsl_forward(q, k, v, softmax_scale=None):
        calls.append("flydsl")
        raise AttributeError("module 'flydsl.expr.rocdl' has no attribute 'make_buffer_ptr'")

    def aiter_forward(**kwargs):
        calls.append("aiter")
        return torch.empty((2, 256, 4, 128), dtype=torch.bfloat16), torch.empty((2, 4, 256)), None, None

    monkeypatch.setattr(
        flash_attn_interface, "flash_attn_flydsl_gfx950_mla_forward_bshd_impl", flydsl_forward
    )
    monkeypatch.setattr(flash_attn_interface, "attention_aiter_forward_impl", aiter_forward)
    monkeypatch.setattr(flash_attn_interface, "_GLUON_BORROWED_FORWARD", {})
    q = torch.empty((2, 256, 4, 192), dtype=torch.bfloat16)
    v = torch.empty((2, 256, 4, 128), dtype=torch.bfloat16)

    flash_attn_interface._gluon_forward(q, q, v, None, True, "bshd")
    flash_attn_interface._gluon_forward(q, q, v, None, True, "bshd")

    assert calls == ["flydsl", "aiter", "aiter"]  # tried once, then not again


@pytest.mark.parametrize(
    ("known", "expected"),
    [
        # A traced call cannot catch a failed import: an untried kernel is not tried there.
        pytest.param({}, "gluon", id="untried"),
        pytest.param({"aiter": False}, "gluon", id="known-broken"),
        pytest.param({"aiter": True}, "aiter", id="known-good"),
    ],
)
def test_gluon_qk192_v128_does_not_probe_a_borrowed_forward_while_compiling(known, expected, monkeypatch):
    calls = []

    def aiter_forward(**kwargs):
        calls.append("aiter")
        return torch.empty((2, 256, 4, 128), dtype=torch.bfloat16), torch.empty((2, 4, 256)), None, None

    def gluon_forward(q, k, v, **kwargs):
        calls.append("gluon")
        return torch.empty((2, 256, 4, 128), dtype=torch.bfloat16), torch.empty((2, 4, 256))

    monkeypatch.setattr(flash_attn_interface, "attention_aiter_forward_impl", aiter_forward)
    monkeypatch.setattr(flash_attn_interface, "flash_attn_gluon_forward_impl", gluon_forward)
    monkeypatch.setattr(flash_attn_interface, "_GLUON_BORROWED_FORWARD", dict(known))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    q = torch.empty((2, 256, 4, 192), dtype=torch.bfloat16)
    v = torch.empty((2, 256, 4, 128), dtype=torch.bfloat16)

    flash_attn_interface._gluon_forward(q, q, v, None, False, "bshd")

    assert calls == [expected]
    assert flash_attn_interface._GLUON_BORROWED_FORWARD == known


def test_gluon_qk192_v128_backward_runs_in_batch_chunks_within_32_bit_offsets():
    from primus_turbo.gluon.attention import flash_attn_bwd_gfx950_qk192_v128 as backward

    def tensor(shape, stride, element_size=2):
        return SimpleNamespace(
            shape=shape,
            stride=lambda dim=None: stride if dim is None else stride[dim],
            element_size=lambda: element_size,
        )

    row = 256 * 128
    contiguous = tensor((3, 4, 256, 128), (4 * row, row, 128, 1))
    assert backward._batch_chunk((contiguous,)) >= 3  # the whole batch in one launch
    # A batch stride of 2**30 + 128 elements: two entries no longer fit one launch.
    far_apart = tensor((3, 4, 256, 128), (2**30 + 128, row, 128, 1))
    assert backward._batch_chunk((contiguous, far_apart)) == 1
    # One entry beyond 2 GiB cannot be addressed at all.
    with pytest.raises(ValueError, match="at most 2 GiB"):
        backward._batch_chunk((tensor((1, 1, 256, 128), (256 * 2**23, 256 * 2**23, 2**23, 1)),))


@pytest.mark.parametrize("qkv_format", ["bshd", "bhsd"])
def test_gluon_forward_fake_follows_v_head_dim(qkv_format):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():

        def make(head_dim):
            if qkv_format == "bshd":
                return torch.empty((2, 256, 4, head_dim), device="cuda", dtype=torch.float16)
            return torch.empty((2, 4, 256, head_dim), device="cuda", dtype=torch.float16).transpose(1, 2)

        q, k, v = make(192), make(192), make(128)
        out, lse = attention_gluon_impl.flash_attn_gluon_forward_impl(q, k, v, qkv_format=qkv_format)

    assert out.shape == v.shape
    assert out.stride() == v.stride()
    assert lse.shape == (2, 4, 256)


@pytest.mark.parametrize("qkv_format", ["bshd", "bhsd"])
def test_gluon_backward_wrapper_passes_bhsd_views_and_returns_caller_layout(
    qkv_format, gluon_cuda_device, monkeypatch
):
    calls = []

    def raw_backward(q, k, v, o, do, lse, causal=False):
        calls.append(
            {
                "shapes": tuple(t.shape for t in (q, k, v, o, do)),
                "do_stride": do.stride(),
                "o_stride": o.stride(),
                "aligned": all(t.data_ptr() % 16 == 0 for t in (q, k, do)),
                "causal": causal,
            }
        )
        return tuple(torch.full_like(t, fill) for t, fill in ((q, 1.0), (k, 2.0), (v, 3.0)))

    def import_raw(module_name):
        assert module_name == "primus_turbo.gluon.attention.flash_attn_bwd_gfx950"
        return SimpleNamespace(flash_attn_gluon_backward_raw=raw_backward)

    monkeypatch.setattr(attention_gluon_impl, "_import_module", import_raw)

    def make(seqlen, heads):
        if qkv_format == "bshd":
            return torch.empty((2, seqlen, heads, 128), device=gluon_cuda_device, dtype=torch.bfloat16)
        return torch.empty((2, heads, seqlen, 128), device=gluon_cuda_device, dtype=torch.bfloat16).transpose(
            1, 2
        )

    q, k, v, out = make(256, 4), make(256, 2), make(256, 2), make(256, 4)
    lse = torch.empty((2, 4, 256), device=gluon_cuda_device, dtype=torch.float32)
    # A gradient in neither storage order: the wrapper must hand the kernel one it can read.
    dout = torch.ones((1, 1, 1, 1), device=gluon_cuda_device, dtype=torch.bfloat16).expand(2, 256, 4, 128)

    dq, dk, dv = attention_gluon_impl.flash_attn_gluon_backward_impl(dout, q, k, v, out, lse, causal=True)

    assert calls[0]["shapes"] == (
        (2, 4, 256, 128),
        (2, 2, 256, 128),
        (2, 2, 256, 128),
        (2, 4, 256, 128),
        (2, 4, 256, 128),
    )
    assert calls[0]["do_stride"] == (4 * 256 * 128, 256 * 128, 128, 1)
    assert calls[0]["aligned"] is True
    assert calls[0]["causal"] is True
    for grad, source, fill in ((dq, q, 1.0), (dk, k, 2.0), (dv, v, 3.0)):
        assert grad.shape == source.shape
        assert grad.stride() == source.stride()
        assert grad.dtype == source.dtype
        assert bool((grad == fill).all())

    # A gradient the kernel can read is passed through without a copy: in the forward output's
    # layout, and in the other storage order too (dO has its own strides).
    calls.clear()
    attention_gluon_impl.flash_attn_gluon_backward_impl(torch.ones_like(out), q, k, v, out, lse)
    assert calls[0]["do_stride"] == calls[0]["o_stride"]
    assert calls[0]["causal"] is False

    calls.clear()
    if qkv_format == "bshd":
        other_order = torch.ones((2, 4, 256, 128), device=gluon_cuda_device, dtype=torch.bfloat16).transpose(
            1, 2
        )
    else:
        other_order = torch.ones((2, 256, 4, 128), device=gluon_cuda_device, dtype=torch.bfloat16)
    attention_gluon_impl.flash_attn_gluon_backward_impl(other_order, q, k, v, out, lse)
    assert calls[0]["do_stride"] == other_order.transpose(1, 2).stride()
    assert calls[0]["do_stride"] != calls[0]["o_stride"]


@pytest.mark.parametrize(
    ("shape", "stride", "readable"),
    [
        pytest.param((2, 4, 256, 128), (4 * 256 * 128, 256 * 128, 128, 1), True, id="contiguous"),
        pytest.param((2, 4, 256, 128), (4 * 256 * 128, 128, 4 * 128, 1), True, id="other-storage-order"),
        pytest.param((2, 4, 256, 128), (0, 0, 0, 0), False, id="expanded"),
        pytest.param((2, 4, 256, 128), (4 * 256 * 256, 256 * 256, 256, 2), False, id="strided-head-dim"),
        pytest.param((2, 4, 256, 128), (4 * 256 * 136, 256 * 136, 136, 1), False, id="rows-not-16-aligned"),
        # One batch entry spans 255 * 2**23 elements: beyond signed 32-bit byte offsets.
        pytest.param((1, 1, 256, 128), (256 * 2**23, 256 * 2**23, 2**23, 1), False, id="span-over-2gib"),
    ],
)
def test_gluon_backward_wrapper_copies_a_gradient_the_kernel_cannot_address(shape, stride, readable):
    tensor = SimpleNamespace(shape=shape, stride=lambda dim=None: stride if dim is None else stride[dim])
    tensor.element_size = lambda: 2

    assert attention_gluon_impl._kernel_can_read(tensor) is readable


def test_gluon_backward_fake_matches_input_layouts():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q = torch.empty((2, 8, 256, 128), device="cuda", dtype=torch.float16).transpose(1, 2)
        k = torch.empty((2, 256, 2, 128), device="cuda", dtype=torch.float16)
        v = torch.empty((2, 256, 2, 128), device="cuda", dtype=torch.float16)
        lse = torch.empty((2, 8, 256), device="cuda", dtype=torch.float32)
        grads = attention_gluon_impl.flash_attn_gluon_backward_impl(torch.empty_like(q), q, k, v, q, lse)

    for grad, source in zip(grads, (q, k, v)):
        assert grad.shape == source.shape
        assert grad.stride() == source.stride()
        assert grad.dtype == source.dtype


def test_gluon_wrapper_bshd_returns_contiguous_output_on_current_stream(gluon_cuda_device, fake_gluon_raw):
    q = torch.empty((2, 3, 8, 64), device=gluon_cuda_device, dtype=torch.float16)
    k = torch.empty((2, 5, 2, 64), device=gluon_cuda_device, dtype=torch.float16)
    v = torch.empty_like(k)
    caller_stream = torch.cuda.Stream(device=gluon_cuda_device)

    with torch.cuda.stream(caller_stream):
        out, lse = attention_gluon_impl.flash_attn_gluon_forward_impl(
            q,
            k,
            v,
            softmax_scale=Fraction(1, 4),
            causal=True,
            qkv_format="bshd",
        )
    caller_stream.synchronize()

    assert out.shape == (2, 3, 8, 64)
    assert out.stride() == (1536, 512, 64, 1)
    assert out.is_contiguous()
    assert out.dtype == torch.float16
    assert out.device == gluon_cuda_device
    assert torch.all(out == 1.25)
    assert lse.shape == (2, 8, 3)
    assert lse.dtype == torch.float32
    assert lse.device == gluon_cuda_device
    assert torch.all(lse == 0.25)
    assert fake_gluon_raw == [
        {
            "shapes": (q.shape, k.shape, v.shape),
            "strides": (q.stride(), k.stride(), v.stride()),
            "contiguous": (True, True, True),
            "scale_type": float,
            "stream": caller_stream,
        }
    ]


def test_gluon_wrapper_bhsd_preserves_physical_layout_and_defaults_scale(gluon_cuda_device, fake_gluon_raw):
    q = torch.empty((2, 8, 3, 64), device=gluon_cuda_device, dtype=torch.bfloat16).transpose(1, 2)
    k = torch.empty((2, 2, 5, 64), device=gluon_cuda_device, dtype=torch.bfloat16).transpose(1, 2)
    v = torch.empty_like(k.transpose(1, 2)).transpose(1, 2)

    out, lse = attention_gluon_impl.flash_attn_gluon_forward_impl(
        q, k, v, softmax_scale=None, causal=False, qkv_format="bhsd"
    )

    assert out.shape == (2, 3, 8, 64)
    assert out.stride() == (1536, 64, 192, 1)
    assert not out.is_contiguous()
    assert out.dtype == torch.bfloat16
    assert out.device == gluon_cuda_device
    assert torch.all(out == 0.125)
    assert lse.shape == (2, 8, 3)
    assert lse.dtype == torch.float32
    assert lse.device == gluon_cuda_device
    assert torch.all(lse == 0.125)
    assert fake_gluon_raw[0]["shapes"] == (
        torch.Size((2, 8, 3, 64)),
        torch.Size((2, 2, 5, 64)),
        torch.Size((2, 2, 5, 64)),
    )
    assert fake_gluon_raw[0]["strides"] == (
        (1536, 192, 64, 1),
        (640, 320, 64, 1),
        (640, 320, 64, 1),
    )
    assert fake_gluon_raw[0]["contiguous"] == (True, True, True)


@pytest.mark.parametrize(
    ("qkv_format", "expected_stride"),
    [("bshd", (1536, 512, 64, 1)), ("bhsd", (1536, 64, 192, 1))],
)
def test_gluon_fake_matches_eager_metadata_and_exact_strides(qkv_format, expected_stride):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        if qkv_format == "bshd":
            q = torch.empty((2, 3, 8, 64), device="cuda", dtype=torch.float16)
            k = torch.empty((2, 5, 2, 64), device="cuda", dtype=torch.float16)
        else:
            q = torch.empty((2, 8, 3, 64), device="cuda", dtype=torch.float16).transpose(1, 2)
            k = torch.empty((2, 2, 5, 64), device="cuda", dtype=torch.float16).transpose(1, 2)
        v = torch.empty_like(k)

        out, lse = attention_gluon_impl.flash_attn_gluon_forward_impl(
            q, k, v, softmax_scale=None, causal=False, qkv_format=qkv_format
        )

    assert out.shape == (2, 3, 8, 64)
    assert out.stride() == expected_stride
    assert out.dtype == q.dtype
    assert out.device == q.device
    assert lse.shape == (2, 8, 3)
    assert lse.dtype == torch.float32
    assert lse.device == q.device


def test_gluon_compile_preserves_bshd_singleton_batch_stride(gluon_cuda_device, fake_gluon_raw):
    q = torch.empty((5, 1, 8, 64), device=gluon_cuda_device, dtype=torch.float16).permute(1, 0, 2, 3)
    k = torch.empty((7, 1, 2, 64), device=gluon_cuda_device, dtype=torch.float16).permute(1, 0, 2, 3)
    v = torch.empty_like(k)

    def forward(query, key, value):
        out, _ = attention_gluon_impl.flash_attn_gluon_forward_impl(
            query,
            key,
            value,
            softmax_scale=None,
            causal=False,
            qkv_format="bshd",
        )
        return out, out.stride(0)

    eager_out, eager_stride = forward(q, k, v)
    torch._dynamo.reset()
    try:
        compiled_forward = torch.compile(forward, backend="eager", fullgraph=True)
        compiled_out, compiled_stride = compiled_forward(q, k, v)
    finally:
        torch._dynamo.reset()

    assert q.stride() == (512, 512, 64, 1)
    assert eager_out.stride() == (512, 512, 64, 1)
    assert compiled_out.stride() == (512, 512, 64, 1)
    assert eager_stride == 512
    assert compiled_stride == 512


def test_gluon_wrapper_rejects_invalid_format_before_dispatch():
    q = torch.empty((1, 2, 4, 8), dtype=torch.float16)

    with pytest.raises(ValueError, match="qkv_format must be 'bshd' or 'bhsd'"):
        attention_gluon_impl.flash_attn_gluon_forward_impl(q, q, q, qkv_format="sbhd")


@pytest.mark.parametrize(
    ("qkv_format", "bad_storage", "error_match"),
    [
        ("bshd", "bhsd_view", "storage does not match"),
        ("bhsd", "bshd_contiguous", "storage does not match"),
        ("bshd", "inner_stride", "unit stride"),
    ],
)
def test_gluon_wrapper_rejects_invalid_public_storage(qkv_format, bad_storage, error_match):
    if qkv_format == "bshd":
        q = torch.empty((1, 2, 4, 8), dtype=torch.float16)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
    else:
        q = torch.empty((1, 4, 2, 8), dtype=torch.float16).transpose(1, 2)
        k = torch.empty((1, 4, 2, 8), dtype=torch.float16).transpose(1, 2)
        v = torch.empty((1, 4, 2, 8), dtype=torch.float16).transpose(1, 2)

    if bad_storage == "bhsd_view":
        k = torch.empty((1, 4, 2, 8), dtype=torch.float16).transpose(1, 2)
    elif bad_storage == "bshd_contiguous":
        k = torch.empty((1, 2, 4, 8), dtype=torch.float16)
    else:
        k = torch.empty((1, 2, 4, 16), dtype=torch.float16)[..., ::2]

    with pytest.raises(ValueError, match=error_match):
        attention_gluon_impl.flash_attn_gluon_forward_impl(q, k, v, qkv_format=qkv_format)


def test_gluon_wrapper_import_does_not_load_raw_kernel():
    raw_module = "primus_turbo.gluon.attention.f16_fa_gfx950_rotated_4cluster"
    code = (
        "import importlib, sys; "
        "importlib.import_module('primus_turbo.pytorch.kernels.attention.attention_gluon_impl'); "
        f"assert {raw_module!r} not in sys.modules"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=os.getcwd(),
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_gluon_compiler_capability_error_names_gluon_and_triton(monkeypatch):
    import_error = ModuleNotFoundError(
        "No module named 'triton.experimental.gluon'",
        name="triton.experimental.gluon",
    )

    def unavailable_raw_module(module_name):
        assert module_name == "primus_turbo.gluon.attention.f16_fa_gfx950_rotated_4cluster"
        raise import_error

    monkeypatch.setattr(attention_gluon_impl, "_import_module", unavailable_raw_module)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="test-triton-9.9"))

    with pytest.raises(RuntimeError) as error:
        attention_gluon_impl._load_flash_attn_gluon_raw()

    message = str(error.value)
    assert "Gluon" in message
    assert "Triton test-triton-9.9" in message
    assert "triton.experimental.gluon" in message
    assert "CDNA4" in message
    assert error.value.__cause__ is import_error


def test_gluon_allows_requires_grad_inputs_under_no_grad(fake_public_gluon_launcher):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q, k, v = _fake_public_gluon_tensors((True, True, True))

        with torch.no_grad():
            out = flash_attn_func(q, k, v, causal=False)

    assert out.shape == q.shape
    assert out.requires_grad is False


def test_gluon_grad_mode_rejects_unsupported_backward_before_launch(fake_public_gluon_launcher):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(), torch.enable_grad():
        # Head dim 64: a valid Gluon forward that the Gluon backward does not cover.
        q, k, v = _fake_public_gluon_tensors((False, True, False))

        with pytest.raises(ValueError, match="backend GLUON cannot handle the given inputs"):
            flash_attn_func(q, k, v, causal=False)


@pytest.mark.parametrize("requires_grad", [(True, True, True), (False, True, False), (True, False, False)])
def test_gluon_grad_mode_runs_forward_and_backward_on_gluon(
    requires_grad, fake_public_gluon_launcher, monkeypatch
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    backward_calls = []

    def backward(dout, q, k, v, out, lse, causal=False):
        backward_calls.append((dout.shape, out.shape, lse.shape, causal))
        return tuple(
            torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device) for t in (q, k, v)
        )

    monkeypatch.setattr(flash_attn_interface, "flash_attn_gluon_backward_impl", backward)
    monkeypatch.setattr(attention_gluon_impl, "_gluon_backward_compiler_unsupported_reason", lambda: None)

    with FakeTensorMode(), torch.enable_grad():
        q, k, v = (
            torch.empty(shape, device="cuda", dtype=torch.bfloat16, requires_grad=grad)
            for shape, grad in zip(((2, 256, 8, 128), (2, 256, 2, 128), (2, 256, 2, 128)), requires_grad)
        )
        out = flash_attn_func(q, k, v, causal=True)
        assert out.requires_grad
        out.backward(torch.empty_like(out))

        for tensor, grad in zip((q, k, v), requires_grad):
            assert (tensor.grad is not None) == grad
            if grad:
                assert tensor.grad.shape == tensor.shape

    assert backward_calls == [((2, 256, 8, 128), (2, 256, 8, 128), (2, 8, 256), True)]


def test_gluon_return_lse_preserves_the_public_return_contract(fake_public_gluon_launcher):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(), torch.enable_grad():
        q, k, v = _fake_public_gluon_tensors()
        result = flash_attn_func(q, k, v, causal=False, return_lse=True)

    assert isinstance(result, tuple)
    assert len(result) == 2
    out, lse = result
    assert out.shape == q.shape
    assert lse.shape == (2, 8, 3)


def test_gluon_return_attn_probs_is_strictly_rejected_before_launch(
    fake_public_gluon_launcher,
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(), torch.enable_grad():
        q, k, v = _fake_public_gluon_tensors()

        with pytest.raises(ValueError, match="backend GLUON cannot handle the given inputs"):
            flash_attn_func(q, k, v, causal=False, return_attn_probs=True)


def test_gluon_lifecycle_direct_apply_rejects_unsupported_backward_before_launch_under_optimize():
    script = r"""
import torch
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.ops.attention import flash_attn_interface

launches = []
def launch(*args, **kwargs):
    launches.append((args, kwargs))
    return torch.empty_like(args[0]), torch.empty((1, 1, 1))

flash_attn_interface.flash_attn_gluon_forward_impl = launch
q = torch.empty((1, 1, 1, 8), dtype=torch.float16, requires_grad=True)
k = torch.empty_like(q)
v = torch.empty_like(q)
try:
    flash_attn_interface.FlashAttnFunc.apply(
        q, k, v, 0.0, None, False, (-1, -1), None, None,
        False, False, False, True, 1, None, "bshd", BackendType.GLUON,
    )
except RuntimeError as error:
    if str(error) != (
        "gluon flash-attn backward is unsupported: head dims (QK, V) must be one of "
        "((128, 128), (192, 128)), got (8, 8, 8)"
    ):
        raise AssertionError("optimized direct Gluon apply used the wrong error")
else:
    raise AssertionError("optimized direct Gluon apply did not reject backward")
if launches:
    raise AssertionError("optimized direct Gluon apply reached the launcher")
print("optimized Gluon direct apply rejected before launch")
"""
    result = subprocess.run(
        [sys.executable, "-O", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout.strip() == "optimized Gluon direct apply rejected before launch"


@pytest.mark.parametrize(
    (
        "dtype",
        "qkv_format",
        "causal",
        "seqlen_q",
        "seqlen_kv",
        "num_heads_q",
        "num_heads_kv",
        "head_dim",
        "softmax_scale",
    ),
    _GLUON_CORRECTNESS_CASES,
)
def test_gluon_correctness_gfx950(
    dtype,
    qkv_format,
    causal,
    seqlen_q,
    seqlen_kv,
    num_heads_q,
    num_heads_kv,
    head_dim,
    softmax_scale,
):
    device = _gfx950_device_for_test()
    generator = torch.Generator(device=device).manual_seed(20260818)
    q, k, v = _make_gluon_runtime_inputs(
        batch=1,
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        qkv_format=qkv_format,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    _require_exact_gfx950(q)

    with torch.no_grad():
        output_ref, lse_ref = _gluon_attention_fp32_reference(
            q,
            k,
            v,
            softmax_scale,
            causal,
        )
        with _pinned_gluon_backend():
            output, lse = flash_attn_func(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                causal=causal,
                return_lse=True,
            )
    torch.cuda.synchronize(device)

    assert output.device == q.device
    assert output.dtype == dtype
    assert output.shape == q.shape
    assert lse.device == q.device
    assert lse.dtype == torch.float32
    assert lse.shape == (1, num_heads_q, seqlen_q)
    assert torch.isfinite(output).all()
    assert torch.isfinite(lse).all()
    output_snr = compute_snr(output_ref, output)
    assert output_snr > 40.0, f"Gluon output SNR {output_snr:.2f} dB is not above 40 dB"
    torch.testing.assert_close(output.float(), output_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("dtype", "qkv_format", "causal", "batch", "seqlen", "num_heads_q", "num_heads_kv"),
    [
        pytest.param(torch.bfloat16, "bshd", True, 2, 512, 4, 2, id="bf16-bshd-causal-gqa"),
        pytest.param(torch.bfloat16, "bhsd", False, 1, 1024, 8, 8, id="bf16-bhsd-noncausal-mha"),
        pytest.param(torch.float16, "bshd", False, 3, 256, 6, 2, id="fp16-bshd-noncausal-gqa3"),
        pytest.param(torch.float16, "bhsd", True, 2, 512, 4, 4, id="fp16-bhsd-causal-mha"),
    ],
)
def test_gluon_backward_correctness_gfx950(
    dtype, qkv_format, causal, batch, seqlen, num_heads_q, num_heads_kv
):
    device = _gfx950_device_for_test()
    reason = attention_gluon_impl.flash_attn_gluon_backward_unsupported_reason(
        torch.empty((batch, seqlen, num_heads_q, 128)),
        torch.empty((batch, seqlen, num_heads_kv, 128)),
        torch.empty((batch, seqlen, num_heads_kv, 128)),
    )
    if reason is not None:
        pytest.skip(f"Gluon backward is unavailable here: {reason}")
    generator = torch.Generator(device=device).manual_seed(20261201)

    # The first call records and checks a launch plan, the later ones replay it: fresh values
    # each time, so a replay that kept reading the first call's tensors could not pass.
    for _ in range(3):
        q, k, v = _make_gluon_runtime_inputs(
            batch=batch,
            seqlen_q=seqlen,
            seqlen_kv=seqlen,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=128,
            qkv_format=qkv_format,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        _require_exact_gfx950(q)
        dout = torch.randn(q.shape, dtype=dtype, device=device, generator=generator)

        q_ref, k_ref, v_ref = (t.float().requires_grad_(True) for t in (q, k, v))
        output_ref, _ = _gluon_attention_fp32_reference(q_ref, k_ref, v_ref, None, causal)
        output_ref.backward(dout.float())

        q, k, v = (t.requires_grad_(True) for t in (q, k, v))
        with _pinned_gluon_backend():
            output = flash_attn_func(q, k, v, causal=causal)
            output.backward(dout)
        torch.cuda.synchronize(device)

        assert compute_snr(output_ref, output) > 40.0
        for name, tensor, reference in (("dq", q, q_ref), ("dk", k, k_ref), ("dv", v, v_ref)):
            grad = tensor.grad
            assert grad.dtype == dtype
            assert grad.shape == tensor.shape
            assert grad.stride() == tensor.stride(), f"{name} must come back in the caller's storage order"
            assert torch.isfinite(grad).all()
            grad_snr = compute_snr(reference.grad, grad)
            assert grad_snr > 40.0, f"Gluon {name} SNR {grad_snr:.2f} dB is not above 40 dB"


@pytest.mark.parametrize(
    ("dtype", "qkv_format", "causal", "batch", "seqlen", "num_heads"),
    [
        pytest.param(torch.bfloat16, "bshd", True, 2, 512, 8, id="bf16-bshd-causal"),
        pytest.param(torch.bfloat16, "bhsd", False, 1, 1024, 16, id="bf16-bhsd-noncausal"),
        pytest.param(torch.float16, "bshd", False, 3, 256, 6, id="fp16-bshd-noncausal"),
        pytest.param(torch.float16, "bhsd", True, 1, 768, 24, id="fp16-bhsd-causal"),
        # Grids that fill the device several times over take the 192-row-tile kernel.
        pytest.param(torch.bfloat16, "bshd", True, 2, 1024, 128, id="bf16-bshd-causal-large-grid"),
        pytest.param(torch.bfloat16, "bshd", False, 2, 1024, 128, id="bf16-bshd-noncausal-large-grid"),
    ],
)
def test_gluon_qk192_v128_forward_and_backward_correctness_gfx950(
    dtype, qkv_format, causal, batch, seqlen, num_heads
):
    device = _gfx950_device_for_test()
    reason = attention_gluon_impl.flash_attn_gluon_backward_unsupported_reason(
        torch.empty((batch, seqlen, num_heads, 192)),
        torch.empty((batch, seqlen, num_heads, 192)),
        torch.empty((batch, seqlen, num_heads, 128)),
    )
    if reason is not None:
        pytest.skip(f"Gluon backward is unavailable here: {reason}")
    generator = torch.Generator(device=device).manual_seed(20261204)

    def make(head_dim):
        if qkv_format == "bshd":
            shape = (batch, seqlen, num_heads, head_dim)
            return torch.randn(shape, dtype=dtype, device=device, generator=generator)
        shape = (batch, num_heads, seqlen, head_dim)
        return torch.randn(shape, dtype=dtype, device=device, generator=generator).transpose(1, 2)

    for _ in range(2):  # the second pass replays the cached launch plan on fresh values
        q, k, v, dout = make(192), make(192), make(128), make(128)
        _require_exact_gfx950(q)

        q_ref, k_ref, v_ref = (t.float().requires_grad_(True) for t in (q, k, v))
        output_ref, lse_ref = _gluon_attention_fp32_reference(q_ref, k_ref, v_ref, None, causal)
        output_ref.backward(dout.float())

        q, k, v = (t.requires_grad_(True) for t in (q, k, v))
        with _pinned_gluon_backend():
            output, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)
            output.backward(dout)
        torch.cuda.synchronize(device)

        assert output.shape == v.shape and output.stride() == v.stride()
        assert compute_snr(output_ref, output) > 40.0
        torch.testing.assert_close(lse, lse_ref.detach(), rtol=1e-2, atol=1e-2)
        for name, tensor, reference in (("dq", q, q_ref), ("dk", k, k_ref), ("dv", v, v_ref)):
            grad = tensor.grad
            assert grad.shape == tensor.shape and grad.dtype == dtype
            assert grad.stride() == tensor.stride(), f"{name} must come back in the caller's storage order"
            assert torch.isfinite(grad).all()
            grad_snr = compute_snr(reference.grad, grad)
            assert grad_snr > 40.0, f"Gluon {name} SNR {grad_snr:.2f} dB is not above 40 dB"


def _gluon_backward_or_skip(device):
    reason = attention_gluon_impl.flash_attn_gluon_backward_unsupported_reason(
        *(torch.empty((2, 512, heads, 128)) for heads in (4, 2, 2))
    )
    if reason is not None:
        pytest.skip(f"Gluon backward is unavailable here: {reason}")
    from primus_turbo.gluon.attention import launch_plan

    launch_plan.clear()
    generator = torch.Generator(device=device).manual_seed(20261202)

    def inputs(heads_kv=2):
        return tuple(
            torch.randn((2, 512, heads, 128), dtype=torch.bfloat16, device=device, generator=generator)
            for heads in (4, heads_kv, heads_kv, 4)
        )

    def grads(q, k, v, dout, shared=False):
        q = q.detach().clone().requires_grad_(True)
        k, v = (q, q) if shared else (t.detach().clone().requires_grad_(True) for t in (k, v))
        with _pinned_gluon_backend():
            flash_attn_func(q, k, v, causal=True).backward(dout)
        torch.cuda.synchronize(device)
        return q.grad, k.grad, v.grad

    def reference(q, k, v, dout):
        q, k, v = (t.float().requires_grad_(True) for t in (q, k, v))
        _gluon_attention_fp32_reference(q, k, v, None, True)[0].backward(dout.float())
        return q.grad, k.grad, v.grad

    return launch_plan, inputs, grads, reference


def test_gluon_backward_fp16_partial_sums_do_not_overflow_gfx950():
    device = _gfx950_device_for_test()
    _gluon_backward_or_skip(device)
    dtype, seqlen = torch.float16, 512
    generator = torch.Generator(device=device).manual_seed(20261203)

    def grads(q, k, v, dout):
        q, k, v = (t.requires_grad_(True) for t in (q, k, v))
        with _pinned_gluon_backend():
            flash_attn_func(q, k, v, causal=False).backward(dout)
        torch.cuda.synchronize(device)
        return q.grad, k.grad, v.grad

    # dQ: the two 256-row key tiles contribute opposite values, each beyond the FP16 range.
    q = 0.1 * torch.randn((1, seqlen, 1, 128), dtype=dtype, device=device, generator=generator)
    half = 1.0 + torch.randn((1, 256, 1, 128), dtype=dtype, device=device, generator=generator)
    k = torch.cat([half, half], dim=1)
    ones = torch.ones((1, 256, 1, 128), dtype=dtype, device=device)
    v = torch.cat([ones, -ones], dim=1)
    dq, dk, dv = grads(q, k, v, torch.full((1, seqlen, 1, 128), 2e4, dtype=dtype, device=device))
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    # The exact answer is zero; the two tiles cancel at about 1e5 in a BF16 scratch.
    assert dq.float().abs().max() < 4096.0

    # dK/dV: the two query heads of one KV head carry opposite gradients, each beyond the
    # FP16 range once summed over the queries (every query attends key 0).
    q = torch.zeros((1, seqlen, 2, 128), dtype=dtype, device=device)
    q[..., 0] = 60.0
    k = torch.zeros((1, seqlen, 1, 128), dtype=dtype, device=device)
    k[:, 0, :, 0] = 2.0
    v = torch.randn((1, seqlen, 1, 128), dtype=dtype, device=device, generator=generator)
    dout = torch.zeros((1, seqlen, 2, 128), dtype=dtype, device=device)
    dout[:, :, 0] = 300.0
    dout[:, :, 1] = -300.0
    dq, dk, dv = grads(q, k, v, dout)
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    assert dv.float().abs().max() == 0.0


def test_gluon_backward_launch_plan_check_leaves_the_random_stream_alone_gfx950():
    device = _gfx950_device_for_test()
    launch_plan, inputs, grads, _ = _gluon_backward_or_skip(device)

    case = inputs()
    with torch.cuda.device(device):
        torch.cuda.manual_seed(1234)
        expected = torch.rand(8, device=device)
        torch.cuda.manual_seed(1234)
        grads(*case)  # a cache miss: records and checks a plan
        assert launch_plan.stats()["recorded"] >= 1
        assert torch.equal(torch.rand(8, device=device), expected)


def test_gluon_backward_runs_inside_a_cuda_graph_capture_gfx950():
    device = _gfx950_device_for_test()
    launch_plan, inputs, grads, reference = _gluon_backward_or_skip(device)

    q, k, v, dout = inputs()
    grads(q, k, v, dout)  # compile outside the capture
    launch_plan.clear()  # ... but meet the capture with no plan for this signature
    before = launch_plan.stats()
    with torch.cuda.device(device):
        q, k, v = (t.requires_grad_(True) for t in (q, k, v))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), _pinned_gluon_backend():
            out = flash_attn_func(q, k, v, causal=True)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
        # The plan check reads results back and synchronizes: not during a capture.
        after = launch_plan.stats()
        assert (after["recorded"], after["rejected"], after["plans"]) == (
            before["recorded"],
            before["rejected"],
            0,
        )
        graph.replay()
        torch.cuda.synchronize(device)
    for name, grad, ref in zip(
        ("dq", "dk", "dv"), (dq, dk, dv), reference(q.detach(), k.detach(), v.detach(), dout)
    ):
        assert compute_snr(ref, grad) > 40.0, f"{name} is wrong after a graph replay"


def test_gluon_backward_launch_plan_survives_a_zero_gradient_first_call_gfx950():
    device = _gfx950_device_for_test()
    launch_plan, inputs, grads, reference = _gluon_backward_or_skip(device)

    # The first call of a signature decides whether it gets a plan. A zero gradient makes
    # every output zero, and inputs sharing one storage are not what later calls pass.
    q, _, _, dout = inputs(heads_kv=4)
    grads(q, q, q, torch.zeros_like(dout), shared=True)
    grads(q, q, q, torch.zeros_like(dout), shared=True)

    for _ in range(3):
        q, k, v, dout = inputs(heads_kv=4)
        for name, grad, ref in zip(("dq", "dk", "dv"), grads(q, k, v, dout), reference(q, k, v, dout)):
            assert compute_snr(ref, grad) > 40.0, f"{name} is wrong after a zero-gradient first call"
    assert launch_plan.stats()["hits"] > 0


def test_gluon_backward_launch_plan_keeps_concurrent_streams_apart_gfx950():
    device = _gfx950_device_for_test()
    launch_plan, inputs, grads, _ = _gluon_backward_or_skip(device)

    cases = [inputs() for _ in range(2)]
    grads(*cases[0])  # records the plan
    expected = [grads(*case) for case in cases]
    assert launch_plan.stats()["hits"] > 0

    for _ in range(3):
        leaves, outputs = [], []
        for q, k, v, _ in cases:
            with torch.cuda.stream(torch.cuda.Stream(device=device)), _pinned_gluon_backend():
                q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
                outputs.append(flash_attn_func(q, k, v, causal=True))
                leaves.append((q, k, v))
        torch.cuda.synchronize(device)
        # Both backward passes are in flight together, one per stream.
        torch.autograd.backward(outputs, [case[3] for case in cases])
        torch.cuda.synchronize(device)
        for (q, k, v), (dq, dk, dv) in zip(leaves, expected):
            assert compute_snr(dq, q.grad) > 40.0
            assert torch.equal(k.grad, dk)
            assert torch.equal(v.grad, dv)


def test_gluon_backward_launch_plan_holds_no_device_memory_gfx950():
    device = _gfx950_device_for_test()
    launch_plan, inputs, grads, _ = _gluon_backward_or_skip(device)

    with torch.cuda.device(device):
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        case = inputs()
        for _ in range(3):
            grads(*case)
        assert launch_plan.stats()["plans"] >= 1  # the backward's, and the forward's own
        del case
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == before


def test_gluon_backward_runs_the_normal_path_under_a_triton_launch_hook_gfx950():
    device = _gfx950_device_for_test()
    launch_plan, inputs, grads, _ = _gluon_backward_or_skip(device)
    from triton import knobs

    case = inputs()
    for _ in range(2):
        expected = grads(*case)
    hits = launch_plan.stats()["hits"]
    assert hits > 0

    seen = []

    def enter(metadata):
        seen.append(metadata)

    chain = knobs.runtime.launch_enter_hook
    if not hasattr(chain, "add"):
        pytest.skip("this Triton has no launch hook chain")
    chain.add(enter)
    try:
        got = grads(*case)
    finally:
        chain.remove(enter)

    assert seen and all(metadata is not None for metadata in seen)
    assert launch_plan.stats()["hits"] == hits
    assert torch.equal(got[1], expected[1]) and torch.equal(got[2], expected[2])


@pytest.mark.parametrize(
    ("head_dim", "batch", "seqlen", "num_heads"),
    [
        # Head dims below the padded block width (192 and 160 in 256, 96 in 128): an unmasked
        # K/V tile load read past the end of the tensor.  The tensors are large enough to be
        # their own allocations, so that read faulted.
        pytest.param(192, 2, 1024, 16, id="d192"),
        pytest.param(160, 2, 1024, 16, id="d160"),
        pytest.param(96, 4, 1024, 32, id="d96"),
    ],
)
def test_gluon_noncausal_partial_head_dim_stays_in_bounds_gfx950(head_dim, batch, seqlen, num_heads):
    device = _gfx950_device_for_test()
    generator = torch.Generator(device=device).manual_seed(20261205)
    q, k, v = _make_gluon_runtime_inputs(
        batch=batch,
        seqlen_q=seqlen,
        seqlen_kv=seqlen,
        num_heads_q=num_heads,
        num_heads_kv=num_heads,
        head_dim=head_dim,
        qkv_format="bshd",
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    _require_exact_gfx950(q)

    with torch.no_grad():
        output_ref, lse_ref = _gluon_attention_fp32_reference(q, k, v, None, False)
        with _pinned_gluon_backend():
            output, lse = flash_attn_func(q, k, v, causal=False, return_lse=True)
    torch.cuda.synchronize(device)

    assert compute_snr(output_ref, output) > 40.0
    torch.testing.assert_close(lse, lse_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("head_dim", "batch", "seqlen", "num_heads_q", "num_heads_kv"),
    [
        # Exactly four key tiles (S=256 at 64-row tiles, S=128 at 32-row tiles) with grouped
        # heads under a full-size launch: the 8-warp rotated loop returned wrong rows on most
        # calls.  Every autotune candidate is run by the first call, so this covers them all.
        pytest.param(128, 8, 256, 32, 8, id="d128-s256"),
        pytest.param(128, 5, 256, 28, 4, id="d128-s256-group7"),
        pytest.param(64, 8, 256, 32, 8, id="d64-s256"),
        pytest.param(128, 8, 128, 32, 8, id="d128-s128"),
    ],
)
def test_gluon_noncausal_four_tile_range_is_repeatable_gfx950(
    head_dim, batch, seqlen, num_heads_q, num_heads_kv
):
    device = _gfx950_device_for_test()
    generator = torch.Generator(device=device).manual_seed(20261206)

    for _ in range(12):
        q, k, v = _make_gluon_runtime_inputs(
            batch=batch,
            seqlen_q=seqlen,
            seqlen_kv=seqlen,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            qkv_format="bshd",
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        _require_exact_gfx950(q)
        with torch.no_grad():
            output_ref, lse_ref = _gluon_attention_fp32_reference(q, k, v, None, False)
            with _pinned_gluon_backend():
                output, lse = flash_attn_func(q, k, v, causal=False, return_lse=True)
        torch.cuda.synchronize(device)

        assert compute_snr(output_ref, output) > 40.0
        torch.testing.assert_close(lse, lse_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("dtype", "qkv_format", "seqlen"),
    [
        pytest.param(torch.float16, "bshd", 384, id="fp16-bshd-s384"),
        pytest.param(torch.bfloat16, "bhsd", 512, id="bf16-bhsd-s512"),
    ],
)
def test_gluon_short_causal_compile_boundaries_gfx950(dtype, qkv_format, seqlen):
    """The aligned D128 causal specialization compiles at S384/S512."""
    device = _gfx950_device_for_test()
    generator = torch.Generator(device=device).manual_seed(20260818)
    q, k, v = _make_gluon_runtime_inputs(
        batch=1,
        seqlen_q=seqlen,
        seqlen_kv=seqlen,
        num_heads_q=64,
        num_heads_kv=64,
        head_dim=128,
        qkv_format=qkv_format,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    _require_exact_gfx950(q)

    with torch.no_grad():
        output_ref, lse_ref = _gluon_attention_fp32_reference(q, k, v, None, True)
        with _pinned_gluon_backend():
            output, lse = flash_attn_func(q, k, v, causal=True, return_lse=True)
    torch.cuda.synchronize(device)

    assert output.shape == q.shape
    assert lse.shape == (1, 64, seqlen)
    assert compute_snr(output_ref, output) > 40.0
    torch.testing.assert_close(output.float(), output_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("qkv_format", "expected_output_stride"),
    [
        pytest.param("bshd", (18944, 512, 64, 1), id="bshd"),
        pytest.param("bhsd", (18944, 64, 2368, 1), id="bhsd"),
    ],
)
@pytest.mark.filterwarnings("error:Dynamo detected a call to a .*lru_cache.*attention_impl\\.py")
def test_gluon_compile_fullgraph_values_and_exact_strides_gfx950(
    qkv_format,
    expected_output_stride,
):
    device = _gfx950_device_for_test()
    generator = torch.Generator(device=device).manual_seed(20260818)
    q, k, v = _make_gluon_runtime_inputs(
        batch=2,
        seqlen_q=37,
        seqlen_kv=53,
        num_heads_q=8,
        num_heads_kv=2,
        head_dim=64,
        qkv_format=qkv_format,
        dtype=torch.float16,
        device=device,
        generator=generator,
    )
    _require_exact_gfx950(q)

    def forward(query, key, value):
        return flash_attn_func(
            query,
            key,
            value,
            softmax_scale=0.19,
            causal=False,
            return_lse=True,
        )

    previous_backend = GlobalBackendManager._attn_backend
    GlobalBackendManager._attn_backend = None if previous_backend is None else dict(previous_backend)
    GlobalBackendManager.set_attn_backend(
        BackendType.GLUON,
        PrecisionType.BF16_FP16_FP32,
    )
    torch._dynamo.reset()
    try:
        with torch.no_grad():
            eager_output, eager_lse = forward(q, k, v)
            attention_impl._GFX950_DEVICE_CACHE.clear()
            compiled_forward = torch.compile(forward, fullgraph=True)
            compiled_output, compiled_lse = compiled_forward(q, k, v)
        torch.cuda.synchronize(device)
    finally:
        GlobalBackendManager._attn_backend = previous_backend
        torch._dynamo.reset()

    assert q.stride() == expected_output_stride
    assert eager_output.stride() == expected_output_stride
    assert compiled_output.stride() == expected_output_stride
    assert eager_lse.stride() == (296, 37, 1)
    assert compiled_lse.stride() == (296, 37, 1)
    assert torch.isfinite(eager_output).all()
    assert torch.isfinite(eager_lse).all()
    torch.testing.assert_close(compiled_output, eager_output, rtol=0, atol=0)
    torch.testing.assert_close(compiled_lse, eager_lse, rtol=0, atol=0)


def test_gluon_non_default_stream_uses_q_device_gfx950():
    device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    target_device = _gfx950_device_for_test(prefer_nonzero=device_count >= 2)
    original_device_index = torch.cuda.current_device()
    original_target_stream = torch.cuda.current_stream(target_device)
    launch_stream = torch.cuda.Stream(device=target_device)
    other_device_index = next(
        (index for index in range(device_count) if index != target_device.index),
        target_device.index,
    )

    try:
        torch.cuda.set_device(target_device)
        torch.cuda.set_stream(launch_stream)
        assert torch.cuda.current_stream(target_device) == launch_stream
        assert launch_stream != original_target_stream

        generator = torch.Generator(device=target_device).manual_seed(20260818)
        q, k, v = _make_gluon_runtime_inputs(
            batch=1,
            seqlen_q=37,
            seqlen_kv=53,
            num_heads_q=16,
            num_heads_kv=4,
            head_dim=64,
            qkv_format="bshd",
            dtype=torch.float16,
            device=target_device,
            generator=generator,
        )
        _require_exact_gfx950(q)
        with torch.no_grad():
            output_ref, lse_ref = _gluon_attention_fp32_reference(q, k, v, 0.2, True)

        if device_count >= 2:
            torch.cuda.set_device(other_device_index)
            assert torch.cuda.current_device() != q.device.index

        with torch.no_grad(), _pinned_gluon_backend():
            output, lse = flash_attn_func(
                q,
                k,
                v,
                softmax_scale=0.2,
                causal=True,
                return_lse=True,
            )

        expected_current_device = other_device_index if device_count >= 2 else target_device.index
        assert torch.cuda.current_device() == expected_current_device
        launch_stream.synchronize()

        assert {q.device, k.device, v.device, output.device, lse.device} == {target_device}
        assert torch.isfinite(output).all()
        assert torch.isfinite(lse).all()
        assert compute_snr(output_ref, output) > 40.0
        torch.testing.assert_close(output.float(), output_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(lse, lse_ref, rtol=1e-2, atol=1e-2)
    finally:
        torch.cuda.set_device(target_device)
        torch.cuda.set_stream(original_target_stream)
        torch.cuda.set_device(original_device_index)


@pytest.mark.deterministic
def test_gluon_repeatability_is_bitwise_after_warmup_gfx950():
    device = _gfx950_device_for_test()
    generator = torch.Generator(device=device).manual_seed(20260818)
    q, k, v = _make_gluon_runtime_inputs(
        batch=1,
        seqlen_q=128,
        seqlen_kv=257,
        num_heads_q=16,
        num_heads_kv=4,
        head_dim=128,
        qkv_format="bhsd",
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    _require_exact_gfx950(q)

    with torch.no_grad(), _pinned_gluon_backend():
        flash_attn_func(q, k, v, causal=False, return_lse=True)
        torch.cuda.synchronize(device)
        repeated = [flash_attn_func(q, k, v, causal=False, return_lse=True) for _ in range(3)]
        torch.cuda.synchronize(device)

    first_output, first_lse = repeated[0]
    assert torch.isfinite(first_output).all()
    assert torch.isfinite(first_lse).all()
    for output, lse in repeated[1:]:
        assert torch.equal(output, first_output), "Gluon output changed bitwise after warmup"
        assert torch.equal(lse, first_lse), "Gluon LSE changed bitwise after warmup"


@pytest.mark.skipif(
    not _has_gfx950(),
    reason="Gluon FA forward runtime coverage requires an exact gfx950 device",
)
@pytest.mark.parametrize("case", WORKERS)
def test_gluon_causal_regression_in_isolated_process(case: str) -> None:
    result = _run_worker(case)
    assert result.returncode == 0, result.stdout
    assert "PASS" in result.stdout, result.stdout


test_cases = [
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=32, num_head_kv=32, head_dim_qk=128, head_dim_v=128),
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=64, num_head_kv=8, head_dim_qk=128, head_dim_v=128),
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=32, num_head_kv=8, head_dim_qk=128, head_dim_v=128),
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=28, num_head_kv=4, head_dim_qk=128, head_dim_v=128),
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=16, num_head_kv=16, head_dim_qk=192, head_dim_v=128),
    AttnConfig(
        seqlen_q=1024, seqlen_kv=1024, num_head_q=128, num_head_kv=128, head_dim_qk=192, head_dim_v=128
    ),
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=48, num_head_kv=8, head_dim_qk=128, head_dim_v=128),
    # begin regression tests for https://ontrack-internal.amd.com/browse/SWDEV-548136
    AttnConfig(
        seqlen_q=4096 + 64, seqlen_kv=4096 + 64, num_head_q=2, num_head_kv=1, head_dim_qk=32, head_dim_v=32
    ),
    AttnConfig(seqlen_q=2048, seqlen_kv=2048, num_head_q=64, num_head_kv=8, head_dim_qk=128, head_dim_v=128),
    # end regression tests for https://ontrack-internal.amd.com/browse/SWDEV-548136
    AttnConfig(seqlen_q=512, seqlen_kv=512, num_head_q=40, num_head_kv=40, head_dim_qk=192, head_dim_v=128),
    # head_dim 64, and a query chunk against a longer kv context: the rest of the table is
    # square at head_dim 128/192, so neither the 64-wide kernels nor the bottom-right causal
    # offset a rectangular shape carries would be reached otherwise.
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=64, num_head_kv=8, head_dim_qk=64, head_dim_v=64),
    AttnConfig(seqlen_q=512, seqlen_kv=2048, num_head_q=64, num_head_kv=8, head_dim_qk=128, head_dim_v=128),
]


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("config", test_cases)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("enable_sink", [False, True])
@pytest.mark.parametrize("window_size_left", [-1, 32, 64, 128])
@pytest.mark.parametrize("qkv_format", ["bshd", "sbhd", "bhsd"])
@pytest.mark.parametrize("is_v3_atomic_fp32", [False, True])
# None is whatever resolves; the rest pin one backend so its own path stays covered.
# HIPKITTENS takes a narrow slice of this table -- bf16, causal, sbhd, head dim 64/128, no
# sink -- and pinned_backend_takes asserts it refuses the rest rather than letting another
# backend answer for it.
@pytest.mark.parametrize("backend", [None, BackendType.FLYDSL, BackendType.HIPKITTENS])
def test_attention_16bit(
    batch, dtype, config, causal, enable_sink, window_size_left, qkv_format, is_v3_atomic_fp32, backend
):
    envs.set_env("PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32", "1" if is_v3_atomic_fp32 else "0")

    device = "cuda"
    seqlen_q, seqlen_kv, num_head_q, num_head_kv, head_dim_qk, head_dim_v = (
        config.seqlen_q,
        config.seqlen_kv,
        config.num_head_q,
        config.num_head_kv,
        config.head_dim_qk,
        config.head_dim_v,
    )

    # Sliding window coverage only applies when sink attention is enabled.
    if not enable_sink and window_size_left != -1:
        pytest.skip("window_size_left only applies when sink is enabled")

    # Sink attention constraints / runtime control (skip early to avoid big allocations).
    if enable_sink:
        # Triton kernel limitation for sink: requires same qk/v head dim and head dim > 32
        if head_dim_qk != head_dim_v or head_dim_qk < 32:
            pytest.skip("Sink attention requires head_dim_qk == head_dim_v and head_dim >= 32")
        if window_size_left != -1 and not causal:
            pytest.skip("sink sliding window coverage only applies to causal attention")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    window_size = (window_size_left, -1) if enable_sink and window_size_left != -1 else (-1, -1)

    print(
        f"\nDType={dtype}, B={batch}, SeqQ={seqlen_q}, SeqKV={seqlen_kv}, NHQ={num_head_q}, NHKV={num_head_kv}, "
        f"HDQK={head_dim_qk}, HDV={head_dim_v}, Causal={causal}, Sink={enable_sink}, WindowLeft={window_size_left}, Format={qkv_format}"
    )

    if qkv_format == "sbhd":
        q_layout = (seqlen_q, batch, num_head_q, head_dim_qk)
        k_layout = (seqlen_kv, batch, num_head_kv, head_dim_qk)
        v_layout = (seqlen_kv, batch, num_head_kv, head_dim_v)
        o_layout = (seqlen_q, batch, num_head_q, head_dim_v)
    elif qkv_format == "bhsd":
        q_layout = (batch, num_head_q, seqlen_q, head_dim_qk)
        k_layout = (batch, num_head_kv, seqlen_kv, head_dim_qk)
        v_layout = (batch, num_head_kv, seqlen_kv, head_dim_v)
        o_layout = (batch, num_head_q, seqlen_q, head_dim_v)
    elif qkv_format == "bshd":
        q_layout = (batch, seqlen_q, num_head_q, head_dim_qk)
        k_layout = (batch, seqlen_kv, num_head_kv, head_dim_qk)
        v_layout = (batch, seqlen_kv, num_head_kv, head_dim_v)
        o_layout = (batch, seqlen_q, num_head_q, head_dim_v)
    else:
        raise AssertionError(f"Unsupported qkv format: {qkv_format}")

    query = torch.randn(q_layout, device=device, dtype=dtype, requires_grad=True)
    key = torch.randn(k_layout, device=device, dtype=dtype, requires_grad=True)
    value = torch.randn(v_layout, device=device, dtype=dtype, requires_grad=True)
    grad_out = torch.randn(o_layout, device=device, dtype=dtype)
    query_ref = query.clone().detach().requires_grad_()
    key_ref = key.clone().detach().requires_grad_()
    value_ref = value.clone().detach().requires_grad_()
    grad_out_ref = grad_out.clone().detach()

    query_orig, key_orig, value_orig = query, key, value

    if qkv_format == "sbhd":
        query = query.permute(1, 0, 2, 3)
        key = key.permute(1, 0, 2, 3)
        value = value.permute(1, 0, 2, 3)
        grad_out = grad_out.permute(1, 0, 2, 3)
    elif qkv_format == "bhsd":
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        grad_out = grad_out.transpose(1, 2)

    sm_scale = head_dim_qk ** (-0.5)

    sink = None
    sink_ref = None
    if enable_sink:
        sink = torch.randn((num_head_q,), device=device, dtype=torch.float32, requires_grad=True)

    # Ahead of the reference, which is the expensive part and pointless for a combo the
    # pinned backend does not implement (that case is covered by the refusal assert inside).
    if not pinned_backend_takes(
        backend,
        q=query,
        k=key,
        v=value,
        dropout_p=0.0,
        softmax_scale=sm_scale,
        causal=causal,
        window_size=window_size,
        bias=None,
        alibi_slopes=None,
        sink=sink,
        qkv_format=_infer_qkv_format(query, key, value),
    ):
        return

    if enable_sink:
        sink_ref = sink.clone().detach().requires_grad_()
        o_ref = attention_with_sink_ref_impl(
            query_ref,
            key_ref,
            value_ref,
            sink_ref,
            sm_scale,
            causal,
            window_size=window_size,
            qkv_format=qkv_format,
        )
    else:
        o_ref = attention_vanilla_forward_pytorch_ref_impl(
            query_ref, key_ref, value_ref, sm_scale, causal, qkv_format
        )

    o_ref.backward(grad_out_ref)
    GlobalBackendManager.set_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    try:
        o = flash_attn_func(
            query,
            key,
            value,
            dropout_p=0.0,
            softmax_scale=sm_scale,
            causal=causal,
            window_size=window_size,
            bias=None,
            alibi_slopes=None,
            deterministic=False,
            return_lse=False,
            return_attn_probs=False,
            sink=sink,
        )
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    o.backward(grad_out)

    torch.cuda.synchronize()

    if qkv_format == "sbhd":
        o_ref_cmp = o_ref.permute(1, 0, 2, 3).contiguous()
    elif qkv_format == "bhsd":
        o_ref_cmp = o_ref.transpose(1, 2).contiguous()
    else:
        o_ref_cmp = o_ref
    out_snr = compute_snr(o_ref_cmp, o)
    query_grad_snr = compute_snr(query_ref.grad, query_orig.grad)
    key_grad_snr = compute_snr(key_ref.grad, key_orig.grad)
    value_grad_snr = compute_snr(value_ref.grad, value_orig.grad)
    sink_grad_snr = compute_snr(sink_ref.grad, sink.grad) if enable_sink else None
    msg = f"out={out_snr:.2f}, dq={query_grad_snr:.2f}, dk={key_grad_snr:.2f}, dv={value_grad_snr:.2f}"
    if enable_sink:
        msg += f", dsink={sink_grad_snr:.2f}"
    print(msg)

    assert out_snr > 40, f"out_snr too low: {out_snr}"
    assert query_grad_snr > 40, f"query_grad_snr too low: {query_grad_snr}"
    assert key_grad_snr > 40, f"key_grad_snr too low: {key_grad_snr}"
    assert value_grad_snr > 40, f"value_grad_snr too low: {value_grad_snr}"
    # SNR threshold for sink grad is 5e-2, reference from aiter: https://github.com/ROCm/aiter/blob/c71075ceda2788004f1a6e02608e114137dee856/op_tests/triton_tests/attention/test_mha_with_sink.py#L151-L157
    if sink_grad_snr is not None:
        torch.testing.assert_close(
            sink.grad,
            sink_ref.grad,
            atol=5e-2,
            rtol=5e-2,
            msg=lambda msg: f"sink_grad mismatch (snr={sink_grad_snr:.2f})\n\n{msg}\n",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("seqlen_kv", [512, 128], ids=["self", "fewer-keys"])
@pytest.mark.parametrize("qkv_format", ["bshd", "sbhd", "bhsd"])
@pytest.mark.parametrize("enable_sink", [False, True])
@pytest.mark.parametrize("causal", [True, False])
def test_attention_backward_does_not_read_the_dq_buffer(qkv_format, enable_sink, causal, seqlen_kv):
    """The AITER backward allocates dq without a fill: whatever the allocator hands back must not reach the gradient.

    Freed NaN blocks of the gradients' sizes are left in the caching allocator so the backward's dq, dk
    and dv allocations reuse them; a kernel that read dq before writing it, or left part of it unwritten,
    would return NaN (and, before this change, dq off by the ones it was filled with). With fewer keys
    than queries and a causal mask, the first seqlen_q - seqlen_kv query rows see no key, so their dq
    must be exactly zero; aiter's sink backward skips those rows.
    """
    device, dtype = "cuda", torch.bfloat16
    batch, seqlen_q, num_heads, head_dim = 2, 512, 4, 128
    torch.manual_seed(7)

    def layout(seqlen):
        if qkv_format == "sbhd":
            return (seqlen, batch, num_heads, head_dim)
        if qkv_format == "bhsd":
            return (batch, num_heads, seqlen, head_dim)
        return (batch, seqlen, num_heads, head_dim)

    q0, dout = (torch.randn(layout(seqlen_q), device=device, dtype=dtype) for _ in range(2))
    k0, v0 = (torch.randn(layout(seqlen_kv), device=device, dtype=dtype) for _ in range(2))
    sink0 = torch.randn((num_heads,), device=device, dtype=torch.float32) if enable_sink else None

    def to_call(t):
        if qkv_format == "sbhd":
            return t.permute(1, 0, 2, 3)
        if qkv_format == "bhsd":
            return t.transpose(1, 2)
        return t

    def grads(poison):
        q, k, v = (t.clone().requires_grad_() for t in (q0, k0, v0))
        sink = sink0.clone().requires_grad_() if enable_sink else None
        # The AITER backend is the one that allocates dq here; the sink path does not take deterministic=True.
        GlobalBackendManager.set_attn_backend(BackendType.AITER, PrecisionType.BF16_FP16_FP32)
        try:
            o = flash_attn_func(
                to_call(q), to_call(k), to_call(v), causal=causal, deterministic=not enable_sink, sink=sink
            )
        finally:
            GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
        if poison:
            blocks = [
                torch.full(layout(seqlen), float("nan"), device=device, dtype=dtype)
                for seqlen in (seqlen_q, seqlen_q, seqlen_kv, seqlen_kv, seqlen_kv, seqlen_kv)
            ]
            del blocks
        o.backward(to_call(dout))
        torch.cuda.synchronize()
        return to_call(q.grad), k.grad, v.grad

    clean, poisoned = grads(False), grads(True)
    for name, a, b in zip(("dq", "dk", "dv"), clean, poisoned):
        assert torch.isfinite(b).all(), f"{name} read or left uninitialised memory"
        assert compute_snr(a, b) > 40, f"{name} differs"
    rows_without_keys = seqlen_q - seqlen_kv
    if causal and rows_without_keys > 0:
        # to_call() gives the [b, s, h, d] view: the rows that see no key come first.
        assert torch.all(poisoned[0][:, :rows_without_keys] == 0), "dq of query rows that see no key"


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("config", test_cases)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("backend", [None, BackendType.FLYDSL, BackendType.HIPKITTENS])
@pytest.mark.skip(reason="Temporarily disabled due to external dependency issues.")
@pytest.mark.deterministic
def test_attention_16bit_deterministic(batch, dtype, config, causal, backend):
    device = "cuda"
    seqlen_q, seqlen_kv, num_head_q, num_head_kv, head_dim_qk, head_dim_v = (
        config.seqlen_q,
        config.seqlen_kv,
        config.num_head_q,
        config.num_head_kv,
        config.head_dim_qk,
        config.head_dim_v,
    )

    # NOTE: For `head_dim_qk != head_dim_v` (e.g. 192/128), this deterministic
    # test currently fails; skip temporarily to keep CI green.
    if head_dim_qk != head_dim_v:
        pytest.skip("deterministic test currently fails when head_dim_qk != head_dim_v; skip temporarily")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    print(
        f"\n[deterministic] DType={dtype}, B={batch}, SeqQ={seqlen_q}, SeqKV={seqlen_kv}, "
        f"NHQ={num_head_q}, NHKV={num_head_kv}, HDQK={head_dim_qk}, HDV={head_dim_v}, Causal={causal}"
    )

    q_layout = (batch, seqlen_q, num_head_q, head_dim_qk)
    k_layout = (batch, seqlen_kv, num_head_kv, head_dim_qk)
    v_layout = (batch, seqlen_kv, num_head_kv, head_dim_v)
    o_layout = (batch, seqlen_q, num_head_q, head_dim_v)

    q0 = torch.randn(q_layout, device=device, dtype=dtype)
    k0 = torch.randn(k_layout, device=device, dtype=dtype)
    v0 = torch.randn(v_layout, device=device, dtype=dtype)
    grad_out = torch.randn(o_layout, device=device, dtype=dtype)

    sm_scale = head_dim_qk ** (-0.5)

    # Ahead of the reference, which is the expensive part and pointless for a combo the
    # pinned backend does not implement (that case is covered by the refusal assert inside).
    if not pinned_backend_takes(
        backend,
        q=q0,
        k=k0,
        v=v0,
        dropout_p=0.0,
        softmax_scale=sm_scale,
        causal=causal,
        window_size=(-1, -1),
        bias=None,
        alibi_slopes=None,
        sink=None,
        qkv_format="bshd",
    ):
        return

    # Correctness check against reference implementation
    q_ref = q0.clone().detach().requires_grad_()
    k_ref = k0.clone().detach().requires_grad_()
    v_ref = v0.clone().detach().requires_grad_()
    o_ref = attention_vanilla_forward_pytorch_ref_impl(q_ref, k_ref, v_ref, sm_scale, causal)
    o_ref.backward(grad_out)

    def _run_once():
        q = q0.clone().detach().requires_grad_()
        k = k0.clone().detach().requires_grad_()
        v = v0.clone().detach().requires_grad_()

        o = flash_attn_func(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=sm_scale,
            causal=causal,
            window_size=(-1, -1),
            bias=None,
            alibi_slopes=None,
            deterministic=True,
            return_lse=False,
            return_attn_probs=False,
            sink=None,
        )
        o.backward(grad_out)
        return (
            o.detach(),
            q.grad.detach(),
            k.grad.detach(),
            v.grad.detach(),
        )

    # Determinism check (bitwise identical across multiple runs).
    repeats = 10
    outs = []
    GlobalBackendManager.set_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    try:
        for _ in range(repeats):
            outs.append(_run_once())
            torch.cuda.synchronize()
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)

    o1, dq1, dk1, dv1 = outs[0]
    for i in range(1, repeats):
        o_i, dq_i, dk_i, dv_i = outs[i]
        torch.testing.assert_close(o1, o_i, rtol=0, atol=0)
        torch.testing.assert_close(dq1, dq_i, rtol=0, atol=0)
        torch.testing.assert_close(dk1, dk_i, rtol=0, atol=0)
        torch.testing.assert_close(dv1, dv_i, rtol=0, atol=0)

    # Correctness check (close to reference)
    out_snr = compute_snr(o_ref, o1)
    query_grad_snr = compute_snr(q_ref.grad, dq1)
    key_grad_snr = compute_snr(k_ref.grad, dk1)
    value_grad_snr = compute_snr(v_ref.grad, dv1)
    print(
        f"deterministic: out={out_snr:.2f}, dq={query_grad_snr:.2f}, dk={key_grad_snr:.2f}, dv={value_grad_snr:.2f}"
    )
    assert out_snr > 40, f"out_snr too low: {out_snr}"
    assert query_grad_snr > 40, f"query_grad_snr too low: {query_grad_snr}"
    assert key_grad_snr > 40, f"key_grad_snr too low: {key_grad_snr}"
    assert value_grad_snr > 40, f"value_grad_snr too low: {value_grad_snr}"


@pytest.mark.parametrize("batch", [4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("config", test_cases)
@pytest.mark.parametrize("causal", [True, False])
def test_attention_fp8(batch, dtype, config, causal):
    device = "cuda"
    seqlen_q, seqlen_kv, num_head_q, num_head_kv, head_dim_qk, head_dim_v = (
        config.seqlen_q,
        config.seqlen_kv,
        config.num_head_q,
        config.num_head_kv,
        config.head_dim_qk,
        config.head_dim_v,
    )

    print(
        f"\nDType={dtype}, B={batch}, SeqQ={seqlen_q}, SeqKV={seqlen_kv}, NHQ={num_head_q}, NHKV={num_head_kv}, HDQK={head_dim_qk}, HDV={head_dim_v}, Causal={causal}"
    )

    q_layout = (batch, seqlen_q, num_head_q, head_dim_qk)
    k_layout = (batch, seqlen_kv, num_head_kv, head_dim_qk)
    v_layout = (batch, seqlen_kv, num_head_kv, head_dim_v)
    o_layout = (batch, seqlen_q, num_head_q, head_dim_v)

    query = torch.randn(q_layout, device=device, dtype=dtype, requires_grad=True)
    key = torch.randn(k_layout, device=device, dtype=dtype, requires_grad=True)
    value = torch.randn(v_layout, device=device, dtype=dtype, requires_grad=True)
    grad_out = torch.randn(o_layout, device=device, dtype=dtype)
    query_ref = query.clone().detach().requires_grad_()
    key_ref = key.clone().detach().requires_grad_()
    value_ref = value.clone().detach().requires_grad_()

    sm_scale = query.shape[-1] ** (-0.5)
    o_ref = attention_vanilla_forward_pytorch_ref_impl(query_ref, key_ref, value_ref, sm_scale, causal)
    o_ref.backward(grad_out)
    o = flash_attn_fp8_func(
        query,
        key,
        value,
        dropout_p=0.0,
        softmax_scale=sm_scale,
        causal=causal,
        window_size=(-1, -1),
        bias=None,
        alibi_slopes=None,
        deterministic=False,
        return_lse=False,
        return_attn_probs=False,
    )
    o.backward(grad_out)
    torch.cuda.synchronize()

    out_snr = compute_snr(o_ref, o)
    query_grad_snr = compute_snr(query_ref.grad, query.grad)
    key_grad_snr = compute_snr(key_ref.grad, key.grad)
    value_grad_snr = compute_snr(value_ref.grad, value.grad)
    print(f"{out_snr:.2f}", f"{query_grad_snr:.2f}", f"{key_grad_snr:.2f}", f"{value_grad_snr:.2f}")
    assert out_snr > 20, "out_snr too low"
    assert query_grad_snr > 20, "query_grad_snr too low"
    assert key_grad_snr > 20, "key_grad_snr too low"
    assert value_grad_snr > 20, "value_grad_snr too low"


@pytest.mark.parametrize("qkv_format", ["bshd", "sbhd", "bhsd"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("return_lse", [False, True])
def test_attention_fp8_strided_layout(qkv_format, causal, return_lse):
    device = "cuda"
    torch.manual_seed(1234)
    batch, seqlen, num_head_q, num_head_kv, head_dim = 2, 1024, 16, 4, 128

    def make(num_head):
        # Logical [b, s, h, d] with qkv_format storage, as callers such as Megatron pass sbhd views.
        if qkv_format == "sbhd":
            t = torch.randn(seqlen, batch, num_head, head_dim, device=device).transpose(0, 1)
        elif qkv_format == "bhsd":
            t = torch.randn(batch, num_head, seqlen, head_dim, device=device).transpose(1, 2)
        else:
            t = torch.randn(batch, seqlen, num_head, head_dim, device=device)
        return t.to(torch.bfloat16).requires_grad_()

    query, key, value = make(num_head_q), make(num_head_kv), make(num_head_kv)
    grad_out = torch.randn(batch, seqlen, num_head_q, head_dim, device=device, dtype=torch.bfloat16)
    query_ref, key_ref, value_ref = (t.detach().contiguous().requires_grad_() for t in (query, key, value))

    sm_scale = head_dim ** (-0.5)
    o_ref = attention_vanilla_forward_pytorch_ref_impl(query_ref, key_ref, value_ref, sm_scale, causal)
    o_ref.backward(grad_out)
    o = flash_attn_fp8_func(query, key, value, softmax_scale=sm_scale, causal=causal, return_lse=return_lse)
    if return_lse:
        o, lse = o
        assert lse.dtype == torch.float32 and lse.shape[:2] == (batch, num_head_q)
    o.backward(grad_out)
    torch.cuda.synchronize()

    assert o.shape == o_ref.shape
    assert _infer_qkv_format(o, o, o) == qkv_format
    assert compute_snr(o_ref, o) > 20, "out_snr too low"
    assert compute_snr(query_ref.grad, query.grad) > 20, "query_grad_snr too low"
    assert compute_snr(key_ref.grad, key.grad) > 20, "key_grad_snr too low"
    assert compute_snr(value_ref.grad, value.grad) > 20, "value_grad_snr too low"


@pytest.mark.parametrize("batch", [4])
@pytest.mark.parametrize("config", test_cases)
@pytest.mark.parametrize("causal", [True, False])
def test_attention_fp8_with_sparse_do(batch, config, causal):
    # regression test for https://ontrack-internal.amd.com/browse/SWDEV-548136
    device = "cuda"
    torch.manual_seed(1234)

    dtype = torch.bfloat16
    seqlen_q, seqlen_kv, num_head_q, num_head_kv, head_dim_qk, head_dim_v = (
        config.seqlen_q,
        config.seqlen_kv,
        config.num_head_q,
        config.num_head_kv,
        config.head_dim_qk,
        config.head_dim_v,
    )
    q_shape = (batch, seqlen_q, num_head_q, head_dim_qk)
    k_shape = (batch, seqlen_kv, num_head_kv, head_dim_qk)
    v_shape = (batch, seqlen_kv, num_head_kv, head_dim_v)
    do_shape = (batch, seqlen_q, num_head_q, head_dim_v)

    do = torch.randn(do_shape, device=device, dtype=dtype) * 1e-3
    do_mask_0 = (torch.randn(do_shape[:-2], device=device, dtype=dtype) > 0.9).unsqueeze(-1).unsqueeze(-1)
    do_mask_1 = (torch.randn(do_shape[:-1], device=device, dtype=dtype) > 0.9).unsqueeze(-1)
    do = do * do_mask_0 * do_mask_1

    q = torch.randn(q_shape, device=device, dtype=dtype)
    k = torch.randn(k_shape, device=device, dtype=dtype)
    v = torch.randn(v_shape, device=device, dtype=dtype)

    sm_scale = q.shape[-1] ** -0.5

    q_fp8, q_descale = block_scaling_node(q, True)
    k_fp8, k_descale = block_scaling_node(k, True)
    v_fp8, v_descale = block_scaling_node(v, True)

    o, softmax_lse, _ = attention_triton_forward_impl(
        q_fp8,
        k_fp8,
        v_fp8,
        F8_FWD_MAX,
        q_descale,
        k_descale,
        v_descale,
        0,
        sm_scale,
        causal,
        -1,
        -1,
        None,
        None,
        False,
        True,
    )

    dq, dk, dv = attention_triton_backward_impl(
        do,
        q,
        k,
        v,
        o,
        torch.scalar_tensor(1.0, device=device),
        torch.scalar_tensor(1.0, device=device),
        torch.scalar_tensor(1.0, device=device),
        1.0,
        softmax_lse,
        None,
        None,
        None,
        None,
        None,
        q_fp8.shape[1],
        k_fp8.shape[1],
        sm_scale,
        causal,
        -1,
        -1,
        None,
        False,
    )

    dq_fp8, dk_fp8, dv_fp8 = attention_triton_backward_impl(
        do,
        q_fp8,
        k_fp8,
        v_fp8,
        o,
        q_descale,
        k_descale,
        v_descale,
        F8_FWD_MAX,
        softmax_lse,
        None,
        None,
        None,
        None,
        None,
        q_fp8.shape[1],
        k_fp8.shape[1],
        sm_scale,
        causal,
        -1,
        -1,
        None,
        True,
    )

    dq_snr = compute_snr(dq, dq_fp8)
    dk_snr = compute_snr(dk, dk_fp8)
    dv_snr = compute_snr(dv, dv_fp8)
    print(f"dq_snr: {dq_snr}, dk_snr: {dk_snr}, dv_snr: {dv_snr}")
    assert dq_snr > 15, "query_grad_snr too low"
    assert dk_snr > 15, "key_grad_snr too low"
    assert dv_snr > 15, "value_grad_snr too low"


@pytest.mark.skipif(not (torch.cuda.is_available() and is_gfx950()), reason="FlyDSL attention is gfx950-only")
# Hq*D of 5*128 and 6*64 is 128 mod 256: one row of it only tiles a 16-thread reduce work-group.
@pytest.mark.parametrize(
    "head_dim,num_head_q,num_head_kv", [(64, 8, 1), (128, 8, 1), (64, 6, 6), (128, 5, 5)]
)
# The dQ reduce folds q rows in pairs sharing one band range: an odd Sq makes a pair straddle
# two batches (B*Sq odd asserted, otherwise it read unwritten rows) and an odd causal offset
# hands the second row a band the first lacks (it lost its diagonal term). Full causal only: a
# window whose offset is off the 64-row grid is a separate, known backward issue.
@pytest.mark.parametrize(
    "batch,seqlen_q,seqlen_kv", [(1, 1001, 1001), (2, 1001, 1001), (2, 1023, 1024), (2, 1022, 1025)]
)
def test_flydsl_attention_backward_odd_rows(batch, seqlen_q, seqlen_kv, head_dim, num_head_q, num_head_kv):
    """dQ against an fp32 backward from the kernel's own O and LSE, row by row: a lost
    diagonal band costs a row 0.1-0.7 of the median row norm but the tensor only ~4 dB of SNR."""
    device = "cuda"
    torch.manual_seed(42)
    group = num_head_q // num_head_kv
    scale = head_dim ** (-0.5)
    # sbhd storage, handed to the op as its [b, s, h, d] view
    query = torch.randn((seqlen_q, batch, num_head_q, head_dim), device=device, dtype=torch.bfloat16)
    key = torch.randn((seqlen_kv, batch, num_head_kv, head_dim), device=device, dtype=torch.bfloat16)
    value = torch.randn((seqlen_kv, batch, num_head_kv, head_dim), device=device, dtype=torch.bfloat16)
    grad_out = torch.randn((seqlen_q, batch, num_head_q, head_dim), device=device, dtype=torch.bfloat16)
    query.requires_grad_()

    GlobalBackendManager.set_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        out, lse = flash_attn_func(
            query.permute(1, 0, 2, 3),
            key.permute(1, 0, 2, 3),
            value.permute(1, 0, 2, 3),
            softmax_scale=scale,
            causal=True,
            return_lse=True,
        )
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    out.backward(grad_out.permute(1, 0, 2, 3))

    # [B, H, S, D]; bottom-right causal: row i sees keys j <= i + (Skv - Sq).
    qh = query.detach().float().permute(1, 2, 0, 3)
    kh = key.float().permute(1, 2, 0, 3).repeat_interleave(group, 1)
    vh = value.float().permute(1, 2, 0, 3).repeat_interleave(group, 1)
    oh = out.detach().float().permute(0, 2, 1, 3)
    doh = grad_out.float().permute(1, 2, 0, 3)
    i = torch.arange(seqlen_q, device=device)[:, None] + (seqlen_kv - seqlen_q)
    j = torch.arange(seqlen_kv, device=device)[None, :]
    p = torch.exp(qh @ kh.transpose(-1, -2) * scale - lse.float()[..., None]).masked_fill(j > i, 0.0)
    ds = p * (doh @ vh.transpose(-1, -2) - (doh * oh).sum(-1, keepdim=True))
    dq_ref = ds @ kh * scale
    dq = query.grad.float().permute(1, 2, 0, 3)

    assert torch.isfinite(dq).all(), "non-finite dq"
    # Normalised by the median row. A row seeing only a few keys has near-zero dQ and carries the
    # kernel's bf16-rounded scaled-Q floor at up to ~0.08 of that, so the bound starts at 64 keys,
    # where the fixed kernel stays under 0.035 and a lost band shows 0.12 or more.
    keys_seen = torch.arange(seqlen_q, device=device) + (seqlen_kv - seqlen_q) + 1
    row_err = (dq - dq_ref).norm(dim=-1) / dq_ref.norm(dim=-1).median()
    row_err = torch.where(keys_seen >= 64, row_err, torch.zeros_like(row_err))
    worst = tuple(int(x) for x in torch.unravel_index(row_err.argmax(), row_err.shape))
    assert row_err.max() < 6e-2, f"dq row err {row_err.max():.4g} at (b, h, q) {worst}"


def _mla_case(qkv_format, batch, seqlen, num_head, dtype=torch.bfloat16):
    """q/k [b, s, h, 192] and v [b, s, h, 128] views over storage in ``qkv_format`` order."""
    perm = {"sbhd": (1, 0, 2, 3), "bshd": (0, 1, 2, 3), "bhsd": (0, 2, 1, 3)}[qkv_format]
    dims = {"b": batch, "s": seqlen, "h": num_head}

    def make(d, requires_grad=True):
        storage = torch.randn([dims[c] for c in qkv_format[:3]] + [d], device="cuda", dtype=dtype)
        return storage.permute(*perm).requires_grad_(requires_grad)

    return make(192), make(192), make(128), make(128, requires_grad=False)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="FlyDSL MLA attention is gfx950-only"
)
# DeepSeek-V3 / Kimi-K2 MLA head dims: long enough that the persistent forward and the banded dQ
# images of the backward each run several tiles per head.
@pytest.mark.parametrize("batch,seqlen,num_head", [(1, 4096, 16), (2, 2048, 8), (1, 8192, 4)])
@pytest.mark.parametrize("qkv_format", ["sbhd", "bshd", "bhsd"])
@pytest.mark.parametrize("backend", [None, BackendType.FLYDSL])
def test_flydsl_gfx950_mla_attention(batch, seqlen, num_head, qkv_format, backend):
    _check_mla_attention(batch, seqlen, num_head, qkv_format, backend, 192 ** (-0.5))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="FlyDSL MLA attention is gfx950-only"
)
# DeepSeek-V3's YaRN scale (rotary factor 40, mscale_all_dim 1): baked into the forward.
@pytest.mark.parametrize("qkv_format", ["sbhd", "bshd"])
def test_flydsl_gfx950_mla_attention_softmax_scale(qkv_format):
    mscale = 0.1 * math.log(40.0) + 1.0
    _check_mla_attention(1, 4096, 16, qkv_format, BackendType.FLYDSL, mscale * mscale * 192 ** (-0.5))


def _check_mla_attention(batch, seqlen, num_head, qkv_format, backend, scale):
    torch.manual_seed(42)
    q, k, v, dout = _mla_case(qkv_format, batch, seqlen, num_head)
    # Unpinned, these shapes resolve to FlyDSL, not to aiter.
    assert (
        resolve_flash_attn_backend(
            varlen=False, user_backend=None, q=q, k=k, v=v, causal=True, qkv_format=_infer_qkv_format(q, k, v)
        )
        == BackendType.FLYDSL
    )

    GlobalBackendManager.set_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    try:
        out, lse = flash_attn_func(q, k, v, softmax_scale=scale, causal=True, return_lse=True)
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    out.backward(dout)

    q_ref, k_ref, v_ref = (t.detach().clone().requires_grad_() for t in (q, k, v))
    o_ref = attention_vanilla_forward_pytorch_ref_impl(q_ref, k_ref, v_ref, scale, True, "bshd")
    o_ref.backward(dout)
    # [B, H, S] natural-log LSE, as the aiter path returns it.
    s = torch.einsum("bqhd,bkhd->bhqk", q.detach().float(), k.detach().float()) * scale
    s = s.masked_fill(torch.ones(seqlen, seqlen, device="cuda", dtype=torch.bool).triu(1), float("-inf"))
    lse_ref = torch.logsumexp(s, dim=-1)

    snrs = {
        "out": compute_snr(o_ref, out),
        "lse": compute_snr(lse_ref, lse),
        "dq": compute_snr(q_ref.grad, q.grad),
        "dk": compute_snr(k_ref.grad, k.grad),
        "dv": compute_snr(v_ref.grad, v.grad),
    }
    print(", ".join(f"{n}={x:.2f}" for n, x in snrs.items()))
    for name, snr in snrs.items():
        assert snr > 40, f"{name} snr too low: {snr:.2f}"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="FlyDSL MLA attention is gfx950-only"
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"causal": False},
        {"seqlen": 1000},
        {"deterministic": True},
        {"window_size": (128, 0)},
        {"dtype": torch.float16},
        # Past the forward's persistent job packing.
        {"batch": 129, "seqlen": 256},
    ],
)
def test_flydsl_gfx950_mla_refuses_what_the_kernels_lack(kwargs):
    kwargs = dict(kwargs)
    seqlen = kwargs.pop("seqlen", 1024)
    batch = kwargs.pop("batch", 1)
    q, k, v, _ = _mla_case("sbhd", batch, seqlen, 2, dtype=kwargs.pop("dtype", torch.bfloat16))
    call = {"causal": True, **kwargs}
    assert not attention_impl.DenseAttnFwdFlydslBackend.can_handle(q=q, k=k, v=v, qkv_format="sbhd", **call)
    with pytest.raises(ValueError, match="cannot handle the given inputs"):
        resolve_flash_attn_backend(
            varlen=False, user_backend=BackendType.FLYDSL, q=q, k=k, v=v, qkv_format="sbhd", **call
        )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="FlyDSL MLA attention is gfx950-only"
)
def test_flydsl_gfx950_mla_deterministic_misses_the_tune_cache(monkeypatch):
    """A FlyDSL winner tuned without ``deterministic`` is not replayed for a deterministic call."""
    torch.manual_seed(42)
    q, k, v, dout = _mla_case("bshd", 1, 1024, 2)
    flydsl = attention_impl.DenseAttnFwdFlydslBackend
    cache = attention_impl.FlashAttnDenseDispatcher._cache
    GlobalBackendManager.reset()
    GlobalBackendManager.set_auto_tune(True)
    try:
        flash_attn_func(q, k, v, causal=True).backward(dout)
        assert len(cache) == 1, "forward was not auto-tuned"
        # Whichever backend won, make the warm entry the one deterministic runs cannot take.
        for key in list(cache._cache):
            cache.put(key, flydsl)
        flydsl_calls = []
        execute = flydsl.execute
        monkeypatch.setattr(
            flydsl, "execute", staticmethod(lambda **kw: flydsl_calls.append(1) or execute(**kw))
        )
        flash_attn_func(q, k, v, causal=True, deterministic=True).backward(dout)
        assert not flydsl_calls, "the deterministic call reused the non-deterministic FlyDSL entry"
    finally:
        GlobalBackendManager.reset()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="FlyDSL MLA attention is gfx950-only"
)
@pytest.mark.parametrize("qkv_format", ["sbhd", "bshd"])
def test_flydsl_gfx950_mla_attention_compile_fullgraph(qkv_format):
    torch.manual_seed(42)
    q, k, v, dout = _mla_case(qkv_format, 2, 1024, 4)

    out_eager = flash_attn_func(q, k, v, causal=True)
    grads_eager = torch.autograd.grad(out_eager, (q, k, v), dout)

    torch._dynamo.reset()

    @torch.compile(fullgraph=True)
    def fn(q, k, v):
        return flash_attn_func(q, k, v, causal=True)

    out = fn(q, k, v)
    grads = torch.autograd.grad(out, (q, k, v), dout)

    assert out.shape == out_eager.shape and out.stride() == out_eager.stride()
    torch.testing.assert_close(out, out_eager, rtol=0, atol=0)
    for name, g, g_eager in zip(("dq", "dk", "dv"), grads, grads_eager):
        assert g.shape == g_eager.shape, name
        # dQ sums bf16 atomics, whose order varies run to run: two eager runs already differ by
        # 59-62 dB (dQ vs an fp32 reference is ~46 dB), so dQ gets the looser bound.
        bound = 50 if name == "dq" else 60
        assert compute_snr(g_eager, g) > bound, f"{name} compiled vs eager snr {compute_snr(g_eager, g):.2f}"


@pytest.mark.parametrize("qkv_format", ["bshd", "sbhd", "bhsd"])
def test_attention_fake_kernel_strides(qkv_format):
    """Verify that torch.compile sees correct output strides for every qkv_format.

    The fake (meta) kernel must produce output tensors whose strides match the
    eager kernel so that torch.compile's shape/stride propagation is correct.
    """
    device = "cuda"
    dtype = torch.bfloat16
    batch, seq_q, seq_kv, num_heads, head_dim = 2, 32, 32, 4, 64

    if qkv_format == "sbhd":
        q = torch.randn(seq_q, batch, num_heads, head_dim, device=device, dtype=dtype).permute(1, 0, 2, 3)
        k = torch.randn(seq_kv, batch, num_heads, head_dim, device=device, dtype=dtype).permute(1, 0, 2, 3)
        v = torch.randn(seq_kv, batch, num_heads, head_dim, device=device, dtype=dtype).permute(1, 0, 2, 3)
    elif qkv_format == "bhsd":
        q = torch.randn(batch, num_heads, seq_q, head_dim, device=device, dtype=dtype).transpose(1, 2)
        k = torch.randn(batch, num_heads, seq_kv, head_dim, device=device, dtype=dtype).transpose(1, 2)
        v = torch.randn(batch, num_heads, seq_kv, head_dim, device=device, dtype=dtype).transpose(1, 2)
    else:
        q = torch.randn(batch, seq_q, num_heads, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, seq_kv, num_heads, head_dim, device=device, dtype=dtype)
        v = torch.randn(batch, seq_kv, num_heads, head_dim, device=device, dtype=dtype)

    out_eager = flash_attn_func(q, k, v, causal=True)
    eager_strides = out_eager.stride()

    torch._dynamo.reset()

    @torch.compile(fullgraph=True)
    def fn(q, k, v):
        return flash_attn_func(q, k, v, causal=True)

    out_compiled = fn(q, k, v)

    assert out_compiled.stride() == eager_strides, (
        f"Stride mismatch for qkv_format={qkv_format}: "
        f"compiled={out_compiled.stride()}, eager={eager_strides}"
    )
    assert out_compiled.shape == out_eager.shape


# ============================================================================
# DeepSeek-V4 single-latent sparse-MLA attention (flydsl, gfx950/MI355X and gfx1250/MI455X).
# ============================================================================

# Fixed dims: kv_lora_rank (single latent, K == V) + rope pad; SWA local window.
SPARSE_MLA_ROPE_DIM = 64
SPARSE_MLA_HEAD_DIM = 512
SPARSE_MLA_SWA_WINDOW = 128
# (variant -> num_heads, index-topk cap). cr spans pure-SWA / random-pool / deterministic-pool (HCA).
SPARSE_MLA_VARIANTS = {"flash": (64, 512), "pro": (128, 1024)}


def _sparse_mla_topk(variant, cr, seqlen):
    if cr == 0:
        return 0, 0, SPARSE_MLA_SWA_WINDOW
    if cr == 4:
        pool = max(seqlen // 4, 1)
        topk_pool = min(SPARSE_MLA_VARIANTS[variant][1], pool)
        return pool, topk_pool, SPARSE_MLA_SWA_WINDOW + topk_pool
    pool = max(seqlen // cr, 1)
    return pool, 0, SPARSE_MLA_SWA_WINDOW + pool


def _build_sparse_mla(cr, num_heads, seqlen, pool, topk_pool, seed=0):
    """DSV4 sparse-MLA inputs: single-latent kv, per-token top-k (SWA band + optional pool),
    zero-padded rope cols, random sink / grad_out."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev, dt, d, w = "cuda", torch.bfloat16, SPARSE_MLA_HEAD_DIM, SPARSE_MLA_SWA_WINDOW
    latent = torch.randn(seqlen, d, generator=gen, device=dev, dtype=dt)
    q = torch.randn(seqlen, num_heads, d, generator=gen, device=dev, dtype=dt)
    q = torch.cat([q, torch.zeros(seqlen, num_heads, SPARSE_MLA_ROPE_DIM, device=dev, dtype=dt)], -1)
    sink = torch.randn(num_heads, generator=gen, device=dev, dtype=torch.float32) * 0.1
    grad_out = torch.randn(seqlen, num_heads, d, generator=gen, device=dev, dtype=dt)

    tok = torch.arange(seqlen, device=dev).view(seqlen, 1)
    win = tok - w + 1 + torch.arange(w, device=dev).view(1, w)
    win = torch.where(win >= 0, win, torch.full_like(win, -1))
    if cr == 0:
        kv = latent.unsqueeze(1)
        topk = win
    else:
        p = torch.randn(pool, d, generator=gen, device=dev, dtype=dt)
        kv = torch.cat([latent, p], 0).unsqueeze(1)
        if cr == 4:
            pool_topk = seqlen + torch.randint(0, pool, (seqlen, topk_pool), generator=gen, device=dev)
        else:
            ps = torch.arange(pool, device=dev).view(1, pool)
            pool_topk = torch.where(
                ((ps + 1) * cr - 1) <= tok, seqlen + ps, torch.full_like(ps.expand(seqlen, pool), -1)
            )
        topk = torch.cat([win, pool_topk], 1)
    pad = ((topk.shape[1] + 63) // 64) * 64 - topk.shape[1]
    if pad > 0:
        topk = torch.cat([topk, torch.full((seqlen, pad), -1, device=dev, dtype=topk.dtype)], 1)
    kv = torch.cat([kv, torch.zeros(kv.shape[0], 1, SPARSE_MLA_ROPE_DIM, device=dev, dtype=dt)], -1)
    return q.contiguous(), kv.contiguous(), topk.to(torch.int32).contiguous(), sink, grad_out


@pytest.mark.gfx1250  # every backend it can pick runs there (primus_turbo/flydsl/attention/gfx1250_sparse_mla)
@pytest.mark.skipif(
    not (torch.cuda.is_available() and (is_gfx950() or is_gfx1250())),
    reason="sparse-MLA (flydsl) is gfx950 / gfx1250 only",
)
@pytest.mark.parametrize("seqlen", [512, 1024, 2048])
@pytest.mark.parametrize("variant", ["flash", "pro"])
@pytest.mark.parametrize("cr", [0, 4, 128])
@pytest.mark.parametrize("backend", [None, BackendType.FLYDSL, BackendType.TRITON])
@pytest.mark.parametrize("auto_tune", [False, True])
def test_sparse_mla_op(variant, cr, seqlen, backend, auto_tune):
    """Public multi-backend training op ``sparse_mla_func``, against the triton kernels called
    directly as oracle. Covers the pure-SWA (cr=0), random-pool (cr=4) and
    deterministic-pool/HCA (cr=128) paths; seqlen=512 also exercises the cr=4 small-seq
    dkv-dispatch guard."""
    # Skip redundant test: auto_tune is ignored when backend is explicitly specified
    if backend is not None and auto_tune:
        pytest.skip("auto_tune is ignored when backend is explicitly specified")

    d = SPARSE_MLA_HEAD_DIM
    num_heads = SPARSE_MLA_VARIANTS[variant][0]
    pool, topk_pool, _ = _sparse_mla_topk(variant, cr, seqlen)
    scale = 1.0 / math.sqrt(d)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla(cr, num_heads, seqlen, pool, topk_pool)

    # Oracle: the triton kernels called directly, outside the op.
    out_ref, lse_ref = sparse_mla_fwd_triton(q, kv, topk_idx, attn_sink=sink, kv_lora_rank=d, scale=scale)
    dq_ref, dkv_ref, dsink_ref = sparse_mla_bwd_triton(
        q, kv, out_ref, grad_out, topk_idx, lse_ref, attn_sink=sink, kv_lora_rank=d, scale=scale
    )
    # Pinned TRITON is the oracle's own kernels; FLYDSL is a separate bf16 implementation.
    snr_floor = 60.0 if backend == BackendType.TRITON else 40.0

    GlobalBackendManager.set_sparse_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    GlobalBackendManager.set_auto_tune(auto_tune)

    def _run_op():
        qg = q.clone().requires_grad_(True)
        kvg = kv.clone().requires_grad_(True)
        sg = sink.clone().requires_grad_(True)
        o = sparse_mla_func(qg, kvg, topk_idx, attn_sink=sg, kv_lora_rank=d, scale=scale)
        o.backward(grad_out)
        return o, qg.grad, kvg.grad, sg.grad

    try:
        out, dq, dkv, dsink = _run_op()
        assert torch.isfinite(out).all(), "op forward produced non-finite values"
        assert compute_snr(out_ref, out) > snr_floor, f"op fwd SNR <= {snr_floor}"
        assert compute_snr(dq_ref, dq) > snr_floor, f"op dq SNR <= {snr_floor}"
        assert compute_snr(dkv_ref, dkv) > snr_floor, f"op dkv SNR <= {snr_floor}"
        assert compute_snr(dsink_ref, dsink) > snr_floor, f"op dsink SNR <= {snr_floor}"

        # Determinism: one WG owns each output tile (no float atomics), so a re-run is bit-exact.
        out2, dq2, dkv2, dsink2 = _run_op()
        assert torch.equal(out, out2), "op forward is not deterministic"
        assert torch.equal(dq, dq2), "op dq is not deterministic"
        assert torch.equal(dkv, dkv2), "op dkv is not deterministic"
        assert torch.equal(dsink, dsink2), "op dsink is not deterministic"

        # Each pass owns a dispatcher, so auto-tune has to leave a winner in both tune caches.
        if auto_tune:
            assert len(SparseMlaFwdDispatcher._cache) == 1, "forward was not auto-tuned"
            assert len(SparseMlaBwdDispatcher._cache) == 1, "backward was not auto-tuned"
    finally:
        GlobalBackendManager.reset()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the 64-head forward under test belongs to the gfx950 flydsl kernels",
)
@pytest.mark.parametrize("seqlen", [2048, 8192])
def test_sparse_mla_op_packed_sequences(seqlen):
    """Two packed sequences on a window-only layer with 64 heads: a window slot that falls before
    the start of its sequence is -1, so the first tokens of the second sequence must not attend
    to the first one. The shapes are those of one sequence; only topk_indices tells them apart."""
    d = SPARSE_MLA_HEAD_DIM
    scale = 1.0 / math.sqrt(d)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla(0, 64, seqlen, 0, 0)
    seq_start = (torch.arange(seqlen, device="cuda") // (seqlen // 2) * (seqlen // 2)).view(seqlen, 1)
    topk_idx = torch.where(topk_idx >= seq_start, topk_idx, torch.full_like(topk_idx, -1))

    kw = {"attn_sink": sink, "kv_lora_rank": d, "scale": scale}
    out_ref, lse_ref = sparse_mla_fwd_triton(q, kv, topk_idx, **kw)
    refs = (out_ref,) + sparse_mla_bwd_triton(q, kv, out_ref, grad_out, topk_idx, lse_ref, **kw)

    GlobalBackendManager.set_sparse_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        qg, kvg, sg = (t.clone().requires_grad_(True) for t in (q, kv, sink))
        out = sparse_mla_func(qg, kvg, topk_idx, attn_sink=sg, kv_lora_rank=d, scale=scale)
        outs = (out,) + torch.autograd.grad(out, (qg, kvg, sg), grad_out)
        for name, ref, got in zip(("fwd", "dq", "dkv", "dsink"), refs, outs):
            assert compute_snr(ref, got) > 40.0, f"op {name} SNR <= 40 for packed sequences"
    finally:
        GlobalBackendManager.reset()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the closed-form gathers under test belong to the gfx950 flydsl kernels",
)
@pytest.mark.parametrize("variant", ["flash", "pro"])
@pytest.mark.parametrize(
    "cr, seqlen, order",
    [
        (0, 1024, "valid_first"),
        (0, 8192, "valid_first"),
        (0, 8192, "shuffled"),
        (0, 8192, "other_tokens"),
        (128, 8192, "shuffled"),
        (128, 8192, "pool_swapped"),
    ],
)
def test_sparse_mla_bwd_window_slot_order(variant, cr, seqlen, order):
    """A row of ``topk_indices`` is a set: the order of its slots has no meaning. The gfx950 closed-form
    gathers take the window and the cr=128 pool from the tensor shapes, so the backward first puts the
    window slots in the order they expect, and uses the index-driven gather for rows that are not such a
    window. ``valid_first`` is the order of the DeepSeek-V4.1 reference for the first 127 tokens."""
    from primus_turbo.flydsl.attention.sparse_mla_bwd import sparse_mla_bwd_flydsl

    d, w = SPARSE_MLA_HEAD_DIM, SPARSE_MLA_SWA_WINDOW
    num_heads = SPARSE_MLA_VARIANTS[variant][0]
    pool, topk_pool, _ = _sparse_mla_topk(variant, cr, seqlen)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla(cr, num_heads, seqlen, pool, topk_pool)
    gen = torch.Generator(device="cuda").manual_seed(1)
    win = topk_idx[:, :w]
    if order == "valid_first":
        win = torch.gather(win, 1, torch.argsort((win < 0).to(torch.int8), dim=1, stable=True))
    elif order == "shuffled":
        win = torch.gather(win, 1, torch.argsort(torch.rand(win.shape, generator=gen, device="cuda"), dim=1))
    elif order == "other_tokens":
        tok = torch.arange(seqlen, device="cuda").view(seqlen, 1)
        win = (torch.rand(win.shape, generator=gen, device="cuda") * (tok + 1)).to(torch.int32)
    topk_idx = torch.cat([win, topk_idx[:, w:]], 1).contiguous()
    if order == "pool_swapped":
        topk_idx[:, [w, w + 1]] = topk_idx[:, [w + 1, w]]

    kw = {"attn_sink": sink, "kv_lora_rank": d, "scale": 1.0 / math.sqrt(d)}
    out_ref, lse_ref = sparse_mla_fwd_triton(q, kv, topk_idx, **kw)
    refs = sparse_mla_bwd_triton(q, kv, out_ref, grad_out, topk_idx, lse_ref, **kw)
    outs = sparse_mla_bwd_flydsl(q, kv, out_ref, grad_out, topk_idx, lse_ref, **kw)
    for name, ref, got in zip(("dq", "dkv", "dsink"), refs, outs):
        assert compute_snr(ref, got) > 40.0, f"{name} SNR <= 40 with the {order} slot order"


def _sparse_mla_snr_blocked(ref, out, block_elems=1 << 26):
    """``compute_snr`` over blocks of rows: a 4 GiB operand is compared without a full-size copy."""
    ref, out = ref.reshape(ref.shape[0], -1), out.reshape(out.shape[0], -1)
    rows = max(1, block_elems // ref.shape[1])
    signal = torch.zeros((), dtype=torch.float64, device=ref.device)
    noise = torch.zeros_like(signal)
    for start in range(0, ref.shape[0], rows):
        r, o = ref[start : start + rows].double(), out[start : start + rows].double()
        signal += r.pow(2).sum()
        noise += (r - o).pow(2).sum()
    return (10 * torch.log10(signal / (noise + 1e-12))).item()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the buffers that reach 4 GiB here belong to the gfx950 flydsl kernels",
)
@pytest.mark.parametrize(
    "variant, cr, seqlen",
    [
        ("flash", 128, 16384),  # interm, 4 GiB: fused kernel, banded and pool gathers
        ("flash", 0, 58368),  # q / dq, 4.008 GiB: forward and fused kernels; interm, 7 GiB: banded gather
        ("pro", 0, 29184),  # q / dq, 4.008 GiB: forward, dQ and dKV-interm kernels
        ("pro", 4, 16384),  # dS / P, 4.5 GiB: dQ and dKV-interm kernels
        ("flash", 512, 32768),  # interm, 6 GiB, with a pool the closed-form gather cannot span: CSR gather
    ],
)
def test_sparse_mla_op_4gib_buffers(variant, cr, seqlen):
    """Pinned FLYDSL on shapes where one kernel buffer reaches 4 GiB. A buffer resource holds a
    32-bit size, so a kernel that addresses the whole tensor through one resource reads zeros or
    drops its stores there, without an error."""
    d = SPARSE_MLA_HEAD_DIM
    num_heads = SPARSE_MLA_VARIANTS[variant][0]
    pool, topk_pool, _ = _sparse_mla_topk(variant, cr, seqlen)
    scale = 1.0 / math.sqrt(d)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla(cr, num_heads, seqlen, pool, topk_pool)

    out_ref, lse_ref = sparse_mla_fwd_triton(q, kv, topk_idx, attn_sink=sink, kv_lora_rank=d, scale=scale)
    refs = (out_ref,) + sparse_mla_bwd_triton(
        q, kv, out_ref, grad_out, topk_idx, lse_ref, attn_sink=sink, kv_lora_rank=d, scale=scale
    )

    GlobalBackendManager.set_sparse_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        for t in (q, kv, sink):
            t.requires_grad_(True)
        out = sparse_mla_func(q, kv, topk_idx, attn_sink=sink, kv_lora_rank=d, scale=scale)
        outs = (out,) + torch.autograd.grad(out, (q, kv, sink), grad_out)
        for name, ref, got in zip(("fwd", "dq", "dkv", "dsink"), refs, outs):
            assert _sparse_mla_snr_blocked(ref, got) > 40.0, f"op {name} SNR <= 40 at a 4 GiB buffer"
    finally:
        GlobalBackendManager.reset()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the window gathers under test belong to the gfx950 flydsl backward",
)
@pytest.mark.parametrize("seqlen", [2048, 8192, 12288])
def test_sparse_mla_bwd_packed_sequences(seqlen):
    """Two packed sequences on a window-only layer: a window slot that falls before the start of
    its sequence is -1. The gfx950 backward takes the window from the shapes and does not read
    topk_indices in its dkv gather, so every -1 slot has to contribute zero. Called below the op,
    with the Triton forward's o / lse, because the forward of these shapes is another kernel.
    The three lengths reach the fused kernel and the two window dkv kernels."""
    from primus_turbo.flydsl.attention.sparse_mla_bwd import sparse_mla_bwd_flydsl

    d = SPARSE_MLA_HEAD_DIM
    scale = 1.0 / math.sqrt(d)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla(0, 64, seqlen, 0, 0)
    seq_start = (torch.arange(seqlen, device="cuda") // (seqlen // 2) * (seqlen // 2)).view(seqlen, 1)
    topk_idx = torch.where(topk_idx >= seq_start, topk_idx, torch.full_like(topk_idx, -1))

    kw = {"attn_sink": sink, "kv_lora_rank": d, "scale": scale}
    out_ref, lse_ref = sparse_mla_fwd_triton(q, kv, topk_idx, **kw)
    refs = sparse_mla_bwd_triton(q, kv, out_ref, grad_out, topk_idx, lse_ref, **kw)
    # The kernels' work buffers come from torch.empty: give the allocator stale memory to hand out.
    stale = torch.full((1 << 29,), float("nan"), dtype=torch.bfloat16, device="cuda")
    del stale
    runs = [sparse_mla_bwd_flydsl(q, kv, out_ref, grad_out, topk_idx, lse_ref, **kw) for _ in range(2)]
    for name, ref, got in zip(("dq", "dkv", "dsink"), refs, runs[0]):
        assert torch.isfinite(got).all(), f"{name} is not finite for packed sequences"
        assert compute_snr(ref, got) > 40.0, f"{name} SNR <= 40 for packed sequences"
    assert torch.equal(runs[0][1], runs[1][1]), "dkv differs between two runs"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the split backward under test belongs to the gfx950 flydsl kernels",
)
@pytest.mark.parametrize(
    "topk_pool, with_sink, max_slots",
    [
        (512, False, None),  # top-k 640, more than 32767 kv rows: fused kernel, int32 sort keys, no sink
        (512, True, 640 * 700),  # the same in three chunks of tokens
        (1920, True, None),  # top-k 2048 over 42048 kv rows: dQ kernel and dKV-interm kernel
    ],
)
def test_sparse_mla_op_64head_split_backward(topk_pool, with_sink, max_slots, monkeypatch):
    """Branches of the 64-head backward for top-k above 256 that the shapes of
    ``test_sparse_mla_op`` do not reach: a kv table too large for 16-bit sort keys, more than one
    chunk of tokens, the non-fused kernel pair, and a call without a sink."""
    from primus_turbo.flydsl.attention import sparse_mla_bwd_v2

    if max_slots is not None:
        monkeypatch.setattr(sparse_mla_bwd_v2, "_MAX_INTERM_SLOTS", max_slots)
    d, seqlen = SPARSE_MLA_HEAD_DIM, 2048
    scale = 1.0 / math.sqrt(d)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla(4, 64, seqlen, 40000, topk_pool)
    sink = sink if with_sink else None

    kw = {"attn_sink": sink, "kv_lora_rank": d, "scale": scale}
    out_ref, lse_ref = sparse_mla_fwd_triton(q, kv, topk_idx, **kw)
    refs = (out_ref,) + sparse_mla_bwd_triton(q, kv, out_ref, grad_out, topk_idx, lse_ref, **kw)[:2]

    GlobalBackendManager.set_sparse_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        qg, kvg = q.clone().requires_grad_(True), kv.clone().requires_grad_(True)
        out = sparse_mla_func(qg, kvg, topk_idx, **kw)
        outs = (out,) + torch.autograd.grad(out, (qg, kvg), grad_out)
        for name, ref, got in zip(("fwd", "dq", "dkv"), refs, outs):
            assert compute_snr(ref, got) > 40.0, f"op {name} SNR <= 40"
    finally:
        GlobalBackendManager.reset()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the kv size limit belongs to the gfx950 flydsl kernels",
)
def test_sparse_mla_op_kv_of_4gib():
    """A kv of 4 GiB is outside the gfx950 flydsl kernels, which gather its rows through one
    buffer resource: the op takes TRITON for it, and a pinned FLYDSL refuses it."""
    d, d_qk, num_heads, tokens, topk = (
        SPARSE_MLA_HEAD_DIM,
        SPARSE_MLA_HEAD_DIM + SPARSE_MLA_ROPE_DIM,
        64,
        1024,
        128,
    )
    num_kv = (1 << 32) // (d_qk * 2) + 1
    scale = 1.0 / math.sqrt(d)
    gen = torch.Generator(device="cuda").manual_seed(0)
    q = torch.zeros(tokens, num_heads, d_qk, device="cuda", dtype=torch.bfloat16)
    q[..., :d] = torch.randn(tokens, num_heads, d, generator=gen, device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros(num_kv, 1, d_qk, device="cuda", dtype=torch.bfloat16)
    for start in range(0, num_kv, 1 << 18):
        rows = min(1 << 18, num_kv - start)
        kv[start : start + rows, 0, :d] = torch.randn(
            rows, d, generator=gen, device="cuda", dtype=torch.bfloat16
        )
    # Rows on both sides of the 4 GiB offset.
    topk_idx = torch.randint(0, num_kv, (tokens, topk), generator=gen, device="cuda").to(torch.int32)
    grad_out = torch.randn(tokens, num_heads, d, generator=gen, device="cuda", dtype=torch.bfloat16)

    out_ref, lse_ref = sparse_mla_fwd_triton(q, kv, topk_idx, kv_lora_rank=d, scale=scale)
    refs = (out_ref,) + sparse_mla_bwd_triton(
        q, kv, out_ref, grad_out, topk_idx, lse_ref, kv_lora_rank=d, scale=scale
    )[:2]

    q.requires_grad_(True)
    kv.requires_grad_(True)
    out = sparse_mla_func(q, kv, topk_idx, kv_lora_rank=d, scale=scale)
    outs = (out,) + torch.autograd.grad(out, (q, kv), grad_out)
    for name, ref, got in zip(("fwd", "dq", "dkv"), refs, outs):
        assert _sparse_mla_snr_blocked(ref, got) > 60.0, f"op {name} SNR <= 60 with a 4 GiB kv"

    GlobalBackendManager.set_sparse_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        with pytest.raises(ValueError, match="cannot handle the given inputs"):
            sparse_mla_func(q, kv, topk_idx, kv_lora_rank=d, scale=scale)
    finally:
        GlobalBackendManager.reset()


def _build_sparse_mla_rope(layout, seqlen, with_sink, seed=0, pool=None):
    """``has_rope`` inputs, 64 heads, values in all 576 columns of q and kv.
    ``topk``: up to 2048 distinct tokens at or before the token, ascending, then -1 (GLM-5.3).
    ``mixed``: the 128-token window and up to 512 rows of a second pool, slots shuffled, -1 anywhere.
    ``pool`` sets the size of that pool (default seqlen // 2, causal); every token then picks among all of it."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev, dt, w = "cuda", torch.bfloat16, SPARSE_MLA_SWA_WINDOW
    d_qk = SPARSE_MLA_HEAD_DIM + SPARSE_MLA_ROPE_DIM
    tok = torch.arange(seqlen, device=dev).view(seqlen, 1)

    def picks(visible, n_cols, n_pick):  # per row: distinct columns below visible[row], ascending, then -1
        cols = torch.arange(n_cols, device=dev).view(1, n_cols)
        score = torch.rand(seqlen, n_cols, generator=gen, device=dev).masked_fill(cols >= visible, -math.inf)
        val, pick = score.topk(n_pick, dim=1)
        pick = torch.where(torch.isneginf(val), torch.full_like(pick, n_cols), pick).sort(dim=1).values
        return torch.where(pick >= n_cols, torch.full_like(pick, -1), pick)

    if layout == "topk":
        num_kv = seqlen
        topk = picks(tok + 1, seqlen, min(2048, seqlen))
    else:
        visible = (tok + 1) // 2 if pool is None else torch.full_like(tok, pool)
        pool = seqlen // 2 if pool is None else pool
        num_kv = seqlen + pool
        win = tok - w + 1 + torch.arange(w, device=dev).view(1, w)
        win = torch.where(win >= 0, win, torch.full_like(win, -1))
        pool_topk = picks(visible, pool, min(512, pool))
        topk = torch.cat([win, torch.where(pool_topk >= 0, pool_topk + seqlen, pool_topk)], 1)
        topk = topk.gather(1, torch.rand(topk.shape, generator=gen, device=dev).argsort(dim=1))
    pad = -topk.shape[1] % 64
    if pad:
        topk = torch.cat([topk, torch.full((seqlen, pad), -1, device=dev, dtype=topk.dtype)], 1)
    q = torch.randn(seqlen, 64, d_qk, generator=gen, device=dev, dtype=dt)
    kv = torch.randn(num_kv, 1, d_qk, generator=gen, device=dev, dtype=dt)
    sink = torch.randn(64, generator=gen, device=dev, dtype=torch.float32) * 0.1 if with_sink else None
    grad_out = torch.randn(seqlen, 64, SPARSE_MLA_HEAD_DIM, generator=gen, device=dev, dtype=dt)
    return q, kv, topk.to(torch.int32).contiguous(), sink, grad_out


def _sparse_mla_rope_reference(q, kv, topk_idx, sink, grad_out, scale, chunk=64):
    """fp32 autograd oracle of the ``has_rope`` form: the score over all 576 columns, the value
    over the 512 latent columns. Returns o, dq, dkv and dsink (None without a sink)."""
    kv_leaf = kv.reshape(kv.shape[0], -1).float().requires_grad_()
    sink_leaf = None if sink is None else sink.clone().requires_grad_()
    leaves = (kv_leaf,) if sink is None else (kv_leaf, sink_leaf)
    outs, dqs = [], []
    dkv = torch.zeros_like(kv_leaf)
    dsink = None if sink is None else torch.zeros_like(sink)
    for s in range(0, q.shape[0], chunk):
        idx = topk_idx[s : s + chunk].long()
        qc = q[s : s + chunk].float().requires_grad_()
        sel = kv_leaf[idx.clamp(min=0)]
        score = torch.einsum("chd,ckd->chk", qc, sel) * scale
        score = score.masked_fill((idx < 0)[:, None, :], -math.inf)
        terms = (
            score if sink is None else torch.cat([score, sink_leaf.expand(qc.shape[0], -1)[..., None]], -1)
        )
        prob = torch.exp(score - torch.logsumexp(terms, dim=-1, keepdim=True))
        o = torch.einsum("chk,ckd->chd", prob, sel[..., :SPARSE_MLA_HEAD_DIM])
        grads = torch.autograd.grad((o * grad_out[s : s + chunk].float()).sum(), (qc, *leaves))
        outs.append(o.detach())
        dqs.append(grads[0])
        dkv += grads[1]
        if sink is not None:
            dsink += grads[2]
    return torch.cat(outs), torch.cat(dqs), dkv.reshape(kv.shape), dsink


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the has_rope form has flydsl kernels on gfx950 only",
)
@pytest.mark.parametrize("seqlen", [1024, 2048])
@pytest.mark.parametrize("layout", ["topk", "mixed"])
@pytest.mark.parametrize("with_sink", [False, True])
@pytest.mark.parametrize("backend", [None, BackendType.FLYDSL])
def test_sparse_mla_op_rope(layout, seqlen, with_sink, backend):
    """``has_rope=True`` (DeepSeek-V3.2 / GLM-5.3 form): the rope columns of q and kv take part in
    the score. Against an fp32 autograd oracle, because the Triton backward has no rope path on
    gfx950. The ``mixed`` layout has its slots in random order and more kv rows than tokens."""
    d = SPARSE_MLA_HEAD_DIM
    scale = 1.0 / math.sqrt(d + SPARSE_MLA_ROPE_DIM)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla_rope(layout, seqlen, with_sink)
    refs = _sparse_mla_rope_reference(q, kv, topk_idx, sink, grad_out, scale)

    GlobalBackendManager.set_sparse_attn_backend(backend, PrecisionType.BF16_FP16_FP32)

    def _run_op():
        qg, kvg = q.clone().requires_grad_(True), kv.clone().requires_grad_(True)
        sg = None if sink is None else sink.clone().requires_grad_(True)
        o = sparse_mla_func(qg, kvg, topk_idx, attn_sink=sg, kv_lora_rank=d, scale=scale, has_rope=True)
        o.backward(grad_out)
        return o, qg.grad, kvg.grad, None if sg is None else sg.grad

    try:
        outs = _run_op()
        for name, ref, got in zip(("fwd", "dq", "dkv", "dsink"), refs, outs):
            if ref is None:
                assert got is None, f"op {name} without a sink"
                continue
            assert torch.isfinite(got).all(), f"op {name} produced non-finite values"
            assert compute_snr(ref, got) > 40.0, f"op {name} SNR <= 40 with has_rope"
        # The rope columns carry a gradient in this form.
        assert outs[1][..., d:].abs().max() > 0 and outs[2][..., d:].abs().max() > 0

        # Without has_rope the same inputs give another result: the tail is not read.
        o_plain = sparse_mla_func(q, kv, topk_idx, attn_sink=sink, kv_lora_rank=d, scale=scale)
        assert compute_snr(refs[0], o_plain) < 30.0, "has_rope=False read the rope columns"
    finally:
        GlobalBackendManager.reset()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the has_rope form has flydsl kernels on gfx950 only",
)
@pytest.mark.parametrize(
    "layout, seqlen, pool, scratch_mb",
    [
        ("mixed", 1024, 60000, None),  # 61024 kv rows: 16-bit sort keys with a bias
        ("mixed", 1024, 64512, None),  # 65536 kv rows: the 16-bit keys wrap to zero
        ("mixed", 1024, 70000, None),  # 71024 kv rows: 32-bit sort keys
        ("mixed", 1024, 70000, 256),  # the same in four chunks of tokens
        ("topk", 2048, None, 1024),  # top-k 2048 in six chunks of tokens
    ],
)
def test_sparse_mla_op_rope_kv_rows_and_chunks(layout, seqlen, pool, scratch_mb, monkeypatch):
    """``has_rope=True`` backward: its gather takes one of three kernels by the number of kv rows,
    and it runs the tokens in chunks when the per-slot scratch is over
    PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB. The shapes of ``test_sparse_mla_op_rope`` reach
    neither."""
    if scratch_mb is not None:
        monkeypatch.setenv("PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB", str(scratch_mb))
        envs.reset_cache("PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB")
    d = SPARSE_MLA_HEAD_DIM
    scale = 1.0 / math.sqrt(d + SPARSE_MLA_ROPE_DIM)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla_rope(layout, seqlen, True, pool=pool)
    refs = _sparse_mla_rope_reference(q, kv, topk_idx, sink, grad_out, scale)

    GlobalBackendManager.set_sparse_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        qg, kvg, sg = (t.clone().requires_grad_(True) for t in (q, kv, sink))
        o = sparse_mla_func(qg, kvg, topk_idx, attn_sink=sg, kv_lora_rank=d, scale=scale, has_rope=True)
        outs = (o,) + torch.autograd.grad(o, (qg, kvg, sg), grad_out)
        for name, ref, got in zip(("fwd", "dq", "dkv", "dsink"), refs, outs):
            assert torch.isfinite(got).all(), f"op {name} produced non-finite values"
            assert compute_snr(ref, got) > 40.0, f"op {name} SNR <= 40 with has_rope"
    finally:
        GlobalBackendManager.reset()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="checks which gfx950 backends take the has_rope form",
)
def test_sparse_mla_op_rope_triton_is_forward_only():
    """Pinned TRITON takes ``has_rope`` in the forward only. A call that needs a gradient is
    refused at the forward, before any kernel runs, instead of failing later in autograd."""
    d = SPARSE_MLA_HEAD_DIM
    scale = 1.0 / math.sqrt(d + SPARSE_MLA_ROPE_DIM)
    q, kv, topk_idx, sink, grad_out = _build_sparse_mla_rope("topk", 1024, True)
    o_ref = _sparse_mla_rope_reference(q, kv, topk_idx, sink, grad_out, scale)[0]

    GlobalBackendManager.set_sparse_attn_backend(BackendType.TRITON, PrecisionType.BF16_FP16_FP32)
    try:
        o = sparse_mla_func(q, kv, topk_idx, attn_sink=sink, kv_lora_rank=d, scale=scale, has_rope=True)
        assert compute_snr(o_ref, o) > 40.0, "triton fwd SNR <= 40 with has_rope"
        with pytest.raises(ValueError, match="no backend can handle the given inputs in the backward"):
            sparse_mla_func(
                q.clone().requires_grad_(True),
                kv,
                topk_idx,
                attn_sink=sink,
                kv_lora_rank=d,
                scale=scale,
                has_rope=True,
            )
    finally:
        GlobalBackendManager.reset()


# =============================================================================
# HipKittens attention (gfx950). The shape families the kernels were tuned against.
#
# The backend axis above already crosses HipKittens with the shared table, which is what
# covers its eligibility and its refusals. What that table does not have is the two shape
# families these kernels were measured on, so they live here: the rectangular/windowed meta
# configs, and the head structures real pretrains run at.
# =============================================================================

hipkittens_only = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="HipKittens attention is gfx950-only",
)

# (Hq, Hkv, Sq, Skv, window_left), each run full-causal and windowed. Run at 1/8 the measured
# sequence lengths: the fp32 reference materialises a whole [B, Hq, Sq, Skv] score matrix,
# which at the real lengths cannot share a device with anything else. The head structure, the
# rectangular ratios and the window are what this set covers, and all three survive the
# scale-down.
_HK_META = [
    (128, 16, 2048, 16384, 2048),
    (128, 16, 4096, 16384, 2048),
    (128, 16, 8192, 16384, 2048),
    (128, 16, 16384, 16384, 2048),
    (48, 6, 4096, 4096, 2047),
    (48, 6, 4096, 8192, 2047),
    (48, 6, 4096, 12288, 2047),
    (48, 6, 4096, 16384, 2047),
    (64, 8, 1024, 1024, 2047),
    (64, 8, 1024, 16384, 2047),
]
_HK_META_SCALE = 8

_HK_META_CASES = []
for _hq, _hkv, _sq, _skv, _w in _HK_META:
    _sq_s, _skv_s = _sq // _HK_META_SCALE, _skv // _HK_META_SCALE
    _HK_META_CASES.append((_hq, _hkv, _sq_s, _skv_s, -1))
    _HK_META_CASES.append((_hq, _hkv, _sq_s, _skv_s, max(1, _w // _HK_META_SCALE)))

# (Hq, Hkv) of eleven real pretrain configs, deduplicated to eight -- an average over this set
# is meant to become an accept metric, and a set that measures one shape twice silently gives
# it double weight. All head dim 128; gpt-oss is excluded as head dim 64, which the meta set
# above already covers.
_HK_MODEL_HEADS = [
    (40, 8),  # llama4_17B128E, llama4_17B16E
    (48, 8),  # minimax_m2.5
    (64, 4),  # qwen3_235B_A22B
    (32, 4),  # qwen3_30B_A3B
    (32, 8),  # lfm2_8B_A1B, mixtral_8x7B_v0.1
    (16, 16),  # deepseek_v2_lite (MHA)
    (64, 8),  # grok2
    (48, 8),  # grok1, mixtral_8x22B_v0.1
]
_HK_MODEL_SEQLEN = 1024


def _hk_ref(q, k, v, window_left, scale):
    """fp32 reference over SBHD tensors, bottom-right aligned.

    Not attention_vanilla_forward_pytorch_ref_impl: that takes the op's [b, s, h, d] view,
    and these kernels are driven directly here in their own layout.
    """
    Sq, _, Hq, _ = q.shape
    Skv, _, Hkv, _ = k.shape
    g = Hq // Hkv
    qf = q.float().permute(1, 2, 0, 3)
    kf = k.float().permute(1, 2, 0, 3).repeat_interleave(g, 1)
    vf = v.float().permute(1, 2, 0, 3).repeat_interleave(g, 1)
    s = (qf @ kf.transpose(-1, -2)) * scale
    off = Skv - Sq
    qi = torch.arange(Sq, device=q.device)[:, None]
    ki = torch.arange(Skv, device=q.device)[None, :]
    keep = ki <= qi + off
    if window_left >= 0:
        keep &= ki >= qi + off - window_left
    p = torch.softmax(s.masked_fill(~keep, float("-inf")), dim=-1)
    return (p @ vf).permute(2, 0, 1, 3)


def _run_hk_case(Sq, Skv, B, Hq, Hkv, D, window_left, bar=40.0):
    from primus_turbo.pytorch.kernels.attention.attention_hipkittens_impl import (
        flash_attn_sbhd_hipkittens_backward_impl,
        flash_attn_sbhd_hipkittens_forward_impl,
    )

    torch.manual_seed(0)
    scale = D**-0.5

    def mk(s, h):
        return torch.randn(s, B, h, D, device="cuda", dtype=torch.bfloat16) * 0.5

    q, k, v = mk(Sq, Hq), mk(Skv, Hkv), mk(Skv, Hkv)
    out, lse = flash_attn_sbhd_hipkittens_forward_impl(q, k, v, scale, True, (window_left, 0))
    assert out.shape == q.shape
    assert lse.shape == (B, Hq, 1, Sq)
    assert compute_snr(_hk_ref(q, k, v, window_left, scale), out) > bar, "forward SNR too low"

    dout = torch.randn_like(out)
    dq, dk, dv = flash_attn_sbhd_hipkittens_backward_impl(
        dout, q, k, v, out, lse, scale, True, (window_left, 0)
    )
    assert (dq.shape, dk.shape, dv.shape) == (q.shape, k.shape, v.shape)

    qd, kd, vd = (t.detach().clone().float().requires_grad_(True) for t in (q, k, v))
    _hk_ref(qd, kd, vd, window_left, scale).backward(dout.float())
    for name, ref_g, got in (("dq", qd.grad, dq), ("dk", kd.grad, dk), ("dv", vd.grad, dv)):
        assert compute_snr(ref_g, got) > bar, f"{name} SNR too low"


@hipkittens_only
@pytest.mark.parametrize("Hq, Hkv, Sq, Skv, window_left", _HK_META_CASES, ids=str)
def test_attention_hipkittens_meta_shapes(Hq, Hkv, Sq, Skv, window_left):
    """Rectangular Sq < Skv, GQA, full-causal and sliding-window, head dim 64."""
    _run_hk_case(Sq, Skv, 1, Hq, Hkv, 64, window_left)


@hipkittens_only
@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("heads", _HK_MODEL_HEADS, ids=lambda h: f"H{h[0]}x{h[1]}")
def test_attention_hipkittens_model_shapes(heads, batch):
    """Head dim 128, square, full causal -- the head structures real pretrains run at, over
    the batches the benchmark sweeps. Small batches change the grid and hence which CTAs are
    masked at the causal boundary, so this is not redundant with the head sweep."""
    Hq, Hkv = heads
    _run_hk_case(_HK_MODEL_SEQLEN, _HK_MODEL_SEQLEN, batch, Hq, Hkv, 128, -1)


@hipkittens_only
def test_attention_hipkittens_deterministic():
    """Same inputs must give bit-identical results across launches, forward and backward.

    Constructive rather than hopeful: one workgroup owns each output tile, there are no float
    atomics, and the split-K partials are folded in a fixed band order.
    """
    from primus_turbo.pytorch.kernels.attention.attention_hipkittens_impl import (
        flash_attn_sbhd_hipkittens_backward_impl,
        flash_attn_sbhd_hipkittens_forward_impl,
    )

    D, S, B, Hq, Hkv = 128, 1024, 2, 32, 4
    torch.manual_seed(0)
    scale = D**-0.5
    q = torch.randn(S, B, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(S, B, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(S, B, Hkv, D, device="cuda", dtype=torch.bfloat16)

    o1, l1 = flash_attn_sbhd_hipkittens_forward_impl(q, k, v, scale, True, (-1, 0))
    o2, l2 = flash_attn_sbhd_hipkittens_forward_impl(q, k, v, scale, True, (-1, 0))
    assert torch.equal(o1, o2) and torch.equal(l1, l2), "forward is not run-to-run deterministic"

    do = torch.randn_like(o1)
    g1 = flash_attn_sbhd_hipkittens_backward_impl(do, q, k, v, o1, l1, scale, True, (-1, 0))
    g2 = flash_attn_sbhd_hipkittens_backward_impl(do, q, k, v, o1, l1, scale, True, (-1, 0))
    for name, a, b in zip(("dq", "dk", "dv"), g1, g2):
        assert torch.equal(a, b), f"{name} is not run-to-run deterministic"


@hipkittens_only
@pytest.mark.parametrize(
    "case, needle",
    [
        ("fp16", "bf16"),
        ("non_causal", "causal"),
        ("sink", "sink"),
        ("right_window", "left window"),
        ("head_dim", "head dim"),
        ("sq_gt_skv", "Sq > Skv"),
        ("varlen", "varlen"),
        ("non_contiguous", "contiguous"),
    ],
)
def test_attention_hipkittens_envelope(case, needle):
    """Everything outside the envelope must be refused with a reason, not computed wrongly.

    These kernels read out of bounds or leave output unwritten rather than failing, so the
    checks are load-bearing. Two are worth naming: fp16 would be reinterpreted bit-for-bit
    because the kernels declare gl<bf16, ...>, and Sq > Skv leaves the leading Sq - Skv query
    rows -- which attend to no key at all -- unwritten by the forward.
    """
    from primus_turbo.pytorch.kernels.attention.attention_hipkittens_impl import (
        hipkittens_attn_supported_impl,
    )

    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    D = 32 if case == "head_dim" else 64
    Sq, Skv = (256, 128) if case == "sq_gt_skv" else (128, 128)
    kw = dict(causal=True, window_size=(-1, -1))

    if case == "varlen":
        t = torch.randn(1024, 8, D, device="cuda", dtype=dtype)  # THD packing is 3-D
        q = k = v = t
    else:
        q = torch.randn(Sq, 1, 8, D, device="cuda", dtype=dtype)
        k = v = torch.randn(Skv, 1, 8, D, device="cuda", dtype=dtype)

    if case == "non_causal":
        kw["causal"] = False
    elif case == "sink":
        kw["sink"] = torch.zeros(8, device="cuda", dtype=torch.float32)
    elif case == "right_window":
        kw["window_size"] = (64, 64)
    elif case == "non_contiguous":
        q = torch.randn(Sq, 2, 8, D, device="cuda", dtype=dtype).transpose(0, 1)
        k = v = torch.randn(Skv, 2, 8, D, device="cuda", dtype=dtype)

    ok, why = hipkittens_attn_supported_impl(q, k, v, **kw)
    assert not ok and needle in why, f"expected a refusal mentioning {needle!r}, got {ok} / {why!r}"


# ---------------------------------------------------------------------------
# Dense Triton backend (gfx1250)
# ---------------------------------------------------------------------------


def _triton_gate(monkeypatch, **kwargs):
    """Run DenseAttnFwdTritonBackend.can_handle as if we were on gfx1250.

    The gating rules are arch-independent, but can_handle short-circuits on is_gfx1250()
    first, so on any other card every case below would pass for the wrong reason.
    """
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: True)
    q = kwargs.pop("q", None)
    if q is None:
        q = torch.empty(1, 8, 4, 64, dtype=torch.bfloat16)
    args = dict(k=torch.empty_like(q), v=torch.empty_like(q), qkv_format="bshd")
    args.update(kwargs)
    return attention_impl.DenseAttnFwdTritonBackend.can_handle(q, **args)


def test_triton_dense_gate_accepts_a_plain_causal_call(monkeypatch):
    assert _triton_gate(monkeypatch) is True


@pytest.mark.parametrize(
    "unsupported",
    [
        {"dropout_p": 0.1},
        {"bias": torch.empty(1)},
        {"alibi_slopes": torch.empty(4)},
        {"return_softmax": True},
        {"k": None},
        {"v": None},
    ],
    ids=["dropout", "bias", "alibi", "return_softmax", "no_k", "no_v"],
)
def test_triton_dense_gate_refuses_what_the_kernel_lacks(monkeypatch, unsupported):
    # Each of these would otherwise be ignored and quietly answer a different problem.
    assert _triton_gate(monkeypatch, **unsupported) is False


@pytest.mark.parametrize("dtype", [torch.float32, torch.int8], ids=["fp32", "int8"])
def test_triton_dense_gate_refuses_unsupported_dtypes(monkeypatch, dtype):
    assert _triton_gate(monkeypatch, q=torch.empty(1, 8, 4, 64, dtype=dtype)) is False


@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_triton_dense_gate_takes_a_sink_of_any_float_dtype(monkeypatch, sink_dtype):
    # The adapter casts the sink to fp32 itself. Requiring fp32 here would push a bf16 sink
    # -- gpt-oss trains with one -- back to aiter, i.e. to CK on gfx1250.
    assert _triton_gate(monkeypatch, sink=torch.empty(4, dtype=sink_dtype)) is True


@pytest.mark.parametrize("numel", [3, 5], ids=["too_few", "too_many"])
def test_triton_dense_gate_refuses_a_sink_that_is_not_per_head(monkeypatch, numel):
    assert _triton_gate(monkeypatch, sink=torch.empty(numel, dtype=torch.float32)) is False


def test_triton_dense_gate_is_off_outside_gfx1250(monkeypatch):
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: False)
    q = torch.empty(1, 8, 4, 64, dtype=torch.bfloat16)
    assert (
        attention_impl.DenseAttnFwdTritonBackend.can_handle(
            q, k=torch.empty_like(q), v=torch.empty_like(q), qkv_format="bshd"
        )
        is False
    )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()),
    reason="the dense Triton backend is validated on gfx1250 only",
)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_triton_dense_backend_matches_the_reference(causal, dtype):
    """Pinned TRITON, forward and backward, against the fp32 reference."""
    b, s, hq, hkv, d = 2, 256, 8, 2, 64
    dev = "cuda"
    q, k, v = (torch.randn(b, s, h, d, device=dev, dtype=dtype, requires_grad=True) for h in (hq, hkv, hkv))
    grad_out = torch.randn(b, s, hq, d, device=dev, dtype=dtype)

    GlobalBackendManager.set_attn_backend(BackendType.TRITON, PrecisionType.BF16_FP16_FP32)
    try:
        out = flash_attn_func(q, k, v, causal=causal)
        out.backward(grad_out)
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)

    qr, kr, vr = (t.detach().float().requires_grad_(True) for t in (q, k, v))
    out_ref = attention_vanilla_forward_pytorch_ref_impl(qr, kr, vr, d**-0.5, causal, qkv_format="bshd")
    out_ref.backward(grad_out.float())

    assert compute_snr(out_ref, out.float()) > 40.0
    assert compute_snr(qr.grad, q.grad.float()) > 40.0
    assert compute_snr(kr.grad, k.grad.float()) > 40.0
    assert compute_snr(vr.grad, v.grad.float()) > 40.0


def _mlperf_bwd_causal_out_lse(q, k, v, scale):
    """fp32 causal reference: out [S,B,Hq,D] (q's dtype) and natural-log lse [B,Hq,S], one head at a time."""
    S, B, Hq, D = q.shape
    group = Hq // k.shape[2]
    out = torch.empty_like(q)
    lse = torch.empty(B, Hq, S, device=q.device, dtype=torch.float32)
    mask = torch.ones(S, S, device=q.device, dtype=torch.bool).triu(1)
    for b in range(B):
        for h in range(Hq):
            qh, kh, vh = q[:, b, h].float(), k[:, b, h // group].float(), v[:, b, h // group].float()
            s = (qh @ kh.T) * scale
            s.masked_fill_(mask, float("-inf"))
            lse[b, h] = torch.logsumexp(s, dim=-1)
            out[:, b, h] = (torch.softmax(s, dim=-1) @ vh).to(q.dtype)
    return out, lse


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx950(), reason="the FlyDSL attention backward is gfx950 only"
)
@pytest.mark.parametrize("lse_layout", ["interface", "contiguous"])
@pytest.mark.parametrize("batch, seqlen", [(1, 8192), (2, 2048)])
def test_flydsl_attention_backward_mlperf_matches_stock(batch, seqlen, lse_layout):
    """flash_attn_bwd_mlperf (PRIMUS_TURBO_ATTN_BWD_IMPL=mlperf) at the shape class it takes, imported
    directly (tests/test_flux_selection.py checks the switch selects it), against the stock backward.
    lse comes in the [B,Sq,Hq].permute(0,2,1) view the attention op passes (the path training takes)
    or as a contiguous [B,Hq,Sq], which the fork copies into that view first."""
    from primus_turbo.flydsl.attention import flash_attn_bwd_mlperf as fork
    from primus_turbo.flydsl.attention import flash_attn_bwd_stock as stock

    Hq, Hkv, D = 64, 8, 128
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(0)
    q = torch.randn(seqlen, batch, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seqlen, batch, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seqlen, batch, Hkv, D, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn_like(q)
    out, lse = _mlperf_bwd_causal_out_lse(q, k, v, scale)
    if lse_layout == "interface":
        lse = lse.permute(0, 2, 1).contiguous().permute(0, 2, 1)
        assert lse.stride() == (seqlen * Hq, 1, Hq)
    else:
        assert lse.is_contiguous()

    args = (dout, q, k, v, out, lse, batch, seqlen, seqlen, Hq, Hkv, D, scale)
    assert fork._mlperf_shape(q, seqlen, seqlen, Hq, Hkv, D, -1, True, None, None, None, False)
    # MHA (and odd GQA groups) are handed to stock: the paired body needs an even group.
    assert not fork._mlperf_shape(q, seqlen, seqlen, Hq, Hq, D, -1, True, None, None, None, False)
    first = fork.flydsl_varlen_backward(*args, sbhd=True)[:3]
    again = fork.flydsl_varlen_backward(*args, sbhd=True)[:3]
    ref = stock.flydsl_varlen_backward(*args, sbhd=True)[:3]
    torch.cuda.synchronize()

    for name, got, want in zip(("dq", "dk", "dv"), first, ref):
        snr = compute_snr(want, got)
        assert snr > 40, f"{name}: SNR vs stock {snr:.2f} dB"
    # dK/dV are plain stores of each work-group's own tiles: bitwise from call to call. dQ is
    # accumulated with atomics (as the stock a16 path), so only its error is bounded.
    assert torch.equal(first[1], again[1]) and torch.equal(first[2], again[2])
    assert compute_snr(first[0], again[0]) > 40


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx950(), reason="the FlyDSL attention backward is gfx950 only"
)
def test_flydsl_attention_backward_mlperf_hands_mha_to_stock(monkeypatch):
    """MHA through the fork's dispatcher: the gate hands it to the stock backward (the fork's paired
    dK/dV body needs an even GQA group), and the result is stock's."""
    from primus_turbo.flydsl.attention import flash_attn_bwd_mlperf as fork
    from primus_turbo.flydsl.attention import flash_attn_bwd_stock as stock

    def _not_here(*args, **kwargs):
        raise AssertionError("the fork's own backward ran for a shape it does not take")

    monkeypatch.setattr(fork, "_flydsl_varlen_backward_mlperf", _not_here)
    batch, seqlen, Hq, Hkv, D = 1, 1024, 8, 8, 128
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(0)
    q = torch.randn(seqlen, batch, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seqlen, batch, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seqlen, batch, Hkv, D, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn_like(q)
    out, lse = _mlperf_bwd_causal_out_lse(q, k, v, scale)
    lse = lse.permute(0, 2, 1).contiguous().permute(0, 2, 1)

    args = (dout, q, k, v, out, lse, batch, seqlen, seqlen, Hq, Hkv, D, scale)
    got = fork.flydsl_varlen_backward(*args, sbhd=True)[:3]
    ref = stock.flydsl_varlen_backward(*args, sbhd=True)[:3]
    torch.cuda.synchronize()

    for name, g, want in zip(("dq", "dk", "dv"), got, ref):
        snr = compute_snr(want, g)
        assert snr > 40, f"{name}: SNR vs stock {snr:.2f} dB"
    # the same stock kernels ran: dK/dV are plain stores, so bitwise; dQ is atomically accumulated.
    assert torch.equal(got[1], ref[1]) and torch.equal(got[2], ref[2])
