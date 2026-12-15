###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FP8 tensorwise grouped GEMM's wgrad and dgrad as one hipBLASLt GEMM per expert
(``grouped_gemm_fp8_scaled_mm_impl``; PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_WGRAD / _DGRAD).

Which calls take the paths, the grouped transpose, the numerics against an FP32 reference and against
the default backend (equal up to FP32 accumulation order), and the transposed-weight cache. The kernel
and op tests need a GPU (``DEVICE``); the kernel tests also run on the CPU under TRITON_INTERPRET=1 where
the package imports without one."""

import os

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    BackendChoice,
    BackendType,
    GlobalBackendManager,
)
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.kernels.grouped_gemm import grouped_gemm_fp8_impl
from primus_turbo.pytorch.kernels.grouped_gemm import (
    grouped_gemm_fp8_scaled_mm_impl as sm,
)
from primus_turbo.pytorch.ops import grouped_gemm_fp8
from primus_turbo.pytorch.ops.grouped_gemm_fp8 import (
    _grouped_gemm_fp8_variable_k_impl_wrapper,
)
from primus_turbo.triton.grouped_gemm.grouped_gemm_fp8_transpose_kernel import (
    grouped_transpose_fp8,
)

WGRAD = "PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_WGRAD"
DGRAD = "PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_DGRAD"
TW = ScalingGranularity.TENSORWISE
TRITON = BackendType.TRITON.value

if torch.cuda.is_available():
    DEVICE = "cuda"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
else:
    DEVICE = None
kernels_run = pytest.mark.skipif(DEVICE is None, reason="needs a GPU")
gpu_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _offs(lens, device="cpu"):
    offs = torch.zeros(len(lens) + 1, dtype=torch.int64, device=device)
    offs[1:] = torch.cumsum(torch.tensor(lens, dtype=torch.int64, device=device), 0)
    return offs


def _fp8(*shape, dtype=float8_e4m3, device="cpu", gen=None, pad_cols=0):
    x = torch.randn(*shape, generator=gen, device=device)
    if pad_cols:
        x[..., -pad_cols:] = 0
    return x.to(dtype)


def _scale(v, device="cpu"):
    return torch.tensor(v, dtype=torch.float32, device=device)


# ── which calls take the paths ──


def test_host_group_lens():
    lens = torch.tensor([3, 0, 5])
    assert sm.host_group_lens(lens, _offs([3, 0, 5])) == [3, 0, 5]
    assert sm.host_group_lens(lens, torch.tensor([0, 3, 4, 9])) is None  # a gap after group 1
    assert sm.host_group_lens(lens, torch.tensor([1, 4, 4, 9])) is None  # does not start at 0
    assert sm.host_group_lens(lens, torch.tensor([0, 3, 3])) is None  # wrong length


def _wgrad_call(**over):
    a, b = _fp8(64, 2944), _fp8(64, 5760)
    call = dict(
        a=a,
        b=b,
        a_scales=_scale(1.0),
        b_scales=_scale(1.0),
        group_lens=torch.tensor([32, 32]),
        trans_a=True,
        trans_b=False,
        trans_c=True,
        out_dtype=torch.bfloat16,
        granularity=TW,
        m_real=None,
        n_real=2880,
    )
    call.update(over)
    return call


def test_backend_left_to_default(monkeypatch):
    default = BackendChoice(backend=BackendType.TRITON)
    assert sm.backend_left_to_default(default, None)
    assert sm.backend_left_to_default(default, BackendChoice(backend=None))
    assert not sm.backend_left_to_default(default, BackendChoice(backend=BackendType.CK))
    assert not sm.backend_left_to_default(default, BackendChoice(backend=None, auto_tune=True))
    assert not sm.backend_left_to_default(BackendChoice(backend=BackendType.TRITON, auto_tune=True), None)
    monkeypatch.setattr(sm.GlobalBackendManager, "auto_tune_enabled", classmethod(lambda cls: True))
    assert not sm.backend_left_to_default(default, None)


@pytest.mark.parametrize(
    "over, expected",
    [
        ({}, True),
        ({"granularity": ScalingGranularity.ROWWISE}, False),
        ({"trans_c": False}, False),
        ({"trans_b": True}, False),
        ({"n_real": 2888}, False),  # not a multiple of 16
        ({"a": torch.randn(64, 2944, dtype=torch.bfloat16)}, False),
        ({"a_scales": torch.ones(64)}, False),
        ({"group_lens": torch.ones(sm.MAX_GROUPS + 1, dtype=torch.int64)}, False),
        # torch._scaled_mm takes no E5M2 x E5M2 product, nor two FP8 families
        ({"a": _fp8(64, 2944, dtype=float8_e5m2), "b": _fp8(64, 5760, dtype=float8_e5m2)}, False),
        (
            {
                "a": _fp8(64, 2944, dtype=torch.float8_e4m3fn),
                "b": _fp8(64, 5760, dtype=torch.float8_e5m2fnuz),
            },
            False,
        ),
        ({"m_real": 5776}, False),  # wider than the operand
    ],
)
def test_takes_wgrad(monkeypatch, over, expected):
    monkeypatch.setenv(WGRAD, "1")
    assert sm.takes_wgrad(**_wgrad_call(**over)) is expected
    monkeypatch.setenv(WGRAD, "0")
    envs.reset_cache(WGRAD)
    assert sm.takes_wgrad(**_wgrad_call(**over)) is False


def _dgrad_call(**over):
    call = dict(
        a=_fp8(64, 5760, dtype=float8_e5m2),
        b=_fp8(4, 5760, 2944),
        a_scales=_scale(1.0),
        b_scales=_scale(1.0),
        group_lens=torch.tensor([16, 16, 16, 16]),
        trans_a=False,
        trans_b=False,
        out_dtype=torch.bfloat16,
        granularity=TW,
        n_real=2880,
        group_offs_out=None,
        b_k_blocked=False,
    )
    call.update(over)
    return call


@pytest.mark.parametrize(
    "over, expected",
    [
        ({}, True),  # GPT-OSS-20B's fc1 dgrad
        ({"a": _fp8(64, 2944), "b": _fp8(4, 2944, 2944)}, False),  # its fc2 dgrad stays on the backend
        ({"trans_b": True}, False),  # a forward
        ({"granularity": ScalingGranularity.BLOCKWISE}, False),
        ({"group_offs_out": torch.zeros(5, dtype=torch.int64)}, False),
        ({"b_k_blocked": True}, False),
        ({"group_lens": torch.tensor([16, 16, 16, 8, 8])}, False),  # more groups than experts
        ({"a": _fp8(64, 5760, dtype=float8_e5m2), "b": _fp8(4, 5760, 2944, dtype=float8_e5m2)}, False),
    ],
)
def test_takes_dgrad(monkeypatch, over, expected):
    monkeypatch.setenv(DGRAD, "1")
    assert sm.takes_dgrad(**_dgrad_call(**over)) is expected
    monkeypatch.setenv(DGRAD, "0")
    envs.reset_cache(DGRAD)
    assert sm.takes_dgrad(**_dgrad_call(**over)) is False


# ── the transposed-weight cache ──


def test_transposed_weight_cache():
    w = torch.randn(2, 6, 5)
    wt = sm.transposed_weight(w, 4)
    assert wt.shape == (2, 4, 6) and wt.is_contiguous()
    assert torch.equal(wt, w[:, :, :4].transpose(1, 2))
    assert sm.transposed_weight(w, 4) is wt
    assert sm.transposed_weight(w, 3) is not wt  # another output width
    wt = sm.transposed_weight(w, 4)

    w.add_(1)  # an in-place update bumps the version
    wt2 = sm.transposed_weight(w, 4)
    assert wt2 is not wt and torch.equal(wt2, w[:, :, :4].transpose(1, 2))

    # a write PyTorch does not see, announced the documented way
    w.data.mul_(2)  # ``.data`` has its own version counter
    torch.autograd.graph.increment_version(w)
    wt3 = sm.transposed_weight(w, 4)
    assert wt3 is not wt2 and torch.equal(wt3, w[:, :, :4].transpose(1, 2))


def test_transposed_weight_inference_tensor_is_not_cached():
    with torch.inference_mode():
        w = torch.randn(2, 6, 5)
    wt = sm.transposed_weight(w, 4)
    assert torch.equal(wt, w[:, :, :4].transpose(1, 2))
    assert sm.transposed_weight(w, 4) is not wt


def test_transposed_weight_new_tensor_same_storage_is_not_stale():
    """A weight quantized again into a new tensor object never sees the old one's copy, even when the
    allocator hands back the same block (here: literally the same storage)."""
    storage = torch.randn(2, 6, 5)
    old = storage.view(2, 6, 5)
    sm.transposed_weight(old, 5)
    storage.copy_(torch.randn(2, 6, 5))
    new = storage.view(2, 6, 5)
    assert torch.equal(sm.transposed_weight(new, 5), new.transpose(1, 2))


# ── the kernels ──


@kernels_run
def test_grouped_transpose_fp8():
    lens = [5, 0, 130, 1]
    offs = _offs(lens, DEVICE)
    poffs = sm.padded_offsets(lens)
    assert poffs == [0, 128, 128, 384, 512]
    x = _fp8(sum(lens), 40, device=DEVICE)
    out = grouped_transpose_fp8(x, offs, torch.tensor(poffs, device=DEVICE), poffs[-1], 33)
    assert out.shape == (33, poffs[-1]) and out.dtype == x.dtype
    expected = torch.zeros(33, poffs[-1], dtype=torch.uint8, device=DEVICE)
    for g, n in enumerate(lens):
        s = int(offs[g])
        expected[:, poffs[g] : poffs[g] + n] = x.view(torch.uint8)[s : s + n, :33].t()
    assert torch.equal(out.view(torch.uint8), expected)


@kernels_run
@pytest.mark.parametrize("lens", [[64, 0, 200, 17], [128, 128]])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_wgrad_scaled_mm_matches_fp32(lens, out_dtype, monkeypatch):
    """Padded pitch (operands wider than the output), empty experts, ragged rows, row chunks."""
    monkeypatch.setattr(sm, "ROW_CHUNK", 32)
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    T, N, K = sum(lens), 80, 48
    go = _fp8(T, N + 16, dtype=float8_e5m2, device=DEVICE, gen=gen)
    a = _fp8(T, K + 16, device=DEVICE, gen=gen)
    s_go, s_a = _scale(0.5, DEVICE), _scale(0.25, DEVICE)
    out = sm.grouped_gemm_fp8_wgrad_scaled_mm(go, a, s_go, s_a, lens, _offs(lens, DEVICE), N, K, out_dtype)
    assert out.shape == (len(lens), N, K) and out.dtype == out_dtype
    s = 0
    for g, n in enumerate(lens):
        ref = go[s : s + n, :N].float().t() @ a[s : s + n, :K].float() * 0.125
        torch.testing.assert_close(out[g].float(), ref, rtol=1e-2, atol=1e-2)
        s += n


@kernels_run
@pytest.mark.parametrize("lens", [[64, 0, 200, 17], [128, 128]])
def test_dgrad_scaled_mm_matches_fp32(lens):
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    G, Np, Kp, n_out = len(lens), 96, 64, 48
    rows = sum(lens) + 7  # rows past the last group are zero
    a = _fp8(rows, Np, dtype=float8_e5m2, device=DEVICE, gen=gen)
    b = _fp8(G, Np, Kp, device=DEVICE, gen=gen)
    out = sm.grouped_gemm_fp8_dgrad_scaled_mm(
        a, b, _scale(0.5, DEVICE), _scale(0.25, DEVICE), lens, n_out, torch.bfloat16
    )
    assert out.shape == (rows, n_out)
    s = 0
    for g, n in enumerate(lens):
        ref = a[s : s + n].float() @ b[g, :, :n_out].float() * 0.125
        torch.testing.assert_close(out[s : s + n].float(), ref, rtol=1e-2, atol=1e-2)
        s += n
    assert torch.equal(out[s:], torch.zeros_like(out[s:]))


# ── through the ops, against the default backend (GPU) ──


def _rel(got, ref):
    return ((got.float() - ref.float()).norm() / ref.float().norm()).item()


@pytest.fixture
def path_calls(monkeypatch):
    """Counts the calls the ops hand to the wgrad and dgrad paths."""
    calls = {"wgrad": 0, "dgrad": 0}
    for name, fn in (
        ("wgrad", grouped_gemm_fp8_impl.grouped_gemm_fp8_wgrad_scaled_mm),
        ("dgrad", grouped_gemm_fp8_impl.grouped_gemm_fp8_dgrad_scaled_mm),
    ):

        def counted(*args, _name=name, _fn=fn, **kwargs):
            calls[_name] += 1
            return _fn(*args, **kwargs)

        monkeypatch.setattr(grouped_gemm_fp8_impl, f"grouped_gemm_fp8_{name}_scaled_mm", counted)
    return calls


def _wgrad_operands(lens, N, K, pitch_n, pitch_k, fmt, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(1)
    T = sum(lens)
    a = _fp8(T, pitch_k, dtype=float8_e4m3, device=device, gen=gen, pad_cols=pitch_k - K)
    go_dtype = float8_e5m2 if fmt == Format.HYBRID else float8_e4m3
    go = _fp8(T, pitch_n, dtype=go_dtype, device=device, gen=gen, pad_cols=pitch_n - N)
    return a, go


@gpu_only
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID])
@pytest.mark.parametrize("N, pitch_n", [(5760, 5760), (2880, 2944)], ids=["fc1", "fc2"])
@pytest.mark.parametrize("lens", [[4000, 0, 3100, 1], [2048, 2048, 2048, 2048]])
def test_wgrad_op_matches_default_backend(monkeypatch, path_calls, fmt, N, pitch_n, lens):
    K, pitch_k = 2880, 2944
    a, go = _wgrad_operands(lens, N, K, pitch_n, pitch_k, fmt)
    s_a, s_go = _scale(0.02, "cuda"), _scale(0.03, "cuda")
    lens_t = torch.tensor(lens, device="cuda")
    args = (a, go, s_a, s_go, lens_t, _offs(lens, "cuda"), True, False, True, torch.bfloat16, TW.value, None)
    kw = dict(m_real=N if N != pitch_n else None, n_real=K)
    outs = {}
    for on in ("0", "1"):
        monkeypatch.setenv(WGRAD, on)
        envs.reset_cache(WGRAD)
        outs[on] = grouped_gemm_fp8_impl.grouped_gemm_fp8_variable_k_impl(*args, TRITON, **kw)
        assert path_calls["wgrad"] == (1 if on == "1" else 0)
    assert outs["1"].shape == outs["0"].shape == (len(lens), N, K)
    # FP32 accumulation order, then one bf16 rounding
    assert _rel(outs["1"], outs["0"]) < 1e-3


@gpu_only
def test_wgrad_op_with_gaps_keeps_default_backend(monkeypatch, path_calls):
    """Offsets with a gap between groups are not packed: the default backend runs, bit for bit."""
    lens = [256, 256]
    a, go = _wgrad_operands([256, 256, 128], 2880, 2880, 2944, 2944, Format.E4M3)
    offs = torch.tensor([0, 256, 640], device="cuda")
    args = (a, go, _scale(1.0, "cuda"), _scale(1.0, "cuda"), torch.tensor(lens, device="cuda"), offs)
    args += (True, False, True, torch.bfloat16, TW.value, None, TRITON)
    outs = {}
    for on in ("0", "1"):
        monkeypatch.setenv(WGRAD, on)
        envs.reset_cache(WGRAD)
        outs[on] = grouped_gemm_fp8_impl.grouped_gemm_fp8_variable_k_impl(*args, m_real=2880, n_real=2880)
    assert path_calls["wgrad"] == 0
    assert torch.equal(outs["0"], outs["1"])


@gpu_only
def test_explicit_backend_keeps_the_dispatchers_choice(monkeypatch, path_calls):
    """A backend chosen in code keeps the dispatcher's choice with the switch on."""
    lens = [512, 512]
    a, go = _wgrad_operands(lens, 2880, 2880, 2944, 2944, Format.E4M3)
    args = (
        a,
        go,
        _scale(1.0, "cuda"),
        _scale(1.0, "cuda"),
        torch.tensor(lens, device="cuda"),
        _offs(lens, "cuda"),
    )
    args += (True, False, True, torch.bfloat16, TW.value, None, TRITON)
    monkeypatch.setenv(WGRAD, "1")
    GlobalBackendManager.set_grouped_gemm_backend(BackendType.TRITON)
    try:
        grouped_gemm_fp8_impl.grouped_gemm_fp8_variable_k_impl(*args, m_real=2880, n_real=2880)
    finally:
        GlobalBackendManager.reset()
    assert path_calls["wgrad"] == 0


@gpu_only
def test_variable_k_wrapper_out_contract_is_the_default_backends(monkeypatch, path_calls):
    """Without accumulation the wrapper returns the gradient and leaves a passed ``out`` alone, with
    the path as without it."""
    lens = [512, 512]
    a, go = _wgrad_operands(lens, 2880, 2880, 2944, 2944, Format.E4M3)
    for on in ("0", "1"):
        monkeypatch.setenv(WGRAD, on)
        envs.reset_cache(WGRAD)
        out = torch.full((2, 2880, 2880), 7.0, device="cuda", dtype=torch.bfloat16)
        grad = _grouped_gemm_fp8_variable_k_impl_wrapper(
            a,
            go,
            _scale(1.0, "cuda"),
            _scale(1.0, "cuda"),
            torch.tensor(lens, device="cuda"),
            _offs(lens, "cuda"),
            True,
            False,
            True,
            torch.bfloat16,
            TW.value,
            None,
            TRITON,
            inplace_add_to_out=False,
            out=out,
            m_real=2880,
            n_real=2880,
        )
        assert grad is not out and grad.shape == out.shape
        assert torch.equal(out, torch.full_like(out, 7.0))
        assert path_calls["wgrad"] == (1 if on == "1" else 0)


@gpu_only
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID])
@pytest.mark.parametrize("N", [5760, 2880], ids=["fc1", "fc2"])
def test_grouped_gemm_fp8_forward_backward(monkeypatch, path_calls, fmt, N):
    """Through the public op, both paths on: the forward is bitwise the default's, the gradients equal
    up to FP32 accumulation order; with one pre-quantized weight over three micro-batches the dgrad
    makes its transposed weight once (fc1 only: fc2's dgrad is not a measured shape)."""
    from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor
    from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

    G, K = 4, 2880
    lens = torch.tensor([3000, 1000, 0, 2500], device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(int(lens.sum()), K, device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16, generator=gen) / K**0.5
    dy = torch.randn(int(lens.sum()), N, device="cuda", dtype=torch.bfloat16, generator=gen)
    config = Float8QuantConfig(format=fmt, granularity=TW)
    qw = QuantizedTensor.quantize(
        w, _get_fp8_dtype(fmt, True), TW, axis=-1, pad_align_last=128, pad_align_penultimate=128
    )

    copies = []
    transposed_weight = sm.transposed_weight
    monkeypatch.setattr(
        sm, "transposed_weight", lambda b, n: copies.append(transposed_weight(b, n)) or copies[-1]
    )
    results = {}
    for on in ("0", "1"):
        for name in (WGRAD, DGRAD):
            monkeypatch.setenv(name, on)
            envs.reset_cache(name)
        steps = []
        for weight in (w, qw, qw, qw):
            xg = x.clone().requires_grad_(True)
            wg = weight.clone().requires_grad_(True) if weight is w else weight
            y = grouped_gemm_fp8(xg, wg, lens, trans_b=True, config=config)
            y.backward(dy)
            steps.append((y.detach(), xg.grad, wg.grad if weight is w else None))
        results[on] = steps
    for (y0, dx0, dw0), (y1, dx1, dw1) in zip(results["0"], results["1"]):
        assert torch.equal(y0, y1)
        assert _rel(dx1, dx0) < 1e-3
        if dw0 is not None:
            assert _rel(dw1, dw0) < 1e-3
    # the wgrad (at least the step with a BF16 weight); the dgrad of every step at fc1's shape
    assert path_calls["wgrad"] >= 1
    if N == 5760:
        assert path_calls["dgrad"] == 4
        assert len(copies) == 4 and len({id(c) for c in copies[1:]}) == 1
    else:
        assert path_calls["dgrad"] == 0 and not copies
