###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ffn_down_gated_residual: forward and every gradient against autograd of the plain expression (CPU torch path, and the
Triton path on a GPU), plus the 'backward needs no y' property."""

import pytest
import torch

from primus_turbo.pytorch.ops.gated_residual import ffn_down_gated_residual


def _plain(a, w, b, resid, gate):
    y = torch.nn.functional.linear(a, w, b)
    return (resid.float() + y.float() * gate).to(resid.dtype)


def _plain_fused_multiply_add(a, w, b, resid, gate):
    """``resid + y * gate`` rounded to fp32 once, as a fused multiply-add computes it (exact product in fp64)."""
    y = torch.nn.functional.linear(a, w, b)
    return (resid.double() + y.double() * gate.double()).float().to(resid.dtype)


def _assert_forward_matches(out, a, w, b, resid, gate):
    """Bit for bit, per element, either the eager expression (product and sum rounded to fp32 separately) or its fused
    multiply-add (one rounding): whether the kernel's ``r + y * g`` is contracted depends on the Triton / ROCm
    toolchain, and the two differ in the last bit of a few elements of a large output."""
    with torch.no_grad():
        eager = _plain(a, w, b, resid, gate)
        fused = _plain_fused_multiply_add(a, w, b, resid, gate)
    assert out.shape == eager.shape and out.dtype == eager.dtype
    assert bool(((out == eager) | (out == fused)).all())


def _inputs(device, B=3, S=24, D=32, Fd=48, bias=True):
    torch.manual_seed(0)
    mk = lambda *s: torch.randn(*s, device=device, dtype=torch.bfloat16)
    a, w, resid = mk(B, S, Fd), mk(D, Fd) * 0.2, mk(B, S, D)
    b = mk(D) if bias else None
    gate = torch.randn(B, 1, D, device=device, dtype=torch.float32)
    return a, w, b, resid, gate


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("bias", [True, False])
def test_forward_and_gradients_match_the_plain_expression(device, bias):
    a, w, b, resid, gate = _inputs(device, bias=bias)
    ref_in = [t.detach().clone().requires_grad_() if t is not None else None for t in (a, w, b, resid, gate)]
    new_in = [t.detach().clone().requires_grad_() if t is not None else None for t in (a, w, b, resid, gate)]
    out_ref = _plain(*ref_in)
    out_new = ffn_down_gated_residual(*new_in)
    _assert_forward_matches(out_new, *(t.detach() if t is not None else None for t in ref_in))
    g = torch.randn_like(out_ref)
    out_ref.backward(g)
    out_new.backward(g)
    names = ["a", "w", "b", "resid", "gate"]
    for name, r, n in zip(names, ref_in, new_in):
        if r is None:
            continue
        # reference in fp64 for scale; the new path is allowed fp32-reordering and one fewer bf16 rounding (dW)
        got, want = n.grad.float(), r.grad.float()
        denom = want.norm().clamp_min(1e-6)
        assert (got - want).norm() / denom < 2e-2, name


@pytest.mark.parametrize("device", _devices())
def test_backward_does_not_save_the_down_projection_output(device):
    a, w, b, resid, gate = _inputs(device)
    for t in (a, w, b, resid, gate):
        t.requires_grad_()
    saved = []

    def pack(t):
        saved.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = ffn_down_gated_residual(a, w, b, resid, gate)
    B, S, D = resid.shape
    # only the op's inputs a [B,S,F], W [D,F], b [D], gate [B,1,D] are saved: no [B,S,D] tensor (y or the output)
    assert (B, S, D) not in saved
    assert set(saved) <= {tuple(a.shape), tuple(w.shape), tuple(b.shape), tuple(gate.shape)}
    out.sum().backward()


def test_rejects_bad_inputs():
    a, w, b, resid, gate = _inputs("cpu")
    with pytest.raises(ValueError):
        ffn_down_gated_residual(a.float(), w, b, resid, gate)
    with pytest.raises(ValueError):
        ffn_down_gated_residual(a, w, b, resid, gate[:, :, :4])


# ---- batch chunking (any local batch size), P dtype option, and the reordered backward's memory -------------------------
import primus_turbo.pytorch.kernels.gated_residual.ffn_down_gated_residual_impl as _mod  # noqa: E402


def _grads(device, B, chunk, p_dtype="fp32", S=16, D=32, Fd=48):
    old = _mod.P_CHUNK_BATCHES
    _mod.P_CHUNK_BATCHES = chunk
    wgrad_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[p_dtype]
    try:
        a, w, b, resid, gate = _inputs(device, B=B, S=S, D=D, Fd=Fd)
        ins = [t.detach().clone().requires_grad_() for t in (a, w, b, resid, gate)]
        out = ffn_down_gated_residual(*ins, wgrad_dtype=wgrad_dtype)
        g = torch.randn_like(out)
        out.backward(g)
        return [t.grad.float().clone() for t in ins]
    finally:
        _mod.P_CHUNK_BATCHES = old


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("B,chunk", [(9, 8), (16, 8), (9, 4), (16, 3)])
def test_any_local_batch_size_works_and_matches_the_unchunked_result(device, B, chunk):
    torch.manual_seed(1)
    chunked = _grads(device, B, chunk)
    torch.manual_seed(1)
    whole = _grads(device, B, 1 << 20)
    names = ["da", "dW", "db", "dresid", "dgate"]
    for n, x, y in zip(names, chunked, whole):
        assert (x - y).norm() / y.norm().clamp_min(1e-6) < 2e-3, n
    # da / dresid do not depend on the chunking at all
    assert torch.equal(chunked[0], whole[0]) and torch.equal(chunked[3], whole[3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bf16_p_option_stays_within_bf16_gemm_error():
    torch.manual_seed(2)
    f32 = _grads("cuda", 4, 8, "fp32")
    torch.manual_seed(2)
    b16 = _grads("cuda", 4, 8, "bf16")
    for n, x, y in zip(["da", "dW", "db", "dresid", "dgate"], b16, f32):
        assert (x - y).norm() / y.norm().clamp_min(1e-6) < 2e-2, n


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_reordered_backward_peak_is_below_the_old_order():
    """Old order (da before the P bmm) holds dy + da + P at once; the new one frees P before da: peak must not exceed the old."""
    B, S, D, Fd = 4, 4096, 2048, 8192
    dev = "cuda"
    a = torch.randn(B, S, Fd, device=dev, dtype=torch.bfloat16)
    w = torch.randn(D, Fd, device=dev, dtype=torch.bfloat16) * 0.02
    bias = torch.randn(D, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(B, 1, D, device=dev, dtype=torch.float32)
    g = torch.randn(B, S, D, device=dev, dtype=torch.bfloat16)

    def old_order():
        gate2 = _mod._gate2d(gate, B, D)
        dy = (g.float() * gate2[:, None, :]).to(g.dtype)
        da = torch.matmul(dy, w)
        P = _mod._p_bmm(g, a, 0, B, torch.float32)
        return da, P

    def peak(fn):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    new = peak(lambda: _mod._backward_impl(g, a, w, bias, gate, torch.float32))
    old = peak(old_order)
    assert new <= old + 64 * 2**20


# ---- shapes the forward kernel tiles, operand layouts, the bmm fallback, torch.compile ---------------------------------
def _check_against_plain(a, w, b, resid, gate, tol=2e-2):
    ref_in = [t.detach().clone().requires_grad_() if t is not None else None for t in (a, w, b, resid, gate)]
    new_in = [t.detach().clone().requires_grad_() if t is not None else None for t in (a, w, b, resid, gate)]
    out_ref = _plain(*ref_in)
    out_new = ffn_down_gated_residual(*new_in)
    _assert_forward_matches(out_new, *(t.detach() if t is not None else None for t in ref_in))
    g = torch.randn_like(out_ref)
    out_ref.backward(g)
    out_new.backward(g)
    for name, r, n in zip(["a", "w", "b", "resid", "gate"], ref_in, new_in):
        if r is None:
            continue
        got, want = n.grad.float(), r.grad.float()
        assert (got - want).norm() / want.norm().clamp_min(1e-6) < tol, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("D", [8192 + 320, 3 * 8192 + 64])
def test_channels_beyond_one_kernel_block_are_written(D):
    a, w, b, resid, gate = _inputs("cuda", B=2, S=8, D=D, Fd=64)
    _check_against_plain(a, w, b, resid, gate)


@pytest.mark.parametrize("device", _devices())
def test_non_contiguous_resid_matches_the_plain_expression(device):
    a, w, b, resid, gate = _inputs(device)
    resid_sbd = resid.transpose(0, 1).contiguous().transpose(0, 1)  # [B, S, D] view of an [S, B, D] buffer
    assert not resid_sbd.is_contiguous() and torch.equal(resid_sbd, resid)
    _check_against_plain(a, w, b, resid_sbd, gate)


@pytest.mark.parametrize("device", _devices())
def test_non_contiguous_weight_matches_the_plain_expression(device):
    a, w, b, resid, gate = _inputs(device)
    w_t = w.t().contiguous().t()
    assert not w_t.is_contiguous() and torch.equal(w_t, w)
    _check_against_plain(a, w_t, b, resid, gate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bmm_without_out_dtype_falls_back_to_fp32_inputs(monkeypatch):
    torch.manual_seed(3)
    want = _grads("cuda", 4, 8, "fp32")
    real_bmm = torch.bmm

    def bmm_without_out_dtype(x, y, **kwargs):
        if kwargs:
            raise TypeError("bmm() got an unexpected keyword argument")
        return real_bmm(x, y)

    monkeypatch.setattr(torch, "bmm", bmm_without_out_dtype)
    monkeypatch.setattr(_mod, "_BMM_HAS_OUT_DTYPE", True)
    torch.manual_seed(3)
    got = _grads("cuda", 4, 8, "fp32")
    assert _mod._BMM_HAS_OUT_DTYPE is False
    for n, x, y in zip(["da", "dW", "db", "dresid", "dgate"], got, want):
        assert (x - y).norm() / y.norm().clamp_min(1e-6) < 5e-3, n


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("bias", [True, False])
def test_torch_compile_fullgraph_forward_and_backward(bias):
    torch._dynamo.reset()
    a, w, b, resid, gate = _inputs("cuda", B=2, S=64, D=256, Fd=384, bias=bias)

    def block(a, w, b, resid, gate):
        return ffn_down_gated_residual(a, w, b, resid, gate) * 2

    def run(fn):
        ins = [t.detach().clone().requires_grad_() if t is not None else None for t in (a, w, b, resid, gate)]
        out = fn(*ins)
        out.float().square().sum().backward()
        return [out] + [t.grad for t in ins if t is not None]

    eager = run(block)
    compiled = run(torch.compile(block, fullgraph=True))
    assert torch.equal(compiled[0], eager[0])
    for x, y in zip(compiled[1:], eager[1:]):
        assert (x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-6) < 1e-2


def test_wgrad_dtype_must_be_fp32_or_bf16():
    a, w, b, resid, gate = _inputs("cpu")
    with pytest.raises(ValueError, match="wgrad_dtype"):
        ffn_down_gated_residual(a, w, b, resid, gate, wgrad_dtype=torch.float16)
