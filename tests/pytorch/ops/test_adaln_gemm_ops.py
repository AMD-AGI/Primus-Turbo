###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""torch ops over the FlyDSL AdaLN GEMMs: ``primus_turbo.pytorch.kernels.gemm.adaln_gemm_impl``.

* Host: the supported family, the fake (meta) implementations under FakeTensorMode, the ops
  are registered under ``torch.ops.primus_turbo`` and exported from ``primus_turbo.pytorch.ops``; the
  pointer ``adaln_gemm_wgrad_out`` records for ``record_ownership`` under ``torch.compile`` (the kernel
  replaced by a CPU stand-in).
* gfx950: each op bitwise equal to the kernel entry it wraps, and to an fp64 reference at torch's error;
  misaligned / non-contiguous operands and ``out`` give the same bits; ``adaln_gemm_wgrad_out`` overwrites
  only ``out`` and records ownership when asked, also inside ``torch.compile``; inside ``torch.compile`` the
  ops give the eager bits.
"""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from primus_turbo.pytorch.kernels.gemm import adaln_gemm_impl as I

K = 3072
NS = (18432, 9216)


def test_supported_set():
    """All three passes, or one (the op-level form of the kernel entry's per-pass check)."""
    for m in (1, 32):
        for n in NS:
            assert I.adaln_gemm_supported(m, n, K)
    assert I.adaln_gemm_supported(32, 14592, 2432)
    assert I.ADALN_M_MAX == 64
    assert not I.adaln_gemm_supported(64, 9216, K)  # the dgrad stops at M 32
    assert I.adaln_gemm_supported(64, 9216, K, "fwd") and I.adaln_gemm_supported(64, 9216, K, "wgrad")
    assert not I.adaln_gemm_supported(64, 9216, K, "dgrad")
    assert not I.adaln_gemm_supported(65, 9216, K, "fwd")
    assert not I.adaln_gemm_supported(0, 9216, K)
    assert not I.adaln_gemm_supported(32, 9216 + 128, K)
    assert not I.adaln_gemm_supported(32, 9216, K + 64)


def test_registered():
    from primus_turbo.pytorch import ops

    for name in ("adaln_gemm_fwd", "adaln_gemm_dgrad", "adaln_gemm_wgrad", "adaln_gemm_wgrad_out"):
        assert hasattr(torch.ops.primus_turbo, name)
        assert getattr(ops, name) is getattr(I, name)


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_compiled_wgrad_out_records_the_callers_buffer(backend, monkeypatch):
    """``record_ownership`` records the pointer of the buffer the op is called with; under Inductor (which
    applies the mutation of a graph input in place) that is the caller's ``out``. The FlyDSL kernel is
    replaced by a CPU stand-in, so this runs anywhere."""
    from primus_turbo.pytorch.core import grad_ownership

    class _Kernels:
        @staticmethod
        def adaln_wgrad(dy, x, out):
            return out.copy_(dy.T @ x)

    monkeypatch.setattr(I, "_kernels", lambda: _Kernels)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    lib = torch.library.Library("primus_turbo", "IMPL")  # a CPU kernel for this test only
    lib.impl("adaln_gemm_wgrad_out", I.adaln_gemm_wgrad_out._init_fn, "CPU")

    def f(dy, x, mg):
        torch.ops.primus_turbo.adaln_gemm_wgrad_out(dy, x, mg, True)
        return dy.sum()

    try:
        torch._dynamo.reset()
        grad_ownership.begin_step()
        dy, x = torch.randn(32, 64, dtype=torch.bfloat16), torch.randn(32, 48, dtype=torch.bfloat16)
        mg = torch.zeros(64, 48, dtype=torch.bfloat16)
        torch.compile(f, backend=backend, fullgraph=True)(dy, x, mg)
        assert grad_ownership.begin_step() == frozenset({(mg.data_ptr(), mg.numel(), mg.dtype)})
        assert torch.equal(mg, dy.T @ x)
    finally:
        torch._dynamo.reset()
        lib._destroy()


def test_fake_shapes():
    with FakeTensorMode():
        bf = dict(dtype=torch.bfloat16, device="meta")
        x, w, b, dy = (torch.empty(32, K, **bf), torch.empty(9216, K, **bf), torch.empty(9216, **bf),
                       torch.empty(32, 9216, **bf))  # fmt: skip
        assert I.adaln_gemm_fwd(x, w, b).shape == (32, 9216)
        assert I.adaln_gemm_dgrad(dy, w).shape == (32, K)
        assert I.adaln_gemm_wgrad(dy, x).shape == (9216, K)
        assert I.adaln_gemm_wgrad_out(dy, x, torch.empty(9216, K, **bf), True) is None


# ── gfx950 ────────────────────────────────────────────────────────────────────


def _is_gfx950():
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"
    )


gpu = pytest.mark.skipif(not _is_gfx950(), reason="gfx950 only")


def _operands(N, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(32, K, dtype=torch.bfloat16, device="cuda", generator=g)
    w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda", generator=g) * 0.02
    bias = torch.randn(N, dtype=torch.bfloat16, device="cuda", generator=g)
    dy = torch.randn(32, N, dtype=torch.bfloat16, device="cuda", generator=g)
    return x, w, bias, dy


def _bits(t):
    return t.contiguous().view(torch.int16)


def _ops(pass_, x, w, bias, dy):
    return {
        "fwd": lambda: I.adaln_gemm_fwd(x, w, bias),
        "dgrad": lambda: I.adaln_gemm_dgrad(dy, w),
        "wgrad": lambda: I.adaln_gemm_wgrad(dy, x),
    }[pass_]()


def _kernel(pass_, x, w, bias, dy):
    A = I._kernels()
    N = w.size(0)
    if pass_ == "fwd":
        return A.adaln_fwd(x, w, bias, torch.empty(32, N, dtype=torch.bfloat16, device="cuda"))
    if pass_ == "dgrad":
        return A.adaln_dgrad(dy, w, torch.empty(32, K, dtype=torch.bfloat16, device="cuda"))
    return A.adaln_wgrad(dy, x, torch.empty(N, K, dtype=torch.bfloat16, device="cuda"))


@gpu
@pytest.mark.parametrize("N", NS)
@pytest.mark.parametrize("pass_", ["fwd", "dgrad", "wgrad"])
def test_op_bitwise_vs_kernels_and_fp64(pass_, N):
    x, w, bias, dy = _operands(N, 11 * N + len(pass_))
    out = _ops(pass_, x, w, bias, dy)
    assert torch.equal(_bits(out), _bits(_kernel(pass_, x, w, bias, dy)))
    gold = {
        "fwd": lambda: x.double() @ w.double().T + bias.double(),
        "dgrad": lambda: dy.double() @ w.double(),
        "wgrad": lambda: dy.double().T @ x.double(),
    }[pass_]()
    ref = {"fwd": lambda: torch.addmm(bias, x, w.T), "dgrad": lambda: dy @ w, "wgrad": lambda: dy.T @ x}[
        pass_
    ]()

    def err(t):
        return ((t.double() - gold).abs().max() / gold.abs().max()).item()

    assert err(out) <= 1.5 * err(ref) + 1e-3


@gpu
def test_misaligned_and_strided_operands():
    N = 9216
    x, w, bias, dy = _operands(N, 3)
    want = [I.adaln_gemm_fwd(x, w, bias), I.adaln_gemm_dgrad(dy, w), I.adaln_gemm_wgrad(dy, x)]

    def shifted(t):  # same values at an address 2 bytes off a 16-byte boundary
        flat = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
        v = flat[1:].view(t.shape)
        v.copy_(t)
        return v

    def strided(t):  # same values, non-contiguous
        return t.T.contiguous().T

    for f in (shifted, strided):
        got = [
            I.adaln_gemm_fwd(f(x), f(w), shifted(bias)),
            I.adaln_gemm_dgrad(f(dy), f(w)),
            I.adaln_gemm_wgrad(f(dy), f(x)),
        ]
        for a, b in zip(got, want):
            assert torch.equal(_bits(a), _bits(b))


@gpu
@pytest.mark.parametrize("aligned", [True, False])
def test_wgrad_out_overwrites_only_out_and_records(aligned):
    from primus_turbo.pytorch.core import grad_ownership

    N = 9216
    x, w, bias, dy = _operands(N, 9)
    pad = 64 if aligned else 1  # elements before the slice: 128 B (aligned) or 2 B (misaligned)
    big = torch.full((N * K + 2 * pad,), 7.0, dtype=torch.bfloat16, device="cuda")
    out = big[pad : pad + N * K].view(N, K)  # a slice of a flat buffer, like a main_grad
    grad_ownership.begin_step()
    I.adaln_gemm_wgrad_out(dy, x, out, False)
    assert grad_ownership.begin_step() == frozenset()
    out.fill_(-3.0)
    I.adaln_gemm_wgrad_out(dy, x, out, True)
    assert grad_ownership.begin_step() == frozenset({(out.data_ptr(), out.numel(), out.dtype)})
    assert torch.equal(_bits(out), _bits(I.adaln_gemm_wgrad(dy, x)))
    assert torch.equal(big[:pad], torch.full_like(big[:pad], 7.0))
    assert torch.equal(big[pad + N * K :], torch.full_like(big[pad + N * K :], 7.0))
    with pytest.raises(ValueError, match="out must be"):
        I.adaln_gemm_wgrad_out(dy, x, torch.empty(N, K, dtype=torch.float32, device="cuda"))


@gpu
def test_compiled_matches_eager():
    N = 18432
    x, w, bias, dy = _operands(N, 21)
    mg = torch.zeros(N, K, dtype=torch.bfloat16, device="cuda")

    def f(x, w, bias, dy, mg):
        y = torch.ops.primus_turbo.adaln_gemm_fwd(x, w, bias)
        dx = torch.ops.primus_turbo.adaln_gemm_dgrad(dy, w)
        torch.ops.primus_turbo.adaln_gemm_wgrad_out(dy, x, mg, False)
        return y, dx

    y, dx = torch.compile(f, fullgraph=True)(x, w, bias, dy, mg)
    assert torch.equal(_bits(y), _bits(I.adaln_gemm_fwd(x, w, bias)))
    assert torch.equal(_bits(dx), _bits(I.adaln_gemm_dgrad(dy, w)))
    assert torch.equal(_bits(mg), _bits(I.adaln_gemm_wgrad(dy, x)))


@gpu
def test_compiled_wgrad_out_records_main_grad():
    from primus_turbo.pytorch.core import grad_ownership

    N = 9216
    x, w, bias, dy = _operands(N, 23)
    mg = torch.zeros(N, K, dtype=torch.bfloat16, device="cuda")

    def f(dy, x, mg):
        torch.ops.primus_turbo.adaln_gemm_wgrad_out(dy, x, mg, True)

    torch._dynamo.reset()
    grad_ownership.begin_step()
    torch.compile(f, fullgraph=True)(dy, x, mg)
    assert grad_ownership.begin_step() == frozenset({(mg.data_ptr(), mg.numel(), mg.dtype)})
    assert torch.equal(_bits(mg), _bits(I.adaln_gemm_wgrad(dy, x)))
    torch._dynamo.reset()
