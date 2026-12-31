###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch
import torch.nn.functional as F

import primus_turbo.pytorch.ops.normalization as norm_ops
from primus_turbo.pytorch.kernels.normalization import ln_modulate_impl
from primus_turbo.pytorch.ops.normalization import (
    LN_MODULATE_SINGLE_PASS,
    LN_MODULATE_STRIDED,
    ln_modulate,
)

_CUDA = torch.cuda.is_available()
requires_gpu = pytest.mark.skipif(not _CUDA, reason="needs a GPU")
_TOL = {torch.bfloat16: 6e-3, torch.float16: 1e-3, torch.float32: 2e-5}


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def _inputs(S, B, H, dtype, mod_rows=6, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((S, B, H), generator=g).to(dtype).cuda()
    mods = (0.5 * torch.randn(B, mod_rows * H, generator=g)).to(dtype).cuda()  # one modulation GEMM output
    return x, mods[:, H : 2 * H], mods[:, :H]  # scale, shift: chunks with row stride mod_rows * H


def _run(x, scale, shift, eps=1e-6, seed=1, **kw):
    xs, sc, sh = (t.detach().clone().requires_grad_() for t in (x, scale, shift))
    out = ln_modulate(xs, sc, sh, eps, **kw)
    g = torch.randn(out.shape, generator=torch.Generator(device="cpu").manual_seed(seed)).to(out.dtype).cuda()
    out.backward(g)
    return out, xs.grad, sc.grad, sh.grad, g


# ------------------------------------------------------------------------------------------------ CPU
def test_options_map_to_opts(monkeypatch):
    seen = []

    def fake(x, scale, shift, eps, opts):
        seen.append((eps, opts))
        return (x,)

    monkeypatch.setattr(norm_ops, "ln_modulate_op", fake)
    monkeypatch.setattr(norm_ops, "ln_modulate_transparent_op", lambda *a: seen.append("v2") or (a[0],))
    z = torch.zeros(2, 2, 8)
    ln_modulate(z, z[0], z[0], 1e-5)
    ln_modulate(z, z[0], z[0], 1e-5, strided_mod=False)
    ln_modulate(z, z[0], z[0], 1e-5, single_pass_bwd=False)
    ln_modulate(z, z[0], z[0], 1e-5, strided_mod=False, single_pass_bwd=False)
    ln_modulate(z, z[0], z[0], 1e-5, transparent=True)
    assert seen == [
        (1e-5, LN_MODULATE_STRIDED | LN_MODULATE_SINGLE_PASS),
        (1e-5, LN_MODULATE_SINGLE_PASS),
        (1e-5, LN_MODULATE_STRIDED),
        (1e-5, 0),
        "v2",
    ]


def test_unknown_option_bits_raise():
    with pytest.raises(ValueError, match="unknown option bits"):
        ln_modulate_impl.check_opts(4)
    ln_modulate_impl.check_opts(0)
    ln_modulate_impl.check_opts(LN_MODULATE_STRIDED | LN_MODULATE_SINGLE_PASS)


def test_ops_are_registered():
    for name in (
        "ln_modulate",
        "ln_modulate_backward",
        "ln_modulate_backward2",
        "ln_modulate_v2",
        "ln_modulate_backward_v2",
    ):
        assert hasattr(torch.ops.primus_turbo, name), name


def test_meta_shapes():
    """The fake (meta) implementations give the kernels' shapes, dtypes and contiguous strides."""
    x = torch.empty(32, 4, 64, dtype=torch.bfloat16, device="meta").transpose(0, 1).transpose(0, 1)
    s = torch.empty(4, 64, dtype=torch.bfloat16, device="meta")
    for op in (torch.ops.primus_turbo.ln_modulate, torch.ops.primus_turbo.ln_modulate_v2):
        out, mean, rstd = op(x, s, s, 1e-6, LN_MODULATE_STRIDED | LN_MODULATE_SINGLE_PASS)
        assert out.shape == x.shape and out.dtype == x.dtype and out.is_contiguous()
        assert mean.shape == rstd.shape == (128,) and mean.dtype == torch.float32
    for op in (torch.ops.primus_turbo.ln_modulate_backward, torch.ops.primus_turbo.ln_modulate_backward_v2):
        dx, dsc, dsh = op(out, x, mean, rstd, s, 3)
        assert dx.shape == x.shape and dsc.shape == dsh.shape == s.shape and dsc.dtype == s.dtype
    dx, dsc, dsh = torch.ops.primus_turbo.ln_modulate_backward2(out, out, x, mean, rstd, s, 3)
    assert dx.shape == x.shape and dsc.shape == s.shape


# ------------------------------------------------------------------------------------------------ GPU
@requires_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("strided_mod", [True, False])
@pytest.mark.parametrize("single_pass_bwd", [True, False])
@pytest.mark.parametrize("S,B,H", [(64, 4, 3072), (37, 3, 1000)])
def test_against_fp64(dtype, strided_mod, single_pass_bwd, S, B, H):
    x, scale, shift = _inputs(S, B, H, dtype)
    out, dx, dsc, dsh, g = _run(x, scale, shift, strided_mod=strided_mod, single_pass_bwd=single_pass_bwd)
    xr, scr, shr = (t.detach().double().requires_grad_() for t in (x, scale.contiguous(), shift.contiguous()))
    ref = F.layer_norm(xr, (H,), eps=1e-6) * (1 + scr[None]) + shr[None]
    ref.backward(g.double())
    for name, a, b in (
        ("y", out, ref),
        ("dx", dx, xr.grad),
        ("dscale", dsc, scr.grad),
        ("dshift", dsh, shr.grad),
    ):
        assert _rel(a, b) < _TOL[dtype], (name, _rel(a, b))


@requires_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_options_keep_the_values(dtype):
    """strided_mod reads the same values in place (bit-identical); the single-pass backward's dx is
    bit-identical to the two-kernel dx in BF16 (FP16: within an ulp), and dscale / dshift only regroup fp32 sums."""
    x, scale, shift = _inputs(128, 8, 3072, dtype)
    a = _run(x, scale, shift, strided_mod=False, single_pass_bwd=False)
    b = _run(x, scale, shift, strided_mod=True, single_pass_bwd=False)
    c = _run(x, scale, shift, strided_mod=True, single_pass_bwd=True)
    for i in range(4):
        assert torch.equal(a[i], b[i])
    assert torch.equal(a[0], c[0])
    if dtype == torch.bfloat16:
        assert torch.equal(a[1], c[1])
    else:
        assert _rel(c[1], a[1]) < 1e-3
    for i in (2, 3):
        assert _rel(c[i], a[i]) < 4e-3


@requires_gpu
def test_backward2_sums_while_loading():
    x, scale, shift = _inputs(64, 4, 3072, torch.bfloat16)
    opts = LN_MODULATE_STRIDED | LN_MODULATE_SINGLE_PASS
    out, mean, rstd = torch.ops.primus_turbo.ln_modulate(x, scale, shift, 1e-6, opts)
    ga, gb = torch.randn_like(out), torch.randn_like(out)
    one = torch.ops.primus_turbo.ln_modulate_backward(ga + gb, x, mean, rstd, scale, opts)
    two = torch.ops.primus_turbo.ln_modulate_backward2(ga, gb, x, mean, rstd, scale, opts)
    assert all(torch.equal(p, q) for p, q in zip(one, two))
    # without the single pass the sum is formed first
    one = torch.ops.primus_turbo.ln_modulate_backward(ga + gb, x, mean, rstd, scale, 0)
    two = torch.ops.primus_turbo.ln_modulate_backward2(ga, gb, x, mean, rstd, scale, 0)
    assert all(torch.equal(p, q) for p, q in zip(one, two))


@requires_gpu
def test_transparent_matches_opaque():
    x, scale, shift = _inputs(64, 4, 3072, torch.bfloat16)
    a = _run(x, scale, shift)
    b = _run(x, scale, shift, transparent=True)
    assert all(torch.equal(p, q) for p, q in zip(a, b))


@requires_gpu
def test_wide_rows_take_the_fallbacks():
    """H = 5000: single-pass would need a 8192-wide tile, so the two-kernel backward runs; H = 9000 > 8192: eager."""
    for H in (5000, 9000):
        x, scale, shift = _inputs(16, 2, H, torch.bfloat16, mod_rows=2)
        out, dx, dsc, dsh, g = _run(x, scale, shift)
        xr, scr, shr = (
            t.detach().double().requires_grad_() for t in (x, scale.contiguous(), shift.contiguous())
        )
        ref = F.layer_norm(xr, (H,), eps=1e-6) * (1 + scr[None]) + shr[None]
        ref.backward(g.double())
        for a, b in ((out, ref), (dx, xr.grad), (dsc, scr.grad), (dsh, shr.grad)):
            assert _rel(a, b) < _TOL[torch.bfloat16]


@requires_gpu
def test_deterministic_and_compile():
    x, scale, shift = _inputs(128, 8, 3072, torch.bfloat16)
    a = _run(x, scale, shift)
    b = _run(x, scale, shift)
    assert all(torch.equal(p, q) for p, q in zip(a, b))

    def f(x, sc, sh):
        return ln_modulate(x, sc, sh, 1e-6).float().square().sum()

    def grads(fn):
        leaves = [t.detach().clone().requires_grad_() for t in (x, scale, shift)]
        fn(*leaves).backward()
        return [t.grad for t in leaves]

    for p, q in zip(grads(f), grads(torch.compile(f, fullgraph=True))):
        assert torch.equal(p, q)


@requires_gpu
def test_fake_tensors_match_real():
    from torch._subclasses.fake_tensor import FakeTensorMode

    x, scale, shift = _inputs(32, 4, 3072, torch.bfloat16)
    opts = LN_MODULATE_STRIDED | LN_MODULATE_SINGLE_PASS
    real = torch.ops.primus_turbo.ln_modulate(x, scale, shift, 1e-6, opts)
    breal = torch.ops.primus_turbo.ln_modulate_backward(real[0], x, real[1], real[2], scale, opts)
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        fx_, fs, fh = (mode.from_tensor(t) for t in (x, scale, shift))
        fake = torch.ops.primus_turbo.ln_modulate(fx_, fs, fh, 1e-6, opts)
        bfake = torch.ops.primus_turbo.ln_modulate_backward(fake[0], fx_, fake[1], fake[2], fs, opts)
    for r, f in zip(list(real) + list(breal), list(fake) + list(bfake)):
        assert r.shape == f.shape and r.dtype == f.dtype and r.stride() == f.stride()


@requires_gpu
def test_validation():
    x = torch.zeros(4, 2, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"\[B, H\]"):  # a broadcast scale must be expanded
        ln_modulate(x, torch.zeros(1, 64, device="cuda", dtype=torch.bfloat16), x[0])
    with pytest.raises(ValueError, match="unknown option bits"):
        torch.ops.primus_turbo.ln_modulate(x, x[0], x[0], 1e-6, 4)
    with pytest.raises(ValueError, match="mean"):
        torch.ops.primus_turbo.ln_modulate_backward(
            x, x, torch.zeros(3, device="cuda"), torch.zeros(8, device="cuda"), x[0], 0
        )


def test_eager_forward_returns_x_dtype():
    """The eager formula (H > 8192, non-3-D x) keeps x's dtype with FP32 scale / shift, as the kernel and fake paths do."""
    x = torch.randn(2, 3, 16).bfloat16()
    scale, shift = torch.randn(3, 16), torch.randn(3, 16)  # FP32
    out, mean, rstd = ln_modulate_impl._fwd_eager(x, scale, shift, 1e-6)
    assert out.dtype == torch.bfloat16 and mean.dtype == rstd.dtype == torch.float32
    out2, _, _ = ln_modulate_impl._fwd_eager(x[0], scale, shift, 1e-6)  # 2-D x
    assert out2.dtype == torch.bfloat16 and out2.shape == x[0].shape


@requires_gpu
def test_eager_path_op_dtype_wide_rows():
    """H = 9000 takes the eager path through the registered op: BF16 x, FP32 scale / shift gives a BF16 output."""
    x, _, _ = _inputs(4, 2, 9000, torch.bfloat16, mod_rows=2)
    scale, shift = (0.5 * torch.randn(2, 9000, device="cuda"), 0.5 * torch.randn(2, 9000, device="cuda"))
    out, mean, rstd = torch.ops.primus_turbo.ln_modulate(x, scale, shift, 1e-6, 0)
    assert out.dtype == torch.bfloat16
    assert out.dtype == ln_modulate_impl._fwd_fake(x, scale, shift, 1e-6)[0].dtype


def test_eager_backward_2d_x_keeps_scale_shape():
    """2-D x [B, H] with scale [B, H] has nothing to reduce: dscale / dshift are [B, H], not scalars."""
    B, H = 3, 16
    x = torch.randn(B, H, dtype=torch.float64)
    scale, shift, g = (
        torch.randn(B, H, dtype=torch.float64),
        torch.randn(B, H, dtype=torch.float64),
        torch.randn(B, H, dtype=torch.float64),
    )
    xr, scr, shr = (t.clone().requires_grad_() for t in (x, scale, shift))
    ref = F.layer_norm(xr, (H,), eps=1e-6) * (1 + scr) + shr
    ref.backward(g)
    _, mean, rstd = ln_modulate_impl._fwd_eager(x, scale, shift, 1e-6)
    dx, dscale, dshift = ln_modulate_impl._bwd_eager(g, x, mean, rstd, scale)
    assert dscale.shape == dshift.shape == scale.shape
    for a, b in ((dx, xr.grad), (dscale, scr.grad), (dshift, shr.grad)):
        assert _rel(a, b) < 1e-5
    # a [H] scale on 2-D x still reduces over the leading dim
    _, dsc1, dsh1 = ln_modulate_impl._bwd_eager(g, x, mean, rstd, scale[0])
    assert dsc1.shape == dsh1.shape == (H,)
