###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""CPU tests of the MXFP8 experiment knobs (ops/mxq_knobs.py): the shrink fix (PRIMUS_TURBO_MXQ_SHRINK_FIX), the
stochastic-rounding reference of the quant kernel (PRIMUS_TURBO_MXQ_SR) and the BF16 backward
(PRIMUS_TURBO_MXFP8_BWD_BF16). Shapes: the FLUX.1 census K = 3072 / 12288 / 15360. The gfx1250 checks (kernel vs these
references, default path bit-identical) are in tests/pytorch/ops/gpu_check_mxq_knobs.py."""
import importlib.util
import os
import sys
import types

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_OPS = os.path.join(_HERE, "..", "..", "..", "primus_turbo", "pytorch", "ops")


def _load():
    """mxq_knobs and scheme2; by file path (stub parent packages) when the built package cannot be imported."""
    try:
        from primus_turbo.pytorch.ops import mxq_knobs, scheme2

        return mxq_knobs, scheme2
    except Exception:
        pass
    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.ops"):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = []
    mods = {}
    for n in ("scheme2", "mxq_knobs"):
        spec = importlib.util.spec_from_file_location(f"primus_turbo.pytorch.ops.{n}", os.path.join(_OPS, f"{n}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        setattr(sys.modules["primus_turbo.pytorch.ops"], n, m)
        mods[n] = m
    return mods["mxq_knobs"], mods["scheme2"]


K_, S2 = _load()
KS = (3072, 12288, 15360)


def _x(R, K, seed, heavy=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(R, K, generator=g)
    if heavy:  # per-row scales over 3 decades + a few outliers per row (activation-like)
        x = x * torch.exp(torch.randn(R, 1, generator=g) * 1.5)
        idx = torch.randint(0, K, (R, 8), generator=g)
        x.scatter_(1, idx, x.gather(1, idx) * 20)
    return x.to(torch.bfloat16)


def _proj(xq, x):
    """sum(xq * x) / sum(x * x) - 1 (fp64)."""
    xq, x = xq.double(), x.double()
    return ((xq * x).sum() / (x * x).sum() - 1).item()


# ------------------------------------------------------------------ knob flags
def test_flags_default_off():
    for v in ("PRIMUS_TURBO_MXQ_SHRINK_FIX", "PRIMUS_TURBO_MXQ_SR", "PRIMUS_TURBO_MXFP8_BWD_BF16"):
        assert os.environ.get(v, "") in ("", "0"), f"run the tests with {v} unset"
    assert not (K_.SHRINK_FIX or K_.SR or K_.BWD_BF16 or K_.any_on())


# ------------------------------------------------------------------ the shrink (RNE) and the fix
@pytest.mark.parametrize("K", KS)
def test_rne_shrink_and_fix_per_operand(K):
    x = _x(256, K, 1)
    q8, e = K_.mx_quant_ref(x)
    dq = K_.dequant(q8, e)
    p = _proj(dq, x)
    assert -1.2e-3 < p < -5e-4, p  # RNE: -7.4e-4 on fp64 Gaussian data, ~ -9e-4 on bf16 Gaussian data
    c = K_.shrink_c(x, q8, e)
    assert abs(_proj(dq * c, x)) < 1e-6  # c makes the copy's projection on x exact


def _t(R, K, seed, dof=4.0):
    """Student-t rows (heavy tails, no outlier structure)."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(R, K, generator=g)
    u = torch.randn(R, K, int(dof), generator=g).pow(2).sum(-1) / dof
    return (z / u.sqrt()).to(torch.bfloat16)


def _gemm_proj(x, w, kx=None, kw=None, fix=False, out_bf16=False):
    """Sum(Y_q Y) / Sum(Y Y) - 1 of Y_q = X_q W_q^T (fp32 accumulate, as the GEMM) vs Y = X W^T (fp32)."""
    y = x.float() @ w.float().t()
    xq, ex = K_.mx_quant_ref(x, key=kx)
    wq, ew = K_.mx_quant_ref(w, key=kw)
    yq = K_.dequant(xq, ex) @ K_.dequant(wq, ew).t()
    if fix:
        c = K_.shrink_c(x, xq, ex) * K_.shrink_c(w, wq, ew)
        yq = K_.scale_to(yq, c, torch.bfloat16 if out_bf16 else torch.float32)
    elif out_bf16:
        yq = yq.to(torch.bfloat16)
    return _proj(yq.float(), y)


@pytest.mark.parametrize("K", KS)
@pytest.mark.parametrize("dist", ["gauss", "t4"])
def test_shrink_fix_gemm_output(K, dist):
    """Sum(Y_q Y) / Sum(Y Y) - 1 vs the fp32 reference Y = X W^T: RNE ~ -1.5e-3 (two operands); with c_X c_W ~ 0,
    also after the one rounding of the fp32 GEMM output into bf16 (the production path)."""
    M, N = 512, 1024
    x = _x(M, K, 2) if dist == "gauss" else _t(M, K, 2)
    w = _x(N, K, 3) * 0.02
    p_rne = _gemm_proj(x, w)
    p_fix = _gemm_proj(x, w, fix=True)
    p_fix16 = _gemm_proj(x, w, fix=True, out_bf16=True)
    p_rne16 = _gemm_proj(x, w, out_bf16=True)
    assert p_rne < -1.0e-3 and p_rne16 < -1.0e-3, (p_rne, p_rne16)
    assert abs(p_fix) < 1e-4 and abs(p_fix16) < 1e-4, (p_rne, p_fix, p_fix16)


@pytest.mark.parametrize("K", KS)
def test_shrink_fix_transposed_copies(K):
    """wgrad dW = dY^T X from the transposed copies (1x32 along tokens), each with its own c; dgrad dX = dY W from the
    dY row copy and the W^T copy."""
    M, N = 2048, 512
    gy, x = _x(M, N, 4) * 1e-3, _x(M, K, 5)
    w = _x(N, K, 16) * 0.02
    gt8, egt = K_.mx_quant_ref(gy.t().contiguous())
    xt8, ext = K_.mx_quant_ref(x.t().contiguous())
    ct_g, ct_x = K_.shrink_c(gy.t(), gt8, egt), K_.shrink_c(x.t(), xt8, ext)
    dw = gy.float().t() @ x.float()
    dwq = K_.dequant(gt8, egt) @ K_.dequant(xt8, ext).t()
    p_rne, p_fix = _proj(dwq, dw), _proj(dwq * (ct_g * ct_x), dw)
    assert p_rne < -1.0e-3 and abs(p_fix) < 1e-4, (p_rne, p_fix)
    xr8, exr = K_.mx_quant_ref(x)
    # row and column copies: E4M3 rounding of a normal-range element does not depend on the power-of-two block scale,
    # so the two c differ only through the elements that fall to subnormals (none to speak of here)
    assert abs(K_.shrink_c(x, xr8, exr).item() - ct_x.item()) < 1e-5
    gr8, egr = K_.mx_quant_ref(gy)
    wt8, ewt = K_.mx_quant_ref(w.t().contiguous())
    dx = gy.float() @ w.float()
    dxq = K_.dequant(gr8, egr) @ K_.dequant(wt8, ewt).t()
    c = K_.shrink_c(gy, gr8, egr) * K_.shrink_c(w.t(), wt8, ewt)
    p_rne, p_fix = _proj(dxq, dx), _proj(dxq * c, dx)
    assert p_rne < -1.0e-3 and abs(p_fix) < 1e-4, (p_rne, p_fix)


def test_shrink_fix_padded_rows():
    """Modulation Linears: M padded to 1024 rows of zeros. The zero rows add nothing to either sum: c is unchanged."""
    B, K = 16, 3072
    x = _x(B, K, 6, heavy=True)
    xp = torch.cat([x, torch.zeros(1024 - B, K, dtype=x.dtype)])
    q8, e = K_.mx_quant_ref(x)
    q8p, ep = K_.mx_quant_ref(xp)
    assert torch.equal(q8p[:B].view(torch.uint8), q8.view(torch.uint8))
    assert (q8p[B:].view(torch.uint8) == 0).all()
    c, cp = K_.shrink_c(x, q8, e), K_.shrink_c(xp, q8p, ep)
    assert abs(c.item() - cp.item()) <= 2e-7 * abs(c.item()), (c.item(), cp.item())
    # transposed copy (wgrad operand, 1x32 along the padded token dim): the B real rows share a block with zeros
    xt32 = torch.cat([x, torch.zeros(32 - B, K, dtype=x.dtype)]).t().contiguous()
    q8t, et = K_.mx_quant_ref(xt32)
    q8tp, etp = K_.mx_quant_ref(xp.t().contiguous())
    ct, ctp = K_.shrink_c(xt32, q8t, et), K_.shrink_c(xp.t(), q8tp, etp)
    assert abs(ct.item() - ctp.item()) <= 2e-7 * abs(ct.item()), (ct.item(), ctp.item())


def test_shrink_c_degenerate():
    z = torch.zeros(128, 256, dtype=torch.bfloat16)
    q8, e = K_.mx_quant_ref(z)
    assert K_.shrink_c(z, q8, e).item() == 1.0


def test_scale_needs_fp32_output():
    """c - 1 ~ 7e-4 is below half a bf16 ulp: scaling a bf16 GEMM output by c is a no-op, so the rescaled GEMMs write
    fp32 and round once after the multiply (scale_to)."""
    y32 = torch.randn(256, 512, generator=torch.Generator().manual_seed(7))
    c = torch.tensor(1.00074, dtype=torch.float32)
    y16 = y32.to(torch.bfloat16)
    assert torch.equal((y16.float() * c).to(torch.bfloat16), y16)  # the no-op
    out = K_.scale_to(y32.clone(), c, torch.bfloat16)
    assert torch.equal(out, (y32 * c).to(torch.bfloat16))
    frac = (out != y16).float().mean().item()
    assert 0.05 < frac < 0.5, frac
    assert abs(_proj(out.float(), y32) - (c.item() - 1)) < 1e-4


def test_unpack_scales_layout():
    """unpack_scales inverts the documented dsv4up packing packed[r // 128, (k32 // 4) * 512 + (r % 32) * 16 +
    ((r % 128) // 32) * 4 + k32 % 4]."""
    R, K = 256, 512
    e = torch.randint(0, 255, (R, K // 32), dtype=torch.uint8)
    packed = torch.empty(R // 128, K * 4, dtype=torch.uint8)
    r = torch.arange(R).view(R, 1)
    k32 = torch.arange(K // 32).view(1, K // 32)
    col = (k32 // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k32 % 4
    packed[(r // 128).expand(R, K // 32), col] = e
    assert torch.equal(K_.unpack_scales(packed, R, K), e)


# ------------------------------------------------------------------ stochastic rounding
def _e4m3_grid():
    v = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    v = v[torch.isfinite(v) & (v >= 0)]
    return torch.unique(v)


def test_sr_exact_expectation_over_full_dither():
    """For each value, enumerate all 2^20 dithers: the result is on the E4M3 grid, it is one of the two neighbours,
    and its mean is the value (exact in the normal range; within 2^-20 of a subnormal ulp below 2^-6)."""
    grid = _e4m3_grid()
    g = torch.Generator().manual_seed(8)
    vals = [0.0, 2.0 ** -6, 448.0, 447.9, 416.5, 1.0, 1.0 + 2 ** -20, 2.0 - 2 ** -21, 0.9999, 2 ** -6 - 2 ** -24,
            2 ** -6 + 2 ** -26, 3 * 2 ** -9 + 2 ** -15, 2 ** -12, 2 ** -30, 7.3, 255.9, 256.1]
    vals += (torch.rand(24, generator=g) * 448).tolist() + (torch.rand(8, generator=g) * 2 ** -6).tolist()
    h = torch.arange(1 << 20, dtype=torch.int64) << 12
    for v in vals:
        for s in (1.0, -1.0):
            q = torch.full((1 << 20,), s * v, dtype=torch.float32)
            out = K_.sr_round_ref(q, h)
            a = out.abs()
            assert torch.isin(a, grid).all(), v
            lo = grid[grid <= abs(v)].max()
            hi = grid[grid >= abs(v)].min()
            assert ((a == lo) | (a == hi)).all(), v
            assert torch.equal(out.to(torch.float8_e4m3fn).float(), out)  # exact in E4M3: the cast does not round
            mean = out.double().mean().item()
            qv = torch.tensor(s * v, dtype=torch.float32).item()
            ulp = (hi - lo).item() if hi > lo else 1.0
            tol = 0.0 if abs(v) >= 2 ** -6 else 2.0 ** -19 * ulp
            assert abs(mean - qv) <= tol, (v, mean, qv)


def test_sr_zero_stays_zero():
    x = _x(64, 3072, 9)
    x[:, 512:1024] = 0
    x[5] = 0
    q8, _ = K_.mx_quant_ref(x, key=0x1234567)
    assert (q8.view(torch.uint8)[x == 0] & 0x7F == 0).all()
    q8t, _ = K_.mx_quant_ref(x.t().contiguous(), key=0x7654321, col_copy=True)
    assert (q8t.view(torch.uint8)[x.t() == 0] & 0x7F == 0).all()


@pytest.mark.parametrize("K", KS)
def test_sr_unbiased_and_deterministic(K):
    """E[q | x] = x: over 32 keys the projection bias is within 4 standard errors of 0 (RNE: -7e-4..-9e-4, far
    outside); per element (heavy-tailed data) the mean over the keys stays within 5 sigma; same key -> same bytes."""
    x = _x(128, K, 10)
    n = 32
    ps = []
    for i in range(n):
        q8, e = K_.mx_quant_ref(x, key=K_._i32(0x9E3779B1 * (i + 1)))
        ps.append(_proj(K_.dequant(q8, e), x))
    t = torch.tensor(ps, dtype=torch.float64)
    p, se = t.mean().item(), (t.std() / n ** 0.5).item()
    q8r, er = K_.mx_quant_ref(x)
    p_rne = _proj(K_.dequant(q8r, er), x)
    assert p_rne < -5e-4 and p_rne < -20 * se, (p_rne, se)
    assert abs(p) < 4 * se + 1e-6, (p, se, p_rne)
    # per element, heavy-tailed data
    xh = _x(64, K, 17, heavy=True)
    xf = xh.float()
    acc = torch.zeros_like(xf, dtype=torch.float64)
    for i in range(n):
        q8, e = K_.mx_quant_ref(xh, key=K_._i32(0x7F4A7C15 * (i + 1)))
        acc += K_.dequant(q8, e).double()
    _, e = K_.mx_quant_ref(xh)
    p2e = torch.exp2(e.float()).repeat_interleave(32, dim=1)
    a = xf.abs() / p2e  # scaled block values
    ulp_s = torch.where(a < 2 ** -6, torch.full_like(a, 2 ** -9),
                        torch.exp2(torch.floor(torch.log2(a.clamp(min=2 ** -6))) - 3))
    dev = ((acc / n) - xf.double()).abs()
    assert (dev <= 5 * (ulp_s * p2e).double() / 2 / n ** 0.5).float().mean().item() > 0.999
    k = K_._i32(0x12345)
    a1, _ = K_.mx_quant_ref(x, key=k)
    a2, _ = K_.mx_quant_ref(x, key=k)
    a3, _ = K_.mx_quant_ref(x, key=k + 1)
    assert torch.equal(a1.view(torch.uint8), a2.view(torch.uint8))
    assert not torch.equal(a1.view(torch.uint8), a3.view(torch.uint8))


@pytest.mark.parametrize("K", KS)
def test_sr_gemm_output_unbiased(K):
    """Sum(Y_q Y) / Sum(Y Y) - 1 with SR on both operands over 8 key pairs: within 4 standard errors of 0, while RNE
    is ~ -1.5e-3."""
    M, N = 256, 512
    x, w = _x(M, K, 11), _x(N, K, 12) * 0.02
    ps = [_gemm_proj(x, w, kx=K_._i32(1000003 * (i + 1)), kw=K_._i32(7919 * (i + 1))) for i in range(8)]
    t = torch.tensor(ps, dtype=torch.float64)
    p, se = t.mean().item(), (t.std() / 8 ** 0.5).item()
    p_rne = _gemm_proj(x, w)
    assert p_rne < -1.0e-3 and abs(p) < 4 * se + 1e-6 and abs(p) < 2.5e-4, (p, se, p_rne)


def test_sr_keys_deterministic_per_step():
    """Keys: per step (scheme2 set_iteration) and per launch; a rerun from the same step draws the same keys."""
    S2.set_iteration(7)
    K_.sr_reset()
    a = [K_.sr_keys("a"), K_.sr_keys("w"), K_.sr_keys("g")]
    S2.set_iteration(7)
    K_.sr_reset()
    b = [K_.sr_keys("a"), K_.sr_keys("w"), K_.sr_keys("g")]
    assert a == b
    assert len({k for p in a for k in p}) == 6
    S2.set_iteration(8)
    c = [K_.sr_keys("a"), K_.sr_keys("w"), K_.sr_keys("g")]
    assert not set(k for p in c for k in p) & set(k for p in a for k in p)
    assert all(-(1 << 31) <= k < (1 << 31) for p in a + c for k in p)
    S2.set_iteration(0)
    K_.sr_reset()


def test_sr_hash_uniform():
    """The 20 dither bits are uniform: chi-square over 64 bins of 2^20 / 64, and the means of the row / column copy
    dithers of one element are uncorrelated."""
    i = torch.arange(512, dtype=torch.int64).view(512, 1)
    j = torch.arange(1024, dtype=torch.int64).view(1, 1024)
    h = K_.sr_bits_ref(i, j, 0x2545F491)
    r = (h >> 12).flatten()
    cnt = torch.bincount((r >> 14), minlength=64).double()
    exp = r.numel() / 64
    chi2 = ((cnt - exp) ** 2 / exp).sum().item()
    assert chi2 < 120, chi2  # 63 dof: p ~ 1e-5
    u1 = (h >> 12).double() / 2 ** 20
    u2 = (K_.sr_bits_ref(i, j, 0x1B873593) >> 12).double() / 2 ** 20
    corr = torch.corrcoef(torch.stack([u1.flatten(), u2.flatten()]))[0, 1].item()
    assert abs(corr) < 0.01, corr


# ------------------------------------------------------------------ BF16 backward
@pytest.mark.parametrize("K", KS)
def test_bf16_backward_matches_linear(K):
    """dX, dW of the knob are bit-identical to torch's linear backward on the same BF16 X, W, dY."""
    M, N = 256, 384
    x = _x(M, K, 13).requires_grad_(True)
    w = (_x(N, K, 14) * 0.02).requires_grad_(True)
    gy = _x(M, N, 15) * 1e-3
    torch.nn.functional.linear(x, w).backward(gy)
    dx, dw = K_.bf16_backward(gy, x.detach(), w.detach())
    assert dx.dtype == dw.dtype == torch.bfloat16
    assert torch.equal(dx, x.grad)
    assert torch.equal(dw, w.grad)


# ------------------------------------------------------------------ MXFP8GemmGfx1250Function plumbing (CPU emulation)
def _pack(e_bytes):
    """Inverse of unpack_scales: E8M0 bytes [R, K/32] -> dsv4up packed [R/128, K*4]."""
    R, K32 = e_bytes.shape
    return e_bytes.view(R // 128, 4, 32, K32 // 4, 4).permute(0, 3, 2, 1, 4).reshape(R // 128, K32 * 128).contiguous()


def _emu_quant(x, dtype=torch.float8_e4m3fn, row=True, col=True, nb=None, sr=None, **kw):
    assert nb is None
    out = []
    for on, xx, k, cc in ((row, x, None if sr is None else sr[0], False),
                          (col, x.t().contiguous(), None if sr is None else sr[1], True)):
        if not on:
            out += [None, None]
            continue
        q8, e = K_.mx_quant_ref(xx.cpu(), key=k, col_copy=cc)
        out += [q8, _pack((e + 127).to(torch.uint8))]
    return tuple(out)


def _emu_gemm(a, b, ap, bp, out_dtype=None, out=None, accumulate=False):
    assert out is None and not accumulate
    y = K_.dequant(a, K_.unpack_scales(ap, *a.shape)) @ K_.dequant(b, K_.unpack_scales(bp, *b.shape)).t()
    return y.to(out_dtype)


def test_function_plumbing_cpu(monkeypatch):
    """MXFP8GemmGfx1250Function with the quant kernel and the GEMM replaced by the torch references: knobs off = the
    plain composition; shrink fix = c-scaled fp32 GEMMs rounded once (fwd / dgrad / wgrad), projections ~ 0; SR =
    three keyed launches per fwd + bwd, rerun identical; BF16 backward = torch linear backward, forward unchanged."""
    try:
        from primus_turbo.gluon.quantization import quant_mxfp8_dual_kernel as mxq
        from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g
        from primus_turbo.pytorch.ops import gemm_mxfp8_gfx1250 as mxg

        from primus_turbo.pytorch.core.low_precision import (
            Float8QuantConfig,
            Format,
            ScaleDtype,
            ScalingGranularity,
        )

        monkeypatch.setattr(mxq, "mx_quant_dual", _emu_quant)
        monkeypatch.setattr(g, "gemm_nt", _emu_gemm)
        cfg = Float8QuantConfig(granularity=ScalingGranularity.MX_BLOCKWISE, format=Format.E4M3, block_size=32,
                                scale_dtype=ScaleDtype.E8M0)
    except Exception:  # CPU host (the package needs a GPU at import): load the op by path against stub modules
        def stub(name, **attrs):
            m = sys.modules.get(name)
            if m is None:
                m = types.ModuleType(name)
                m.__path__ = []
                monkeypatch.setitem(sys.modules, name, m)
            for k, v in attrs.items():
                monkeypatch.setattr(m, k, v, raising=False)
            parent, _, leaf = name.rpartition(".")
            if parent:
                monkeypatch.setattr(stub(parent), leaf, m, raising=False)
            return m

        stub("primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel", mx_quant_dual=_emu_quant)
        stub("primus_turbo.pytorch.kernels.gemm.gemm_fp8_gluon_gfx1250_impl", gemm_nt=_emu_gemm)
        stub("primus_turbo.pytorch.kernels.gemm.gemm_fp8_flydsl_gfx1250_impl", accum_supported=lambda *a: False)
        stub("primus_turbo.pytorch.ops.utils", _get_fp8_dtype=lambda fmt, fwd: torch.float8_e4m3fn,
             _setup_fused_grad_accum=lambda b, pat: (False, None), _get_dummy_wgrad=None,
             main_grad_first_write=None)
        stub("primus_turbo.pytorch.ops", mxq_knobs=K_, scheme2=S2)
        spec = importlib.util.spec_from_file_location("primus_turbo.pytorch.ops.gemm_mxfp8_gfx1250",
                                                      os.path.join(_OPS, "gemm_mxfp8_gfx1250.py"))
        mxg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mxg)
        cfg = types.SimpleNamespace(format=None)
    KK = mxg._K
    M, N, K = 256, 384, 3072
    a, w, gy = _x(M, K, 21), _x(N, K, 22) * 0.02, _x(M, N, 23) * 1e-3

    def run(**kn):
        for n, v in (("SHRINK_FIX", False), ("SR", False), ("BWD_BF16", False)):
            monkeypatch.setattr(KK, n, kn.get(n, v))
        KK.sr_reset()
        aa, ww = a.clone().requires_grad_(True), w.clone().requires_grad_(True)
        y = mxg.MXFP8GemmGfx1250Function.apply(aa, ww, torch.bfloat16, cfg, None)
        y.backward(gy)
        return y.detach(), aa.grad, ww.grad

    y0, dx0, dw0 = run()
    ar, asc, at, atsc = _emu_quant(a)
    wr, wsc, wt, wtsc = _emu_quant(w)
    gr, gsc, gt, gtsc = _emu_quant(gy)
    assert torch.equal(y0, _emu_gemm(ar, wr, asc, wsc, torch.bfloat16))
    assert torch.equal(dx0, _emu_gemm(gr, wt, gsc, wtsc, torch.bfloat16))
    assert torch.equal(dw0, _emu_gemm(gt, at, gtsc, atsc, torch.bfloat16))

    y1, dx1, dw1 = run(SHRINK_FIX=True)
    c = lambda x, q, p: KK.shrink_c_packed(x, q, p)
    ref_y = (_emu_gemm(ar, wr, asc, wsc, torch.float32) * (c(a, ar, asc) * c(w, wr, wsc))).to(torch.bfloat16)
    ref_dx = (_emu_gemm(gr, wt, gsc, wtsc, torch.float32) * (c(gy, gr, gsc) * c(w.t(), wt, wtsc))).to(torch.bfloat16)
    ref_dw = (_emu_gemm(gt, at, gtsc, atsc, torch.float32) * (c(gy.t(), gt, gtsc) * c(a.t(), at, atsc))).to(torch.bfloat16)
    assert torch.equal(y1, ref_y) and torch.equal(dx1, ref_dx) and torch.equal(dw1, ref_dw)
    for q0, q1, r in ((y0, y1, a.float() @ w.float().t()), (dx0, dx1, gy.float() @ w.float()),
                      (dw0, dw1, gy.float().t() @ a.float())):
        p0, p1 = _proj(q0.float(), r), _proj(q1.float(), r)
        assert p0 < -1e-3 and abs(p1) < 2.5e-4, (p0, p1)

    S2.set_iteration(3)
    y2, dx2, dw2 = run(SR=True)
    assert KK._SRC["n"] == 3  # a, w in forward; g in backward
    y2b, dx2b, dw2b = run(SR=True)
    assert torch.equal(y2, y2b) and torch.equal(dx2, dx2b) and torch.equal(dw2, dw2b)
    assert not torch.equal(y2, y0)
    S2.set_iteration(0)

    y3, dx3, dw3 = run(BWD_BF16=True)
    al, wl = a.clone().requires_grad_(True), w.clone().requires_grad_(True)
    torch.nn.functional.linear(al, wl).backward(gy)
    assert torch.equal(y3, y0) and torch.equal(dx3, al.grad) and torch.equal(dw3, wl.grad)
    KK.sr_reset()


# ------------------------------------------------------------------ one-pass Triton sums (interpreter on CPU)
_INTERP_CHECK = r"""
import importlib.util, os, sys, types, torch
ops = sys.argv[1]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
sys.path.insert(0, os.path.join(ops, "..", "..", "..", "tests", "pytorch", "ops"))
import test_mxq_knobs as T
K_ = T.K_
mk = load("mxq_shrink_kernel_interp", os.path.join(ops, "mxq_shrink_kernel.py"))
mk._NPROG[torch.device("cpu")] = 6
x = T._x(256, 384, 31, heavy=True)
x[200:] = 0
x[5, 7] = x[5, 6] * 1e-6  # an element far below its block maximum (E4M3 subnormal)
for xv in (x, x.t()):
    q8, e = K_.mx_quant_ref(xv.contiguous())
    packed = T._pack((e + 127).to(torch.uint8))
    s, d = mk.shrink_sums(xv, q8, packed)
    xf = xv.double(); dq = K_.dequant(q8, e).double()
    s_ref, d_ref = (xf * xf).sum().item(), (xf * (xf - dq)).sum().item()
    assert abs(s.item() - s_ref) <= 1e-6 * s_ref and abs(d.item() - d_ref) <= 1e-5 * abs(d_ref), (s, s_ref, d, d_ref)
    assert abs(K_.c_from_sums(s, d).item() - K_.shrink_c(xv, q8, e).item()) < 1e-6
print("INTERP_OK")
"""


def test_shrink_sums_kernel_interpreter():
    """mxq_shrink_kernel.shrink_sums under TRITON_INTERPRET=1 (CPU, own process) = the torch sums of shrink_c: row copy,
    transposed copy (x.t() strides), zero rows, an element that falls to an E4M3 subnormal."""
    import subprocess

    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1")
    r = subprocess.run([sys.executable, "-c", _INTERP_CHECK, os.path.abspath(_OPS)], env=env, capture_output=True,
                       text=True, timeout=600)
    if "INTERP_OK" not in r.stdout and "interpreter" in (r.stderr or "").lower() and "not" in r.stderr.lower():
        pytest.skip(r.stderr[-500:])
    assert "INTERP_OK" in r.stdout, (r.stdout[-2000:], r.stderr[-4000:])
