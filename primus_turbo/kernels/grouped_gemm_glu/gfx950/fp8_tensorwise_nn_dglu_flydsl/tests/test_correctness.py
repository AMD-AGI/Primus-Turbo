###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm_glu/gfx950/fp8_tensorwise_nn_dglu_flydsl against an fp64 reference written here, at the ends
of the claimed range, on shapes that are not tile multiples, in every form the entries take, and its refusals.

    python -m primus_turbo.kernels test grouped_gemm_glu/gfx950/fp8_tensorwise_nn_dglu_flydsl

No contract defines this operator yet, so the bounds are the Cell's: every element of an output within
2^-7 of its reference value plus 2^-8 of the largest reference value of that output (bfloat16 rounds to 2^-9; the
products accumulate in fp32 and the gate uses the hardware's exp and reciprocal), and an SNR of at least 45 dB.
Needs one gfx950 GPU, torch and flydsl; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo.kernels.grouped_gemm_glu.gfx950.fp8_tensorwise_nn_dglu_flydsl.src import (  # noqa: E402
    entry,
)

DEV = "cuda"
FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
OUT = {"bf16": torch.bfloat16, "fp16": torch.float16}
SLOTS = 1024
G, M, I, K = entry.G_MAX, entry.M_MAX, entry.I_MAX, entry.K_MAX

# (g, m, i, k, form): form names what differs from silu, no clamp, e4m3 x e4m3, bfloat16, ragged groups
SHAPES = [
    (1, 1, 8, 132, {}),  # the lower ends (k a multiple of 4; dglu: i a multiple of 8)
    (8, 4096, 104, 1000, {}),  # nothing a multiple of a tile
    (3, 1536, 384, 1152, {"act": "gelu", "clamp": 1.0}),
    (16, 5000, 2880, 2880, {"split": "empty", "a": "e5m2", "b": "e5m2", "out": "fp16"}),
    (5, 3000, 512, 512, {"split": "unfilled", "a": "e5m2", "amax": False}),
    (4, 2048, 320, 1024, {"b": "e5m2", "cap_cu": 64, "clamp": 3.0}),
    (G, 32768, 256, 512, {"act": "gelu"}),  # the upper end of g
    (1, 1000, I, K, {}),  # of i and k
    (2, M, 256, 8192, {"clamp": 2.0}),  # of m; a holds 2^31 bytes
    (4, 131072, 8192, 1024, {}),  # intermediate holds 2^32 bytes
    (8, 32768, 2048, 7168, {}),  # DeepSeek-V3, 8 experts of a rank
]
DGLU_PITCH = {(8, 4096, 104, 1000): 128, (3, 1536, 384, 1152): 512}  # fc2's weight padded on i


def _split(m, g, gen, kind):
    if kind == "unfilled":  # the last 37 rows belong to no group
        return _split(m - 37, g, gen, "ragged")
    if kind == "empty":  # every other group empty
        lens = [m // ((g + 1) // 2) if j % 2 == 0 else 0 for j in range(g)]
    else:
        w = torch.rand(g, generator=gen, device=DEV).double() + 0.05
        lens = (w / w.sum() * m).floor().long().tolist()
    lens[0] += m - sum(lens)
    offs = [0]
    for n in lens:
        offs.append(offs[-1] + n)
    return torch.tensor(offs, device=DEV, dtype=torch.int64)


def _quant(x, dtype):
    fmax = torch.finfo(dtype).max
    scale = fmax / x.abs().amax().float().clamp_min(1e-12)
    return (x.float() * scale).clamp(-fmax, fmax).to(dtype), (1.0 / scale).reshape(1).float()


def _gate(x, act):
    """(f(x), f'(x)) in fp64."""
    if act == "silu":
        s = torch.sigmoid(x)
        return x * s, s + x * s * (1 - s)
    a, b = 0.7978845608028654, 0.044715
    t = torch.tanh(a * (x + b * x**3))
    return 0.5 * x * (1 + t), 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * a * (1 + 3 * b * x * x)


def _products(a, sa, b, sb, offs, n, nn=False):
    """Per group ``(a * sa) @ op(b[j] * sb)`` in fp64, ``[m, n]``; zero past the last group."""
    out = torch.zeros(a.shape[0], n, dtype=torch.float64, device=DEV)
    offs = offs.tolist()
    for j in range(len(offs) - 1):
        lo, hi = offs[j], offs[j + 1]
        if hi > lo:
            w = b[j].double() * sb.double()
            out[lo:hi] = (a[lo:hi].double() * sa.double()) @ (w[:, :n] if nn else w.T)
    return out


def _close(name, got, ref, end):
    got, ref = got[:end].double(), ref[:end]
    if got.numel() == 0:
        return
    assert torch.isfinite(got).all(), f"{name}: not finite"
    err, top = (got - ref).abs(), ref.abs().max()
    bad = int((err > 2**-7 * ref.abs() + 2**-8 * top).sum())
    assert bad == 0, f"{name}: {bad} elements off, the worst by {float(err.max() / top):.3g} of the largest"
    snr = 10 * torch.log10((ref**2).sum() / ((got - ref) ** 2).sum().clamp_min(1e-300))
    assert snr >= 45, f"{name}: SNR {float(snr):.1f} dB"


def _operands(g, m, i, k, form, seed, direction):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    offs = _split(m, g, gen, form.get("split", "ragged"))
    probs = torch.rand(m, generator=gen, device=DEV) + 0.25
    a, sa = _quant(torch.randn(m, k, generator=gen, device=DEV) * 0.1, FP8[form.get("a", "e4m3")])
    if direction == "glu":
        b, sb = _quant(torch.randn(g, 2 * i, k, generator=gen, device=DEV) * 0.3, FP8[form.get("b", "e4m3")])
        return a, sa, b, sb, probs, offs
    pitch = DGLU_PITCH.get((g, m, i, k), i)
    w = torch.zeros(g, k, pitch, device=DEV)
    w[:, :, :i] = torch.randn(g, k, i, generator=gen, device=DEV) * 0.02
    b, sb = _quant(w, FP8[form.get("b", "e4m3")])
    l1 = (torch.randn(m, 2 * i, generator=gen, device=DEV) * 1.5).to(OUT[form.get("out", "bf16")])
    return a, sa, b, sb, probs, offs, l1


def _kwargs(form):
    kw = {"activation": form.get("act", "silu"), "clamp_limit": form.get("clamp")}
    if "cap_cu" in form:
        kw["cap_cu"] = form["cap_cu"]
    return kw


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"g{s[0]}_m{s[1]}_i{s[2]}_k{s[3]}")
def test_correctness(shape):
    g, m, i, k, form = shape
    a, sa, b, sb, probs, offs, l1 = _operands(g, m, i, k, form, 2, "dglu")
    out = torch.full((m, 2 * i), float("nan"), device=DEV, dtype=l1.dtype)
    gp = torch.full((m,), float("nan"), device=DEV)
    amax = torch.zeros(SLOTS, device=DEV) if form.get("amax", True) else None
    entry.run(a, sa, b, sb, probs, offs, l1, out, gp, amax_partial=amax, **_kwargs(form))
    torch.cuda.synchronize()
    end = int(offs[-1])
    dact = _products(a, sa, b, sb, offs, i, nn=True)
    gate, up = l1[:, :i].double(), l1[:, i:].double()
    kept_g = kept_u = 1.0
    L = form.get("clamp")
    if L is not None:  # the gradient passes where the clamp kept the value, |x| == L included
        kept_g, kept_u = (gate <= L).double(), (up.abs() <= L).double()
        gate, up = gate.clamp(max=L), up.clamp(-L, L)
    f, df = _gate(gate, form.get("act", "silu"))
    d = dact * probs.double()[:, None]
    _close("out", out, torch.cat([kept_g * d * up * df, kept_u * d * f], dim=1), end)
    _close("grad_probs", gp, (dact * f * up).sum(1), end)
    assert torch.isnan(out[end:].float()).all() and (gp[end:] == 0).all(), "wrote past the groups"
    if amax is not None:
        assert float(amax.max()) == float(out[:end].float().abs().max())


def _small(direction="glu"):
    return _operands(2, 256, 64, 256, {}, 3, direction)


def _refused(fn, *args, **kw):
    with pytest.raises(ValueError):
        fn(*args, **kw)


def test_refusals():
    a, sa, b, sb, probs, offs, l1 = _small("dglu")
    m = a.shape[0]
    out, gp = torch.empty_like(l1), torch.empty(m, device=DEV)
    ok = (a, sa, b, sb, probs, offs, l1, out, gp)
    entry.run(*ok)

    def dglu_with(pos, value, **kw):
        args = list(ok)
        args[pos] = value
        _refused(entry.run, *args, **kw)

    dglu_with(0, a.float())  # not FP8
    dglu_with(0, a[:1].expand(m, 256))  # stride 0
    dglu_with(1, sa.double())
    dglu_with(4, probs[:-1].contiguous())
    dglu_with(5, offs.int())
    dglu_with(2, b[:, :, :32].contiguous())  # pitch below i
    dglu_with(2, b[:, :128].contiguous())  # k differs
    dglu_with(6, l1[:, :-1].contiguous())  # 2i odd
    dglu_with(7, out.half())
    odd = _operands(1, 16, 12, 256, {}, 5, "dglu")  # i not a multiple of 8
    _refused(entry.run, *odd, torch.empty(16, 24, device=DEV, dtype=torch.bfloat16), torch.empty(16, device=DEV))
    dglu_with(8, gp[:-1].contiguous())
    dglu_with(8, gp.double())
    _refused(entry.run, *ok, activation="relu")
    _refused(entry.run, *ok, cap_cu=-1)
    for k in (128, 258):  # below two steps of 128, or not a multiple of 4
        short = _operands(1, 16, 64, k, {}, 6, "dglu")
        _refused(entry.run, *short, torch.empty(16, 128, device=DEV, dtype=torch.bfloat16), torch.empty(16, device=DEV))
    _refused(entry.run, *ok, amax_partial=torch.zeros(SLOTS, device=DEV, dtype=torch.float16))
    torch.cuda.synchronize()
