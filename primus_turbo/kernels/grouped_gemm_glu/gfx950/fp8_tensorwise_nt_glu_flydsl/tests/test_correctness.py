###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm_glu/gfx950/fp8_tensorwise_nt_glu_flydsl against an fp64 reference written here, at the ends
of the claimed range, on shapes that are not tile multiples, in every form the entries take, and its refusals.

    python -m primus_turbo.kernels test grouped_gemm_glu/gfx950/fp8_tensorwise_nt_glu_flydsl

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

from primus_turbo.kernels.grouped_gemm_glu.gfx950.fp8_tensorwise_nt_glu_flydsl.src import (  # noqa: E402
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
GLU_ONLY = [(1, 1, 1, 132, {}), (2, 300, 7, 260, {"clamp": 1.0}), (3, 700, 33, 300, {"act": "gelu"})]  # odd i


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


def _operands(g, m, i, k, form, seed, direction="glu"):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    offs = _split(m, g, gen, form.get("split", "ragged"))
    probs = torch.rand(m, generator=gen, device=DEV) + 0.25
    a, sa = _quant(torch.randn(m, k, generator=gen, device=DEV) * 0.1, FP8[form.get("a", "e4m3")])
    b, sb = _quant(torch.randn(g, 2 * i, k, generator=gen, device=DEV) * 0.3, FP8[form.get("b", "e4m3")])
    return a, sa, b, sb, probs, offs


def _kwargs(form):
    kw = {"activation": form.get("act", "silu"), "clamp_limit": form.get("clamp")}
    if "cap_cu" in form:
        kw["cap_cu"] = form["cap_cu"]
    return kw


@pytest.mark.parametrize("shape", SHAPES + GLU_ONLY, ids=lambda s: f"g{s[0]}_m{s[1]}_i{s[2]}_k{s[3]}")
def test_correctness(shape):
    g, m, i, k, form = shape
    a, sa, b, sb, probs, offs = _operands(g, m, i, k, form, 1, "glu")
    dtype = OUT[form.get("out", "bf16")]
    l1 = torch.full((m, 2 * i), float("nan"), device=DEV, dtype=dtype)
    act = torch.full((m, i), float("nan"), device=DEV, dtype=dtype)
    amax = torch.zeros(SLOTS, device=DEV) if form.get("amax", True) else None
    entry.run(a, sa, b, sb, probs, offs, l1, act, amax_partial=amax, **_kwargs(form))
    torch.cuda.synchronize()
    end = int(offs[-1])
    ref = _products(a, sa, b, sb, offs, 2 * i)
    _close("intermediate", l1, ref, end)
    gate, up = ref[:, :i], ref[:, i:]
    L = form.get("clamp")
    if L is not None:
        gate, up = gate.clamp(max=L), up.clamp(-L, L)
    _close("act", act, _gate(gate, form.get("act", "silu"))[0] * up * probs.double()[:, None], end)
    assert torch.isnan(l1[end:].float()).all() and torch.isnan(act[end:].float()).all(), "wrote past the groups"
    if amax is not None:
        assert float(amax.max()) == float(act[:end].float().abs().max())
    again = torch.empty_like(act)
    entry.run(a, sa, b, sb, probs, offs, torch.empty_like(l1), again, **_kwargs(form))
    assert torch.equal(again[:end], act[:end]), "not deterministic"


def _small(direction="glu"):
    return _operands(2, 256, 64, 256, {}, 3, direction)


def _refused(fn, *args, **kw):
    with pytest.raises(ValueError):
        fn(*args, **kw)


def test_refusals():
    a, sa, b, sb, probs, offs = _small()
    m, i = a.shape[0], b.shape[1] // 2
    l1, act = torch.empty(m, 2 * i, device=DEV, dtype=torch.bfloat16), torch.empty(m, i, device=DEV, dtype=torch.bfloat16)
    ok = (a, sa, b, sb, probs, offs, l1, act)
    entry.run(*ok)

    def glu_with(pos, value, **kw):
        args = list(ok)
        args[pos] = value
        _refused(entry.run, *args, **kw)

    glu_with(0, a.float())  # not FP8
    glu_with(0, a[:1, :1].expand(m, 256))  # stride 0
    glu_with(0, a[:, :255].contiguous())  # k of b differs
    glu_with(1, sa.double())
    glu_with(1, torch.ones(2, device=DEV))
    glu_with(2, b[:, :, :128].contiguous())  # k differs
    glu_with(2, b[:, :127].contiguous())  # 2i odd
    glu_with(4, probs[:-1].contiguous())
    glu_with(4, probs.half())
    glu_with(5, offs.int())
    glu_with(5, offs[:-1].contiguous())
    glu_with(6, l1.float())
    glu_with(6, l1[:, :-2].contiguous())
    glu_with(7, act.half())  # not the dtype of intermediate
    glu_with(7, torch.empty(m, 2 * i, device=DEV, dtype=torch.bfloat16)[:, ::2])  # not contiguous
    glu_with(7, torch.empty(m * i + 1, device=DEV, dtype=torch.bfloat16)[1:].view(m, i))  # misaligned
    _refused(entry.run, *ok, activation="relu")
    _refused(entry.run, *ok, clamp_limit=0.0)
    _refused(entry.run, *ok, clamp_limit=-1.0)
    _refused(entry.run, *ok, cap_cu=-1)
    _refused(entry.run, *ok, amax_partial=torch.zeros(512, device=DEV))
    for k in (128, 129, 130, 255, 257):  # below two steps of 128, or not a multiple of 4: main sums those wrong
        short = _operands(1, 16, 64, k, {}, 4, "glu")
        _refused(entry.run, *short, torch.empty(16, 128, device=DEV, dtype=torch.bfloat16),
                 torch.empty(16, 64, device=DEV, dtype=torch.bfloat16))
    big = _operands(G + 1, G + 1, 2, 256, {}, 6, "glu")  # past the claimed g
    _refused(entry.run, *big, torch.empty(G + 1, 4, device=DEV, dtype=torch.bfloat16),
             torch.empty(G + 1, 2, device=DEV, dtype=torch.bfloat16))
    torch.cuda.synchronize()
