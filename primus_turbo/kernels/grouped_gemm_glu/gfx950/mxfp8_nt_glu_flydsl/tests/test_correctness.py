###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm_glu/gfx950/mxfp8_nt_glu_flydsl against an fp64 reference written here, at the ends of the
claimed range, on shapes that are not tile multiples, in every form the entries take, and its refusals.

    python -m primus_turbo.kernels test grouped_gemm_glu/gfx950/mxfp8_nt_glu_flydsl

No contract defines this operator yet, so the bounds are the Cell's. The bfloat16 product (glu's intermediate): every
element within 2^-7 of its reference plus 2^-8 of the largest one, SNR >= 45 dB. The quantized copies, dequantized
with their own scales, against the reference in their layout: every element within one quantization step at its
block's scale (rounding to nearest is half a step), 2^-7 of itself (the bfloat16 roundings before the quantization),
what saturation takes off, and 2^-10 of the block's largest value (the fp32 sums of the product, on elements that
cancel); every scale 2^(e - emax) for the exponent e of its block's largest value, rounded (OCP MX);
the padding as the layout says. grad_probs as
the product. Needs one gfx950 GPU, torch and flydsl; skipped with the reason otherwise.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo.kernels.grouped_gemm_glu.gfx950.mxfp8_nt_glu_flydsl.src import (  # noqa: E402
    entry,
)

DEV = "cuda"
FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
STEP = {"e4m3": (3, -6), "e5m2": (2, -14)}  # mantissa bits, smallest normal exponent
FMAX = {"e4m3": 448.0, "e5m2": 57344.0}
TINY = 2.0**-100  # below this the kernels' fp32 / bfloat16 values flush to zero
G, M, I, K = entry.G_MAX, entry.M_MAX, entry.I_MAX, entry.K_MAX

# (g, m, i, k, form): form names what differs from silu, no clamp, e4m3 x e4m3 in, e4m3 copies, row_major b, ragged
SHAPES = [
    (1, 1, 64, 256, {}),  # the lower ends
    (4, 2048, 512, 1024, {}),
    (3, 1536, 320, 1152, {"act": "gelu", "clamp": 1.0, "q": "e5m2"}),  # i not a multiple of 128
    (8, 5000, 2880, 2944, {"split": "empty", "a": "e5m2", "kblk": True}),  # gpt-oss-120B, k blocked weights
    (5, 3000, 576, 512, {"split": "unfilled", "b": "e5m2", "clamp": 2.0}),
    (2, 4096, 512, 768, {"a": "e5m2", "b": "e5m2", "q": "e5m2"}),
    (G, 32768, 256, 512, {"act": "gelu"}),  # the upper end of g
    (1, 1000, I, K, {}),  # of i and k
    (2, M, 256, 8192, {}),  # of m
    (8, 32768, 2048, 7168, {"kblk": True}),  # DeepSeek-V3, 8 experts of a rank
]


def _ceil(x, n):
    return -(-x // n) * n


def _lens(m, g, gen, kind):
    if kind == "unfilled":  # the last 37 rows of intermediate belong to no group
        return _lens(m - 37, g, gen, "ragged")
    if kind == "empty":
        lens = [m // ((g + 1) // 2) if j % 2 == 0 else 0 for j in range(g)]
    else:
        w = torch.rand(g, generator=gen, device=DEV).double() + 0.05
        lens = (w / w.sum() * m).floor().long().tolist()
    lens[0] += m - sum(lens)
    return lens


def _offs(lens, pad=1):
    offs = [0]
    for n in lens:
        offs.append(offs[-1] + _ceil(n, pad))
    return offs


def _codes(shape, gen, fmt):
    return (torch.randn(shape, generator=gen, device=DEV) * 8).to(FP8[fmt])


def _scales(shape, gen, center):
    return torch.randint(center - 2, center + 3, shape, generator=gen, device=DEV, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )


def _deq(codes, scales):
    return codes.double() * torch.exp2(scales.view(torch.uint8).double() - 127).repeat_interleave(32, dim=-1)


def _gate(x, act):
    """(f(x), f'(x)) in fp64."""
    if act == "silu":
        s = torch.sigmoid(x)
        return x * s, s + x * s * (1 - s)
    # gelu (tanh approximation) as x * sigmoid(2u), u = a (x + b x^3): the same function as 0.5 x (1 + tanh u),
    # which underflows to exactly 0 in fp64 below x = -8 while the value is still ~1e-20 (an MX block of such values
    # gets a scale of its own)
    a, b = 0.7978845608028654, 0.044715
    s = torch.sigmoid(2 * a * (x + b * x**3))
    return x * s, s + x * s * (1 - s) * 2 * a * (1 + 3 * b * x * x)


class Case:
    """The operands of one call, its output buffers filled with a sentinel, and the reference."""

    def __init__(self, g, m, i, k, form, direction, seed):
        gen = torch.Generator(device=DEV).manual_seed(seed)
        self.g, self.m, self.i, self.k, self.form, self.dir = g, m, i, k, form, direction
        self.lens = _lens(m, g, gen, form.get("split", "ragged"))
        self.rows, self.cols = _offs(self.lens, entry.ROW_PAD), _offs(self.lens, entry.COL_PAD)
        self.tight = _offs(self.lens)
        self.m_pad, m_col = _ceil(m + 64 * g, 64), _ceil(m + 128 * g, 128)
        n_gemm, self.n_out = (2 * i, i) if direction == "glu" else (i, 2 * i)
        self.a = _codes((self.m_pad, k), gen, form.get("a", "e4m3"))  # the padding rows hold codes too
        self.a_scale = _scales((self.m_pad, k // 32), gen, 124)
        b = _codes((g, n_gemm, k), gen, form.get("b", "e4m3"))
        self.b_scale = _scales((g, n_gemm, k // 32), gen, 124 - round(math.log2(math.sqrt(k) * 8 / 2)))
        self.b_rows = b
        self.b = b
        if form.get("kblk"):  # each group's [n, k] codes stored [k / 128, n, 128]
            self.b = b.view(torch.uint8).view(g, n_gemm, k // 128, 128).transpose(1, 2).contiguous()
            self.b = self.b.view(g, n_gemm, k).view(b.dtype)
        self.probs = torch.rand(m, generator=gen, device=DEV) + 0.25
        self.group_offs = torch.tensor(self.rows, device=DEV)
        self.group_offs_out = torch.tensor(self.tight, device=DEV)
        q = FP8[form.get("q", "e4m3")]
        n_pad = _ceil(self.n_out, 128)

        def sentinel(shape, dtype):
            return torch.full(shape, 0x5A, device=DEV, dtype=torch.uint8).view(dtype)

        self.row, self.row_scale = sentinel((self.m_pad, n_pad), q), sentinel((self.m_pad, n_pad // 32), torch.float8_e8m0fnu)
        self.col, self.col_scale = sentinel((self.n_out, m_col), q), sentinel((self.n_out, m_col // 32), torch.float8_e8m0fnu)
        if direction == "glu":
            self.intermediate = torch.full((m, 2 * i), float("nan"), device=DEV, dtype=torch.bfloat16)
        else:
            self.intermediate = (torch.randn(m, 2 * i, generator=gen, device=DEV) * 1.5).bfloat16()
            self.grad_probs = torch.full((m,), float("nan"), device=DEV)

    def run(self):
        kw = {"activation": self.form.get("act", "silu"), "clamp_limit": self.form.get("clamp")}
        kw["operand_format"] = "b_k_blocked" if self.form.get("kblk") else "row_major"
        ops = (self.a, self.a_scale, self.b, self.b_scale, self.probs, self.group_offs, self.group_offs_out)
        copies = (self.row, self.row_scale, self.col, self.col_scale)
        if self.dir == "glu":
            entry.run(*ops, self.intermediate, *copies, **kw)
        else:
            entry.run(*ops, self.intermediate, *copies, self.grad_probs, **kw)
        torch.cuda.synchronize()

    def reference(self):
        """The product at the tight rows [m, n_gemm] and the value the copies hold [m, n_out], in fp64."""
        a, b = _deq(self.a, self.a_scale), _deq(self.b_rows, self.b_scale)
        prod = torch.zeros(self.m, b.shape[1], dtype=torch.float64, device=DEV)
        for j, n in enumerate(self.lens):
            if n:
                prod[self.tight[j] : self.tight[j] + n] = a[self.rows[j] : self.rows[j] + n] @ b[j].T
        i, L, act = self.i, self.form.get("clamp"), self.form.get("act", "silu")
        probs = self.probs.double()[:, None]
        if self.dir == "glu":
            # the second launch applies the GLU to intermediate as stored, in bfloat16 (checked against prod on its
            # own): f of the rounded gate, which in gelu's tail moves f by up to a third of itself
            stored = self.intermediate.double()
            gate, up = stored[:, :i], stored[:, i:]
            if L is not None:
                gate, up = gate.clamp(max=L), up.clamp(-L, L)
            return prod, _gate(gate, act)[0] * up * probs, None
        l1 = self.intermediate.double()
        gate, up = l1[:, :i], l1[:, i:]
        kept_g = kept_u = 1.0
        if L is not None:  # the gradient passes where the clamp kept the value, |x| == L included
            kept_g, kept_u = (gate <= L).double(), (up.abs() <= L).double()
            gate, up = gate.clamp(max=L), up.clamp(-L, L)
        f, df = _gate(gate, act)
        d = prod * probs
        return prod, torch.cat([kept_g * d * up * df, kept_u * d * f], dim=1), (prod * f * up).sum(1)


def _close(name, got, ref):
    if got.numel() == 0:
        return
    got = got.double()
    assert torch.isfinite(got).all(), f"{name}: not finite"
    err, top = (got - ref).abs(), ref.abs().max()
    bad = int((err > 2**-7 * ref.abs() + 2**-8 * top).sum())
    assert bad == 0, f"{name}: {bad} elements off, the worst by {float(err.max() / top):.3g} of the largest"
    snr = 10 * torch.log10((ref**2).sum() / ((got - ref) ** 2).sum().clamp_min(1e-300))
    assert snr >= 45, f"{name}: SNR {float(snr):.1f} dB"


def _quantized(name, codes, scales, ref, fmt):
    """A copy in its own layout (codes [r, c], E8M0 scales [r, c / 32]) against ``ref`` [r, c] in the same layout,
    zeros where the layout pads. Every element within one quantization step at its block's scale, plus 2^-7 of
    itself (the bfloat16 roundings before the quantization), plus what saturation at the format's largest value
    takes off, plus 2^(emax - 10) of the scale (2^-10 of the block's largest value: the fp32 sums of the product err
    by that much on elements that cancel). Every block's scale is 2^(e - emax), e the exponent of the block's
    largest value with its mantissa rounded to the format's bits (the OCP MX rule as the C++ compute_tile_scale has
    it, which saturates what lies above the format's largest value), one binade off only within bfloat16 rounding of
    a threshold."""
    mant, emin = STEP[fmt]
    top = FMAX[fmt]
    emax = math.floor(math.log2(top))
    s = torch.exp2(scales.view(torch.uint8).double() - 127)
    sc = s.repeat_interleave(32, dim=1)[:, : ref.shape[1]]
    got = codes.double() * sc
    e = torch.floor(torch.log2((ref.abs() / sc).clamp_min(1e-300))).clamp_min(emin)
    bound = torch.exp2(e - mant) * sc + 2**-7 * ref.abs() + (ref.abs() - top * sc).clamp_min(0) + 2.0 ** (emax - 10) * sc
    bound = bound + TINY
    worst = float(((got - ref).abs() / bound).max()) if ref.numel() else 0.0
    assert worst <= 1.0, f"{name}: off by {worst:.3g} of the bound"
    blocks = ref.abs()
    pad = (-blocks.shape[1]) % 32
    blocks = torch.nn.functional.pad(blocks, (0, pad)).view(blocks.shape[0], -1, 32).amax(-1)
    live = blocks > TINY
    # the E8M0 exponent of the OCP MX rule as the C++ compute_tile_scale writes it: the exponent of the block's largest
    # value after rounding its mantissa to the format's bits (up from 1.9375 for e4m3, 1.875 for e5m2), minus emax
    threshold = {"e4m3": 1.9375, "e5m2": 1.875}[fmt]
    octave = torch.floor(torch.log2(blocks.clamp_min(1e-300)))
    mantissa = blocks / torch.exp2(octave)  # in [1, 2)
    want = octave + (mantissa >= threshold).double() - emax
    diff = torch.log2(s[:, : blocks.shape[1]]) - want
    # the kernel rounds from its own values, the GLU of a bfloat16 product rounded to bfloat16 (measured: up to 0.018
    # off in the mantissa): one within 2^-5 of the threshold, or of a power of two, may land on the other side
    near = ((mantissa - threshold).abs() < 2**-5) | (mantissa < 1 + 2**-5) | (mantissa > 2 - 2**-5)
    ok = (diff == 0) | ((diff.abs() == 1) & near)
    bad = int((live & ~ok).sum())
    assert bad == 0, f"{name}: {bad} block scales are not the one of the block's largest value"


def _check_copies(c, ref):
    fmt = c.form.get("q", "e4m3")
    q = FP8[fmt]
    rows = torch.cat([torch.arange(c.rows[j], c.rows[j] + n, device=DEV) for j, n in enumerate(c.lens)])
    cols = torch.cat([torch.arange(c.cols[j], c.cols[j] + n, device=DEV) for j, n in enumerate(c.lens)])
    # the row-wise copy at the rows of the tokens (a block is 32 columns of one row); the col-wise copy over the
    # groups' padded columns (a block is 32 tokens of one group), the reference zero in a group's padding
    row = c.row.view(torch.uint8)[rows, : c.n_out].contiguous().view(q)
    _quantized("row-wise copy", row, c.row_scale[rows], ref, fmt)
    end = c.cols[-1]
    full = torch.zeros(c.n_out, end, dtype=torch.float64, device=DEV)
    full[:, cols] = ref.T
    _quantized("col-wise copy", c.col.view(torch.uint8)[:, :end].contiguous().view(q), c.col_scale[:, : end // 32], full, fmt)
    if c.row.shape[1] != c.n_out:  # the columns past n_out: code 0, scale 2^0
        assert (c.row.view(torch.uint8)[:, c.n_out :] == 0).all() and (c.row_scale.view(torch.uint8)[:, c.n_out // 32 :] == 127).all()
    tail = torch.zeros(c.col.shape[1], dtype=torch.bool, device=DEV)
    for j, n in enumerate(c.lens):
        tail[c.cols[j] + n : c.cols[j + 1]] = True
    assert (c.col.view(torch.uint8)[:, tail] & 0x7F == 0).all(), "a group's columns up to its multiple of 128 are zeros"


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"g{s[0]}_m{s[1]}_i{s[2]}_k{s[3]}")
def test_correctness(shape):
    g, m, i, k, form = shape
    direction = "glu"
    c = Case(g, m, i, k, form, direction, seed=g + m + i + k + (direction == "dglu"))
    c.run()
    prod, ref, gp = c.reference()
    end = c.tight[-1]
    if direction == "glu":
        _close("intermediate", c.intermediate[:end], prod[:end])
        assert torch.isnan(c.intermediate[end:].float()).all(), "wrote past the groups"
    else:
        _close("grad_probs", c.grad_probs[:end], gp[:end])
        assert (c.grad_probs[end:] == 0).all()
    _check_copies(c, ref[:end])
    row, col = c.row.clone(), c.col.clone()
    c.run()
    assert torch.equal(c.row.view(torch.uint8), row.view(torch.uint8)) and torch.equal(
        c.col.view(torch.uint8), col.view(torch.uint8)
    ), "not deterministic"


def _refused(fn, *args, **kw):
    with pytest.raises(ValueError):
        fn(*args, **kw)


def test_refusals():
    c = Case(2, 256, 64, 256, {}, "glu", 3)
    ops = [c.a, c.a_scale, c.b, c.b_scale, c.probs, c.group_offs, c.group_offs_out, c.intermediate, c.row,
           c.row_scale, c.col, c.col_scale]
    entry.run(*ops)

    def glu_with(pos, value, **kw):
        args = list(ops)
        args[pos] = value
        _refused(entry.run, *args, **kw)

    glu_with(0, c.a.view(torch.uint8))  # not FP8
    glu_with(0, c.a[:1].expand(c.m_pad, 256))  # stride 0
    glu_with(0, c.a[:-64].contiguous())  # fewer rows than m + 63 g
    glu_with(1, c.a_scale[:, :4].contiguous())
    glu_with(2, c.b[:, :, :128].contiguous())  # k of a differs
    glu_with(2, c.b[:, :127].contiguous())  # 2i odd
    glu_with(4, c.probs[:-1].contiguous())
    glu_with(5, c.group_offs.int())
    glu_with(6, c.group_offs_out[:-1].contiguous())
    glu_with(7, c.intermediate.half())
    glu_with(8, c.row[:, :64].contiguous())
    glu_with(8, c.row.view(torch.uint8))
    glu_with(10, c.col[:, :-128].contiguous())  # m_col too small
    glu_with(11, c.col_scale[:, :-1].contiguous())
    _refused(entry.run, *ops, activation="relu")
    _refused(entry.run, *ops, clamp_limit=0.0)
    _refused(entry.run, *ops, operand_format="block16")
    for i, k in ((32, 256), (64, 128), (64, 320)):  # i not a multiple of 64, k below 256 or not of 128
        bad = Case(1, 64, i, k, {}, "glu", 4)
        _refused(entry.run, bad.a, bad.a_scale, bad.b, bad.b_scale, bad.probs, bad.group_offs, bad.group_offs_out,
                 bad.intermediate, bad.row, bad.row_scale, bad.col, bad.col_scale)
    torch.cuda.synchronize()
