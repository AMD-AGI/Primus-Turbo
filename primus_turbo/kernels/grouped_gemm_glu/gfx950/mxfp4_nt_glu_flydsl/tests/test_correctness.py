###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm_glu/gfx950/mxfp4_nt_glu_flydsl against an fp64 reference written here, at the ends of the
claimed range, on shapes that are not tile multiples, in every form the entries take, and its refusals.

    python -m primus_turbo.kernels test grouped_gemm_glu/gfx950/mxfp4_nt_glu_flydsl

No contract defines this operator yet, so the bounds are the Cell's. The bfloat16 product (glu's intermediate): every
element within 2^-7 of its reference plus 2^-8 of the largest one, SNR >= 45 dB. The quantized copies, dequantized
with their own scales: every element within one quantization step of the reference at that scale, plus 2^-8 of
the reference (rounding to nearest is half a step, stochastic rounding less than one; the rest covers the bfloat16
rounding before the quantization and the kernel's fp32 arithmetic), so that nothing saturates either; the col-wise
copy is compared with the reference rotated by the same 16-point Hadamard transform. The padding as the layout says.
grad_probs as glu's product. Needs one gfx950 GPU, torch and flydsl; skipped with the reason otherwise.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo.kernels.grouped_gemm_glu.gfx950.mxfp4_nt_glu_flydsl.src import (  # noqa: E402
    entry,
)

DEV = "cuda"
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
G, M, I, K = entry.G_MAX, entry.M_MAX, entry.I_MAX, entry.K_MAX

# (g, m, i, k, form): form names what differs from silu, no clamp, round to nearest, scale_rounding 0, ragged groups.
# glu needs k / 128 odd and at least 7, so its ends of k are 896 and 16256.
SHAPES = [
    (1, 1, 32, 896, {}),  # the lower ends (k / 128 odd from 7)
    (4, 2048, 512, 1152, {}),
    (3, 1536, 352, 1152, {"act": "gelu", "clamp": 1.0, "row_sr": True, "col_sr": True}),  # i not of 128
    (8, 5000, 2880, 2944, {"split": "empty", "rnd": 1}),  # gpt-oss-120B
    (5, 3000, 576, 1408, {"split": "unfilled", "rnd": 2, "clamp": 2.0, "col_sr": True}),
    (G, 32768, 256, 896, {"act": "gelu"}),  # the upper end of g
    (1, 1000, I, 16256, {}),  # of i and k
    (2, M, 256, 8064, {}),  # of m
    (8, 32768, 2048, 2944, {"row_sr": True}),
]


def _ceil(x, n):
    return -(-x // n) * n


def _lens(m, g, gen, kind):
    if kind == "unfilled":  # the last 37 rows belong to no group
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


def _codes(shape, gen):
    """Random MXFP4 bytes, two codes each: every value of E2M1 occurs."""
    return torch.randint(0, 256, shape, generator=gen, device=DEV, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)


def _scales(shape, gen, center):
    return torch.randint(center - 2, center + 3, shape, generator=gen, device=DEV, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )


def _values(codes):
    """[..., n / 2] MXFP4 bytes -> [..., n] fp64, the first element of a pair in the low nibble."""
    u = codes.view(torch.uint8).long()
    table = torch.tensor(E2M1, dtype=torch.float64, device=DEV)
    return torch.stack([table[u & 15], table[u >> 4]], dim=-1).flatten(-2)


def _deq(codes, scales):
    return _values(codes) * torch.exp2(scales.view(torch.uint8).double() - 127).repeat_interleave(32, dim=-1)


def _h16():
    """The 16-point Hadamard transform, orthonormal (H16 / 4), its own inverse."""
    h = torch.ones(1, 1, dtype=torch.float64, device=DEV)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / 4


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
        self.tight = self.rows = _offs(self.lens)
        self.cols = _offs(self.lens, entry.COL_PAD)
        m_col = _ceil(m + 256 * g, 256)
        n_gemm, self.n_out = (2 * i, i) if direction == "glu" else (i, 2 * i)
        self.a = _codes((m, k // 2), gen)
        self.a_scale = _scales((m, k // 32), gen, 126)
        self.b = self.b_rows = _codes((g, n_gemm, k // 2), gen)
        self.b_scale = _scales((g, n_gemm, k // 32), gen, 127 - round(math.log2(math.sqrt(k) * 2.0 / 2)))
        self.probs = torch.rand(m, generator=gen, device=DEV) + 0.25
        self.group_offs = torch.tensor(self.tight, device=DEV)
        n_pad = _ceil(self.n_out, 128)

        def sentinel(shape, dtype):
            return torch.full(shape, 0x5A, device=DEV, dtype=torch.uint8).view(dtype)

        fp4, e8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
        self.row, self.row_scale = sentinel((m, n_pad // 2), fp4), sentinel((m, n_pad // 32), e8)
        self.col, self.col_scale = sentinel((self.n_out, m_col // 2), fp4), sentinel((self.n_out, m_col // 32), e8)
        if direction == "glu":
            self.intermediate = torch.full((m, 2 * i), float("nan"), device=DEV, dtype=torch.bfloat16)
        else:
            self.intermediate = (torch.randn(m, 2 * i, generator=gen, device=DEV) * 1.5).bfloat16()
            self.grad_probs = torch.full((m,), float("nan"), device=DEV)

    def run(self):
        kw = {"activation": self.form.get("act", "silu"), "clamp_limit": self.form.get("clamp")}
        kw.update(row_sr=bool(self.form.get("row_sr")), col_sr=bool(self.form.get("col_sr")), sr_seed=-123456789,
                  scale_rounding=self.form.get("rnd", 0))
        ops = (self.a, self.a_scale, self.b, self.b_scale, self.probs, self.group_offs)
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
            gate, up = prod[:, :i], prod[:, i:]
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


def _quantized(name, values, scales, ref, sr=False):
    """Dequantized-free values [n, c] (E2M1 in fp64) and the scale bytes of each, against ``ref`` [n, c]."""
    sc = torch.exp2(scales.double() - 127)
    got = values * sc
    e = torch.floor(torch.log2((ref.abs() / sc).clamp_min(1e-300))).clamp_min(0)  # E2M1: 1 mantissa bit from 1
    pad = (-ref.shape[1]) % 32
    block = torch.nn.functional.pad(ref.abs(), (0, pad)).view(ref.shape[0], -1, 32).amax(-1)
    block = block.repeat_interleave(32, dim=1)[:, : ref.shape[1]]
    # the bfloat16 roundings of the values a rotated element mixes are relative to the block, not to the element
    # stochastic rounding: main's kernels may round a value just below a power of two past it, to the second
    # neighbour, so its error reaches the step of the binade above (twice the value's own)
    bound = torch.exp2(e - 1) * sc * (2 if sr else 1) + 2**-8 * ref.abs() + 2**-7 * block
    bound = bound + 2.0**-100  # below this the kernels' fp32 / bfloat16 values flush to zero
    worst = float(((got - ref).abs() / bound).max()) if ref.numel() else 0.0
    assert worst <= 1.0, f"{name}: off by {worst:.3g} of the bound"


def _check_copies(c, ref):
    rows = torch.cat([torch.arange(c.rows[j], c.rows[j] + n, device=DEV) for j, n in enumerate(c.lens)])
    cols = torch.cat([torch.arange(c.cols[j], c.cols[j] + n, device=DEV) for j, n in enumerate(c.lens)])
    row_sc = c.row_scale.view(torch.uint8).repeat_interleave(32, dim=1)
    _quantized("row-wise copy", _values(c.row)[rows, : c.n_out], row_sc[rows, : c.n_out], ref, c.form.get("row_sr", False))
    # the col-wise copy holds, per row of the transpose, H16 / 4 applied to every 16 consecutive columns; a group's
    # columns past its length (to its multiple of 256) hold zeros, which the rotation mixes with nothing else
    full = torch.zeros(c.n_out, c.col.shape[1] * 2, dtype=torch.float64, device=DEV)
    full[:, cols] = ref.T
    rotated = (full.view(c.n_out, -1, 16) @ _h16()).view(c.n_out, -1)
    col_sc = c.col_scale.view(torch.uint8).repeat_interleave(32, dim=1)
    inside = torch.zeros(full.shape[1], dtype=torch.bool, device=DEV)
    for j, n in enumerate(c.lens):
        inside[c.cols[j] : c.cols[j + 1]] = True
    _quantized("col-wise copy", _values(c.col)[:, inside], col_sc[:, inside], rotated[:, inside], c.form.get("col_sr", False))
    if 2 * c.row.shape[1] != c.n_out:  # the columns past n_out: zero codes and scale bytes
        assert (c.row.view(torch.uint8)[:, c.n_out // 2 :] == 0).all()
        assert (c.row_scale.view(torch.uint8)[:, c.n_out // 32 :] == 0).all()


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
    row, col = c.row.view(torch.uint8).clone(), c.col.view(torch.uint8).clone()
    c.run()  # the same seed: the same bytes, stochastic rounding included
    assert torch.equal(c.row.view(torch.uint8), row) and torch.equal(c.col.view(torch.uint8), col), "not deterministic"


def _refused(fn, *args, **kw):
    with pytest.raises(ValueError):
        fn(*args, **kw)


def test_refusals():
    c = Case(2, 256, 64, 1152, {}, "glu", 3)
    ops = [c.a, c.a_scale, c.b, c.b_scale, c.probs, c.group_offs, c.intermediate, c.row, c.row_scale, c.col,
           c.col_scale]
    entry.run(*ops)

    def glu_with(pos, value, **kw):
        args = list(ops)
        args[pos] = value
        _refused(entry.run, *args, **kw)

    glu_with(0, c.a.view(torch.int8))  # not MXFP4
    glu_with(0, c.a.view(torch.uint8)[:1].expand(256, 576))  # stride 0
    glu_with(1, c.a_scale[:, :4].contiguous())
    glu_with(2, c.b.view(torch.uint8)[:, :, :64].contiguous())  # k of a differs
    glu_with(2, c.b.view(torch.uint8)[:, :127].contiguous())  # 2i odd
    glu_with(4, c.probs[:-1].contiguous())
    glu_with(5, c.group_offs.int())
    glu_with(6, c.intermediate.half())
    glu_with(7, c.row.view(torch.uint8)[:, :16].contiguous())
    glu_with(9, c.col.view(torch.uint8)[:, :-128].contiguous())  # m_col too small
    glu_with(10, c.col_scale[:, :-1].contiguous())
    _refused(entry.run, *ops, activation="relu")
    _refused(entry.run, *ops, clamp_limit=-1.0)
    _refused(entry.run, *ops, sr_seed=1 << 31)
    _refused(entry.run, *ops, scale_rounding=3)
    _refused(entry.run, *ops, row_sr=1)
    for i, k in ((16, 1152), (64, 1024), (64, 128), (64, 384), (64, 640), (64, 1120)):  # i of 16; k / 128 even, below 7, not whole
        bad = Case(1, 64, i, k, {}, "glu", 4)
        _refused(entry.run, bad.a, bad.a_scale, bad.b, bad.b_scale, bad.probs, bad.group_offs, bad.intermediate,
                 bad.row, bad.row_scale, bad.col, bad.col_scale)
    torch.cuda.synchronize()
