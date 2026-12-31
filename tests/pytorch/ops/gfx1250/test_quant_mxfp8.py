###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 MXFP8 quantization kernels (primus_turbo/flydsl/quantization/gfx1250/mxfp8_quant_kernel.py) against the
recipe reference tests/pytorch/ref/mxfp8_ref.py, bit for bit (reference on the CPU: IEEE denormals, no device pow).
Each case compiles its own kernel (widths, expert counts, layouts and producers are compile-time), so every feature
appears in a few cases rather than in a full sweep: K / M tails (K % 128, K % 8, M % 128 / 32 / 16), 2-D blocks,
every operand layout, each producer (dense, grouped, GLU / dGLU, gather, MX-row gather), single copies, empty
experts, and inputs that end where their mapping does. The dispatch to these kernels, the layout's inverse and the
operands' storage slack are checked on the host."""

import contextlib
import ctypes

import pytest
import torch

from primus_turbo.pytorch.core.low_precision import ScalingRecipe
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.quantization import quantization_impl as QI
from tests.pytorch.ref import mxfp8_ref as R
from tests.pytorch.ref.mxfp8_ref import assert_bytes_equal as _eq
from tests.pytorch.ref.mxfp8_ref import mx_input as _x

pytestmark = pytest.mark.skipif(not is_gfx1250(), reason="gfx1250 kernels")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
if is_gfx1250():
    from primus_turbo.flydsl.quantization.gfx1250 import mxfp8_quant_kernel as Q

# The kernels' layout bits (SHUF_ROW, SHUF_COL = 4, 8: that copy's codes in 16x16 blocks). Every MX GEMM operand
# copy is in 16x16 blocks (OPND: ops.utils' MX_A / MX_B / MX_W); row-major copies (ROWS, and COLS16: only the column
# copy in blocks) are the kernels' other layouts, still covered. Blocks need rows % 16 == 0: a column copy's rows
# are K.
ROWS, COLS16, OPND = 0, 8, 12
NAMES = ("q_row", "s_row", "q_col", "s_col")


def _flags(lay):
    return dict(pack_row=True, pack_col=True, shuf_row=bool(lay & 4), shuf_col=bool(lay & 8))


def _c128(n):
    return -(-n // 128) * 128


def _offs(lens):
    return torch.nn.functional.pad(torch.cumsum(lens, 0), (1, 0))


def _dense_ref(x, lay, blk_2d=False):
    """The reference copies of x [M, K] as the kernels pad and lay them out: each copy's last dim to 128, which is
    the quantization of the zero-padded x (zero codes and byte-0 scales; NaN codes in the padding of a NaN block)."""
    M, K = x.shape
    xp = torch.nn.functional.pad(x.cpu(), (0, _c128(K) - K, 0, _c128(M) - M))
    qr, sr, qc, sc = (R.quant_2d if blk_2d else R.quant_dual)(xp)
    return R.to_layout((qr[:M], sr[:M], qc[:K], sc[:K]), **_flags(lay))


def _written(out, lay):
    """The part of a grouped 8-tuple a call writes: the rows / tokens up to the padded totals offs_row[G] /
    offs_col[G] (16x16 column codes undone) and the lens / offsets, not the rest of the bounds-sized copies."""
    qr, sr, qc, sc, *lo = out
    Mr, Mc = int(lo[1][-1]), int(lo[3][-1])
    if qr is not None:
        qr, sr = qr[:Mr], sr[: Mr // 32]
    if qc is not None:
        qc, sc = (R.unpreshuffle_b16(qc) if lay & 8 else qc)[:, :Mc], sc[:, : Mc // 128]
    return (qr, sr, qc, sc), lo


def _same(got, ref, lay, what):
    """Two grouped 8-tuples hold the same written bytes; a copy ``got`` leaves out (None) is not compared."""
    (gc, glo), (rc, rlo) = _written(got, lay), _written(ref, lay)
    for a, b, name in zip(gc, rc, NAMES):
        if a is not None:
            _eq(a, b, f"{what}: {name}")
    for a, b in zip(glo, rlo):
        assert torch.equal(a, b), f"{what}: lens / offsets"


def _row_blocks(q):
    """The rows a dense call wrote of a 2-D row copy in 16x16 blocks, row-major, on the CPU. With M % 16 != 0 the
    tensor is the first M rows of its whole 16-row blocks, so its own bytes are not the M rows: the blocks are read
    from its storage, and their rows past M, which the kernel does not write, are left out."""
    M, Kp = q.shape
    return R.unpreshuffle_b16(torch.as_strided(q, (-(-M // 16) * 16, Kp), (Kp, 1)).cpu())[:M]


# K: 1 / 33 / 300 (K % 8 != 0: the input gets storage past its end), 336 / 576 (K % 128 != 0: the last row's partial
# k-tile by masked loads), 7168; M: 1, 100, 130, 160, 257, 300 (M % 128 / 32 / 16).
@gpu
@pytest.mark.parametrize(
    "M,K,lay",
    [
        (1, 1, ROWS),
        (100, 33, ROWS),
        (130, 300, ROWS),
        (160, 336, OPND),
        (100, 336, OPND),
        (257, 576, OPND),
        (300, 7168, COLS16),
    ],
)
def test_dense(M, K, lay):
    """M % 16 != 0 with a row copy in blocks: its storage holds the last 16-row block (the rows past M unwritten)."""
    x = _x(M, K, seed=M * 7 + K)
    got = list(Q.quant_mxfp8(x, layout=lay))
    if lay & 4:
        got[0] = _row_blocks(got[0])
    for g, ref, what in zip(got, _dense_ref(x, lay & ~4), NAMES):
        _eq(g, ref, what)


@gpu
@pytest.mark.parametrize("B,N,K", [(1, 1, 1), (3, 64, 96), (2, 129, 257), (1, 304, 7168)])
def test_2d(B, N, K):
    """Weights: one scale per 32 x 32 block, shared by both copies; a batch of them in one launch."""
    w = _x(B, N, K, seed=B + N + K)
    lay = OPND if N % 16 == K % 16 == 0 else ROWS
    out = Q.quant_mxfp8(w, blk_2d=True, layout=lay)
    for b in range(B):
        for got, ref, what in zip(out, _dense_ref(w[b], lay, blk_2d=True), NAMES):
            _eq(got[b], ref, f"{what}[{b}]")
    if B == 1:
        for got, ref, what in zip(Q.quant_mxfp8(w[0], blk_2d=True, layout=lay), out, NAMES):
            _eq(got, ref[0], f"2-D input: {what}")


@gpu
@pytest.mark.parametrize("M,K,lay,blk_2d", [(130, 576, COLS16, False), (160, 336, OPND, True)])
def test_single_copy(M, K, lay, blk_2d):
    """``rows`` / ``cols`` False: the other copy of the dual cast, bit for bit, alone."""
    x = _x(M, K, seed=M + K)
    both = Q.quant_mxfp8(x, blk_2d=blk_2d, layout=lay)
    rows = Q.quant_mxfp8(x, blk_2d=blk_2d, cols=False, layout=lay)
    cols = Q.quant_mxfp8(x, blk_2d=blk_2d, rows=False, layout=lay)
    assert rows[2:] == (None, None) and cols[:2] == (None, None)
    for got, ref, what in zip(rows[:2] + cols[2:], both, NAMES):
        _eq(got, ref, what)


@gpu
def test_into():
    """``into``: an input of the same shape is quantized into the tensors an earlier call returned (the same
    objects, the same storage), with the bytes of a call of its own; a tuple of another shape, copy set or
    allocation (another layout's with the same shapes, tensors without the operands' storage slack), or no tuple
    of four, are refused."""
    for kw, shape in (
        (dict(blk_2d=True, layout=OPND), (2, 64, 256)),
        (dict(), (48, 300)),
        (dict(cols=False), (40, 96)),
        (dict(layout=OPND), (100, 336)),  # M % 16 != 0: the row copy is the first rows of its whole blocks
    ):
        a, b = _x(*shape, seed=5), _x(*shape, seed=6)
        # a 2-D row copy in blocks: the M rows are a call's bytes, not the tensor's own (_row_blocks)
        blocks = len(shape) == 2 and kw.get("layout", ROWS) & 4
        first = Q.quant_mxfp8(a, **kw)
        ptrs = [None if t is None else t.data_ptr() for t in first]
        fresh = Q.quant_mxfp8(b, **kw)
        want = [
            None if t is None else _row_blocks(t) if blocks and i == 0 else t.clone()
            for i, t in enumerate(fresh)
        ]
        got = Q.quant_mxfp8(b, **kw, into=first)
        for i, (g, f, w, ptr, what) in enumerate(zip(got, first, want, ptrs, NAMES)):
            assert g is f, f"{kw} {what}: not the tensor handed in"
            if g is not None:
                assert g.data_ptr() == ptr, f"{kw} {what}: moved"
                _eq(_row_blocks(g) if blocks and i == 0 else g, w, f"{kw} {what}")
    w, odd = _x(2, 64, 256, seed=7), _x(100, 336, seed=9)
    kw = dict(blk_2d=True, layout=OPND)
    first = Q.quant_mxfp8(w, **kw)
    refused = {
        "another shape": lambda: Q.quant_mxfp8(_x(2, 64, 384, seed=8), **kw, into=first),
        "a copy the call does not write": lambda: Q.quant_mxfp8(w, cols=False, **kw, into=first),
        "a copy the tuple does not hold": lambda: Q.quant_mxfp8(w, **kw, into=(*first[:2], None, None)),
        "no storage slack": lambda: Q.quant_mxfp8(w, **kw, into=tuple(t.clone() for t in first)),
        "three tensors": lambda: Q.quant_mxfp8(w, **kw, into=first[:3]),
        "not a tuple": lambda: Q.quant_mxfp8(w, **kw, into=first[0]),
        # the same shapes, but row-major rows end at M: the blocks' last 16-row block would run into the scales
        "another layout": lambda: Q.quant_mxfp8(odd, layout=OPND, into=Q.quant_mxfp8(odd)),
    }
    for what, call in refused.items():
        with pytest.raises(ValueError, match="into"):
            call()


@gpu
def test_special_blocks():
    """Hand-made blocks: zero, denormal, NaN, +-Inf, exact powers, the rule's boundary."""
    vals = [0.0, 2.0**-133, -(2.0**-130), 2.0**-126, 448.0, -448.0, 449.0, 1.9375 * 2**20, -1.875 * 2**-90,
            float("inf"), -float("inf"), float("nan"), 3.0e38, -3.0e38, 1.0, -0.0]  # fmt: skip
    x = torch.zeros(64, 64)
    for i, v in enumerate(vals):
        x[i, :32] = v * torch.linspace(-1, 1, 32) if i % 2 else v  # whole-block value or a ramp ending in it
        x[i, 32 + i] = v
        x[16 + i, 7] = v
    x = x.to(torch.bfloat16).cuda()
    for got, ref, what in zip(Q.quant_mxfp8(x), _dense_ref(x, ROWS), NAMES):
        _eq(got, ref, what)


@gpu
@pytest.mark.parametrize("M,K", [(130, 512), (3, 200)])
def test_wire_rows(M, K):
    """``quant_mxfp8_rows``, MegaMoE's wire format: row-major codes and raw scales, K padded to 128."""
    x = _x(M, K, seed=M + K)
    ref = R.quant_rows(torch.nn.functional.pad(x.cpu(), (0, _c128(K) - K)))
    for got, exp, what in zip(Q.quant_mxfp8_rows(x), ref, NAMES):
        _eq(got, exp, what)


def _lens(case, seed):
    if case in ("random", "many"):  # many: 70 experts, the lookup's multi-chunk path
        g = torch.Generator().manual_seed(seed)
        n, hi = (13, 300) if case == "random" else (70, 60)
        lens = torch.randint(0, hi, (n,), generator=g)
        lens[torch.randint(0, n, (n // 4,), generator=g)] = 0
        return lens
    if case == "skew":  # one hot expert, empties, a single token
        return torch.tensor([1500, 0, 1, 300, 0, 0, 77, 640, 0, 2, 129, 0, 31, 0, 0, 256])
    return torch.tensor(case)


RAGGED = [31, 32, 33, 1, 0, 127, 128, 129]


# (Inf / NaN inputs only for K % 32 == 0: in a partial 32-block the K padding of a NaN block holds NaN codes, which
# the reference, quantizing at K, does not model.)
@gpu
@pytest.mark.parametrize(
    "case,K,lay",
    [
        ([1], 64, OPND),
        ([0, 5, 0], 200, ROWS),
        (RAGGED, 2048, OPND),
        ([256, 256, 256, 256], 200, ROWS),
        ([0, 0, 0], 200, ROWS),  # no tokens: only the lens / offsets are written
        ("many", 64, COLS16),
    ],
)
def test_grouped(case, K, lay):
    lens = _lens(case, K)
    M = int(lens.sum())
    x = _x(M, K, seed=K + M, special=M > 0 and K % 32 == 0)
    lens_d = lens.cuda()
    out = Q.grouped_quant_mxfp8(x, lens_d, _offs(lens_d), layout=lay)
    R.check_grouped(out, x, lens, **_flags(lay))
    if case == RAGGED:  # one copy alone
        rows = Q.grouped_quant_mxfp8(x, lens_d, _offs(lens_d), cols=False, layout=lay)
        cols = Q.grouped_quant_mxfp8(x, lens_d, _offs(lens_d), rows=False, layout=lay)
        assert rows[2:4] == (None, None) and cols[:2] == (None, None)
        _same(rows, out, lay, "rows only")
        _same(cols, out, lay, "columns only")


# ---- fused producers: GLU / dGLU (gfx950 phase-2 math), gather (permute), gather of MX rows
def _ulp_close(got, ref, what):
    """bf16 within one ulp of the torch math, and nearly all exactly equal. The kernels evaluate the same fp32
    formula with the device's exp2 and division, whose last bits may differ from the host's; a few fp32 ulps move
    the bf16 rounding only for values next to a rounding boundary, by one bf16 ulp. The 99.5 % floor is empirical
    (every case here is above it): it catches a systematic difference, not a derived bound."""
    a, b = got.cpu().view(torch.int16).int(), ref.cpu().view(torch.int16).int()
    near = ((a - b).abs() <= 1) | ((got.cpu().float() - ref.cpu().float()).abs() <= 1e-35)
    assert near.all(), f"{what}: {int((~near).sum())} values more than an ulp off"
    assert (a == b).float().mean() > 0.995, f"{what}: only {float((a == b).float().mean()):.4f} exact"


# (group lengths, I, activation, clamp limit, alpha, glu_offset): the last three are Megatron's quick_geglu,
# as MiniMax-M3 has it (alpha 1.702, up + 1, clamp 7, its experts' width), each of the two alone, unclamped
GLU_CASES = [
    ([0, 5, 0], 128, "silu", None, 1.0, 0.0),
    (RAGGED, 2048, "silu", 7.0, 1.0, 0.0),
    ("random", 256, "gelu", 7.0, 1.0, 0.0),
    ("skew", 2048, "gelu", None, 1.0, 0.0),
    (RAGGED, 3072, "silu", 7.0, 1.702, 1.0),
    ("skew", 256, "silu", None, 1.702, 0.0),
    ("random", 256, "gelu", None, 1.0, 0.5),
]


def _glu_inputs(case, I, seed):
    lens = _lens(case, seed)
    M = int(lens.sum())
    g = torch.Generator(device="cuda").manual_seed(M + seed)
    l1 = (torch.randn(M, 2 * I, generator=g, device="cuda") * 3).to(torch.bfloat16)
    dact = torch.randn(M, I, generator=g, device="cuda").to(torch.bfloat16)
    probs = torch.rand(M, generator=g, device="cuda")
    probs[::17] = 0
    return lens, lens.cuda(), _offs(lens.cuda()), l1, dact, probs


@gpu
@pytest.mark.parametrize("case,I,act,clamp,alpha,offset", GLU_CASES)
def test_glu(case, I, act, clamp, alpha, offset):
    """The activation (taken out by ``act_out``) is the torch math's within an ulp, and what the kernel made of it
    is its quantization bit for bit; without ``act_out`` (the kernel training runs) the outputs are the same."""
    lens, lens_d, offs, l1, _, probs = _glu_inputs(case, I, I)
    glu = dict(alpha=alpha, glu_offset=offset)
    act_v = torch.full((l1.shape[0], I), float("nan"), dtype=torch.bfloat16, device="cuda")
    out = Q.grouped_glu_quant_mxfp8(l1, probs, lens_d, offs, act, clamp, act_out=act_v, layout=OPND, **glu)
    _ulp_close(act_v, R.glu_ref(l1.cpu(), probs.cpu(), act, clamp, alpha, offset), "act")
    R.check_grouped(out, act_v, lens, **_flags(OPND))
    plain = Q.grouped_glu_quant_mxfp8(l1, probs, lens_d, offs, act, clamp, layout=OPND, **glu)
    _same(plain, out, OPND, "no act_out")
    if case == "skew":  # MegaMoE's forward when no backward follows: no column copy
        rows = Q.grouped_glu_quant_mxfp8(l1, probs, lens_d, offs, act, clamp, cols=False, layout=OPND, **glu)
        assert rows[2:4] == (None, None)
        _same(rows, out, OPND, "rows only")


# both copies in blocks (the GEMM layout); once with row-major rows (COLS16), for both of the kernel's row stores
@gpu
@pytest.mark.parametrize("case,I,act,clamp,alpha,offset", GLU_CASES)
def test_dglu(case, I, act, clamp, alpha, offset):
    lens, lens_d, offs, l1, dact, probs = _glu_inputs(case, I, I + 1)
    lay = COLS16 if case == "random" else OPND
    glu = dict(alpha=alpha, glu_offset=offset)
    grad_v = torch.full((l1.shape[0], 2 * I), float("nan"), dtype=torch.bfloat16, device="cuda")
    gp, *out = Q.grouped_dglu_quant_mxfp8(
        dact, l1, probs, lens_d, offs, act, clamp, grad_out=grad_v, layout=lay, **glu
    )
    ref_grad, ref_gp = R.dglu_ref(dact.cpu(), l1.cpu(), probs.cpu(), act, clamp, alpha, offset)
    _ulp_close(grad_v, ref_grad, "grad_l1")
    torch.testing.assert_close(gp.cpu(), ref_gp, rtol=1e-4, atol=1e-4 * float(ref_gp.abs().max() + 1))
    R.check_grouped(out, grad_v, lens, **_flags(lay))
    gp2, *plain = Q.grouped_dglu_quant_mxfp8(dact, l1, probs, lens_d, offs, act, clamp, layout=lay, **glu)
    _same(plain, out, lay, "no grad_out")
    assert torch.equal(gp2, gp), "no grad_out: grad_probs"


@gpu
@pytest.mark.parametrize("case,I,act,clamp,alpha,offset", GLU_CASES[:3])
def test_unit_probs(case, I, act, clamp, alpha, offset):
    """probs None (unit probs) gives the GLU / dGLU copies bit for bit as probs of ones, and no grad_probs."""
    lens, lens_d, offs, l1, dact, probs = _glu_inputs(case, I, I + 2)
    glu = dict(alpha=alpha, glu_offset=offset)
    ones = torch.ones_like(probs)
    got = Q.grouped_glu_quant_mxfp8(l1, None, lens_d, offs, act, clamp, layout=OPND, **glu)
    _same(got, Q.grouped_glu_quant_mxfp8(l1, ones, lens_d, offs, act, clamp, layout=OPND, **glu), OPND, "glu")
    gp, *got = Q.grouped_dglu_quant_mxfp8(dact, l1, None, lens_d, offs, act, clamp, layout=OPND, **glu)
    _, *ref = Q.grouped_dglu_quant_mxfp8(dact, l1, ones, lens_d, offs, act, clamp, layout=OPND, **glu)
    assert gp is None
    _same(got, ref, OPND, "dglu")


@gpu
def test_glu_alpha_offset_rejected():
    """alpha is the silu gate's (a positive finite number) and the offset is finite and not negative (the zero
    padding rows would become -0): anything else raises before a kernel is built."""
    _, lens_d, offs, l1, dact, probs = _glu_inputs([0, 5, 0], 128, 1)
    bad = (
        dict(activation="gelu", alpha=1.702),
        dict(alpha=0.0),
        dict(alpha=float("nan")),
        dict(glu_offset=float("inf")),
        dict(glu_offset=-0.5),
    )
    for kw in bad:
        with pytest.raises(ValueError, match="alpha"):
            Q.grouped_glu_quant_mxfp8(l1, probs, lens_d, offs, **kw)
        with pytest.raises(ValueError, match="alpha"):
            Q.grouped_dglu_quant_mxfp8(dact, l1, probs, lens_d, offs, **kw)


@gpu
@pytest.mark.parametrize(
    "case,H,with_probs,lay",
    [(RAGGED, 200, False, ROWS), ("random", 7168, True, OPND), ("skew", 7168, False, COLS16)],
)
def test_gather(case, H, with_probs, lay):
    lens = _lens(case, H)
    M = int(lens.sum())
    T = max(1, M // 3)
    g = torch.Generator(device="cuda").manual_seed(M + H)
    x = _x(T, H, seed=H, special=H % 32 == 0)
    d2s = torch.randint(0, T, (M,), generator=g, device="cuda", dtype=torch.int32)
    if M > 4:
        d2s[1::9], d2s[3] = -1, T + 5  # rows of no token
    pp = torch.rand(M, generator=g, device="cuda") if with_probs else None
    if pp is not None:
        pp[::7] = 0
    lens_d = lens.cuda()
    out = Q.grouped_gather_quant_mxfp8(x, d2s, lens_d, _offs(lens_d), pp, layout=lay)
    vals = R.gather_rows(x.cpu(), d2s.cpu(), None if pp is None else pp.cpu())
    R.check_grouped(out, vals, lens, **_flags(lay))


# MegaMoE's pool gather of dispatched MX rows (both copies in the GEMM layout; once with row-major rows), and the
# rows alone
@gpu
@pytest.mark.parametrize("case,H,lay", [(RAGGED, 7168, OPND), ("skew", 7168, COLS16)])
def test_gather_fp8(case, H, lay):
    """Codes and scales kept by the row copy, the columns re-quantized from the exact dequantized values."""
    lens = _lens(case, H)
    M = int(lens.sum())
    T = max(1, M // 3)
    x = _x(T, H, seed=H)  # denormal rows too: scale byte 0 with non-zero codes
    q, s = R.quant_rows(x.cpu())
    g = torch.Generator(device="cuda").manual_seed(M + H)
    d2s = torch.randint(-1, T, (M,), generator=g, device="cuda", dtype=torch.int32)
    if M > 4:
        d2s[3] = T + 5
    lens_d = lens.cuda()
    out = Q.grouped_gather_fp8_quant_mxfp8(q.cuda(), s.cuda(), d2s, lens_d, _offs(lens_d), layout=lay)
    R.check_grouped_ref(out, R.quant_grouped_fp8(q, s, d2s.cpu(), lens), lens, **_flags(lay))
    if case == "skew":
        rows = Q.grouped_gather_fp8_quant_mxfp8(q.cuda(), s.cuda(), d2s, lens_d, _offs(lens_d), cols=False)
        assert rows[2:4] == (None, None)
        _same(rows, out, lay, "rows only")


class _HipMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _HipMemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleType", ctypes.c_int),
        ("location", _HipMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_uint32),
    ]


class _HipMemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _HipMemLocation), ("flags", ctypes.c_int)]


class _CudaArray:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


@contextlib.contextmanager
def tensor_at_mapping_end(shape, dtype):
    """A CUDA tensor whose last byte is the last mapped byte of its virtual address range: HIP's virtual memory API
    reserves a page more than it maps, so a kernel that reads past the tensor faults instead of reading a neighbour.
    A regression therefore shows as a GPU page fault that ends the pytest process, not as a failed assertion.
    Skips the test where the API is not available. Unmapped on exit, after a device synchronize; the tensor must
    not be used afterwards."""
    torch.zeros(1, device="cuda")  # the runtime is up, so its library is loaded
    if not torch.version.hip:
        pytest.skip("HIP virtual memory API")
    with open("/proc/self/maps") as maps:
        path = next((line.split()[-1] for line in maps if "libamdhip64" in line), None)
    if path is None:
        pytest.skip("libamdhip64 not loaded")
    hip = ctypes.CDLL(path)
    loc = _HipMemLocation(type=1, id=torch.cuda.current_device())  # hipMemLocationTypeDevice
    prop = _HipMemAllocationProp(type=1, requestedHandleType=0, location=loc)  # pinned, no export handle
    gran = ctypes.c_size_t()
    if hip.hipMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0):
        pytest.skip("hipMemGetAllocationGranularity failed")
    nbytes = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
    page = gran.value
    size = max(1, -(-nbytes // page)) * page
    va, handle = ctypes.c_void_p(), ctypes.c_void_p()
    no_flags = ctypes.c_ulonglong(0)
    if hip.hipMemAddressReserve(
        ctypes.byref(va), ctypes.c_size_t(size + page), ctypes.c_size_t(page), None, no_flags
    ):
        pytest.skip("hipMemAddressReserve failed")
    mapped = False
    try:
        if hip.hipMemCreate(ctypes.byref(handle), ctypes.c_size_t(size), ctypes.byref(prop), no_flags):
            pytest.skip("hipMemCreate failed")
        if hip.hipMemMap(va, ctypes.c_size_t(size), ctypes.c_size_t(0), handle, no_flags):
            pytest.skip("hipMemMap failed")
        mapped = True
        access = _HipMemAccessDesc(location=loc, flags=3)  # read-write
        if hip.hipMemSetAccess(va, ctypes.c_size_t(size), ctypes.byref(access), ctypes.c_size_t(1)):
            pytest.skip("hipMemSetAccess failed")
        raw = torch.as_tensor(_CudaArray(va.value + size - nbytes, nbytes), device="cuda")
        yield raw.view(dtype).view(shape)
    finally:
        torch.cuda.synchronize()  # nothing may still use the range
        if mapped:
            hip.hipMemUnmap(va, ctypes.c_size_t(size))
        if handle.value:
            hip.hipMemRelease(handle)
        hip.hipMemAddressFree(va, ctypes.c_size_t(size + page))


def _o_norm_gate_ref(x, gate, npg, s_grp, eps):
    """Primus's Triton o_norm gate (``_o_norm_gate_fwd_kernel`` in Primus's ``muse_spark/norm_fwd_kernels.py``: one
    [heads, 64] block per token, its layout and so its reduction order) on x [M, K] and the gate view: the values the
    fused o_norm gate (``P_ONORM``) reproduces bit for bit."""
    import triton
    import triton.language as tl

    @triton.jit
    def kern(X, G, Y, eps, s_tok, s_grp, NPG: tl.constexpr, NH: tl.constexpr):
        tok = tl.program_id(0)
        h = tl.arange(0, NH)
        off = (tok * NH + h)[:, None] * 64 + tl.arange(0, 64)[None, :]
        x = tl.load(X + off).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=1) / 64 + eps)
        y = (x * r[:, None]).to(tl.bfloat16).to(tl.float32)
        goff = tok * s_tok + (h // NPG) * s_grp + (h % NPG) * 64
        s = tl.sigmoid(tl.load(G + goff[:, None] + tl.arange(0, 64)[None, :]).to(tl.float32))
        tl.store(Y + off, (y * s).to(tl.bfloat16))

    M, K = x.shape
    y = torch.empty_like(x)
    kern[(M,)](x, gate, y, eps, gate.stride(0), s_grp, NPG=npg, NH=K // 64, num_warps=8 if K >= 8192 else 4)
    return y


@gpu
@pytest.mark.parametrize("M,groups,npg,lay", [(512, 16, 8, OPND), (336, 4, 8, OPND), (100, 2, 2, ROWS)])
def test_o_norm_gate(M, groups, npg, lay):
    """The fused o_norm gate's y (taken out by ``out``) is the Triton o_norm gate's bit for bit (zero rows, gates
    whose sigmoid is denormal or 1, tiny and large values), and its copies are ``quant_mxfp8`` of it: the codes,
    scales and allocations (M off 128: the column copy's zero padding; off 16 with row-major codes, as a row copy in
    16x16 blocks leaves its last block's rows past M unwritten). The gate is read in place from a packed QKV row (the
    q / gate / k / v blocks of each group)."""
    g = torch.Generator(device="cuda").manual_seed(M)
    w = npg * 64
    x = (torch.randn(M, groups * w, device="cuda", generator=g) * 3).bfloat16()
    qkv = (torch.randn(M, groups, 2 * w + 128, device="cuda", generator=g) * 4).bfloat16()
    qkv[:, :, w : w + 7] = -95.0
    qkv[:, :, w + 64 : w + 70] = 95.0
    qkv[3, :, w : 2 * w] = -100.0
    x[:2] = 0
    x[5, 100:200] *= 1e-20
    x[7, 30:40] = 3e4
    gate = qkv[:, :, w : 2 * w]
    want = _o_norm_gate_ref(x, gate, npg, gate.stride(1), 1e-5)
    y = torch.empty_like(x)
    got = Q.o_norm_gate_quant_mxfp8(x, gate, npg, gate.stride(1), 1e-5, layout=lay, out=y)
    _eq(y, want, "y")
    for a, b, name in zip(got, Q.quant_mxfp8(want, layout=lay), NAMES):
        assert (a.shape, a.stride(), a.untyped_storage().nbytes()) == (
            b.shape,
            b.stride(),
            b.untyped_storage().nbytes(),
        )
        _eq(a, b, name)
    for a, b, name in zip(
        Q.o_norm_gate_quant_mxfp8(x, gate, npg, gate.stride(1), 1e-5, layout=lay), got, NAMES
    ):
        _eq(a, b, f"without out: {name}")


@gpu
def test_o_norm_gate_rejects():
    x = torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    for args in (
        (x[:, :192], gate[:, :192], 2, 128),
        (x, gate, 1, 64),
        (x.float(), gate, 2, 128),
        (x, gate[:32], 2, 128),
    ):
        with pytest.raises(ValueError, match="o_norm gate"):
            Q.o_norm_gate_quant_mxfp8(*args, 1e-5)


@gpu
def test_tail_at_mapping_end():
    """Inputs whose last byte ends their GPU mapping (a read past them faults), with K % 128 != 0: the tile load
    addresses whole 128-column rows, so the last row's partial k-tile must not come in by TDM. Every producer and
    entry, each input in turn; K % 8 != 0 and K < 64 (a row's tile load reaches several rows ahead) go through a
    copy with room. The outputs are those of the same inputs in ordinary storage."""
    M, K, I = 257, 576, 128
    lens = torch.tensor([100, 0, 157], device="cuda")
    offs = _offs(lens)
    x, w, x300 = _x(M, K, seed=1), _x(3, 64, 96, seed=2), _x(130, 300, seed=3)
    x32, x8 = _x(130, 32, seed=6), _x(129, 8, seed=7)
    g = torch.Generator(device="cuda").manual_seed(4)
    l1 = (torch.randn(M, 2 * I, generator=g, device="cuda") * 3).to(torch.bfloat16)
    dact = torch.randn(M, I, generator=g, device="cuda").to(torch.bfloat16)
    probs = torch.rand(M, generator=g, device="cuda")
    d2s = torch.arange(M, device="cuda", dtype=torch.int32).flip(0)  # the last row first
    q8, s8 = (t.cuda() for t in R.quant_rows(_x(M, 512, seed=5, special=False).cpu()))
    cases = {
        "dual": (lambda a: Q.quant_mxfp8(a, layout=COLS16), [x]),
        "2d": (lambda a: Q.quant_mxfp8(a, blk_2d=True, layout=OPND), [w]),
        "K % 8 != 0": (lambda a: Q.quant_mxfp8(a), [x300]),
        "K = 32": (lambda a: Q.quant_mxfp8(a), [x32]),
        "K = 8": (lambda a: Q.quant_mxfp8(a), [x8]),
        "grouped": (lambda a: Q.grouped_quant_mxfp8(a, lens, offs), [x]),
        "glu": (lambda a: Q.grouped_glu_quant_mxfp8(a, probs, lens, offs), [l1]),
        "dglu": (lambda a, b: Q.grouped_dglu_quant_mxfp8(a, b, probs, lens, offs)[1:], [dact, l1]),
        "gather": (lambda a: Q.grouped_gather_quant_mxfp8(a, d2s, lens, offs), [x]),
        "fp8 rows": (lambda a, b: Q.grouped_gather_fp8_quant_mxfp8(a, b, d2s, lens, offs), [q8, s8]),
    }
    for name, (fn, inputs) in cases.items():
        ref = fn(*inputs)
        for i, t in enumerate(inputs):  # each input in turn at the end of its mapping
            with tensor_at_mapping_end(t.shape, t.dtype) as e:
                e.copy_(t)
                got = fn(*[e if j == i else u for j, u in enumerate(inputs)])
                what = f"{name}, input {i} at the mapping end"
                if len(got) == 8:
                    _same(got, ref, ROWS, what)
                else:
                    for a, b, n in zip(got, ref, NAMES):
                        assert (a is None) == (b is None)
                        if a is not None:
                            _eq(a, b, f"{what}: {n}")


@gpu
def test_refused():
    """What the kernels do not write, or cannot keep in bounds, raises ``ValueError`` before anything runs."""
    x, x256 = _x(8, 128, special=False), _x(8, 256, special=False)
    l1, probs = _x(8, 192, special=False), torch.ones(8, device="cuda")
    lens = torch.tensor([8], device="cuda")
    offs = _offs(lens)
    d2s = torch.zeros(8, dtype=torch.int32, device="cuda")
    q8, s8 = (t.cuda() for t in R.quant_rows(x.cpu()))
    bad = {
        "no copy": lambda: Q.quant_mxfp8(x, rows=False, cols=False),
        "unknown layout bits": lambda: Q.quant_mxfp8(x, layout=1),
        "fp16 input": lambda: Q.quant_mxfp8(x.half()),
        "E5M2 codes": lambda: Q.quant_mxfp8(x, torch.float8_e5m2),
        "16x16 codes, a batch with rows % 16 != 0": lambda: Q.quant_mxfp8(
            _x(2, 100, 128, special=False), layout=OPND
        ),
        "16x16 column codes, K % 16 != 0": lambda: Q.quant_mxfp8(_x(32, 120, special=False), layout=OPND),
        "int32 offsets": lambda: Q.grouped_quant_mxfp8(x, lens, offs.int()),
        "offsets on another device": lambda: Q.grouped_quant_mxfp8(x, lens, offs.cpu()),
        "no experts": lambda: Q.grouped_quant_mxfp8(x, lens[:0], offs[:1]),
        "K = 0": lambda: Q.grouped_quant_mxfp8(x[:, :0], lens, offs),
        "GLU width off the 128-column tiles": lambda: Q.grouped_glu_quant_mxfp8(l1, probs, lens, offs),
        "probs dtype": lambda: Q.grouped_glu_quant_mxfp8(x256, probs.double(), lens, offs),
        "act_out shape": lambda: Q.grouped_glu_quant_mxfp8(x256, probs, lens, offs, act_out=x[:, :64]),
        "dest2src dtype": lambda: Q.grouped_gather_quant_mxfp8(x, d2s.long(), lens, offs),
        "dest2src shorter than M": lambda: Q.grouped_gather_quant_mxfp8(x, d2s[:4], lens, offs, total_m=8),
        "gather width % 8 != 0": lambda: Q.grouped_gather_quant_mxfp8(
            _x(8, 300, special=False), d2s, lens, offs
        ),
        "MX rows: scales shape": lambda: Q.grouped_gather_fp8_quant_mxfp8(
            q8, s8[:, :2].contiguous(), d2s, lens, offs
        ),
    }
    for what, call in bad.items():
        try:
            call()
        except ValueError:
            continue
        pytest.fail(f"{what}: no ValueError")


def test_operand_slack(monkeypatch):
    """Every copy an entry allocates keeps the storage past its last byte that the MX GEMM's two-step K loop may
    address (2048 bytes: the next 16 rows of a B operand's 128-wide step); without it the GEMM falls back to its
    one-step kernels. Host-only: the entries allocate, the kernels are not run."""
    monkeypatch.setattr(Q, "_run", lambda *a, **k: None)
    monkeypatch.setattr(Q, "_check", lambda x, *a: x)
    bf = torch.bfloat16
    x, w = torch.zeros(208, 256, dtype=bf), torch.zeros(3, 64, 96, dtype=bf)
    lens = torch.tensor([0, 37, 1, 170])
    outs = {
        "dual": Q.quant_mxfp8(x, layout=COLS16),
        "weights": Q.quant_mxfp8(w, blk_2d=True, layout=OPND),
        "wire rows": Q.quant_mxfp8_rows(x),
        # every MoE producer allocates its copies the same way
        "grouped": Q.grouped_quant_mxfp8(x, lens, _offs(lens), layout=COLS16)[:4],
    }
    for name, ts in outs.items():
        for i, t in enumerate(ts):
            assert t.is_contiguous() and Q._slack(t) >= 2048, f"{name}[{i}]: {Q._slack(t)} bytes past its end"


# ---- the dispatch to these kernels (the recipes' checks and the layout's inverse: host-only)
RAW, PACKED = ScalingRecipe(), ScalingRecipe(shuffle_scale=True)  # (PACKED: packed scales, row-major codes)
MX_A = MX_B = ScalingRecipe(shuffle_scale=True, shuffle_out=True)


@gpu
def test_grouped_single_copy_op():
    """``grouped_quantize_fp8(axis=)`` with the MX GEMM recipes returns that copy of the grouped dual cast and its
    lens / offsets."""
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.ops import quantization as O

    E4, MX, kw = torch.float8_e4m3fn, ScalingGranularity.MX_BLOCKWISE, dict(block_size=32)
    x = _x(130, 576, seed=1)
    lens = torch.tensor([0, 37, 1, 92], device="cuda")
    offs = _offs(lens)
    ref = Q.grouped_quant_mxfp8(x, lens, offs, layout=OPND)
    q, s, ln, of = O.grouped_quantize_fp8(x, E4, MX, lens, offs, axis=1, scaling_recipe=MX_A, **kw)
    _same((q, s, None, None, ln, of, *ref[6:]), ref, OPND, "grouped rows")
    q, s, ln, of = O.grouped_quantize_fp8(x, E4, MX, lens, offs, axis=0, scaling_recipe=MX_B, **kw)
    _same((None, None, q, s, *ref[4:6], ln, of), ref, OPND, "grouped columns")


def test_gemm_layout_dispatch(monkeypatch):
    """``_gfx1250_mxfp8``: raw recipes keep the usual path, a GEMM layout the quantizer cannot write raises, and
    nothing is taken off gfx1250."""
    x, E4 = torch.empty(32, 64, dtype=torch.bfloat16), torch.float8_e4m3fn
    assert QI._gfx1250_mxfp8(x, E4, RAW, RAW) is None
    for args in (
        (x.float(), E4, MX_A, MX_A),
        (x, torch.float8_e5m2, MX_A, MX_A),
        (x, E4, MX_A, RAW),
        (x, E4, RAW, MX_B),
        (x, E4, MX_A, ScalingRecipe(shuffle_scale=True, use_sr=True)),
        (x, E4, MX_A, MX_A, False),
    ):
        with pytest.raises(NotImplementedError, match="MX GEMM layout"):
            QI._gfx1250_mxfp8(*args)
    monkeypatch.setattr(QI, "is_gfx1250", lambda: False)
    assert QI._gfx1250_mxfp8(x, E4, MX_A, MX_B) is None


@pytest.mark.parametrize("shape", [(3, 64, 128), (100, 200)])
def test_gemm_layout_undone(shape):
    """``_gfx1250_unshuffle_mxfp8`` gives dequantization row-major codes and raw scales back (rows % 32 != 0: the
    packed scales' pad rows are dropped; a 2-D copy in blocks with rows % 16 != 0: its storage holds the last
    16-row block); a raw recipe's tensors pass through."""
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(sum(shape))).to(torch.bfloat16)
    x = torch.nn.functional.pad(x, (0, _c128(shape[-1]) - shape[-1]))
    qs = [R.quant_rows(t) for t in x.reshape(-1, *x.shape[-2:])]
    q, s = (torch.stack(t).reshape(*x.shape[:-1], -1) for t in zip(*qs))
    for rec in (PACKED, MX_A):
        qg = q
        if rec.shuffle_out:
            R_ = shape[-2]
            full = torch.nn.functional.pad(q.view(torch.uint8), (0, 0, 0, -R_ % 16)).view(q.dtype)
            qg = R.preshuffle_b16(full)[..., :R_, :]
        got = QI._gfx1250_unshuffle_mxfp8(qg, R.pack_scales(s), rec)
        _eq(got[0], q, f"{rec}: codes")
        _eq(got[1], s, f"{rec}: scales")
    for rec in (RAW, None):
        got = QI._gfx1250_unshuffle_mxfp8(q, s, rec)
        assert got[0] is q and got[1] is s
