###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP6 pair packer (``quantize_mxfp6_pair_dual``): both dual packs of a single block's two activations in one
launch.

Host: the kernel's address arithmetic against ``tilescale`` and the reference code packing, the shape contract, the
fake's sizes, the argument validation. gfx950 (skipped elsewhere): the eight blobs byte for byte against the two
packers the kernel replaces (``quantize_mxfp6_dual`` of the first activation, ``quantize_mxfp6_fused_dual`` with the
``BIAS_GELU`` prologue of the second), at the Flux single-block shapes and on data that takes every path of the packers
(all-zero groups, negative zeros, denormals, inputs at the overflow-safe threshold, infinities, NaNs, every bf16 value
through the GELU).
"""

import itertools
import random
import warnings

import pytest
import torch

import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.quantization import quantization_fp6_impl as impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6_PAIR_LAYOUTS,
    MXFP6Prologue,
    _quantize_mxfp6_pair_dual_impl_fake,
    mxfp6_pack_layout,
    mxfp6_pack_sizes,
    mxfp6_pair_pack_error,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_pair_dual,
)

BF16 = torch.bfloat16
ROW, COL = MXFP6_PAIR_LAYOUTS

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 pair packer requires gfx950"
)


def _kernel():
    """The kernel module, or skip: FlyDSL (which the module imports) is not installed everywhere the host tests run."""
    pytest.importorskip("flydsl")
    from primus_turbo.flydsl.quantization import mxfp6_pair_dual

    return mxfp6_pair_dual


# ── host: the kernel's addresses are tilescale's ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("k", [256, 512, 768, 3072, 12288])
@pytest.mark.parametrize("rows", [256, 1024, 16384])
def test_scale_addresses_are_tilescales(rows, k):
    kernel = _kernel()
    row = torch.arange(rows, dtype=torch.int64).view(-1, 1)
    kblk = torch.arange(k // 32, dtype=torch.int64).view(1, -1)
    assert torch.equal(kernel.ts_scale_byte_a(row, kblk, k), TS.ts_scale_byte(row, kblk, is_b=False, K=k))
    assert torch.equal(
        kernel.ts_scale_byte_b4(row, kblk, k), TS.ts_scale_byte(row, kblk, is_b=True, K=k, ilv=4)
    )


@pytest.mark.parametrize("rows, k", [(256, 512), (512, 768), (768, 1024)])
def test_row_code_addresses_land_in_their_own_group(rows, k):
    """Each (row, group) of the MXFP6 operand owns 16 bytes of the C0 plane and 8 bytes of the C1 plane, where the
    reference packing (``pack_fp6_codes``) puts that group's 32 codes: all groups together cover both planes once, and
    a buffer with only that group's codes set has its set bytes inside those 24."""
    kernel = _kernel()
    c0_bytes = rows * k // 2
    seen0 = torch.zeros(c0_bytes, dtype=torch.int32)
    seen1 = torch.zeros(rows * k // 4, dtype=torch.int32)
    for r in range(rows):
        for g in range(k // 32):
            c0, c1 = kernel.ts_row_code_words(r, g, k, rows)
            seen0[c0 * 4 : c0 * 4 + 16] += 1
            seen1[c1 * 4 - c0_bytes : c1 * 4 - c0_bytes + 8] += 1
    assert bool((seen0 == 1).all()) and bool((seen1 == 1).all())

    gen = torch.Generator().manual_seed(0)
    for r, g in ((0, 0), (1, 3), (17, 4), (rows - 1, k // 32 - 1), (rows // 2 + 5, k // 32 // 2)):
        codes = torch.zeros(rows, k, dtype=torch.uint8)
        codes[r, g * 32 : g * 32 + 32] = torch.randint(1, 64, (32,), generator=gen, dtype=torch.uint8)
        buf = TS.pack_fp6_codes(codes).view(torch.uint8).reshape(-1)
        c0, c1 = kernel.ts_row_code_words(r, g, k, rows)
        inside = torch.zeros_like(buf, dtype=torch.bool)
        inside[c0 * 4 : c0 * 4 + 16] = True
        inside[c1 * 4 : c1 * 4 + 8] = True
        assert not bool((buf[~inside] != 0).any()), (r, g)
        assert bool((buf[inside] != 0).any()), (r, g)


# ── host: contract, fakes and validation ─────────────────────────────────────────────────────────────────────


def test_shape_contract():
    kernel = _kernel()
    assert kernel.pair_dual_supported(16384, 3072, 12288) == (True, "")
    assert mxfp6_pair_pack_error(16384, 3072, 12288) is None
    for args, match in (
        ((300, 256, 256), "multiple of 256"),
        ((1024, 300, 256), "multiple of 256"),
        ((1024, 256, 100), "multiple of 256"),
        ((768, 256, 256), "interleave"),  # M / 256 odd
        ((512, 256, 256), "interleave"),  # M / 256 below 4
        ((1 << 20, 4096, 4096), "2 GiB"),
    ):
        why = mxfp6_pair_pack_error(*args)
        assert why is not None and match in why, (args, why)


@pytest.mark.parametrize("m, w0, w1", [(1024, 256, 512), (16384, 3072, 12288), (4096, 768, 1280)])
def test_fake_sizes_are_those_of_the_packers_it_replaces(m, w0, w1):
    x = torch.empty(m, w0, dtype=BF16, device="meta")
    y = torch.empty(m, w1, dtype=BF16, device="meta")
    out = _quantize_mxfp6_pair_dual_impl_fake(x, y, None, ROW, COL)
    # mxfp6_pack_sizes gives (codes, scales) of one direction: the blobs are row codes and scales, column codes and scales
    expected = [
        *mxfp6_pack_sizes(m, w0, ROW),
        *mxfp6_pack_sizes(w0, m, COL),
        *mxfp6_pack_sizes(m, w1, ROW),
        *mxfp6_pack_sizes(w1, m, COL),
    ]
    assert [t.numel() for t in out] == expected
    assert all(t.dtype == torch.uint8 for t in out)


def test_fake_through_the_dispatcher():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(1024, 256, dtype=BF16, device="cuda")
        y = torch.empty(1024, 512, dtype=BF16, device="cuda")
        b = torch.empty(512, dtype=BF16, device="cuda")
        out = torch.ops.primus_turbo.quantize_mxfp6_pair_dual_impl(x, y, b, ROW, COL)
    assert len(out) == 8 and out[0].numel() == mxfp6_pack_sizes(1024, 256, ROW)[0]


def _meta(m, w0, w1, dtype=BF16):
    return (
        torch.empty(m, w0, dtype=dtype, device="meta"),
        torch.empty(m, w1, dtype=dtype, device="meta"),
        torch.empty(w1, dtype=dtype, device="meta"),
    )


def test_validation():
    x, y, b = _meta(1024, 256, 512)
    check = impl._check_pair_operands
    with pytest.raises(ValueError, match="row layout 'ts_a'"):
        check(x, y, b, "aiter", COL)
    with pytest.raises(ValueError, match="row layout 'ts_a'"):
        check(x, y, b, ROW, "aiter")
    with pytest.raises(TypeError, match="bf16"):
        check(*_meta(1024, 256, 512, torch.float16), ROW, COL)
    with pytest.raises(ValueError, match="same rows"):
        check(x, _meta(2048, 256, 512)[1], b, ROW, COL)
    with pytest.raises(ValueError, match="bias must have shape"):
        check(x, y, torch.empty(256, dtype=BF16, device="meta"), ROW, COL)
    with pytest.raises(ValueError, match="bias must be"):
        check(x, y, torch.empty(512, dtype=torch.float32, device="meta"), ROW, COL)
    with pytest.raises(ValueError, match="2D"):
        check(x.view(-1), y, b, ROW, COL)
    with pytest.raises(ValueError, match="multiple of 256|FlyDSL is not importable"):
        check(*_meta(1024, 288, 512), ROW, COL)


def test_the_op_refuses_a_cpu_tensor():
    x = torch.zeros(1024, 256, dtype=BF16)
    with pytest.raises((RuntimeError, NotImplementedError)):
        quantize_mxfp6_pair_dual(x, torch.zeros(1024, 512, dtype=BF16))


# ── gfx950: the blobs are the two packers' ───────────────────────────────────────────────────────────────────


_NAMES = ("x_row", "x_row_s", "x_col", "x_col_s", "y_row", "y_row_s", "y_col", "y_col_s")


def _two_packers(x, y, bias):
    ref0 = quantize_mxfp6_dual(x, ROW, COL)
    ref1 = quantize_mxfp6_fused_dual(y, None, bias, MXFP6Prologue.BIAS_GELU, False, ROW, COL)[:4]
    return (*ref0, *ref1)


def _assert_same_blobs(got, ref):
    assert len(got) == 8
    for name, g, r in zip(_NAMES, got, ref):
        assert g.shape == r.shape and g.dtype == r.dtype, name
        if not torch.equal(g, r):
            bad = (g != r).nonzero().flatten()
            raise AssertionError(
                f"{name}: {bad.numel()} of {g.numel()} bytes differ, first at {bad[:8].tolist()} "
                f"(got {g[bad[:8]].tolist()}, packers {r[bad[:8]].tolist()})"
            )


def _random(m, w, gen, scale=1.0):
    return (torch.randn(m, w, device="cuda", generator=gen) * scale).to(BF16)


@requires_gfx950
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("m, w0, w1", [(1024, 256, 512), (2048, 768, 1280), (16384, 3072, 12288)])
def test_pair_pack_equals_the_two_packers(m, w0, w1, with_bias):
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(m + w0 + w1)
    x = _random(m, w0, gen, 2.0)
    y = _random(m, w1, gen, 3.0)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    got = quantize_mxfp6_pair_dual(x, y, bias)
    _assert_same_blobs(got, _two_packers(x, y, bias))
    assert mxfp6_pack_layout(got[0]) == ROW and mxfp6_pack_layout(got[2]) == COL
    assert mxfp6_pack_layout(got[4]) == ROW and mxfp6_pack_layout(got[6]) == COL


def _at_odd_offset(m, w, gen, scale=1.0):
    """A contiguous ``[m, w]`` bf16 tensor one element (2 bytes) into its storage: ``t.contiguous()`` returns it unchanged and
    its base is not 16-byte aligned."""
    flat = torch.empty(m * w + 16, dtype=BF16, device="cuda")
    t = flat[1 : 1 + m * w].view(m, w)
    t.copy_(_random(m, w, gen, scale))
    assert t.is_contiguous() and t.contiguous() is t and t.data_ptr() % 16 == 2
    return t


@requires_gfx950
@pytest.mark.parametrize("with_bias", [True, False])
def test_the_pair_pack_copies_a_contiguous_operand_at_an_odd_storage_offset(with_bias):
    """The split pair pack reads copies: a contiguous operand whose base is misaligned (``.contiguous()`` returns it unchanged)
    is copied to an aligned buffer and packs the bytes of the aligned operand."""
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(29)
    m, w0, w1 = 1024, 256, 512
    x, y = _at_odd_offset(m, w0, gen, 2.0), _at_odd_offset(m, w1, gen, 3.0)
    bias = _at_odd_offset(1, w1, gen).view(-1) if with_bias else None
    got = quantize_mxfp6_pair_dual(x, y, bias)
    aligned = (x.clone(memory_format=torch.contiguous_format), y.clone(memory_format=torch.contiguous_format))
    _assert_same_blobs(got, quantize_mxfp6_pair_dual(*aligned, None if bias is None else bias.clone()))


def _special_groups(x):
    """Overwrite 32-wide row groups of ``x`` (every 4th row, starting at group 0) with the inputs that take the
    packers' special paths."""
    m, w = x.shape
    ngroups = w // 32
    values = [
        torch.zeros(32),  # all-zero group
        -torch.zeros(32),  # negative zeros
        torch.full((32,), 1e-40),  # bf16 denormals
        torch.full((32,), 2.0**-126),  # the smallest normal
        torch.full((32,), 2.0**120),  # below the overflow-safe threshold
        torch.full((32,), 2.0**123),  # at the threshold: the safe path
        torch.full((32,), 3.0e38),  # near the largest bf16
        torch.tensor([3.0e38, -3.0e38] * 16),  # the butterfly overflows
        torch.full((32,), float("inf")),
        torch.tensor([float("inf")] + [1.0] * 31),
        torch.tensor([float("nan")] + [1.0] * 31),
        torch.tensor([float("inf"), -float("inf")] + [0.0] * 30),
        torch.tensor([1.0] + [0.0] * 31),  # one nonzero
        torch.tensor([0.0] * 31 + [-1.5]),
    ]
    for i, v in enumerate(values):
        row = 4 * i
        group = (i * 7) % ngroups
        x[row, group * 32 : group * 32 + 32] = v.to(device=x.device, dtype=BF16)
        x[(row + 1) % m, group * 32 : group * 32 + 32] = (-v).to(device=x.device, dtype=BF16)
    # the same on columns: a 32-row group of one column
    for i, v in enumerate(values):
        col = (3 * i + 1) % w
        x[32 * (i % (m // 32)) : 32 * (i % (m // 32)) + 32, col] = v.to(device=x.device, dtype=BF16)


@requires_gfx950
@pytest.mark.parametrize("with_bias", [True, False])
def test_pair_pack_special_values(with_bias):
    _kernel()
    m, w0, w1 = 1024, 512, 768
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = _random(m, w0, gen)
    y = _random(m, w1, gen)
    _special_groups(x)
    _special_groups(y)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    _assert_same_blobs(quantize_mxfp6_pair_dual(x, y, bias), _two_packers(x, y, bias))


@requires_gfx950
@pytest.mark.parametrize("with_bias", [False, True])
def test_pair_pack_gelu_matches_the_fused_packer_for_every_bf16(with_bias):
    """Every one of the 65536 bf16 bit patterns goes through the second activation's GELU (with a bias, each is
    added to one: the bias-add is rounded to bf16 first)."""
    _kernel()
    m, w1 = 1024, 512  # 524288 elements: every pattern eight times, in a scrambled order
    gen = torch.Generator(device="cuda").manual_seed(11)
    codes = torch.arange(m * w1, device="cuda", dtype=torch.int64) % 65536
    codes = codes[torch.randperm(m * w1, device="cuda", generator=gen)]
    y = ((codes + 32768) % 65536 - 32768).to(torch.int16).view(m, w1).view(BF16)  # the bit patterns, as int16
    x = _random(m, 256, gen)
    bias = _random(1, w1, gen, 0.5).view(-1) if with_bias else None
    _assert_same_blobs(quantize_mxfp6_pair_dual(x, y, bias), _two_packers(x, y, bias))


def _inject(t, gen, density, patterns):
    """Overwrite a random ``density`` of the entries of the bf16 tensor ``t`` with the given bf16 bit patterns."""
    bits = t.view(torch.int16)
    mask = torch.rand(t.shape, generator=gen, device=t.device) < density
    table = torch.tensor(
        [p - 65536 if p >= 32768 else p for p in patterns], dtype=torch.int16, device=t.device
    )
    pick = torch.randint(0, len(patterns), t.shape, generator=gen, device=t.device)
    bits[mask] = table[pick][mask]


# +inf, -inf, the quiet and the signalling NaNs of both signs; the largest finite values of both signs
_NONFINITE = (0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81)
_HUGE = (0x7F7F, 0xFF7F, 0x7E80, 0xFE80, 0x7A00, 0xFA00)


@requires_gfx950
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("density", [0.004, 0.02, 0.06, 0.2])
@pytest.mark.parametrize(
    "patterns", [_NONFINITE, _NONFINITE + _HUGE], ids=["nonfinite", "nonfinite_and_huge"]
)
def test_pair_pack_nonfinite_groups_match_the_two_packers(patterns, density, with_bias):
    """Random infinities and NaNs of both signs (several in one group): the MXFP4 column pack's butterfly adds
    NaNs of different signs, whose sign depends on the instruction (a packed ``v_pk_add_f32`` with a negate modifier
    differs from ``v_sub_f32``), so the codes of such a group are the same as the packers' only when the kernel adds
    and subtracts as they do."""
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(int(density * 1000) + len(patterns))
    m, w0, w1 = 1024, 256, 512
    x = _random(m, w0, gen, 2.0)
    y = _random(m, w1, gen, 3.0)
    _inject(x, gen, density, patterns)
    _inject(y, gen, density, patterns)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    _assert_same_blobs(quantize_mxfp6_pair_dual(x, y, bias), _two_packers(x, y, bias))


@requires_gfx950
def test_pair_pack_is_deterministic():
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(3)
    x, y = _random(1024, 256, gen), _random(1024, 512, gen)
    bias = _random(1, 512, gen).view(-1)
    first = quantize_mxfp6_pair_dual(x, y, bias)
    second = quantize_mxfp6_pair_dual(x, y, bias)
    _assert_same_blobs(first, second)


@requires_gfx950
def test_pair_pack_handles_non_contiguous_and_refuses_bad_shapes():
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(5)
    wide = _random(1024, 512, gen)
    x = wide[:, :256]  # a column slice: not contiguous
    y = _random(1024, 512, gen)
    _assert_same_blobs(quantize_mxfp6_pair_dual(x, y, None), _two_packers(x.contiguous(), y, None))
    with pytest.raises(ValueError, match="interleave"):
        quantize_mxfp6_pair_dual(_random(768, 256, gen), _random(768, 256, gen), None)


# ── the joined pack: both activations as the two K segments of one operand ───────────────────────────────────
#
# ``quantize_mxfp6_pair_dual(x, y, bias, joined=True)`` writes the packs of ``[x | gelu_tanh(y + bias)]`` as ONE row
# operand (tilescale A, contracting W0 + W1) and ONE column operand (``fp4_b``, W0 + W1 rows). Host: the address
# arithmetic of the two legs tiles the joined slabs, the fake, the contract and the validation. gfx950: the four blobs
# byte for byte against the packers of today's single-operand path applied to the contiguous joined matrix.

_JOINED_SHAPES = [
    (1024, 256, 512),
    (2048, 768, 1280),
    (16384, 3072, 12288),
]  # K = 768 (3 K256 steps), 2048, 15360
_JOINED_NAMES = ("row", "row_s", "col", "col_s")


@pytest.mark.parametrize("rows, w0, w1", [(256, 256, 512), (512, 768, 256), (1024, 256, 1280)])
def test_joined_row_addresses_of_the_two_legs_tile_the_joined_operand(rows, w0, w1):
    """Leg 0's groups are groups ``0 .. w0/32`` and leg 1's groups ``w0/32 .. (w0+w1)/32`` of an operand contracting
    ``w0 + w1``: every (row, group) lands once, in its own 16 + 8 code bytes and its tilescale scale byte."""
    kernel = _kernel()
    k = w0 + w1
    c0_bytes = rows * k // 2
    seen0 = torch.zeros(c0_bytes, dtype=torch.int32)
    seen1 = torch.zeros(rows * k // 4, dtype=torch.int32)
    seen_s = torch.zeros(rows * k // 32, dtype=torch.int32)
    for koff, width in ((0, w0), (w0, w1)):
        for r in range(rows):
            for g in range(width // 32):
                c0, c1 = kernel.ts_row_code_words(r, g + koff // 32, k, rows)
                seen0[c0 * 4 : c0 * 4 + 16] += 1
                seen1[c1 * 4 - c0_bytes : c1 * 4 - c0_bytes + 8] += 1
                seen_s[kernel.ts_scale_byte_a(r, g + koff // 32, k)] += 1
    assert bool((seen0 == 1).all()) and bool((seen1 == 1).all()) and bool((seen_s == 1).all())


@pytest.mark.parametrize("rows, k", [(1024, 768), (2048, 2048), (16384, 15360)])
def test_joined_column_scale_addresses_are_tilescales(rows, k):
    """The joined column pack has ``k = w0 + w1`` rows (the legs' columns, leg 1 after leg 0) contracting ``rows``."""
    kernel = _kernel()
    row = torch.arange(k, dtype=torch.int64).view(-1, 1)
    kblk = torch.arange(rows // 32, dtype=torch.int64).view(1, -1)
    got = kernel.ts_scale_byte_b4(row, kblk, rows)
    assert torch.equal(got, TS.ts_scale_byte(row, kblk, is_b=True, K=rows, ilv=4))
    assert got.numel() == len(torch.unique(got)) == k * rows // 32


def test_joined_shape_contract():
    kernel = _kernel()
    assert kernel.pair_dual_supported(16384, 3072, 12288, True) == (True, "")
    assert mxfp6_pair_pack_error(16384, 3072, 12288, joined=True) is None
    # each row pack is below 2 GiB, the joined one is not
    assert mxfp6_pair_pack_error(1 << 19, 4096, 4096) is None
    why = mxfp6_pair_pack_error(1 << 19, 4096, 4096, joined=True)
    assert why is not None and "2 GiB" in why
    for args, match in (
        ((300, 256, 256), "multiple of 256"),
        ((1024, 300, 256), "multiple of 256"),
        ((768, 256, 256), "interleave"),
    ):
        why = mxfp6_pair_pack_error(*args, joined=True)
        assert why is not None and match in why, (args, why)


@pytest.mark.parametrize("m, w0, w1", _JOINED_SHAPES)
def test_joined_fake_sizes_are_those_of_one_operand(m, w0, w1):
    from torch._subclasses.fake_tensor import FakeTensorMode

    x = torch.empty(m, w0, dtype=BF16, device="meta")
    y = torch.empty(m, w1, dtype=BF16, device="meta")
    out = impl._quantize_mxfp6_pair_dual_joined_impl_fake(x, y, None, ROW, COL)
    k = w0 + w1
    # the same sizes as the single-operand packers' for the [m, k] matrix: row codes and scales, column codes and scales
    expected = [*mxfp6_pack_sizes(m, k, ROW), *mxfp6_pack_sizes(k, m, COL)]
    assert [t.numel() for t in out] == expected and len(out) == 4
    assert all(t.dtype == torch.uint8 for t in out)
    with FakeTensorMode():
        fx_ = torch.empty(m, w0, dtype=BF16, device="cuda")
        fy_ = torch.empty(m, w1, dtype=BF16, device="cuda")
        fb_ = torch.empty(w1, dtype=BF16, device="cuda")
        got = torch.ops.primus_turbo.quantize_mxfp6_pair_dual_joined_impl(fx_, fy_, fb_, ROW, COL)
    assert [t.numel() for t in got] == expected


def test_joined_validation():
    _kernel()
    check = impl._check_pair_operands
    x, y, b = _meta(1024, 256, 512)
    check(x, y, b, ROW, COL, joined=True)  # contiguous operands
    with pytest.raises(ValueError, match="row layout 'ts_a'"):
        check(x, y, b, "aiter", COL, joined=True)
    with pytest.raises(ValueError, match="same rows"):
        check(x, _meta(2048, 256, 512)[1], b, ROW, COL, joined=True)
    with pytest.raises(ValueError, match="2 GiB"):
        check(*_meta(1 << 19, 4096, 4096), ROW, COL, joined=True)
    # a column slice of a wider matrix is read in place ...
    wide = torch.empty(1024, 1024, dtype=BF16, device="meta")
    check(wide[:, 256:512], wide[:, 512:], b, ROW, COL, joined=True)
    # ... a layout the kernel cannot read is refused with its reason, never copied
    with pytest.raises(ValueError, match="column stride"):
        check(x, torch.empty(512, 1024, dtype=BF16, device="meta").t()[:, :512], b, ROW, COL, joined=True)
    odd = torch.empty(1024, 1032, dtype=BF16, device="meta")  # row stride 1032 = 129 x 8: fine
    check(x, odd[:, :512], b, ROW, COL, joined=True)
    odd = torch.empty(1024, 516, dtype=BF16, device="meta")  # row stride 516: not a multiple of 8
    with pytest.raises(ValueError, match="multiple of 8"):
        check(x, odd[:, :512], b, ROW, COL, joined=True)
    with pytest.raises(ValueError, match="multiple of 8"):
        check(odd[:, :256], y, b, ROW, COL, joined=True)


def test_the_unjoined_checks_do_not_change():
    """An unjoined call still takes any strided operand (the op copies it), as before the joined option existed."""
    _kernel()
    wide = torch.empty(1024, 516, dtype=BF16, device="meta")
    _, y, b = _meta(1024, 256, 512)
    impl._check_pair_operands(wide[:, :256], y, b, ROW, COL)


def test_joined_tests_gelu_fixed_points():
    """The GPU tests below build a matrix whose GELU leg is an exact copy of its input: ``gelu_tanh(x)`` is ``x`` itself
    for every bf16 ``x`` from 4 up, with a wide margin (the packer's ``x / (1 + E)`` is within 2e-5 of ``x``, and half a
    bf16 step is at least 2e-3 of it), and for +0 and +inf. That makes ``bf16(y + b)`` the exact activation, so
    ``torch.cat([o, bf16(y + b)])`` is the matrix today's single-operand packer would see."""
    bits = torch.arange(0x4080, 0x7F80, dtype=torch.int32)  # positive finite bf16, 4.0 up to the largest
    x = (bits << 16).view(torch.float32).double()
    inner = (0.7978845608028654 * (x + 0.044715 * x * x * x)).clamp(max=1e30)
    e = torch.exp2(inner * (-2.0 * 1.4426950408889634))
    rel = (x - x / (1.0 + e)).abs() / x
    assert float(rel.max()) < 2e-5
    ulp_half = 2.0**-9  # bf16: 7 explicit mantissa bits, the relative half-step is at least 2^-9
    assert float(rel.max()) < ulp_half / 50


def _fixed_point_values(shape, gen, device="cuda"):
    """Random bf16 values that ``gelu_tanh`` leaves unchanged (see ``test_joined_tests_gelu_fixed_points``): exponents
    spread from 4 to 2^100, a few +0 and +inf, and values at and above the overflow-safe threshold of the packers."""
    exp = torch.randint(129, 227, shape, generator=gen, device=device, dtype=torch.int32)
    mant = torch.randint(0, 128, shape, generator=gen, device=device, dtype=torch.int32)
    bits = (exp << 7) | mant
    pick = torch.rand(shape, generator=gen, device=device)
    bits = torch.where(pick < 0.02, torch.zeros_like(bits), bits)  # +0
    bits = torch.where((pick >= 0.02) & (pick < 0.03), torch.full_like(bits, 0x7F80), bits)  # +inf
    bits = torch.where(
        (pick >= 0.03) & (pick < 0.04), (247 << 7) | mant, bits
    )  # 2^120 and up: the overflow-safe path
    return bits.to(torch.int16).view(BF16)


def _assert_same_four(got, ref, what=""):
    assert len(got) == 4
    for name, g, r in zip(_JOINED_NAMES, got, ref):
        assert g.shape == r.shape and g.dtype == r.dtype, (what, name)
        if not torch.equal(g, r):
            bad = (g != r).nonzero().flatten()
            raise AssertionError(
                f"{what} {name}: {bad.numel()} of {g.numel()} bytes differ, first at {bad[:8].tolist()} "
                f"(got {g[bad[:8]].tolist()}, packers {r[bad[:8]].tolist()})"
            )


def _packers_of_the_cat_with_gelu(o_fixed, y, bias):
    """The one packer of today's path that applies the GELU: the BIAS_GELU prologue over the whole contiguous
    ``[o_fixed | y]`` matrix, with a zero bias over the first leg (``o_fixed`` is a fixed point of the GELU)."""
    z = torch.cat([o_fixed, y], 1)
    zb = (
        None
        if bias is None
        else torch.cat([torch.zeros(o_fixed.shape[1], dtype=BF16, device=y.device), bias])
    )
    return quantize_mxfp6_fused_dual(z, None, zb, MXFP6Prologue.BIAS_GELU, False, ROW, COL)[:4]


def _relayout_two_legs(pair_blobs, m, w0, w1):
    """The 8 blobs of today's pair pack (one operand per leg) moved into the one-operand layout with the tilescale
    reference packers: unpack both legs to logical codes and scales, join them along K (rows of the column pack), pack
    again. Independent of the kernels' address arithmetic."""
    x_row, x_row_s, x_col, x_col_s, y_row, y_row_s, y_col, y_col_s = pair_blobs
    codes = torch.cat([TS.unpack_fp6_codes(x_row, m, w0), TS.unpack_fp6_codes(y_row, m, w1)], 1)
    scales = torch.cat(
        [TS.unpack_scales(x_row_s, m, w0, is_b=False), TS.unpack_scales(y_row_s, m, w1, is_b=False)], 1
    )
    ilv = TS.ts_b_ilv(m)
    col_scales = torch.cat(
        [
            TS.unpack_scales(x_col_s, w0, m, is_b=True, ilv=ilv),
            TS.unpack_scales(y_col_s, w1, m, is_b=True, ilv=ilv),
        ],
        0,
    )
    return (
        TS.pack_fp6_codes(codes),
        TS.pack_scales(scales, is_b=False),
        torch.cat([x_col.view(torch.uint8).reshape(-1), y_col.view(torch.uint8).reshape(-1)]),
        TS.pack_scales(col_scales, is_b=True, ilv=ilv),
    )


def _diff_counts(got, ref):
    """Per blob (``_JOINED_NAMES``): the number of bytes that differ; the two sets of blobs have the same sizes."""
    return {name: int((g != r).sum()) for name, g, r in zip(_JOINED_NAMES, got, ref)}


def _row_groups_that_differ(got_row, ref_row, m, k, z):
    """The (row, 32-wide group) cells of the row pack whose codes differ, each with how many non-finite values and how
    many values at or above 2^120 the input group ``z[row, group]`` holds (at most 16 cells)."""
    bad = (TS.unpack_fp6_codes(got_row, m, k) != TS.unpack_fp6_codes(ref_row, m, k)).nonzero()
    cells = sorted({(int(r), int(c) // 32) for r, c in bad.tolist()})[:16]
    out = []
    for r, g in cells:
        v = z[r, g * 32 : g * 32 + 32].float()
        out.append((r, g, int((~torch.isfinite(v)).sum()), int((v.abs() >= 2.0**120).sum())))
    return out


def _row_code_cells_that_differ(got_row, ref_row, m, k):
    """``[m, k / 32]`` bool: the (row, 32-wide group) cells of the row pack whose codes differ."""
    differ = TS.unpack_fp6_codes(got_row, m, k) != TS.unpack_fp6_codes(ref_row, m, k)
    return differ.view(m, k // 32, 32).any(-1)


def _infinities_per_row_group(o, y, bias):
    """``[m, (w0 + w1) / 32]``: how many infinities each 32-wide group of the packer's input ``[o | gelu(y + bias)]`` holds.
    The first leg is read as it is. The second leg is read after the bias add (rounded to bf16, as the packer's prologue
    rounds it) and the GELU, which keeps ``+inf`` and turns ``-inf`` into 0."""
    act = y if bias is None else (y.float() + bias.float()).to(BF16)
    infinite = torch.cat([torch.isinf(o), torch.isposinf(act)], 1)
    m, k = infinite.shape
    return infinite.view(m, k // 32, 32).sum(-1)


def _assert_only_the_documented_difference(got, hip, o, y, bias, what):
    """``got`` (the joined pack) against ``hip``, the blobs today's single-operand HIP packers give for the contiguous
    ``[o | gelu(y + bias)]``: byte equal, with the one difference the packers document. The row-pack code bytes of a
    32-wide group that holds several infinities may differ (the sign of the NaN the butterfly makes of two infinities
    depends on the instruction that adds them). The scales and the column pack are equal, and so are the code bytes of
    every group with fewer than two infinities. Returns whether the row-pack codes differ at all."""
    assert len(got) == len(hip) == 4
    for name, g, r in zip(_JOINED_NAMES, got, hip):
        assert g.shape == r.shape and g.dtype == r.dtype, (what, name)
    for name, g, r in list(zip(_JOINED_NAMES, got, hip))[1:]:
        assert torch.equal(g, r), f"{what} {name}: {int((g != r).sum())} of {g.numel()} bytes differ"
    if torch.equal(got[0], hip[0]):
        return False
    m, w0 = o.shape
    w1 = y.shape[1]
    stray = (
        _row_code_cells_that_differ(got[0], hip[0], m, w0 + w1) & (_infinities_per_row_group(o, y, bias) < 2)
    ).nonzero()
    assert stray.numel() == 0, (
        f"{what}: row-pack codes differ in {len(stray)} group(s) with fewer than two infinities, first (row, group): "
        f"{stray[:8].tolist()}"
    )
    return True


def _assert_joined_matches_the_packers(got, hip, o, y, bias, what):
    """The joined pack against the HIP packers of the cat: byte equal but for the documented difference
    (``_assert_only_the_documented_difference``). Where the row-pack codes do differ, the joined pack must still be the
    unjoined pair pack's blobs moved into the one-operand layout (the joined option changes only the placement)."""
    if _assert_only_the_documented_difference(got, hip, o, y, bias, what):
        m, w0 = o.shape
        pair = _relayout_two_legs(quantize_mxfp6_pair_dual(o, y, bias), m, w0, y.shape[1])
        _assert_same_four(got, pair, f"{what} (vs the unjoined pair pack, relaid)")


def test_the_joined_equality_check_allows_only_the_documented_difference():
    """Host: blobs built with the tilescale reference packer. Equal blobs pass; a code in a group with two infinities may
    differ; a code in any other group, a scale byte or a column-pack byte may not."""
    m, w0, w1 = 256, 256, 256
    torch.manual_seed(0)
    o = torch.randn(m, w0).to(BF16)
    y = torch.randn(m, w1).to(BF16)
    codes = torch.randint(0, 64, (m, w0 + w1), dtype=torch.uint8)
    rest = tuple(torch.randint(0, 256, (n,), dtype=torch.uint8) for n in (97, 131, 53))
    hip = (TS.pack_fp6_codes(codes), *rest)

    def one_code_changed(row, col):
        changed = codes.clone()
        changed[row, col] ^= 1
        return (TS.pack_fp6_codes(changed), *rest)

    check = _assert_only_the_documented_difference
    assert check(hip, hip, o, y, None, "equal") is False
    with pytest.raises(AssertionError, match="fewer than two infinities"):  # no infinity in the group
        check(one_code_changed(5, 40), hip, o, y, None, "no infinity")
    o_one = o.clone()
    o_one[5, 32] = float("inf")
    with pytest.raises(AssertionError, match="fewer than two infinities"):  # one infinity in the group
        check(one_code_changed(5, 40), hip, o_one, y, None, "one infinity")
    o_two = o_one.clone()
    o_two[5, 33] = float("-inf")
    assert check(one_code_changed(5, 40), hip, o_two, y, None, "two infinities") is True
    # the second leg is read after the GELU: +inf stays, -inf becomes 0, so only +inf counts there
    y_mixed = y.clone()
    y_mixed[7, :2] = torch.tensor([float("inf"), float("-inf")])
    with pytest.raises(AssertionError, match="fewer than two infinities"):
        check(one_code_changed(7, w0 + 5), hip, o, y_mixed, None, "+inf and -inf in the GELU leg")
    y_two = y.clone()
    y_two[7, :2] = float("inf")
    assert check(one_code_changed(7, w0 + 5), hip, o, y_two, None, "two +inf in the GELU leg") is True
    # only code bytes may differ
    for blob in (1, 2, 3):
        changed = list(hip)
        changed[blob] = hip[blob].clone()
        changed[blob][3] ^= 1
        with pytest.raises(AssertionError, match=f"{_JOINED_NAMES[blob]}: 1 of"):
            check(tuple(changed), hip, o_two, y, None, "scale or column pack")


@requires_gfx950
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("m, w0, w1", _JOINED_SHAPES)
def test_joined_pack_equals_the_packer_of_the_cat_with_gelu(m, w0, w1, with_bias):
    """The GELU leg against today's single-operand packer with the BIAS_GELU prologue over the contiguous matrix: random
    ``y`` of every sign and magnitude, a first leg of GELU fixed points (so the prologue leaves it as it is)."""
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(m + w0 + w1 + with_bias)
    o = _fixed_point_values((m, w0), gen)
    y = _random(m, w1, gen, 3.0)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    got = quantize_mxfp6_pair_dual(o, y, bias, joined=True)
    _assert_joined_matches_the_packers(
        got, _packers_of_the_cat_with_gelu(o, y, bias), o, y, bias, "cat+prologue"
    )
    assert mxfp6_pack_layout(got[0]) == ROW and mxfp6_pack_layout(got[1]) == ROW
    assert mxfp6_pack_layout(got[2]) == COL and mxfp6_pack_layout(got[3]) == COL


@requires_gfx950
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("m, w0, w1", _JOINED_SHAPES)
def test_joined_pack_equals_the_plain_packer_of_the_cat(m, w0, w1, with_bias):
    """The plain leg against today's plain single-operand packer, ``quantize_mxfp6_dual`` of
    ``torch.cat([o, gelu(y + b)], 1)``: random ``o``, and a GELU leg of fixed points, so the activation is
    ``bf16(y + b)`` computed in ATen and the cat is the exact matrix the GELU would give."""
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(2 * (m + w0 + w1) + with_bias)
    o = _random(m, w0, gen, 2.0)
    y = _fixed_point_values((m, w1), gen)
    if with_bias:
        bias = (torch.randn(w1, device="cuda", generator=gen) * 0.25).clamp(-1.0, 1.0).to(BF16)
        y = torch.where(
            y.float() >= 6.0, y, torch.full_like(y, 6.0)
        )  # y + b stays at 5 or more: a fixed point
        act = (y.float() + bias.float()).to(
            BF16
        )  # the bias-add rounded to bf16, as the packer's prologue rounds it
        assert bool((act.float() >= 4.0).all())
    else:
        bias, act = None, y
    got = quantize_mxfp6_pair_dual(o, y, bias, joined=True)
    _assert_joined_matches_the_packers(
        got, quantize_mxfp6_dual(torch.cat([o, act], 1), ROW, COL), o, y, bias, "cat+plain"
    )


@requires_gfx950
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("m, w0, w1", _JOINED_SHAPES)
def test_joined_pack_equals_the_hip_packers_of_each_leg_relaid(m, w0, w1, with_bias):
    """The joined blobs against today's HIP packers run on each leg alone (``quantize_mxfp6_dual`` of ``o``, the
    BIAS_GELU prologue of ``quantize_mxfp6_fused_dual`` on ``y``), their blobs moved into the one-operand layout with the
    tilescale reference packers. Every leg runs the same operation on both sides, so the reference does not need the GELU
    to leave anything unchanged."""
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(5 * (m + w0 + w1) + with_bias)
    o = _random(m, w0, gen, 2.0)
    y = _random(m, w1, gen, 3.0)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    got = quantize_mxfp6_pair_dual(o, y, bias, joined=True)
    _assert_same_four(got, _relayout_two_legs(_two_packers(o, y, bias), m, w0, w1), "hip legs relaid")


def _multi_infinity_groups(along, signed, seed):
    """A bf16 ``[1024, 256]`` matrix of random finite values in which every 32-wide group along ``along`` ("row": 32
    columns of one row, "col": 32 rows of one column) holds a different set of infinities: every pair and every triple
    of the 32 positions (5456 sets, which meet in the butterfly of the rotation at every distance and in every XOR-closed
    combination), and random sets of four for the remaining groups. ``signed``: random signs, else all ``+inf``."""
    rows, cols = 1024, 256
    slots = rows * cols // 32
    sets = [c for n in (2, 3) for c in itertools.combinations(range(32), n)]
    rng = random.Random(seed)
    sets += [tuple(sorted(rng.sample(range(32), 4))) for _ in range(slots - len(sets))]
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, cols, generator=gen)
    inf = (
        torch.where(torch.rand(slots, 4, generator=gen) < 0.5, -float("inf"), float("inf"))
        if signed
        else None
    )
    rr, cc, val = [], [], []
    for i, positions in enumerate(sets):
        for j, p in enumerate(positions):
            if along == "row":
                rr.append(i // (cols // 32)), cc.append(i % (cols // 32) * 32 + p)
            else:
                rr.append(i % (rows // 32) * 32 + p), cc.append(i // (rows // 32))
            val.append(float(inf[i, j]) if signed else float("inf"))
    x[torch.tensor(rr), torch.tensor(cc)] = torch.tensor(val)
    return x.to(device="cuda", dtype=BF16)


@requires_gfx950
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("o_along", ["row", "col"])
def test_joined_pack_multi_infinity_groups(o_along, signed, with_bias):
    """Groups with several infinities, in both legs and both packing directions: the sign of the NaN a butterfly makes
    of two infinities depends on the instruction that adds them, so a kernel compiled differently can pack such a group
    differently. The joined blobs must be the unjoined pair pack's, relaid (the gate). The unjoined pair pack against the
    HIP packers on the same data is reported, not asserted: a difference there is the pair pack's, not the joined
    option's."""
    _kernel()
    m, w0, w1 = 1024, 256, 256
    gen = torch.Generator(device="cuda").manual_seed(23)
    o = _multi_infinity_groups(o_along, signed, 31)
    y = _multi_infinity_groups("col" if o_along == "row" else "row", signed, 37)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    pair = _relayout_two_legs(quantize_mxfp6_pair_dual(o, y, bias), m, w0, w1)
    got = quantize_mxfp6_pair_dual(o, y, bias, joined=True)
    legs = _relayout_two_legs(_two_packers(o, y, bias), m, w0, w1)
    counts = _diff_counts(pair, legs)
    if any(counts.values()):
        cells = _row_groups_that_differ(pair[0], legs[0], m, w0 + w1, torch.cat([o, y], 1))
        warnings.warn(
            f"INFO multi-infinity groups ({o_along}, signed={signed}, bias={with_bias}): the unjoined pair pack, relaid, "
            f"differs from the HIP packers per leg, relaid. Differing bytes per blob {counts}. Differing row-pack cells "
            f"(row, group, non-finite values, values >= 2^120 in the input group): {cells}; joined vs the unjoined "
            f"pair pack, relaid: {_diff_counts(got, pair)}",
            UserWarning,
            stacklevel=2,
        )
    _assert_same_four(got, pair, "multi-infinity groups: joined vs the unjoined pair pack, relaid")


@requires_gfx950
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("m, w0, w1", _JOINED_SHAPES)
def test_joined_pack_is_the_pair_pack_in_one_operand(m, w0, w1, with_bias):
    """Random data in both legs, special values included: the joined blobs against today's pair pack, whose two
    operands the tilescale reference packers join. The pair pack is byte equal to the two packers it replaces (above)."""
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(3 * (m + w0 + w1) + with_bias)
    o = _random(m, w0, gen, 2.0)
    y = _random(m, w1, gen, 3.0)
    if m <= 2048:
        _special_groups(o)
        _special_groups(y)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    got = quantize_mxfp6_pair_dual(o, y, bias, joined=True)
    pair = quantize_mxfp6_pair_dual(o, y, bias)
    _assert_same_four(got, _relayout_two_legs(pair, m, w0, w1), "pair relaid")


@requires_gfx950
@pytest.mark.parametrize("with_bias", [False, True])
def test_joined_pack_gelu_matches_the_fused_packer_for_every_bf16(with_bias):
    """Every one of the 65536 bf16 bit patterns through the GELU leg of the joined pack, against the BIAS_GELU prologue
    of the single-operand packer over the cat (the first leg a GELU fixed point)."""
    _kernel()
    m, w0, w1 = 1024, 256, 512
    gen = torch.Generator(device="cuda").manual_seed(11)
    codes = torch.arange(m * w1, device="cuda", dtype=torch.int64) % 65536
    codes = codes[torch.randperm(m * w1, device="cuda", generator=gen)]
    y = ((codes + 32768) % 65536 - 32768).to(torch.int16).view(m, w1).view(BF16)
    o = _fixed_point_values((m, w0), gen)
    bias = _random(1, w1, gen, 0.5).view(-1) if with_bias else None
    _assert_same_four(
        quantize_mxfp6_pair_dual(o, y, bias, joined=True),
        _packers_of_the_cat_with_gelu(o, y, bias),
        "every bf16",
    )


@requires_gfx950
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("density", [0.004, 0.06])
def test_joined_pack_nonfinite_groups_match_the_packer_of_the_cat(density, with_bias):
    """Infinities and NaNs of both signs, several to a group, in the GELU leg (and in the plain leg, against the pair
    pack relaid)."""
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(int(density * 1000) + 5)
    m, w0, w1 = 1024, 256, 512
    o = _fixed_point_values((m, w0), gen)
    y = _random(m, w1, gen, 3.0)
    _inject(y, gen, density, _NONFINITE + _HUGE)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    _assert_same_four(
        quantize_mxfp6_pair_dual(o, y, bias, joined=True),
        _packers_of_the_cat_with_gelu(o, y, bias),
        "nonfinite y",
    )
    o = _random(m, w0, gen, 2.0)
    _inject(o, gen, density, _NONFINITE + _HUGE)
    pair = quantize_mxfp6_pair_dual(o, y, bias)
    _assert_same_four(
        quantize_mxfp6_pair_dual(o, y, bias, joined=True), _relayout_two_legs(pair, m, w0, w1), "nonfinite o"
    )


@requires_gfx950
@pytest.mark.parametrize("with_bias", [True, False])
def test_joined_pack_reads_column_slices_in_place(with_bias):
    """The activation and the attention output as column slices of wider matrices (the fused linear1's output has the
    activation as the last columns of a row of 21504): the same bytes as the contiguous operands', no copy made."""
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(13)
    m, w0, w1 = 1024, 256, 768
    wide_o = _random(m, w0 + 512, gen, 2.0)
    wide_y = _random(m, 1024, gen, 3.0)
    o, y = wide_o[:, 256 : 256 + w0], wide_y[:, 256:]
    assert not o.is_contiguous() and not y.is_contiguous() and y.shape == (m, w1)
    bias = _random(1, w1, gen).view(-1) if with_bias else None
    got = quantize_mxfp6_pair_dual(o, y, bias, joined=True)
    _assert_same_four(
        got, quantize_mxfp6_pair_dual(o.contiguous(), y.contiguous(), bias, joined=True), "slices"
    )
    # the first leg's slice is not 16-byte aligned: refused, not read wrongly
    with pytest.raises(ValueError, match="16-byte aligned"):
        quantize_mxfp6_pair_dual(wide_o[:, 1 : 1 + w0], y, bias, joined=True)
    # a contiguous operand at an odd storage offset: refused, with the advice that works (``.contiguous()`` returns it unchanged)
    odd = _at_odd_offset(m, w0, gen)
    with pytest.raises(
        ValueError, match=r"16-byte aligned.*t\.clone\(memory_format=torch\.contiguous_format\)"
    ):
        quantize_mxfp6_pair_dual(odd, y, bias, joined=True)
    # a row stride that is not a multiple of 8: refused
    with pytest.raises(ValueError, match="multiple of 8"):
        quantize_mxfp6_pair_dual(_random(m, 260, gen)[:, :256], y, bias, joined=True)


@requires_gfx950
def test_joined_pack_is_deterministic_and_leaves_the_pair_pack_alone():
    _kernel()
    gen = torch.Generator(device="cuda").manual_seed(17)
    o, y = _random(1024, 256, gen), _random(1024, 512, gen)
    bias = _random(1, 512, gen).view(-1)
    first = quantize_mxfp6_pair_dual(o, y, bias, joined=True)
    second = quantize_mxfp6_pair_dual(o, y, bias, joined=True)
    _assert_same_four(first, second, "twice")
    # the unjoined call after a joined one (a different compiled kernel) is still the two packers'
    _assert_same_blobs(quantize_mxfp6_pair_dual(o, y, bias), _two_packers(o, y, bias))
