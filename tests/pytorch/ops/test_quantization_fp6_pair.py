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
