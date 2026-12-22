###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP6 packer's gate prologue (``quantize_mxfp6_gate_mul``): the dual pack of ``x * gate[m % B]`` (sbhd
rows) or ``x * gate[m // S]`` (bshd rows).

Host only: operand checks, the fake op's sizes, the fused packer's refusal of the prologue, the multiply-high
division the kernel takes the gate row with (any B, bshd). gfx950 (skipped elsewhere): the product is formed as a
bf16 tensor op forms it (fp32 multiply, one rounding), so

  - the blobs are byte for byte the dual pack of ``mxfp6_gate_mul_ref(x, gate)`` in every layout (AITER
    blob, tilescale A / B, MXFP4 A / B), for M and N that leave partial tiles too, and for fp16;
  - the column sums are bitwise those of the fused packer's identity prologue on that product (same staging,
    same reduction order), and match a torch sum to fp32 summation order;
  - a strided gate (a chunk of a modulation table) gives the same result as its contiguous copy;
  - the same holds for gates the power-of-two path does not serve (B 3, 6, 24, 48; sbhd and bshd rows, partial
    tiles), and one gate row gives the same bytes on both paths;
  - the result does not depend on the run.
"""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6_GATE_MUL,
    MXFP6_GATE_MUL_ROWS,
    MXFP6Prologue,
    _check_fused_operands,
    _check_gate_mul_operands,
    _quantize_mxfp6_gate_mul_impl_fake,
    mxfp6_col_sum_rows,
    mxfp6_data_region,
    mxfp6_pack_sizes,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_gate_mul,
)
from tests.pytorch.ref.quantization_ref import mxfp6_gate_mul_ref

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packer requires gfx950"
)


def _operands(m, n, b, device, seed=0, dtype=torch.bfloat16):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, n, generator=g).to(dtype).to(device)
    gate = (torch.randn(b, n, generator=g) * 0.5).to(dtype).to(device)
    return x, gate


def _region(blob, rows, k, layout, is_scale=False):
    return mxfp6_data_region(blob, rows, k, is_scale=is_scale) if layout == "aiter" else blob


# ── host only ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_fake_sizes():
    x, gate = _operands(768, 512, 32, "meta")
    out = _quantize_mxfp6_gate_mul_impl_fake(x, gate, True, "ts_a", "fp4_b")
    assert (out[0].numel(), out[1].numel()) == mxfp6_pack_sizes(768, 512, "ts_a")
    assert (out[2].numel(), out[3].numel()) == mxfp6_pack_sizes(512, 768, "fp4_b")
    assert tuple(out[4].shape) == (mxfp6_col_sum_rows(768), 512) and out[4].dtype == torch.float32
    assert _quantize_mxfp6_gate_mul_impl_fake(x, gate, False)[4].numel() == 0


def test_fused_packer_rejects_the_prologue():
    x = torch.zeros(64, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unknown MXFP6 prologue"):
        _check_fused_operands(x, None, None, MXFP6_GATE_MUL)
    assert MXFP6_GATE_MUL not in {int(p) for p in MXFP6Prologue}


def test_operand_checks():
    x, gate = _operands(256, 256, 32, "cpu")
    _check_gate_mul_operands(x, gate)
    _check_gate_mul_operands(x[:192], gate[:24])  # any B dividing M
    _check_gate_mul_operands(x[:192], gate[:24], "bshd")
    with pytest.raises(ValueError, match="rows must be one of"):
        _check_gate_mul_operands(x, gate, "bsd")
    with pytest.raises(ValueError, match="multiple of B=24"):
        _check_gate_mul_operands(x, gate[:24], "bshd")
    with pytest.raises(ValueError, match="gate must be"):
        _check_gate_mul_operands(x, gate[:, :128])
    with pytest.raises(TypeError, match="gate must be"):
        _check_gate_mul_operands(x, gate.half())
    with pytest.raises(ValueError, match="at least one row"):
        _check_gate_mul_operands(x, gate[:0])
    with pytest.raises(ValueError, match="multiple of B=64"):
        _check_gate_mul_operands(x[:96], torch.zeros(64, 256, dtype=x.dtype))  # 96 sbhd rows, 64 gate rows
    shifted = torch.zeros(32 * 256 + 4, dtype=gate.dtype)[4:].view(32, 256)  # contiguous, 8 bytes in
    with pytest.raises(ValueError, match="16-byte aligned"):
        _check_gate_mul_operands(x, shifted)


def test_fake_takes_the_row_order():
    x, gate = _operands(768, 512, 3, "meta")
    out = _quantize_mxfp6_gate_mul_impl_fake(x, gate, True, "ts_a", "ts_a", "bshd")
    assert (out[0].numel(), out[1].numel()) == mxfp6_pack_sizes(768, 512, "ts_a")


def test_rows_prologue_is_not_a_fused_prologue():
    assert MXFP6_GATE_MUL_ROWS not in {int(p) for p in MXFP6Prologue}


def _gate_rows_args(divisor):
    """mxfp6_gate_rows_args (csrc/include/primus_turbo/quantization.h): l = ceil(log2(d)), shift = 31 + l,
    magic = ceil(2^shift / d)."""
    l = max(0, (divisor - 1).bit_length())
    shift = 31 + l
    return -(-(1 << shift) // divisor), shift


@pytest.mark.parametrize(
    "divisor", [1, 2, 3, 5, 6, 7, 24, 48, 96, 255, 256, 257, 512, 4095, 65535, (1 << 30) + 3]
)
def test_gate_row_division_is_exact(divisor):
    """The kernel's quotient (m * magic) >> shift (64-bit product) equals m // divisor for every m < 2^31: the
    round-up multiplier for 31-bit dividends. Checked on the boundary rows of every quotient near 0, near 2^31
    and at random."""
    magic, shift = _gate_rows_args(divisor)
    assert magic < 1 << 32
    g = torch.Generator().manual_seed(divisor % 1000)
    qs = list(range(0, 64)) + [(2**31 - 1) // divisor - i for i in range(64)]
    qs += torch.randint(0, (2**31 - 1) // divisor + 1, (256,), generator=g).tolist()
    for q in qs:
        for m in (q * divisor, q * divisor + divisor - 1, q * divisor - 1):
            if 0 <= m < 2**31:
                assert (m * magic) >> shift == m // divisor, (m, divisor)


# ── gfx950 ────────────────────────────────────────────────────────────────────────────────────────────────────

LAYOUTS = [("aiter", "aiter"), ("ts_a", "ts_a"), ("ts_b", "ts_a"), ("fp4_a", "fp4_a"), ("fp4_a", "fp4_b")]


def _assert_same_packs(out, ref, m, n, row_layout, col_layout):
    dims = ((m, n, row_layout), (m, n, row_layout), (n, m, col_layout), (n, m, col_layout))
    for i, (rows, k, lay) in enumerate(dims):
        a = _region(out[i], rows, k, lay, is_scale=i % 2 == 1)
        b = _region(ref[i], rows, k, lay, is_scale=i % 2 == 1)
        assert torch.equal(a, b), f"blob {i} ({lay})"


@requires_gfx950
@pytest.mark.parametrize("row_layout,col_layout", LAYOUTS)
@pytest.mark.parametrize("m,n,b", [(512, 512, 32), (16384, 3072, 32), (4096, 768, 1), (2048, 1024, 8)])
def test_is_the_dual_pack_of_the_product(m, n, b, row_layout, col_layout):
    x, gate = _operands(m, n, b, "cuda", seed=1)
    out = quantize_mxfp6_gate_mul(x, gate, True, row_layout, col_layout)
    prod = mxfp6_gate_mul_ref(x, gate)
    _assert_same_packs(out, quantize_mxfp6_dual(prod, row_layout, col_layout), m, n, row_layout, col_layout)
    fused = quantize_mxfp6_fused_dual(prod, None, None, MXFP6Prologue.IDENTITY, True, row_layout, col_layout)
    assert torch.equal(out[4], fused[4])
    torch.testing.assert_close(out[4].sum(0), prod.float().sum(0), rtol=1e-5, atol=1e-3)
    again = quantize_mxfp6_gate_mul(x, gate, True, row_layout, col_layout)
    _assert_same_packs(out, again, m, n, row_layout, col_layout)
    assert torch.equal(out[4], again[4])


@requires_gfx950
@pytest.mark.parametrize("m,n", [(4064, 3072), (512, 352), (96, 160)])
def test_partial_tiles(m, n):
    """M and N that leave partial tiles (blob layout; a tilescale direction needs multiples of 256)."""
    x, gate = _operands(m, n, 32, "cuda", seed=2)
    out = quantize_mxfp6_gate_mul(x, gate, True)
    prod = mxfp6_gate_mul_ref(x, gate)
    _assert_same_packs(out, quantize_mxfp6_dual(prod), m, n, "aiter", "aiter")
    fused = quantize_mxfp6_fused_dual(prod, None, None, MXFP6Prologue.IDENTITY, True)
    assert torch.equal(out[4], fused[4])


@requires_gfx950
def test_fp16():
    x, gate = _operands(1024, 512, 16, "cuda", seed=3, dtype=torch.float16)
    out = quantize_mxfp6_gate_mul(x, gate, True, "ts_a", "fp4_b")
    prod = mxfp6_gate_mul_ref(x, gate)
    _assert_same_packs(out, quantize_mxfp6_dual(prod, "ts_a", "fp4_b"), 1024, 512, "ts_a", "fp4_b")


@requires_gfx950
def test_strided_gate():
    """The gate as Flux hands it: one chunk of a [B, 6N] modulation table."""
    m, n, b = 2048, 512, 32
    x, _ = _operands(m, n, b, "cuda", seed=4)
    table = torch.randn(b, 6 * n, device="cuda").to(torch.bfloat16)
    gate = table[:, 4 * n : 5 * n]
    out = quantize_mxfp6_gate_mul(x, gate, True, "fp4_a", "fp4_b")
    ref = quantize_mxfp6_gate_mul(x, gate.contiguous(), True, "fp4_a", "fp4_b")
    _assert_same_packs(out, ref, m, n, "fp4_a", "fp4_b")
    assert torch.equal(out[4], ref[4])


@requires_gfx950
def test_without_col_sum():
    x, gate = _operands(512, 256, 32, "cuda", seed=5)
    out = quantize_mxfp6_gate_mul(x, gate, False, "ts_a", "ts_a")
    assert out[4].numel() == 0
    with_sum = quantize_mxfp6_gate_mul(x, gate, True, "ts_a", "ts_a")
    _assert_same_packs(out, with_sum, 512, 256, "ts_a", "ts_a")


GATES = [
    (3, "sbhd"),
    (6, "sbhd"),
    (24, "sbhd"),
    (48, "sbhd"),
    (3, "bshd"),
    (6, "bshd"),
    (24, "bshd"),
    (48, "bshd"),
]
GATES += [(32, "bshd"), (1, "bshd")]


@requires_gfx950
@pytest.mark.parametrize("row_layout,col_layout", [("aiter", "aiter"), ("ts_a", "ts_a"), ("fp4_a", "fp4_b")])
@pytest.mark.parametrize("b,rows", GATES)
@pytest.mark.parametrize("s,n", [(512, 3072), (256, 512)])
def test_any_gate_rows(s, n, b, rows, row_layout, col_layout):
    """B that is not a power of two, and bshd rows: the gate row by a multiply-high division. M = B * S."""
    m = b * s
    if m % 256 and row_layout != "aiter":
        pytest.skip("a tilescale / MXFP4 column direction needs M a multiple of 256")
    x, gate = _operands(m, n, b, "cuda", seed=6)
    out = quantize_mxfp6_gate_mul(x, gate, True, row_layout, col_layout, rows)
    prod = mxfp6_gate_mul_ref(x, gate, rows)
    _assert_same_packs(out, quantize_mxfp6_dual(prod, row_layout, col_layout), m, n, row_layout, col_layout)
    fused = quantize_mxfp6_fused_dual(prod, None, None, MXFP6Prologue.IDENTITY, True, row_layout, col_layout)
    assert torch.equal(out[4], fused[4])
    again = quantize_mxfp6_gate_mul(x, gate, True, row_layout, col_layout, rows)
    _assert_same_packs(out, again, m, n, row_layout, col_layout)
    assert torch.equal(out[4], again[4])


@requires_gfx950
@pytest.mark.parametrize("b,rows", [(3, "sbhd"), (24, "bshd"), (6, "bshd")])
@pytest.mark.parametrize("s,n", [(352, 3072), (32, 352)])
def test_any_gate_rows_partial_tiles(s, n, b, rows):
    """M = B * S and N that leave partial tiles (rows past M and columns past N stage as zero; the packer
    needs M and N multiples of 32)."""
    m = b * s
    x, gate = _operands(m, n, b, "cuda", seed=7)
    out = quantize_mxfp6_gate_mul(x, gate, True, rows=rows)
    prod = mxfp6_gate_mul_ref(x, gate, rows)
    _assert_same_packs(out, quantize_mxfp6_dual(prod), m, n, "aiter", "aiter")
    fused = quantize_mxfp6_fused_dual(prod, None, None, MXFP6Prologue.IDENTITY, True)
    assert torch.equal(out[4], fused[4])


@requires_gfx950
def test_one_gate_row_on_both_paths():
    """B = 1: sbhd takes the power-of-two path (row & 0), bshd the division path (row // M); same bytes."""
    x, gate = _operands(1024, 768, 1, "cuda", seed=8)
    a = quantize_mxfp6_gate_mul(x, gate, True, "ts_a", "fp4_b", "sbhd")
    b = quantize_mxfp6_gate_mul(x, gate, True, "ts_a", "fp4_b", "bshd")
    _assert_same_packs(a, b, 1024, 768, "ts_a", "fp4_b")
    assert torch.equal(a[4], b[4])
