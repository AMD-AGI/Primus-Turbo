###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Row-strided inputs and joined operands for the MXFP6 / MXFP4 dual packers.

``quantize_mxfp6_dual`` and ``quantize_mxfp6_fused_dual`` read a row-strided view (a column slice of a wider matrix)
in place; ``quantize_mxfp6_joined_dual`` packs ``[x0 | prologue(x1, aux, bias)]`` into one operand from two launches.

Host: the operand validation, the shape contract, the fake's sizes. gfx950 (skipped elsewhere): the strided packs byte
for byte against the packs of the contiguous copies, and the joined packs against the packs of the legs relaid into
one operand with the tilescale reference packers (independent of the kernels' address arithmetic) and, for the plain
legs, against the packer of the contiguous concatenation.
"""

import pytest
import torch

import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.quantization import quantization_fp6_impl as impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
    _check_joined_operands,
    _packer_operand,
    _quantize_mxfp6_joined_dual_impl_fake,
    _row_strided_ok,
    mxfp6_data_region,
    mxfp6_joined_pack_error,
    mxfp6_pack_layout,
    mxfp6_pack_sizes,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_joined_dual,
)

BF16 = torch.bfloat16
PRO_BGB = MXFP6Prologue.BIAS_GELU_BACKWARD

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packers require gfx950"
)

# (row layout, col layout): the forward pair (MXFP6 rows, MXFP4 columns), the MXFP4 backward of the A6W6 recipe, both
# MXFP6 tilescale roles.
_LAYOUTS = [("ts_a", "fp4_b"), ("fp4_a", "fp4_a"), ("fp4_a", "fp4_b"), ("ts_a", "ts_b")]
_TRAITS = {"ts_a": ("fp6", False), "ts_b": ("fp6", True), "fp4_a": ("fp4", False), "fp4_b": ("fp4", True)}


# ── host ───────────────────────────────────────────────────────────────────────────────────────────────────


def _cpu(shape, strides=None, offset=0, dtype=BF16):
    strides = strides or (shape[1], 1)
    extent = offset + sum((n - 1) * st for n, st in zip(shape, strides)) + 1
    return torch.as_strided(torch.zeros(extent + 64, dtype=dtype), shape, strides, offset)


_STRIDED_CASES = [
    ((256, 256), None, 0, True),  # contiguous
    ((256, 256), (512, 1), 0, True),  # the first columns of a wider matrix
    ((256, 256), (512, 1), 256, True),  # a later column slice, 512 bytes in
    ((256, 256), (512, 1), 8, True),  # 16 bytes in
    ((256, 256), (512, 1), 4, False),  # 8 bytes in: not 16-byte aligned
    ((256, 256), (260, 1), 0, False),  # row stride not a multiple of 8
    ((256, 256), (128, 1), 0, False),  # rows overlap
    ((256, 256), (1, 256), 0, False),  # transposed
    ((256, 256), (512, 2), 0, False),  # strided columns
]


@pytest.mark.parametrize("shape, strides, offset, ok", _STRIDED_CASES)
def test_row_strided_ok(shape, strides, offset, ok):
    t = _cpu(shape, strides, offset)
    assert _row_strided_ok(t) is ok
    out = _packer_operand(t)
    assert (out is t) is ok
    if not ok:
        assert out.is_contiguous() and torch.equal(out, t)


def test_row_strided_ok_of_a_fake_tensor_reads_no_address(monkeypatch):
    """A plain body that runs under a trace (the composite ops' bodies, for a pre-quantized weight) asks this of fake tensors, whose
    ``data_ptr()`` raises on a GPU build: the storage offset decides, and the answer is the real tensor's."""
    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake

    real_data_ptr = torch.Tensor.data_ptr

    def data_ptr(self):
        if is_fake(self):
            raise RuntimeError("Cannot access data pointer of Tensor (e.g. FakeTensor, FunctionalTensor)")
        return real_data_ptr(self)

    monkeypatch.setattr(torch.Tensor, "data_ptr", data_ptr)
    mode = FakeTensorMode()
    for shape, strides, offset, ok in _STRIDED_CASES:
        fake = mode.from_tensor(_cpu(shape, strides, offset))
        assert is_fake(fake) and fake.storage_offset() == offset
        assert _row_strided_ok(fake) is ok, (shape, strides, offset)
        with mode:
            assert (_packer_operand(fake) is fake) is ok


def test_row_strided_ok_refuses_a_row_stride_past_the_kernels_offsets():
    # the kernel's 32-bit byte offsets: a row stride of 2**24 elements or more is copied, not read in place
    t = torch.empty_strided((2, 256), (1 << 24, 1), dtype=BF16, device="meta")
    assert not _row_strided_ok(t)


@pytest.mark.parametrize(
    "m, w0, w1, row, col, ok",
    [
        (1024, 256, 512, "ts_a", "fp4_b", True),
        (16384, 3072, 12288, "ts_a", "fp4_b", True),
        (16384, 9216, 12288, "fp4_a", "fp4_a", True),
        (1024, 256, 512, "aiter", "fp4_b", False),
        (1024, 256, 512, "ts_a", "aiter", False),
        (1024, 256, 513, "ts_a", "fp4_b", False),
        (1024, 288, 512, "ts_a", "fp4_b", False),
        (1000, 256, 512, "ts_a", "fp4_b", False),
        (1024, 256, 512, "ts_a", "nope", False),
        (1 << 24, 256, 512, "ts_a", "fp4_b", False),
    ],
)
def test_joined_pack_error(m, w0, w1, row, col, ok):
    assert (mxfp6_joined_pack_error(m, w0, w1, row, col) == "") is ok


def test_the_joined_packer_and_its_shape_check_are_exported():
    """``from ... import *`` takes what ``__all__`` lists: the joined packer and its shape check are listed beside the
    pair packer's, and every listed name exists."""
    for name in ("quantize_mxfp6_joined_dual", "mxfp6_joined_pack_error"):
        assert name in impl.__all__ and callable(getattr(impl, name)), name
    assert all(hasattr(impl, name) for name in impl.__all__)
    namespace = {}
    exec("from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import *", namespace)
    assert namespace["quantize_mxfp6_joined_dual"] is quantize_mxfp6_joined_dual
    assert namespace["mxfp6_joined_pack_error"] is mxfp6_joined_pack_error


@pytest.mark.parametrize("row, col", _LAYOUTS)
@pytest.mark.parametrize("want_sum", [False, True])
def test_joined_fake_sizes_are_those_of_one_operand(row, col, want_sum):
    m, w0, w1 = 1024, 256, 768
    x0, x1 = torch.empty(m, w0, dtype=BF16, device="meta"), torch.empty(m, w1, dtype=BF16, device="meta")
    out = _quantize_mxfp6_joined_dual_impl_fake(
        x0, x1, None, None, int(MXFP6Prologue.BIAS_GELU), want_sum, row, col
    )
    sizes = [*mxfp6_pack_sizes(m, w0 + w1, row), *mxfp6_pack_sizes(w0 + w1, m, col)]
    assert [t.numel() for t in out[:4]] == [sizes[0], sizes[1], sizes[2], sizes[3]]
    assert all(t.dtype == torch.uint8 for t in out[:4])
    assert out[4].dtype == torch.float32
    assert tuple(out[4].shape) == ((impl.mxfp6_col_sum_rows(m), w1) if want_sum else (0, 0))
    # through the dispatcher on fake tensors
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        f0, f1 = torch.empty(m, w0, dtype=BF16, device="cuda"), torch.empty(m, w1, dtype=BF16, device="cuda")
        got = impl.quantize_mxfp6_joined_dual_impl(f0, f1, None, None, 0, False, row, col)
        assert [t.numel() for t in got[:4]] == sizes


def test_joined_validation():
    ok = _cpu((256, 256)), _cpu((256, 512), (768, 1))
    bias = torch.zeros(512, dtype=BF16)
    assert (
        _check_joined_operands(*ok, None, bias, int(MXFP6Prologue.BIAS_GELU), "ts_a", "fp4_b")
        == MXFP6Prologue.BIAS_GELU
    )
    with pytest.raises(ValueError, match="row-strided"):
        _check_joined_operands(_cpu((256, 256), (512, 1), 4), ok[1], None, None, 0, "ts_a", "fp4_b")
    with pytest.raises(ValueError, match="row-strided"):
        _check_joined_operands(ok[0], _cpu((256, 512), (516, 1)), None, None, 0, "ts_a", "fp4_b")
    with pytest.raises(ValueError, match="aux1 must be a row-strided"):
        _check_joined_operands(*ok, _cpu((256, 512), (516, 1)), None, int(PRO_BGB), "ts_a", "fp4_b")
    with pytest.raises(ValueError, match="row count"):
        _check_joined_operands(ok[0], _cpu((512, 256)), None, None, 0, "ts_a", "fp4_b")
    with pytest.raises(ValueError, match="same device, dtype"):
        _check_joined_operands(ok[0], _cpu((256, 256), dtype=torch.float16), None, None, 0, "ts_a", "fp4_b")
    with pytest.raises(ValueError, match="aux"):
        _check_joined_operands(*ok, None, None, int(PRO_BGB), "ts_a", "fp4_b")
    with pytest.raises(ValueError, match="tilescale"):
        _check_joined_operands(*ok, None, None, 0, "aiter", "fp4_b")
    with pytest.raises(ValueError, match="multiples of 256"):
        _check_joined_operands(ok[0], _cpu((256, 288)), None, None, 0, "ts_a", "fp4_b")
    with pytest.raises(ValueError, match="unknown MXFP6 prologue"):
        _check_joined_operands(*ok, None, None, 7, "ts_a", "fp4_b")
    with pytest.raises(ValueError, match="2D"):
        _check_joined_operands(torch.zeros(256, dtype=BF16), ok[1], None, None, 0, "ts_a", "fp4_b")


def test_assert_blobs_equal_ignores_the_guard_tiles_of_an_aiter_direction_only():
    """An "aiter" blob's guard tiles are never written: two packs that differ only there are equal, a difference in a
    data tile is not, and a tilescale blob is compared whole."""
    m, n = 256, 256
    packed_bytes, scale_bytes = mxfp6_pack_sizes(m, n, "aiter")
    gen = torch.Generator().manual_seed(0)
    blobs = [
        torch.randint(0, 256, (sz,), generator=gen, dtype=torch.uint8)
        for sz in (packed_bytes, scale_bytes) * 2
    ]
    other = [b.clone() for b in blobs]
    for i, o in enumerate(other):  # scramble the guard tiles of every blob
        tile = mxfp6_data_region(o, *((m, n) if i < 2 else (n, m)), is_scale=bool(i % 2))
        full = o.view(1, -1, tile.shape[-1])
        full[:, tile.shape[1] :, :] ^= 0x5A
    assert not all(torch.equal(a, b) for a, b in zip(blobs, other))
    _assert_blobs_equal(blobs, other, "guard", (m, n, "aiter", "aiter"))
    with pytest.raises(AssertionError, match="blob 0"):  # without the layouts the guard bytes count
        _assert_blobs_equal(blobs, other, "guard")
    other[0][0] ^= 1  # a byte of a data tile
    with pytest.raises(AssertionError, match="blob 0"):
        _assert_blobs_equal(blobs, other, "data", (m, n, "aiter", "aiter"))


# ── gfx950 ─────────────────────────────────────────────────────────────────────────────────────────────


def _rand(shape, gen, scale=1.0):
    return (torch.randn(*shape, device="cuda", generator=gen) * scale).to(BF16)


def _slice(width, gen, wide, offset, rows, scale=1.0):
    """A [rows, width] column slice at column ``offset`` of a random [rows, wide] matrix."""
    return _rand((rows, wide), gen, scale)[:, offset : offset + width]


def _assert_blobs_equal(got, ref, what, dims=None):
    """The blobs of two dual packs byte for byte. ``dims=(m, n, row_layout, col_layout)`` of the ``[m, n]`` input: an
    "aiter" direction has guard tiles that the packers never write (uninitialised memory, different in every
    allocation), so of such a direction only the data region is compared; a tilescale pack has no unwritten byte."""
    assert len(got) == len(ref)
    for i, (g, r) in enumerate(zip(got, ref)):
        assert g.shape == r.shape and g.dtype == r.dtype, (what, i)
        if dims is not None and dims[2 + i // 2] == "aiter":
            m, n = dims[:2]
            rows, k = (m, n) if i < 2 else (n, m)
            g = mxfp6_data_region(g, rows, k, is_scale=bool(i % 2)).reshape(-1)
            r = mxfp6_data_region(r, rows, k, is_scale=bool(i % 2)).reshape(-1)
        if not torch.equal(g, r):
            bad = (g != r).nonzero().flatten()
            raise AssertionError(
                f"{what} blob {i}: {bad.numel()} of {g.numel()} bytes differ, first at {bad[:8].tolist()} "
                f"(got {g[bad[:8]].tolist()}, reference {r[bad[:8]].tolist()})"
            )


def _unpack(codes_blob, scale_blob, rows, k, layout):
    """The logical codes [rows, k] and E8M0 scales [rows, k / 32] of one tilescale pack (a direction of a blob)."""
    fmt, is_b = _TRAITS[layout]
    ilv = TS.ts_b_ilv(k) if fmt == "fp4" and is_b else 0
    codes = (
        TS.unpack_fp6_codes(codes_blob, rows, k) if fmt == "fp6" else TS.unpack_fp4_codes(codes_blob, rows, k)
    )
    return codes, TS.unpack_scales(scale_blob, rows, k, is_b=is_b, ilv=ilv)


def _pack(codes, scales, layout):
    fmt, is_b = _TRAITS[layout]
    ilv = TS.ts_b_ilv(codes.shape[1]) if fmt == "fp4" and is_b else 0
    blob = TS.pack_fp6_codes(codes) if fmt == "fp6" else TS.pack_fp4_codes(codes)
    return blob.reshape(-1), TS.pack_scales(scales, is_b=is_b, ilv=ilv)


def _relay(leg0, leg1, m, w0, w1, row_layout, col_layout):
    """The packs of two legs (blobs of ``quantize_mxfp6_dual`` / ``fused_dual``, each a whole operand) moved into the
    one-operand layout with the tilescale reference packers: unpack to logical codes and scales, join along the
    contraction axis of the row direction (columns) and the rows of the column direction, pack again."""
    r0, rs0 = _unpack(leg0[0], leg0[1], m, w0, row_layout)
    r1, rs1 = _unpack(leg1[0], leg1[1], m, w1, row_layout)
    c0, cs0 = _unpack(leg0[2], leg0[3], w0, m, col_layout)
    c1, cs1 = _unpack(leg1[2], leg1[3], w1, m, col_layout)
    return (
        *_pack(torch.cat([r0, r1], 1), torch.cat([rs0, rs1], 1), row_layout),
        *_pack(torch.cat([c0, c1], 0), torch.cat([cs0, cs1], 0), col_layout),
    )


@requires_gfx950
@pytest.mark.parametrize("row, col", _LAYOUTS + [("aiter", "aiter")])
@pytest.mark.parametrize(
    "m, w, wide, off", [(256, 256, 512, 0), (512, 256, 768, 256), (1024, 512, 1280, 768)]
)
def test_strided_dual_equals_the_packs_of_the_contiguous_copy(row, col, m, w, wide, off):
    gen = torch.Generator(device="cuda").manual_seed(m + w + off)
    x = _slice(w, gen, wide, off, m, 2.0)
    assert not x.is_contiguous() and _row_strided_ok(x)
    got = quantize_mxfp6_dual(x, row, col)
    ref = quantize_mxfp6_dual(x.contiguous(), row, col)
    _assert_blobs_equal(got, ref, "dual strided", (m, w, row, col))
    assert mxfp6_pack_layout(got[0]) == row and mxfp6_pack_layout(got[2]) == col


@requires_gfx950
@pytest.mark.parametrize("row, col", _LAYOUTS)
@pytest.mark.parametrize("prologue", [MXFP6Prologue.BIAS_GELU, PRO_BGB])
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("want_sum", [True, False])
@pytest.mark.parametrize(
    "m, w, wide, off, aux_wide, aux_off", [(256, 256, 512, 256, 256, 0), (1024, 768, 1536, 768, 1024, 256)]
)
def test_strided_fused_equals_the_packs_of_the_contiguous_copies(
    row, col, prologue, with_bias, want_sum, m, w, wide, off, aux_wide, aux_off
):
    gen = torch.Generator(device="cuda").manual_seed(m + w + off + int(prologue))
    x = _slice(w, gen, wide, off, m, 3.0)
    aux = _slice(w, gen, aux_wide, aux_off, m, 2.0) if prologue == PRO_BGB else None
    bias = _rand((w,), gen) if with_bias else None
    got = quantize_mxfp6_fused_dual(x, aux, bias, prologue, want_sum, row, col)
    ref = quantize_mxfp6_fused_dual(
        x.contiguous(), None if aux is None else aux.contiguous(), bias, prologue, want_sum, row, col
    )
    _assert_blobs_equal(got, ref, "fused strided")


@requires_gfx950
def test_strided_dual_refuses_what_it_cannot_read_in_place_by_copying_it():
    """A transposed or oddly strided input is copied first and gives the packs of its contiguous copy, as before."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    t = _rand((512, 256), gen).t()  # [256, 512], strides (1, 256)
    _assert_blobs_equal(
        quantize_mxfp6_dual(t, "ts_a", "fp4_b"),
        quantize_mxfp6_dual(t.contiguous(), "ts_a", "fp4_b"),
        "transposed",
    )
    wide = _rand((256, 520), gen)[:, 4:260]  # base 8 bytes in: not 16-byte aligned
    _assert_blobs_equal(
        quantize_mxfp6_dual(wide, "ts_a", "fp4_b"),
        quantize_mxfp6_dual(wide.contiguous(), "ts_a", "fp4_b"),
        "unaligned",
    )


def _odd_offset(shape, gen, scale=1.0):
    """A contiguous bf16 tensor one element (2 bytes) into its storage: ``t.contiguous()`` returns it unchanged, and its base
    is not 16-byte aligned."""
    n = 1
    for d in shape:
        n *= d
    flat = torch.empty(n + 16, dtype=torch.bfloat16, device="cuda")
    t = flat[1 : 1 + n].view(*shape)
    t.copy_(_rand(shape, gen, scale))
    assert t.is_contiguous() and t.contiguous() is t and t.data_ptr() % 16 == 2
    return t


@requires_gfx950
def test_a_contiguous_operand_at_an_odd_storage_offset_is_copied_aligned_or_refused_with_working_advice():
    """``t.contiguous()`` returns a contiguous tensor whose base is misaligned unchanged. The packers that copy their operand
    copy it to an aligned buffer (the dual pack, the joined pack's bias); the joined pack reads in place and refuses it,
    saying to copy it with ``clone(memory_format=torch.contiguous_format)``, which works."""
    gen = torch.Generator(device="cuda").manual_seed(31)
    t = _odd_offset((512, 256), gen)
    _assert_blobs_equal(
        quantize_mxfp6_dual(t, "ts_a", "fp4_b"),
        quantize_mxfp6_dual(t.clone(memory_format=torch.contiguous_format), "ts_a", "fp4_b"),
        "odd offset",
    )
    x0, x1 = _rand((512, 256), gen), _rand((512, 512), gen)
    bias = _odd_offset((512,), gen)
    _assert_blobs_equal(
        quantize_mxfp6_joined_dual(x0, x1, None, bias, MXFP6Prologue.BIAS_GELU, False),
        quantize_mxfp6_joined_dual(x0, x1, None, bias.clone(), MXFP6Prologue.BIAS_GELU, False),
        "joined bias at an odd offset",
    )
    with pytest.raises(
        ValueError, match=r"data_ptr % 16 = 2.*t\.clone\(memory_format=torch\.contiguous_format\)"
    ):
        quantize_mxfp6_joined_dual(t, x1)
    quantize_mxfp6_joined_dual(t.clone(memory_format=torch.contiguous_format), x1)  # the advice works


_JOINED_SHAPES = [(256, 256, 512), (1024, 768, 1280), (2048, 256, 256), (16384, 3072, 12288)]


@requires_gfx950
@pytest.mark.parametrize("row, col", _LAYOUTS)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("m, w0, w1", _JOINED_SHAPES)
def test_joined_plain_legs_equal_the_packer_of_the_concatenation(row, col, strided, m, w0, w1):
    """Identity prologue: the joined blobs are those of ``quantize_mxfp6_dual`` over the contiguous ``[x0 | x1]``."""
    gen = torch.Generator(device="cuda").manual_seed(m + w0 + w1)
    if (
        strided
    ):  # column slices of wider matrices: x0 of a [m, w0 + 256] matrix, x1 the tail of a [m, 256 + w1] one
        x0 = _slice(w0, gen, w0 + 256, 0, m, 2.0)
        x1 = _slice(w1, gen, w1 + 256, 256, m, 3.0)
        assert not x0.is_contiguous() and not x1.is_contiguous()
    else:
        x0, x1 = _rand((m, w0), gen, 2.0), _rand((m, w1), gen, 3.0)
    got = quantize_mxfp6_joined_dual(x0, x1, None, None, MXFP6Prologue.IDENTITY, False, row, col)
    assert got[4].numel() == 0
    ref = quantize_mxfp6_dual(torch.cat([x0, x1], 1), row, col)
    _assert_blobs_equal(got[:4], ref, "joined vs concatenation")
    assert mxfp6_pack_layout(got[0]) == row and mxfp6_pack_layout(got[1]) == row
    assert mxfp6_pack_layout(got[2]) == col and mxfp6_pack_layout(got[3]) == col


@requires_gfx950
@pytest.mark.parametrize("row, col", _LAYOUTS)
@pytest.mark.parametrize("prologue", [MXFP6Prologue.BIAS_GELU, PRO_BGB])
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("m, w0, w1", _JOINED_SHAPES)
def test_joined_prologue_leg_equals_the_relaid_legs(row, col, prologue, with_bias, strided, m, w0, w1):
    """Leg 1 through a prologue: the joined blobs are the two single-operand packs (``quantize_mxfp6_dual`` of leg 0,
    ``quantize_mxfp6_fused_dual`` of leg 1) relaid into one operand by the tilescale reference packers; the column-sum
    partials are those of the single-operand fused pack."""
    gen = torch.Generator(device="cuda").manual_seed(m + w0 + w1 + int(prologue) + with_bias)
    if (
        strided
    ):  # the backward case: g1 a column slice of a [m, w0 + w1] gradient, y a column slice of a wider output
        x0 = _slice(w0, gen, w0 + w1 + 256, 0, m, 2.0)
        x1 = _slice(w1, gen, w1 + w0, w0, m, 3.0)
        aux = _slice(w1, gen, w1 + 512, 256, m, 2.0) if prologue == PRO_BGB else None
    else:
        x0, x1 = _rand((m, w0), gen, 2.0), _rand((m, w1), gen, 3.0)
        aux = _rand((m, w1), gen, 2.0) if prologue == PRO_BGB else None
    bias = _rand((w1,), gen) if with_bias else None
    got = quantize_mxfp6_joined_dual(x0, x1, aux, bias, prologue, True, row, col)
    leg0 = quantize_mxfp6_dual(x0.contiguous(), row, col)
    leg1 = quantize_mxfp6_fused_dual(
        x1.contiguous(), None if aux is None else aux.contiguous(), bias, prologue, True, row, col
    )
    _assert_blobs_equal(got[:4], _relay(leg0, leg1[:4], m, w0, w1, row, col), "joined vs relaid legs")
    assert torch.equal(got[4], leg1[4]), "column-sum partials"


@requires_gfx950
def test_joined_is_deterministic_and_leaves_the_inputs_alone():
    gen = torch.Generator(device="cuda").manual_seed(5)
    x0, x1 = _rand((1024, 256), gen), _rand((1024, 512), gen)
    aux, bias = _rand((1024, 512), gen), _rand((512,), gen)
    saved = [t.clone() for t in (x0, x1, aux, bias)]
    a = quantize_mxfp6_joined_dual(x0, x1, aux, bias, PRO_BGB, True, "fp4_a", "fp4_a")
    b = quantize_mxfp6_joined_dual(x0, x1, aux, bias, PRO_BGB, True, "fp4_a", "fp4_a")
    _assert_blobs_equal(a, b, "repeat")
    assert all(torch.equal(t, s) for t, s in zip((x0, x1, aux, bias), saved))


@requires_gfx950
def test_joined_refuses_what_it_cannot_read_in_place():
    gen = torch.Generator(device="cuda").manual_seed(6)
    x0, x1 = _rand((1024, 256), gen), _rand((1024, 512), gen)
    with pytest.raises(ValueError, match="row-strided"):
        quantize_mxfp6_joined_dual(
            x0, x1.t().contiguous().t(), None, None, MXFP6Prologue.IDENTITY, False, "ts_a", "fp4_b"
        )
    with pytest.raises(ValueError, match="tilescale"):
        quantize_mxfp6_joined_dual(x0, x1, None, None, MXFP6Prologue.IDENTITY, False, "aiter", "fp4_b")
