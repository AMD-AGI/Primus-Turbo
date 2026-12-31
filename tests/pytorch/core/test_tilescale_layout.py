###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tilescale layout (``primus_turbo.pytorch.core.tilescale``): frozen scale maps, code and scale round
trips, padding, sizes and argument checks. Host only: no GPU needed."""

import hashlib

import pytest
import torch

import primus_turbo.pytorch.core.tilescale as TS
from tests.pytorch.ref.tilescale_ref import (
    dequant_ref,
    quant_mx_ref,
)

# sha256 (first 16 hex digits) of the int64 scale map of 512 rows, frozen from the packed-scale layout
# the 256-wide tilescale kernels read. Covers both parities of K/256 and both role-B interleaves.
GOLDEN = {
    (3072, False, 0): "c5b46b5238e74456",
    (3072, True, 0): "4f600c1968e8f7b4",
    (3072, True, 4): "75161d3c22b54d82",
    (9216, False, 0): "0a84d4276f8b6373",
    (9216, True, 0): "49d7fdc2e2ef4e0a",
    (9216, True, 4): "5b6c8558ebd03d27",
    (12288, False, 0): "d679dbf5472dc532",
    (12288, True, 0): "d5cab66698fe6ca8",
    (12288, True, 4): "187efed496f428f2",
}


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_scale_map_golden(key):
    K, is_b, ilv = key
    m = TS._scale_map(512, K, is_b, ilv, "cpu").to(torch.int64).numpy().tobytes()
    assert hashlib.sha256(m).hexdigest()[:16] == GOLDEN[key]


@pytest.mark.parametrize("K", [256, 768, 1024, 3072, 9216])
@pytest.mark.parametrize("is_b,ilv", [(False, 0), (True, 0), (True, 4)])
def test_scale_map_is_a_permutation_of_the_slab(K, is_b, ilv):
    m = TS._scale_map(512, K, is_b, ilv, "cpu").reshape(-1)
    assert torch.equal(torch.sort(m).values, torch.arange(TS.ts_scale_bytes(512, K)))


@pytest.mark.parametrize("K", [512, 1536, 3072])
def test_scale_unit_holds_128_rows_by_one_k256_step(K):
    """Each 1 KiB unit of the slab covers 128 rows and the 8 k-blocks of one K256 step (or two
    half-steps when K/256 is odd: the unit row is shared between two steps then)."""
    m = TS._scale_map(256, K, False, 0, "cpu")
    unit = m // 1024
    for r0 in (0, 128):
        rows = unit[r0 : r0 + 128]
        assert rows.unique().numel() == K // 256  # one unit per K256 step for these rows
    assert unit[:128].unique().tolist() != unit[128:].unique().tolist()


def test_ilv_is_role_b_only():
    with pytest.raises(ValueError):
        TS.ts_scale_byte(torch.tensor(0), torch.tensor(0), is_b=False, K=256, ilv=4)
    with pytest.raises(ValueError):
        TS.ts_scale_byte(torch.tensor(0), torch.tensor(0), is_b=True, K=256, ilv=2)


@pytest.mark.parametrize("K", [0, 128, 384])
def test_k_must_be_a_multiple_of_256(K):
    with pytest.raises(ValueError):
        TS.ts_scale_byte(torch.tensor(0), torch.tensor(0), is_b=False, K=K)


@pytest.mark.parametrize("K,ilv", [(256, 0), (512, 0), (768, 0), (1024, 4), (1280, 0), (1536, 4), (3072, 4)])
def test_b_ilv(K, ilv):
    assert TS.ts_b_ilv(K) == ilv


@pytest.mark.parametrize("rows", [256, 300, 512])
@pytest.mark.parametrize("K", [256, 1536, 3072])
@pytest.mark.parametrize("is_b,ilv", [(False, 0), (True, 0), (True, 4)])
def test_scale_round_trip_and_padding(rows, K, is_b, ilv):
    g = torch.Generator().manual_seed(rows + K)
    s = torch.randint(0, 256, (rows, K // 32), dtype=torch.uint8, generator=g)
    slab = TS.pack_scales(s, is_b=is_b, ilv=ilv)
    assert slab.dtype == torch.uint8 and slab.numel() == TS.ts_scale_bytes(rows, K)
    assert torch.equal(TS.unpack_scales(slab, rows, K, is_b=is_b, ilv=ilv), s)
    rp = TS.ts_padded_rows(rows)
    if rp > rows:  # padded rows hold scale byte 127 (2^0)
        full = TS.unpack_scales(slab, rp, K, is_b=is_b, ilv=ilv)
        assert bool((full[rows:] == 127).all())


def test_ilv_changes_only_the_order_within_a_unit():
    """The two role-B interleaves place the same bytes in the same 1 KiB units, in a different order."""
    K = 3072
    m0 = TS._scale_map(512, K, True, 0, "cpu")
    m4 = TS._scale_map(512, K, True, 4, "cpu")
    assert not torch.equal(m0, m4)
    assert torch.equal(m0 // 1024, m4 // 1024)


def test_unpack_scales_checks_the_size():
    slab = torch.zeros(TS.ts_scale_bytes(256, 512), dtype=torch.uint8)
    with pytest.raises(ValueError):
        TS.unpack_scales(slab, 512, 512, is_b=False)


@pytest.mark.parametrize("rows,K", [(256, 256), (300, 1024), (512, 3072)])
def test_fp4_codes_round_trip(rows, K):
    g = torch.Generator().manual_seed(rows * K)
    c = torch.randint(0, 16, (rows, K), dtype=torch.uint8, generator=g)
    buf = TS.pack_fp4_codes(c)
    assert buf.numel() == TS.ts_code_bytes(rows, K, TS.FP4)
    assert torch.equal(TS.unpack_fp4_codes(buf, rows, K), c)


def test_fp4_row_is_the_fp4x2_byte_layout():
    """ "row" is a float4_e2m1fn_x2 tensor's bytes: low nibble the even element."""
    c = torch.zeros(256, 256, dtype=torch.uint8)
    c[0, 0], c[0, 1], c[1, 2] = 0x3, 0xA, 0x7
    b = TS.pack_fp4_codes(c, "row")
    assert b.shape == (256, 128)
    assert b[0, 0].item() == 0xA3 and b[1, 1].item() == 0x07


def test_unknown_fp4_layout_rejected():
    with pytest.raises(ValueError):
        TS.pack_fp4_codes(torch.zeros(256, 256, dtype=torch.uint8), "k128")
    with pytest.raises(ValueError):
        TS.unpack_fp4_codes(torch.zeros(256 * 128, dtype=torch.uint8), 256, 256, "plain")


@pytest.mark.parametrize("rows,K", [(256, 256), (300, 1024), (512, 3072)])
def test_fp6_codes_round_trip(rows, K):
    g = torch.Generator().manual_seed(rows + 7 * K)
    c = torch.randint(0, 64, (rows, K), dtype=torch.uint8, generator=g)
    buf = TS.pack_fp6_codes(c)
    assert buf.numel() == TS.ts_code_bytes(rows, K, TS.FP6)
    assert torch.equal(TS.unpack_fp6_codes(buf, rows, K), c)
    c0, c1 = TS.fp6_planes(buf, rows, K)
    rp = TS.ts_padded_rows(rows)
    assert c0.shape == (rp, K // 2) and c1.shape == (rp, K // 4)
    assert c0.data_ptr() == buf.data_ptr() and c1.data_ptr() == buf.data_ptr() + rp * K // 2


def test_fp6_group_bit_order():
    """Value i of a 32-group at bits 6i..6i+5: group bytes 0-15 open C0's first 16-B chunk, 16-23 C1's."""
    c = torch.zeros(256, 256, dtype=torch.uint8)
    c[0, 0], c[0, 1], c[0, 31] = 0x3F, 0x01, 0x2A
    c0, c1 = TS.fp6_planes(TS.pack_fp6_codes(c), 256, 256)
    assert c0[0, 0].item() == 0x7F and c0[0, 1].item() == 0x00  # 0x3F | 0x01 << 6
    assert c1[0, 7].item() == 0x2A << 2  # value 31 occupies bits 186..191 = byte 23 bits 2..7


def test_fp6_planes_are_k128_blocked():
    """C0 holds 16-row x 128-K blocks of 1 KiB, C1 32-row x 128-K blocks of 1 KiB."""
    c = torch.randint(0, 64, (256, 512), dtype=torch.uint8, generator=torch.Generator().manual_seed(5))
    buf = TS.pack_fp6_codes(c)
    flat = buf.reshape(-1)
    # row 17, K128 block 2: C0 block (1, 2) at (1 * 4 + 2) KiB, row 1 within it
    one = torch.zeros_like(c)
    one[17, 256:384] = c[17, 256:384]
    c0_one, c1_one = TS.fp6_planes(TS.pack_fp6_codes(one), 256, 512)
    nz0 = c0_one.reshape(-1).nonzero().flatten()
    assert bool(((nz0 // 1024) == 1 * 4 + 2).all()) and bool(((nz0 % 1024) // 64 == 1).all())
    nz1 = c1_one.reshape(-1).nonzero().flatten()
    assert bool(((nz1 // 1024) == 0 * 4 + 2).all()) and bool(((nz1 % 1024) // 32 == 17).all())
    assert flat.numel() == 256 * 512 * 3 // 4


def test_sizes():
    assert TS.ts_code_bytes(300, 1024, TS.FP4) == 512 * 512
    assert TS.ts_code_bytes(300, 1024, TS.FP6) == 512 * 768
    assert TS.ts_scale_bytes(300, 1024) == 512 * 32
    with pytest.raises(ValueError):
        TS.ts_code_bytes(256, 256, "fp8")


@pytest.mark.parametrize("fmt", [TS.FP4, TS.FP6])
def test_reference_quant_dequant(fmt):
    x = torch.randn(256, 1024, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    codes, scales = quant_mx_ref(x, fmt)
    y = dequant_ref(codes, scales, fmt)
    cos = torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()
    assert cos > (0.99 if fmt == TS.FP4 else 0.999)
    codes2, scales2 = quant_mx_ref(y, fmt)  # representable values are fixed points
    assert torch.equal(dequant_ref(codes2, scales2, fmt), y)
