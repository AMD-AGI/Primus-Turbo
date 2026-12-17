###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Native FlyDSL MXFP6 (A6W6) GEMM against an fp64 reference on the decoded operands.

The operands are random E2M3 codes and E8M0 scales packed into the c0c1_256_padk2 layout by the
reference packer (no quantizer in the loop: the GEMM only has to reproduce sum_k a*b of what the
blobs hold). The layout helpers run on any machine; the GEMM tests need gfx950.
"""

import pytest
import torch

pytest.importorskip("flydsl")

from primus_turbo.flydsl.gemm import gemm_mxfp6_native_kernel as native  # noqa: E402
from primus_turbo.flydsl.gemm.gemm_mxfp6_native_kernel import (  # noqa: E402
    gemm_mxfp6_native_flydsl_kernel,
    mxfp6_c0c1_pack_sizes,
    pack_mxfp6_c0c1_ref,
    unpack_mxfp6_c0c1_ref,
)

# E2M3: sign, 2 exponent bits (bias 1), 3 mantissa bits; no inf / NaN.
_E2M3 = torch.tensor(
    [m / 8 for m in range(8)] + [(1 + m / 8) * 2.0**e for e in range(3) for m in range(8)],
    dtype=torch.float64,
)


def _gfx950():
    # gcnArchName rather than primus_turbo.pytorch's is_gfx950: this file needs no C++ extension.
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")


requires_gfx950 = pytest.mark.skipif(not _gfx950(), reason="the MXFP6 GEMM is gfx950-only")


def _operand(rows, k, gen, device):
    codes = torch.randint(0, 64, (rows, k), dtype=torch.uint8, generator=gen, device="cpu").to(device)
    scales = torch.randint(120, 135, (rows, k // 32), dtype=torch.uint8, generator=gen, device="cpu").to(
        device
    )
    return codes, scales


def _dequant(codes, scales):
    v = _E2M3.to(codes.device)[(codes & 31).long()]
    v = torch.where((codes >> 5) & 1 == 1, -v, v)
    return v * torch.exp2(scales.double() - 127.0).repeat_interleave(32, dim=1)


@pytest.mark.parametrize("rows,k", [(256, 128), (300, 160), (512, 1024), (17, 96)])
def test_mxfp6_c0c1_pack_roundtrip(rows, k):
    gen = torch.Generator().manual_seed(rows * 7 + k)
    codes, scales = _operand(rows, k, gen, "cpu")
    blob, sblob = pack_mxfp6_c0c1_ref(codes, scales)
    assert (blob.numel(), sblob.numel()) == mxfp6_c0c1_pack_sizes(rows, k)
    c2, s2 = unpack_mxfp6_c0c1_ref(blob, sblob, rows, k)
    assert torch.equal(c2, codes) and torch.equal(s2, scales)


def test_mxfp6_c0c1_pack_positions():
    """One code and one scale at hand-computed addresses (AITER mxfp6_c0c1_256_padk2):
    row 17, K32 group 5 of K 256 sits in unit (tile 0, step 1), fragment 1, lane 16 + 1."""
    codes = torch.zeros(256, 256, dtype=torch.uint8)
    scales = torch.full((256, 8), 127, dtype=torch.uint8)
    codes[17, 160] = 0x2A  # first value of the group: bits 0..5 of byte 0
    codes[17, 191] = 0x15  # last value: bits 18..23 of the group's third byte triple 7 -> C1 byte 7
    scales[17, 5] = 0x81
    blob, sblob = pack_mxfp6_c0c1_ref(codes, scales)
    c0 = 24576 + ((17 // 16) * 64 + 1 * 16 + 17 % 16) * 16
    c1 = 24576 + 16384 + ((17 // 16) * 64 + 1 * 16 + 17 % 16) * 8
    assert blob[c0].item() == 0x2A and blob[c1 + 7].item() == 0x15 << 2
    assert int(blob.count_nonzero()) == 2
    assert sblob[1024 + 1 * 128 + (17 % 16) * 8 + 17 // 16].item() == 0x81


def _run(M, N, K, seed=0, bias=False):
    gen = torch.Generator().manual_seed(seed + M * 31 + N * 7 + K)
    a_codes, a_sc = _operand(M, K, gen, "cuda")
    b_codes, b_sc = _operand(N, K, gen, "cuda")
    a, sa = pack_mxfp6_c0c1_ref(a_codes, a_sc)
    b, sb = pack_mxfp6_c0c1_ref(b_codes, b_sc)
    gold = _dequant(a_codes, a_sc) @ _dequant(b_codes, b_sc).T
    bias_t = None
    if bias:
        bias_t = torch.randn(N, generator=gen).to(torch.bfloat16).cuda()
        gold = gold + bias_t.double()
    out = gemm_mxfp6_native_flydsl_kernel(a, sa, b, sb, M, N, K, bias=bias_t)
    return out, gold, (a, sa, b, sb, bias_t)


def _check(out, gold):
    assert out.dtype == torch.bfloat16 and out.shape == gold.shape
    o = out.double()
    assert torch.isfinite(o).all()
    # bf16 RNE of an fp32 sum: half an ulp (2^-9 relative) plus fp32 accumulation, far below the bound.
    tol = gold.abs() * 2.0**-8 + gold.abs().max() * 2.0**-14
    bad = (o - gold).abs() > tol
    assert not bad.any(), (
        f"{int(bad.sum())} / {bad.numel()} elements off, max rel err "
        f"{((o - gold).abs().max() / gold.abs().max()).item():.3e}"
    )


def _walk(monkeypatch, cfg):
    """Pin the tile walk (gm, num_xcd, gn) the first-call autotune would pick."""
    monkeypatch.setattr(native, "_autotune", lambda *args, **kwargs: cfg)


_SHAPES = [
    (256, 256, 128),  # one K128 step: prologue + epilogue only
    (256, 256, 256),
    (512, 768, 1024),
    (1000, 1000, 256),  # N % 256 != 0: masked store; M tail
    (300, 512, 160),  # K not a multiple of 128 (packer pads with zero codes)
    (2048, 3072, 3072),  # Flux K, many tiles
    (512, 256, 12288),  # Flux deep K
]


@requires_gfx950
@pytest.mark.parametrize("bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("M,N,K", _SHAPES)
def test_gemm_mxfp6_native_vs_fp64(M, N, K, bias, monkeypatch):
    _walk(monkeypatch, (4, 8, 0))
    out, gold, _ = _run(M, N, K, bias=bias)
    _check(out, gold)


@requires_gfx950
@pytest.mark.parametrize("cfg", [(8, 8, 0), (4, 8, 4), (4, 1, 0)])
def test_gemm_mxfp6_native_tile_walks(cfg, monkeypatch):
    """Every tile walk the autotune can pick covers each tile exactly once."""
    _walk(monkeypatch, cfg)
    out, gold, _ = _run(2304, 2560, 512, seed=1, bias=True)
    _check(out, gold)


@requires_gfx950
@pytest.mark.parametrize("bias", [False, True], ids=["nobias", "bias"])
def test_gemm_mxfp6_native_autotune_deterministic_and_out(bias):
    out, gold, (a, sa, b, sb, bias_t) = _run(1024, 2048, 768, seed=2, bias=bias)
    _check(out, gold)
    again = gemm_mxfp6_native_flydsl_kernel(a, sa, b, sb, 1024, 2048, 768, bias=bias_t)
    assert torch.equal(out.view(torch.int16), again.view(torch.int16))
    buf = torch.full_like(out, float("nan"))  # the out variant overwrites every element
    assert gemm_mxfp6_native_flydsl_kernel(a, sa, b, sb, 1024, 2048, 768, bias=bias_t, out=buf) is buf
    assert torch.equal(out.view(torch.int16), buf.view(torch.int16))


@requires_gfx950
def test_gemm_mxfp6_native_bias_rounds_once(monkeypatch):
    """With a bias the result is round_bf16(fp32(acc) + fp32(bias)), not round_bf16(round_bf16(acc) + bias): the
    one rounding agrees with the rounded exact value almost everywhere, the two roundings on a visible fraction
    of the elements fewer."""
    _walk(monkeypatch, (4, 8, 0))
    M, N, K = 512, 512, 512
    out, gold, (a, sa, b, sb, bias_t) = _run(M, N, K, seed=3, bias=True)
    plain = gemm_mxfp6_native_flydsl_kernel(a, sa, b, sb, M, N, K)
    twice = (plain.float() + bias_t.float()).to(torch.bfloat16)
    exact = gold.to(torch.bfloat16)  # the exact value, rounded once
    once_off, twice_off = int((out != exact).sum()), int((twice != exact).sum())
    assert once_off <= out.numel() * 1e-3, once_off
    assert twice_off > 10 * max(once_off, 1), (once_off, twice_off)


def test_gemm_mxfp6_native_rejects_bad_arguments():
    blobs = [torch.empty(1, dtype=torch.uint8)] * 4
    with pytest.raises(ValueError, match="stores bf16"):
        gemm_mxfp6_native_flydsl_kernel(*blobs, 256, 256, 128, out_dtype=torch.float16)
    with pytest.raises(ValueError, match="bad shape"):
        gemm_mxfp6_native_flydsl_kernel(*blobs, 256, 256, 100)
    with pytest.raises(ValueError, match="layout needs"):
        gemm_mxfp6_native_flydsl_kernel(*blobs, 256, 256, 128)
