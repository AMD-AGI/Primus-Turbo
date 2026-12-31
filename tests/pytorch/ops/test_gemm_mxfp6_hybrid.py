###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL MXFP6 (A6W6, E2M3 x E2M3) GEMM.

Operands: random fp32 -> E2M3 codes with per-32 E8M0 scales (pure torch), packed into AITER's
mxfp6_c0c1_256_padk2 blobs (the public layout) or the K128-blocked planes (``layout="kblk"``).

The kernel's arithmetic is fully determined -- fp32 accumulator, one rounding per K128 block,
fp32 bias, one RNE to bf16 -- so the output is held bit-exact to that model, checked tile by
tile (a wrong 256x256 tile cannot hide in a whole-matrix norm), with the error against the fp64
product of the dequantised operands bounded per tile as well. Where AITER provides
``gemm_a6w6`` the output must equal it bit for bit. The deterministic suite repeats calls on a
cold cache and requires identical bytes every time.

The kernel is gfx950-only; argument validation is checked on any GPU.
"""

import inspect

import pytest
import torch

from tests.pytorch.ref.gemm_mxfp6_ref import (
    gemm_mxfp6_ref_fp64,
    gemm_mxfp6_ref_k128,
    mx_quant_e2m3,
    pack_mxfp6_c0c1_256_padk2,
    row_planes,
)

flydsl = pytest.importorskip("flydsl")

from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_kernel import (  # noqa: E402
    gemm_mxfp6_check_shape,
    gemm_mxfp6_hybrid_flydsl_kernel,
    gemm_mxfp6_kblk_hybrid_flydsl_kernel,
    kblk_planes,
    preshuffle_mxfp6_scales,
)

_TILE = 256


def _is_gfx950():
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0] == "gfx950"


requires_gfx950 = pytest.mark.skipif(not _is_gfx950(), reason="FlyDSL MXFP6 GEMM requires gfx950")
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _operands(m, n, k, seed, bias=False):
    """E2M3 codes + scales for A [m, k] and B [n, k]; K is zero-padded to 128 the way AITER's
    packer pads it (code 0, scale 127). Optional bf16 bias with a magnitude comparable to C."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((m, k), device="cuda", generator=g)
    b = torch.randn((n, k), device="cuda", generator=g)
    kp = (k + 127) // 128 * 128
    a = torch.nn.functional.pad(a, (0, kp - k))
    b = torch.nn.functional.pad(b, (0, kp - k))
    ac, asc = mx_quant_e2m3(a)
    bc, bsc = mx_quant_e2m3(b)
    bv = None
    if bias:
        bv = (torch.randn(n, device="cuda", generator=g) * (k**0.5)).to(torch.bfloat16)
    return ac, asc, bc, bsc, bv


def _aiter_blobs(ac, asc, bc, bsc):
    A, As = pack_mxfp6_c0c1_256_padk2(ac, asc)
    B, Bs = pack_mxfp6_c0c1_256_padk2(bc, bsc)
    return A, As, B, Bs


def _tiles(m, n):
    for i in range(0, m, _TILE):
        for j in range(0, n, _TILE):
            yield i, j


def assert_tiles_exact(got, want):
    """Every 256x256 output tile bitwise equal; names the tiles that are not."""
    assert got.shape == want.shape and got.dtype == want.dtype
    bad = []
    for i, j in _tiles(*got.shape):
        g, w = got[i : i + _TILE, j : j + _TILE], want[i : i + _TILE, j : j + _TILE]
        if not torch.equal(g.view(torch.int16), w.view(torch.int16)):
            ndiff = (g.view(torch.int16) != w.view(torch.int16)).sum().item()
            bad.append(f"tile ({i // _TILE}, {j // _TILE}): {ndiff} elements differ")
    assert not bad, f"{len(bad)} of {len(list(_tiles(*got.shape)))} tiles wrong: " + "; ".join(bad[:8])


def assert_tiles_close_fp64(got, ref64):
    """Per tile, |got - ref| <= 2^-7 * max|ref| over the tile: the bf16 output rounding (2^-9
    relative) plus the K128-block fp32 accumulation, with margin. Catches a tile holding stale
    or misplaced data, which a whole-matrix norm can absorb."""
    bad = []
    for i, j in _tiles(*got.shape):
        g = got[i : i + _TILE, j : j + _TILE].double()
        r = ref64[i : i + _TILE, j : j + _TILE]
        err = (g - r).abs().max().item()
        scale = r.abs().max().item()
        if not err <= 2**-7 * scale:
            bad.append(f"tile ({i // _TILE}, {j // _TILE}): max err {err:.3g} vs max|ref| {scale:.3g}")
    assert not bad, "; ".join(bad[:8])


def _flush_cache():
    """Evict L2 / MALL between calls: races in a load pipeline show far more often cold."""
    torch.empty(512 << 20, dtype=torch.uint8, device="cuda").zero_()


# Shapes (M, N, K): one tile; a K that is an odd number of K256 pairs; M not on 256 (the
# store drops the padding rows) and K not on 128 (padded by the packer); long K, which runs
# the hardware K loop; and diffusion-transformer GEMMs (fused QKV + MLP up, attention-out /
# MLP down; 16384 = 2 x 8192 rows).
_SHAPES = [
    (256, 256, 256),
    (256, 256, 768),
    (512, 768, 1536),
    (300, 512, 1280),
    (1000, 1024, 992),
    (2048, 3072, 4096),
    (1024, 1536, 9216),
    (8192, 3072, 3072),
]
_LARGE_SHAPES = [
    (16384, 9216, 3072),
    (16384, 3072, 12288),
]


@requires_gfx950
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("m,n,k", _SHAPES + _LARGE_SHAPES)
def test_gemm_mxfp6_hybrid_exact(m, n, k, with_bias):
    """aiter layout, one tile per workgroup: bit-exact to the K128 fp32 model in every tile,
    within bf16 rounding of the fp64 product in every tile, and every output element written."""
    ac, asc, bc, bsc, bias = _operands(m, n, k, seed=m + n + k, bias=with_bias)
    A, As, B, Bs = _aiter_blobs(ac, asc, bc, bsc)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    got = gemm_mxfp6_hybrid_flydsl_kernel(A, As, B, Bs, m=m, n=n, k=k, bias=bias, out=out)
    assert got.data_ptr() == out.data_ptr()
    assert_tiles_exact(got, gemm_mxfp6_ref_k128(ac, asc, bc, bsc, bias))
    assert_tiles_close_fp64(got, gemm_mxfp6_ref_fp64(ac, asc, bc, bsc, bias))


@requires_gfx950
@pytest.mark.parametrize("m,n,k", [(300, 512, 1280), (1000, 1024, 992)])
def test_gemm_mxfp6_hybrid_store_stops_at_m(m, n, k):
    """M is free because the store drops the rows of the last tile past M: with ``out`` the
    first M rows of a larger buffer, the rows after them keep what they held."""
    ac, asc, bc, bsc, _ = _operands(m, n, k, seed=13 * m + n + k)
    A, As, B, Bs = _aiter_blobs(ac, asc, bc, bsc)
    big = torch.full(
        ((m + _TILE - 1) // _TILE * _TILE + _TILE, n), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    got = gemm_mxfp6_hybrid_flydsl_kernel(A, As, B, Bs, m=m, n=n, k=k, out=big[:m])
    torch.cuda.synchronize()
    assert got.data_ptr() == big.data_ptr()
    assert big[m:].isnan().all(), f"{(~big[m:].isnan()).sum().item()} elements past row M were written"
    assert_tiles_exact(got, gemm_mxfp6_ref_k128(ac, asc, bc, bsc))


@requires_gfx950
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("m,n,k", [(256, 256, 256), (512, 768, 1536), (2048, 3072, 4096), (8192, 3072, 3072)])
def test_gemm_mxfp6_hybrid_kblk_layout(m, n, k, with_bias):
    """layout="kblk" (K128-blocked planes, swizzled LDS) computes the same bytes."""
    ac, asc, bc, bsc, bias = _operands(m, n, k, seed=5 * m + n + k, bias=with_bias)
    a0, a1 = kblk_planes(*row_planes(ac))
    b0, b1 = kblk_planes(*row_planes(bc))
    a_sp, b_sp = preshuffle_mxfp6_scales(asc, bsc, m, n, k)
    got = gemm_mxfp6_kblk_hybrid_flydsl_kernel(a0, a1, a_sp, b0, b1, b_sp, bias=bias)
    assert_tiles_exact(got, gemm_mxfp6_ref_k128(ac, asc, bc, bsc, bias))


@requires_gfx950
@pytest.mark.parametrize("m,n,k", [(512, 768, 1536), (8192, 3072, 12288)])
def test_preshuffle_for_tile_is_the_mxfp4_preshuffle(m, n, k):
    """``preshuffle_mxfp4_scales_for_tile`` (the builder ``preshuffle_mxfp6_scales`` calls) at the MXFP4 GEMM's own
    tile and interleave packs the bytes ``preshuffle_mxfp4_scales`` packs."""
    from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel_stock as G4

    torch.manual_seed(m + n + k)
    asc = torch.randint(100, 140, (m, k // 32), dtype=torch.uint8, device="cuda")
    bsc = torch.randint(100, 140, (n, k // 32), dtype=torch.uint8, device="cuda")
    bn = G4.mxfp4_packed_scale_block_n(m, n, k)
    ilv = G4.mxfp4_packed_scale_ilv(k, block_n=bn)
    got = G4.preshuffle_mxfp4_scales_for_tile(asc, bsc, m, n, k, block_m=256, block_n=bn, b_ilv=ilv)
    want = G4.preshuffle_mxfp4_scales(asc, bsc, m, n, k)
    assert all(torch.equal(g, w) for g, w in zip(got, want))


def _aiter_a6w6(with_bias):
    aiter = pytest.importorskip("aiter")
    for name in ("gemm_a6w6", "pack_big_torch", "pack_scale_torch"):
        if not hasattr(aiter, name):
            pytest.skip(f"this aiter has no {name}")
    if with_bias and "bias" not in inspect.signature(aiter.gemm_a6w6).parameters:
        pytest.skip("this aiter's gemm_a6w6 has no bias")
    return aiter


@requires_gfx950
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("m,n,k", [(512, 768, 1536), (300, 512, 1280), (8192, 3072, 3072)] + _LARGE_SHAPES)
def test_gemm_mxfp6_hybrid_matches_aiter(m, n, k, with_bias):
    """Bit-identical to aiter.gemm_a6w6 on the same blobs, and the reference packer here writes
    the bytes AITER's own packers write."""
    aiter = _aiter_a6w6(with_bias)
    ac, asc, bc, bsc, bias = _operands(m, n, k, seed=7 * m + n + k, bias=with_bias)
    A, As, B, Bs = _aiter_blobs(ac, asc, bc, bsc)
    if m % _TILE == 0:
        assert torch.equal(aiter.pack_big_torch(ac), A)
        assert torch.equal(aiter.pack_scale_torch(asc, m), As)
    kw = dict(bias=bias) if with_bias else {}
    want = aiter.gemm_a6w6(A, B, As, Bs, m, n, k, **kw)
    got = gemm_mxfp6_hybrid_flydsl_kernel(A, As, B, Bs, m=m, n=n, k=k, bias=bias)
    assert_tiles_exact(got, want.contiguous())


# ----------------------------------------------------------------------------
# Determinism suite (run with --deterministic-only): bit-exact across cold repeats.
# ----------------------------------------------------------------------------
@requires_gfx950
@pytest.mark.deterministic
@pytest.mark.parametrize(
    "m,n,k,with_bias",
    [
        (512, 768, 1536, True),
        (300, 512, 1280, False),
        (2048, 2048, 4096, False),
        (2048, 2048, 4096, True),
        (16384, 12288, 3072, False),
        (16384, 9216, 3072, True),
        (16384, 3072, 12288, False),
    ],
)
def test_gemm_mxfp6_hybrid_deterministic(m, n, k, with_bias):
    """Eight calls on the same operands, each into a fresh output on a flushed cache, return
    the same bytes, and those bytes are the exact model's in every tile."""
    ac, asc, bc, bsc, bias = _operands(m, n, k, seed=11 * m + n + k, bias=with_bias)
    A, As, B, Bs = _aiter_blobs(ac, asc, bc, bsc)
    want = gemm_mxfp6_ref_k128(ac, asc, bc, bsc, bias)
    for _ in range(8):
        _flush_cache()
        got = gemm_mxfp6_hybrid_flydsl_kernel(A, As, B, Bs, m=m, n=n, k=k, bias=bias)
        torch.cuda.synchronize()
        assert_tiles_exact(got, want)
        del got


# ----------------------------------------------------------------------------
# Validation: hardware-independent (shape rules), and on any GPU (operand checks).
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "m,n,k,kw,needle",
    [
        (512, 300, 1024, {}, "N must be a multiple of 256"),
        (512, 512, 640, {}, "multiple of 256"),
        (300, 512, 1024, dict(layout="kblk"), "M a multiple of 256"),
        (512, 512, 1000, dict(layout="kblk"), "K a multiple of 128"),
        (65536, 32768, 1024, {}, "below 2 GiB"),
        (0, 512, 1024, {}, "positive"),
    ],
)
def test_gemm_mxfp6_check_shape_rejects(m, n, k, kw, needle):
    why = gemm_mxfp6_check_shape(m, n, k, **kw)
    assert why is not None and needle in why, why


@pytest.mark.parametrize(
    "m,n,k", [(256, 256, 256), (300, 512, 1280), (1000, 1024, 992), (16384, 12288, 3072)]
)
def test_gemm_mxfp6_check_shape_accepts(m, n, k):
    assert gemm_mxfp6_check_shape(m, n, k) is None


@requires_gpu
def test_gemm_mxfp6_hybrid_validates_operands():
    m, n, k = 512, 512, 1024
    nk = k // 128 + 2
    A = torch.zeros(2 * nk * 24576, dtype=torch.uint8, device="cuda")
    As = torch.zeros(2 * nk * 1024, dtype=torch.uint8, device="cuda")
    B, Bs = A.clone(), As.clone()

    def call(**over):
        args = dict(a=A, a_scale=As, b=B, b_scale=Bs)
        kw = dict(m=m, n=n, k=k)
        for key, v in over.items():
            (args if key in args else kw)[key] = v
        return gemm_mxfp6_hybrid_flydsl_kernel(args["a"], args["a_scale"], args["b"], args["b_scale"], **kw)

    with pytest.raises(ValueError, match="mxfp6_c0c1_256_padk2 blobs are"):
        call(a=A[:-1].clone())
    with pytest.raises(ValueError, match="mxfp6_c0c1_256_padk2 blobs are"):
        call(b_scale=Bs[: Bs.numel() // 2].clone())
    with pytest.raises(ValueError, match="mxfp6_c0c1_256_padk2 blobs are"):
        call(m=768)  # A blob sized for 512 rows
    with pytest.raises(ValueError, match="uint8 blob"):
        call(a=A.view(torch.float16))
    with pytest.raises(ValueError, match="contiguous"):
        call(a=A.view(2, -1).t())
    with pytest.raises(ValueError, match="N must be a multiple of 256"):
        call(n=300)
    with pytest.raises(ValueError, match="bias must be bf16 with N=512"):
        call(bias=torch.zeros(511, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="bias must be bf16"):
        call(bias=torch.zeros(512, dtype=torch.float32, device="cuda"))
    with pytest.raises(ValueError, match=r"out must be bf16 \[512, 512\]"):
        call(out=torch.empty(512, 256, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="is on cpu"):
        call(b=B.cpu())
    # Contiguous views at an unaligned address: the right size, but the dwordx4 loads and
    # stores need 16-byte alignment (4 bytes for the bias).
    shifted = torch.zeros(A.numel() + 16, dtype=torch.uint8, device="cuda")[1 : 1 + A.numel()]
    with pytest.raises(ValueError, match="a must start at a 16-byte aligned address"):
        call(a=shifted)
    shifted_sc = torch.zeros(Bs.numel() + 16, dtype=torch.uint8, device="cuda")[4 : 4 + Bs.numel()]
    with pytest.raises(ValueError, match="b_scale must start at a 16-byte aligned address"):
        call(b_scale=shifted_sc)
    out_off = torch.empty(m * n + 8, dtype=torch.bfloat16, device="cuda")[2 : 2 + m * n].view(m, n)
    with pytest.raises(ValueError, match="out must start at a 16-byte aligned address"):
        call(out=out_off)
    bias_off = torch.zeros(n + 2, dtype=torch.bfloat16, device="cuda")[1 : 1 + n]
    with pytest.raises(ValueError, match="bias must start at a 4-byte aligned address"):
        call(bias=bias_off)
    if not _is_gfx950():
        with pytest.raises(RuntimeError, match="needs gfx950"):
            call()


@requires_gpu
def test_gemm_mxfp6_kblk_validates_operands():
    m, n, k = 512, 256, 1024
    a0 = torch.zeros(m, k // 2, dtype=torch.uint8, device="cuda")
    a1 = torch.zeros(m, k // 4, dtype=torch.uint8, device="cuda")
    b0 = torch.zeros(n, k // 2, dtype=torch.uint8, device="cuda")
    b1 = torch.zeros(n, k // 4, dtype=torch.uint8, device="cuda")
    sa = torch.zeros(m * k // 128, dtype=torch.int32, device="cuda")
    sb = torch.zeros(n * k // 128, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="b_c1 must be"):
        gemm_mxfp6_kblk_hybrid_flydsl_kernel(a0, a1, sa, b0, b1[:, :-1].contiguous(), sb)
    with pytest.raises(ValueError, match="preshuffle_mxfp6_scales output"):
        gemm_mxfp6_kblk_hybrid_flydsl_kernel(a0, a1, sa[:-1].clone(), b0, b1, sb)
    with pytest.raises(ValueError, match="M a multiple of 256"):
        gemm_mxfp6_kblk_hybrid_flydsl_kernel(a0[:300].clone(), a1[:300].clone(), sa, b0, b1, sb)
    sa_off = torch.zeros(sa.numel() + 4, dtype=torch.int32, device="cuda")[1 : 1 + sa.numel()]
    with pytest.raises(ValueError, match="a_scale must start at a 16-byte aligned address"):
        gemm_mxfp6_kblk_hybrid_flydsl_kernel(a0, a1, sa_off, b0, b1, sb)
