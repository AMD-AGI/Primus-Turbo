###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* GEMM tile (``zero/csrc/gemm``) on one GPU, against fp32 references.

``zero_gemm`` covers the tile itself: every compiled geometry, N tails, long K, GROUP_M orders. The
ZeroAG and ZeroRS launches run with a bank this test fills by hand and flags it raises beforehand, so
their schedules and epilogues (peer rows from the bank, staging slots, partial sums, tile counters)
are checked for several ranks without a second GPU or the SDMA pushes; the full ops are
test_zero_collective_gemm_gfx1250.py's. Outputs start as NaN, so an element the kernel does not
write fails.

    pytest zero/tests/test_zero_gemm_gfx1250.py
"""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.zero.collective_gemm import MAX_CHUNKS


def _module(sub: str = "collective"):
    try:
        import primus_turbo.zero._C as ext
    except ImportError:
        return None
    return getattr(ext, sub)


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and (is_gfx1250() or is_gfx950()) and _module() is not None),
    reason="the Zero* GEMMs need primus_turbo.zero._C and a gfx1250 or gfx950 GPU",
)

# the compiled geometries per architecture; test_tiles_compiled fails when they change
_TILES = {"gfx1250": [(256, 256, 128, 2, 4)], "gfx950": [(256, 256, 64, 4, 2)]}
TILES = _TILES[_module().arch() if _module() is not None else "gfx1250"]
TILE_IDS = ["256x256"]
K_MULTIPLE = 8  # K tails read as zero


def _randn(*shape, seed, scale=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=gen).mul_(scale).bfloat16()


def _nan(*shape):
    return torch.full(shape, float("nan"), dtype=torch.bfloat16, device="cuda")


def _assert_close(out, ref, tag, slack=0.0):
    diff = (out.float() - ref).abs()
    excess = diff - 1e-2 - 1e-2 * ref.abs() - slack
    bad = ~(excess <= 0)
    if bad.any():
        i = excess.nan_to_num(float("inf")).argmax().item()
        pytest.fail(
            f"{tag}: {bad.sum().item()} of {out.numel()} elements out of tolerance, max abs err "
            f"{diff.max().item():.4g}, worst at {divmod(i, out.shape[1])}: got {out.flatten()[i].item():.5g} "
            f"expected {ref.flatten()[i].item():.5g}"
        )


def _ulp_slack(parts):
    """One bf16 ulp per bf16-rounded partial in a sum (each rounded from an fp32 accumulation)."""
    return sum(torch.ldexp(torch.ones_like(p), torch.frexp(p).exponent - 8) for p in parts)


def _skip_unless_fits(tile, M, K):
    if M % tile[0] or K % K_MULTIPLE:
        pytest.skip(f"M={M} not whole {tile[0]}-row tiles or K={K} not a multiple of {K_MULTIPLE}")


def test_tiles_compiled():
    assert [tuple(t) for t in _module("gemm").gemm_tiles()] == TILES


# ---- the tile alone ----


@pytest.mark.parametrize("tile", TILES, ids=TILE_IDS)
@pytest.mark.parametrize(
    "M, N, K",
    [
        (256, 256, 32),  # one tile, a quarter of one K block
        (512, 1000, 576),  # N tail, K tail
        (256, 130, 64),  # N tail under one tile
        (1024, 2048, 1024),
        (768, 1536, 4096),
        (512, 512, 16384),  # long K
        (256, 2, 32),  # the narrowest N
        (2304, 4096, 7168),  # a DeepSeek-V3-like projection
    ],
)
def test_gemm(tile, M, N, K):
    from primus_turbo.zero.collective_gemm import zero_gemm

    _skip_unless_fits(tile, M, K)
    a = _randn(M, K, seed=1)
    b = _randn(N, K, seed=2, scale=K**-0.5)
    out = zero_gemm(a, b, out=_nan(M, N), tile=tile)
    torch.cuda.synchronize()
    _assert_close(out, a.float() @ b.float().t(), f"gemm {tile} M={M} N={N} K={K}")


@pytest.mark.parametrize("tile", TILES, ids=TILE_IDS)
@pytest.mark.parametrize("group_m", [1, 3, 16, 64])
def test_gemm_group_m(tile, group_m):
    from primus_turbo.zero.collective_gemm import zero_gemm

    M, N, K = 2560, 1280, 256
    a = _randn(M, K, seed=3)
    b = _randn(N, K, seed=4, scale=K**-0.5)
    out = zero_gemm(a, b, out=_nan(M, N), tile=tile, group_m=group_m)
    torch.cuda.synchronize()
    _assert_close(out, a.float() @ b.float().t(), f"gemm {tile} group_m={group_m}")


def test_gemm_back_to_back():
    """Many launches queued without a host sync, each on fresh operands."""
    from primus_turbo.zero.collective_gemm import zero_gemm

    M, N, K = 1024, 1024, 512
    work = []
    for it in range(16):
        a, b = _randn(M, K, seed=100 + it), _randn(N, K, seed=200 + it, scale=K**-0.5)
        work.append((a, b, zero_gemm(a, b, tile=TILES[it % len(TILES)])))
    torch.cuda.synchronize()
    for it, (a, b, out) in enumerate(work):
        _assert_close(out, a.float() @ b.float().t(), f"back-to-back call {it}")


@pytest.mark.parametrize(
    "M, N, K, tile, match",
    [
        (300, 256, 256, TILES[0], "multiple of tile_m"),
        (256, 256, 44, TILES[0], "multiple of 8"),
        (256, 255, 256, TILES[0], "even"),
        (256, 256, 256, (128, 128, 32, 2, 2), "no compiled Zero\\* GEMM tile"),
    ],
)
def test_gemm_rejects(M, N, K, tile, match):
    a, b = _randn(M, K, seed=5), _randn(N, K, seed=6)
    with pytest.raises(RuntimeError, match=match):
        _module("gemm").gemm(a, b, _nan(M, N), [*tile, 16])


# ---- ZeroAG / ZeroRS launches over a hand-filled bank ----


def _flags(R, chunks, epoch):
    """Every (src, chunk) flag, at src * MAX_CHUNKS + chunk, already raised to ``epoch`` and the other
    slots 0: the launch must not wait, and waits forever on a slot of another layout."""
    flags = torch.zeros(R, MAX_CHUNKS, dtype=torch.int64, device="cuda")
    flags[:, :chunks] = epoch
    return flags.view(-1)


@pytest.mark.parametrize("tile", TILES, ids=TILE_IDS)
@pytest.mark.parametrize(
    "R, rank, chunks, seg_swizzle",
    [(1, 0, 1, True), (2, 1, 2, True), (4, 2, 2, True), (4, 3, 4, False), (8, 5, 1, True)],
)
@pytest.mark.parametrize("epoch", [0, 3])
def test_ag_gemm_bank(tile, R, rank, chunks, seg_swizzle, epoch):
    M, N, K = 4 * tile[0], 1000, 576
    rows = [_randn(M, K, seed=10 + r) for r in range(R)]
    b = _randn(N, K, seed=9, scale=K**-0.5)
    bank = _nan(R * M, K)  # the own rows must come from a
    for src in range(R):
        if src != rank:
            bank[src * M : (src + 1) * M] = rows[src]
    flags = _flags(R, chunks, epoch)
    out = _nan(R * M, N)
    _module("collective_gemm").ag_gemm(
        rows[rank],
        b,
        out,
        bank.data_ptr(),
        flags.data_ptr(),
        epoch,
        R,
        rank,
        chunks,
        seg_swizzle,
        [*tile, 16],
    )
    torch.cuda.synchronize()
    _assert_close(out, torch.cat(rows).float() @ b.float().t(), f"ag_gemm {tile} R={R} rank={rank}")


@pytest.mark.parametrize("tile", TILES, ids=TILE_IDS)
@pytest.mark.parametrize("R, rank, chunks", [(1, 0, 1), (2, 0, 2), (4, 1, 2), (4, 3, 4), (8, 6, 1)])
@pytest.mark.parametrize("epoch", [0, 5])
def test_gemm_rs_bank(tile, R, rank, chunks, epoch):
    M, N, K = 4 * tile[0], 1000, 576
    a = _randn(R * M, K, seed=20)
    b = _randn(N, K, seed=21, scale=K**-0.5)
    # rank src's partial of this rank's rows, as its copy engine would have delivered it
    bank = _nan(R * M, N)
    partials = []
    for src in range(R):
        if src != rank:
            p = _randn(M, N, seed=30 + src)
            bank[src * M : (src + 1) * M] = p
            partials.append(p.float())
    flags = _flags(R, chunks, epoch)
    counters = torch.zeros(chunks, dtype=torch.int64, device="cuda")
    stage = _nan((R - 1) * M, N) if R > 1 else None
    out = _nan(M, N)
    _module("collective_gemm").gemm_rs(
        a,
        b,
        out,
        stage,
        bank.data_ptr(),
        flags.data_ptr(),
        counters.data_ptr(),
        epoch,
        R,
        rank,
        chunks,
        [*tile, 16],
    )
    torch.cuda.synchronize()
    full = a.float() @ b.float().t()
    own = full[rank * M : (rank + 1) * M]
    tag = f"gemm_rs {tile} R={R} rank={rank} chunks={chunks}"
    _assert_close(out, own + sum(partials, torch.zeros_like(own)), tag, slack=_ulp_slack([own, *partials]))
    for s in range(R - 1):
        dst = (rank + 1 + s) % R
        _assert_close(stage[s * M : (s + 1) * M], full[dst * M : (dst + 1) * M], f"{tag} stage slot {s}")
    tiles_per_chunk = (R - 1) * (M // chunks // tile[0]) * -(-N // tile[1])
    assert counters.tolist() == [tiles_per_chunk] * chunks, f"{tag}: counters {counters.tolist()}"


def test_gemm_rs_no_counters():
    """counters = 0 (a ``parts="gemm"`` launch): the peer tiles count nothing."""
    tile, R, rank, chunks = TILES[0], 2, 0, 2
    M, N, K = 4 * tile[0], 256, 128
    a, b = _randn(R * M, K, seed=40), _randn(N, K, seed=41, scale=K**-0.5)
    bank = torch.zeros(R * M, N, dtype=torch.bfloat16, device="cuda")
    out, stage = _nan(M, N), _nan(M, N)
    flags = _flags(R, chunks, 0)
    _module("collective_gemm").gemm_rs(
        a, b, out, stage, bank.data_ptr(), flags.data_ptr(), 0, 0, R, rank, chunks, [*tile, 16]
    )
    torch.cuda.synchronize()
    full = a.float() @ b.float().t()
    _assert_close(out, full[:M], "gemm_rs no counters")
    _assert_close(stage, full[M:], "gemm_rs no counters stage")
