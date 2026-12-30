###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of sparse_mla/gfx1250/bf16_fwd_flydsl against the fp32 reference of tests/reference.py.

    python -m primus_turbo.kernels test sparse_mla/gfx1250/bf16_fwd_flydsl

Needs one gfx1250 GPU, torch and flydsl; skipped with the reason otherwise. Bound: 40 dB of SNR for o
and lse against the fp32 reference (main's own bound between its sparse-MLA backends; bf16 rounding of o alone
costs about 52 dB).
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) not in ((12, 5),):
    pytest.skip("this Cell is written for gfx1250", allow_module_level=True)

from primus_turbo.kernels.sparse_mla.gfx1250.bf16_fwd_flydsl.src import bands  # noqa: E402
from primus_turbo.kernels.sparse_mla.gfx1250.bf16_fwd_flydsl.src.entry import fwd  # noqa: E402
from primus_turbo.kernels.sparse_mla.gfx1250.bf16_fwd_flydsl.src.supports import supports  # noqa: E402
from primus_turbo.kernels.sparse_mla.gfx1250.bf16_fwd_flydsl.tests.reference import (  # noqa: E402
    build,
    packed,
    random_case,
    reference,
    snr,
    variant,
)

SNR_DB = 40.0
SCALE = 1.0 / math.sqrt(512)


def check(q, kv, topk_indices, sink, scale=SCALE):
    o, lse = fwd(q, kv, topk_indices, attn_sink=sink, scale=scale)
    tokens, heads, _ = q.shape
    assert o.shape == (tokens, heads, 512) and o.dtype == torch.bfloat16
    assert lse.shape == (tokens, heads) and lse.dtype == torch.float32
    ro, rl = reference(q, kv, topk_indices, sink, 1.0 / math.sqrt(576) if scale is None else scale)
    assert torch.isfinite(o).all() and torch.isfinite(lse).all()
    for name, r, x in (("o", ro, o), ("lse", rl, lse)):
        value = snr(r, x)
        assert value > SNR_DB, f"{name}: SNR {value:.1f} dB <= {SNR_DB}"
    return o, lse


# main's cases: flash (64 heads) and pro (128 heads); window only (cr 0), random pool (cr 4), causal pool (cr 128)
@pytest.mark.parametrize("seqlen", [512, 2048])
@pytest.mark.parametrize("cr", [0, 4, 128])
@pytest.mark.parametrize("name", ["flash", "pro"])
def test_deepseek_v4_layers(name, cr, seqlen):
    heads, pool, topk_pool = variant(name, cr, seqlen)
    q, kv, topk_indices, sink, _ = build(cr, heads, seqlen, pool, topk_pool)
    check(q, kv, topk_indices, sink)


@pytest.mark.parametrize("heads", [32, 96, 160, 256])
@pytest.mark.parametrize("cr", [0, 4])
def test_other_head_counts(heads, cr):
    seqlen = 1024 if heads <= 160 else 512
    _, pool, topk_pool = variant("flash", cr, seqlen)
    q, kv, topk_indices, sink, _ = build(cr, heads, seqlen, pool, topk_pool, seed=1)
    check(q, kv, topk_indices, sink)


@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("seqlen", [2048, 8192])
def test_packed_sequences(heads, seqlen):
    """Window slots before the start of a token's sequence are -1: the second sequence must not see the first."""
    q, kv, topk_indices, sink, _ = build(0, heads, seqlen)
    check(q, kv, packed(topk_indices, seqlen), sink)


@pytest.mark.parametrize("heads", [64, 128])
def test_causal_pool_with_packed_windows(heads):
    _, pool, topk_pool = variant("flash", 128, 8192)
    q, kv, topk_indices, sink, _ = build(128, heads, 8192, pool, topk_pool)
    check(q, kv, packed(topk_indices, 8192), sink)


@pytest.mark.parametrize(
    "tokens, heads, kv_rows, topk",
    [
        (1, 32, 1, 32),
        (777, 96, 1000, 96),
        (2048, 64, 512, 128),  # fewer kv rows than tokens
        (300, 64, 5000, 160),
        (1024, 128, 2048, 1152),
        (64, 64, 40000, 2048),
    ],
)
def test_arbitrary_indices(tokens, heads, kv_rows, topk):
    """Indices from anywhere in kv, repeated or -1 in any slot: not the shapes of a DeepSeek-V4 layer."""
    q, kv, topk_indices, sink, _ = random_case(tokens, heads, kv_rows, topk)
    check(q, kv, topk_indices, sink)


def test_window_in_another_slot_order():
    """A row is a set: the same window in shuffled slots gives the same attention."""
    q, kv, topk_indices, sink, _ = build(0, 128, 1024)
    gen = torch.Generator(device="cuda").manual_seed(3)
    order = torch.argsort(torch.rand(topk_indices.shape, generator=gen, device="cuda"), dim=1)
    check(q, kv, torch.gather(topk_indices, 1, order).contiguous(), sink)


def test_without_sink_and_other_scale():
    q, kv, topk_indices, _, _ = build(4, 64, 1024, 256, 256)
    check(q, kv, topk_indices, None)
    check(q, kv, topk_indices, None, scale=None)
    check(q, kv, topk_indices, None, scale=0.3)


def test_the_last_64_columns_are_not_read():
    q, kv, topk_indices, sink, _ = build(0, 64, 512)
    o, lse = fwd(q, kv, topk_indices, attn_sink=sink, scale=SCALE)
    q2, kv2 = q.clone(), kv.clone()
    q2[..., 512:], kv2[..., 512:] = 1.0, -1.0
    o2, lse2 = fwd(q2, kv2, topk_indices, attn_sink=sink, scale=SCALE)
    assert torch.equal(o, o2) and torch.equal(lse, lse2)


def test_repeatable():
    q, kv, topk_indices, sink, _ = build(4, 128, 1024, 256, 256)
    a, b = fwd(q, kv, topk_indices, attn_sink=sink), fwd(q, kv, topk_indices, attn_sink=sink)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def _request(tokens, heads, kv_rows, topk, dqk=576, dv=512):
    return {"tokens": tokens, "heads": heads, "kv_rows": kv_rows, "topk": topk, "dqk": dqk, "dv": dv}


@pytest.mark.parametrize(
    "case",
    [
        {"heads": 48},
        {"topk": 48},
        {"dqk": 512},
        {"dtype": torch.float16},
        {"index_dtype": torch.int64},
        {"sink_dtype": torch.bfloat16},
        {"strided_q": True},
    ],
    ids=str,
)
def test_refuses(case):
    tokens, heads, kv_rows, topk, dqk = (
        128,
        case.get("heads", 64),
        case.get("kv_rows", 256),
        case.get("topk", 64),
        case.get("dqk", 576),
    )
    dtype = case.get("dtype", torch.bfloat16)
    q = torch.randn(tokens, heads, dqk, device="cuda", dtype=dtype)
    if case.get("strided_q"):
        q = torch.randn(heads, tokens, dqk, device="cuda", dtype=dtype).transpose(0, 1)
    kv = torch.randn(kv_rows, 1, dqk, device="cuda", dtype=dtype)
    idx = torch.randint(0, kv_rows, (tokens, topk), device="cuda", dtype=case.get("index_dtype", torch.int32))
    sink = torch.zeros(heads, device="cuda", dtype=case.get("sink_dtype", torch.float32))
    with pytest.raises(ValueError):
        fwd(q, kv, idx, attn_sink=sink)
    if not any(k in case for k in ("dtype", "index_dtype", "sink_dtype", "strided_q")):
        assert not supports(_request(tokens, heads, kv_rows, topk, dqk))


@pytest.mark.parametrize("cr", [0, 128])
def test_band_kernels_only_for_band_indices(cr):
    """main took the band kernels from the shapes alone; here only rows that are the band take them."""
    seqlen = 8192
    _, pool, topk_pool = variant("flash", cr, seqlen)
    q, kv, topk_indices, _, _ = build(cr, 64, seqlen, pool, topk_pool)
    p = bands.band_pool(seqlen, kv.shape[0], topk_indices.shape[1])
    assert p == pool
    assert bands.rows_are_bands(topk_indices, seqlen, p)
    gen = torch.Generator(device="cuda").manual_seed(5)
    order = torch.argsort(torch.rand(topk_indices.shape, generator=gen, device="cuda"), dim=1)
    assert bands.rows_are_bands(torch.gather(topk_indices, 1, order), seqlen, p)  # a set: any slot order
    assert not bands.rows_are_bands(packed(topk_indices, seqlen), seqlen, p)
    twice = topk_indices.clone()
    twice[-1, 1] = twice[-1, 0]  # one row names a kv row twice and misses another
    assert not bands.rows_are_bands(twice, seqlen, p)
