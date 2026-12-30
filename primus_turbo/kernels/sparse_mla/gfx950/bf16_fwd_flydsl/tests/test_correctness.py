###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of sparse_mla/gfx950/bf16_fwd_flydsl against the fp32 reference of tests/reference.py.

    python -m primus_turbo.kernels test sparse_mla/gfx950/bf16_fwd_flydsl

Needs one GPU of gfx950, torch and flydsl; skipped with the reason otherwise. Bound: 40 dB of SNR for o
and lse against the fp32 reference (main's own bound between its sparse-MLA backends; bf16 rounding of o alone
costs about 52 dB).
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) not in ((9, 5),):
    pytest.skip("this Cell is validated on gfx950 only", allow_module_level=True)

from primus_turbo.kernels.sparse_mla.gfx950.bf16_fwd_flydsl.src.entry import (  # noqa: E402
    closed_form_band,
    fwd,
    is_band,
    unsupported_reason,
)
from primus_turbo.kernels.sparse_mla.gfx950.bf16_fwd_flydsl.src.supports import supports  # noqa: E402
from primus_turbo.kernels.sparse_mla.gfx950.bf16_fwd_flydsl.tests.reference import (  # noqa: E402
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


@pytest.mark.parametrize("heads", [192, 256])
@pytest.mark.parametrize("cr", [0, 4])
def test_other_head_counts(heads, cr):
    seqlen = 1024 if heads <= 192 else 512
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
        (1, 64, 1, 32),
        (777, 128, 1000, 96),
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
        {"heads": 32},
        {"heads": 96},
        {"heads": 160},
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


def test_fewer_kv_rows_than_tokens():
    """Unlike main's Triton forward, these kernels take kv_rows < tokens."""
    q, kv, topk_indices, sink, _ = random_case(512, 64, 200, 128)
    check(q, kv, topk_indices, sink)
    q, kv, topk_indices, sink, _ = random_case(512, 128, 200, 128)
    check(q, kv, topk_indices, sink)


def band_reference(idx, kv_rows, pool, cr, window=128):
    """The band test in plain torch: every valid slot a band row, no row twice, as many as the band has."""
    tokens = idx.shape[0]
    t = torch.arange(tokens, device=idx.device).view(tokens, 1)
    valid = idx >= 0
    member = (idx <= t) & (idx > t - window) & (idx < tokens)
    want = torch.clamp(t[:, 0] + 1, max=window)
    if pool:
        p = idx - tokens
        member |= (p >= 0) & (p < pool) & (t >= cr * p + cr - 1)
        want = want + torch.clamp((t[:, 0] + 1) // cr, max=pool)
    srt = torch.sort(idx, dim=1).values
    repeats = ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any(dim=1)
    return bool(((member | ~valid).all(dim=1) & ~repeats & (valid.sum(dim=1) == want)).all())


def test_the_band_is_recognized():
    """The closed form runs for the DeepSeek-V4 layouts, in band order or valid slots first (the DeepSeek-V4.1
    reference's order for the first 127 tokens), and not for packed sequences, shuffled pools or repeats."""
    q, kv, idx, _, _ = build(0, 128, 2048)
    band = closed_form_band(2048, 128, kv.shape[0], idx.shape[1])
    assert band == (0, 0) and is_band(idx, kv.shape[0], *band) and band_reference(idx, kv.shape[0], *band)
    valid_first = torch.gather(
        idx, 1, torch.argsort((idx < 0).to(torch.int8), dim=1, stable=True)
    ).contiguous()
    assert is_band(valid_first, kv.shape[0], *band)
    assert not is_band(packed(idx, 2048), kv.shape[0], *band)
    assert not band_reference(packed(idx, 2048), kv.shape[0], *band)
    repeat = idx.clone()
    repeat[200, 0] = repeat[200, 1]
    assert not is_band(repeat, kv.shape[0], *band) and not band_reference(repeat, kv.shape[0], *band)
    _, pool, _ = variant("pro", 128, 8192)
    q, kv, idx, _, _ = build(128, 128, 8192, pool, 0)
    band = closed_form_band(8192, 128, kv.shape[0], idx.shape[1])
    assert (
        band == (pool, 128) and is_band(idx, kv.shape[0], *band) and band_reference(idx, kv.shape[0], *band)
    )
    shifted = idx.clone()
    shifted[8191, 128:130] = shifted[8191, 128:130].flip(0)  # a set still: same rows
    assert is_band(shifted, kv.shape[0], *band)
    early = idx.clone()
    early[0, 128] = 8192  # pool row 0 before its block is complete
    assert not is_band(early, kv.shape[0], *band) and not band_reference(early, kv.shape[0], *band)
    missing = idx.clone()
    missing[8191, 128] = -1  # a visible pool row left out
    assert not is_band(missing, kv.shape[0], *band) and not band_reference(missing, kv.shape[0], *band)
    assert closed_form_band(2048, 64, 2048, 128) is None  # 64 heads: the kernel reads the indices


def test_refuses_a_kv_of_4gib():
    rows = (1 << 32) // (576 * 2)
    assert unsupported_reason(1024, 64, rows, 128, 576, 512) is None
    assert unsupported_reason(1024, 64, rows + 1, 128, 576, 512) is not None
