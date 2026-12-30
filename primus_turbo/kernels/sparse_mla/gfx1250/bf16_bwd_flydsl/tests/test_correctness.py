###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of sparse_mla/gfx1250/bf16_bwd_flydsl against the fp32 reference of tests/reference.py.

    python -m primus_turbo.kernels test sparse_mla/gfx1250/bf16_bwd_flydsl

Needs one gfx1250 GPU, torch, flydsl and triton; skipped with the reason otherwise. The backward is given the
reference's o (rounded to bf16) and lse, so no forward kernel is involved. Bound: 40 dB of SNR for dq, dkv and
dsink against the fp32 reference (main's own bound between its sparse-MLA backends).
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) not in ((12, 5),):
    pytest.skip("this Cell is written for gfx1250", allow_module_level=True)

from primus_turbo.kernels.sparse_mla.gfx1250.bf16_bwd_flydsl.src import bands  # noqa: E402
from primus_turbo.kernels.sparse_mla.gfx1250.bf16_bwd_flydsl.src.entry import bwd  # noqa: E402
from primus_turbo.kernels.sparse_mla.gfx1250.bf16_bwd_flydsl.src.supports import supports  # noqa: E402
from primus_turbo.kernels.sparse_mla.gfx1250.bf16_bwd_flydsl.tests.reference import (  # noqa: E402
    build,
    packed,
    random_case,
    reference,
    snr,
    variant,
)

SNR_DB = 40.0
SCALE = 1.0 / math.sqrt(512)


def check(q, kv, topk_indices, sink, do, scale=SCALE):
    ref_scale = 1.0 / math.sqrt(576) if scale is None else scale
    ro, rl = reference(q, kv, topk_indices, sink, ref_scale)
    o = ro.to(torch.bfloat16)
    _, _, rdq, rdkv, rdsink = reference(q, kv, topk_indices, sink, ref_scale, do, o=o)
    dq, dkv, dsink = bwd(q, kv, o, do, topk_indices, rl, attn_sink=sink, scale=scale)
    assert dq.shape == q.shape and dq.dtype == torch.bfloat16
    assert dkv.shape == kv.shape and dkv.dtype == torch.bfloat16
    assert (dsink is None) == (sink is None)
    assert not dq[..., 512:].any() and not dkv[..., 512:].any()
    pairs = [("dq", rdq, dq), ("dkv", rdkv, dkv)] + ([("dsink", rdsink, dsink)] if sink is not None else [])
    for name, r, x in pairs:
        assert torch.isfinite(x).all(), f"{name} has non-finite values"
        value = snr(r, x)
        assert value > SNR_DB, f"{name}: SNR {value:.1f} dB <= {SNR_DB}"
    return dq, dkv, dsink


@pytest.mark.parametrize("seqlen", [512, 2048])
@pytest.mark.parametrize("cr", [0, 4, 128])
@pytest.mark.parametrize("name", ["flash", "pro"])
def test_deepseek_v4_layers(name, cr, seqlen):
    heads, pool, topk_pool = variant(name, cr, seqlen)
    q, kv, topk_indices, sink, do = build(cr, heads, seqlen, pool, topk_pool)
    check(q, kv, topk_indices, sink, do)


@pytest.mark.parametrize("heads", [32])
@pytest.mark.parametrize("cr", [0, 4])
def test_other_head_counts(heads, cr):
    seqlen = 1024
    _, pool, topk_pool = variant("flash", cr, seqlen)
    q, kv, topk_indices, sink, do = build(cr, heads, seqlen, pool, topk_pool, seed=1)
    check(q, kv, topk_indices, sink, do)


@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("seqlen", [2048, 8192])
def test_packed_sequences(heads, seqlen):
    q, kv, topk_indices, sink, do = build(0, heads, seqlen)
    check(q, kv, packed(topk_indices, seqlen), sink, do)


@pytest.mark.parametrize("heads", [64, 128])
def test_causal_pool_with_packed_windows(heads):
    _, pool, topk_pool = variant("flash", 128, 8192)
    q, kv, topk_indices, sink, do = build(128, heads, 8192, pool, topk_pool)
    check(q, kv, packed(topk_indices, 8192), sink, do)


@pytest.mark.parametrize(
    "tokens, heads, kv_rows, topk",
    [
        (1, 32, 1, 32),
        (777, 32, 1000, 96),
        (300, 64, 5000, 160),
        (1024, 128, 2048, 1152),
        (64, 64, 40000, 2048),
    ],
)
def test_arbitrary_indices(tokens, heads, kv_rows, topk):
    q, kv, topk_indices, sink, do = random_case(tokens, heads, kv_rows, topk)
    check(q, kv, topk_indices, sink, do)


def test_window_in_another_slot_order():
    q, kv, topk_indices, sink, do = build(0, 128, 8192)
    gen = torch.Generator(device="cuda").manual_seed(3)
    order = torch.argsort(torch.rand(topk_indices.shape, generator=gen, device="cuda"), dim=1)
    check(q, kv, torch.gather(topk_indices, 1, order).contiguous(), sink, do)


def test_without_sink_other_scale_and_2d_kv():
    q, kv, topk_indices, _, do = build(4, 64, 1024, 256, 256)
    check(q, kv, topk_indices, None, do)
    check(q, kv, topk_indices, None, do, scale=None)
    dq, dkv, _ = check(q, kv.view(kv.shape[0], -1), topk_indices, None, do, scale=0.3)
    assert dkv.dim() == 2


def test_strided_gradient_and_repeatable():
    q, kv, topk_indices, sink, do = build(4, 128, 1024, 256, 256)
    ro, rl = reference(q, kv, topk_indices, sink, SCALE)
    o = ro.to(torch.bfloat16)
    do_t = do.transpose(0, 1).contiguous().transpose(0, 1)  # the same values in another byte order
    a = bwd(q, kv, o, do, topk_indices, rl, attn_sink=sink, scale=SCALE)
    b = bwd(q, kv, o, do_t, topk_indices, rl, attn_sink=sink, scale=SCALE)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def _request(tokens, heads, kv_rows, topk, dqk=576, dv=512):
    return {"tokens": tokens, "heads": heads, "kv_rows": kv_rows, "topk": topk, "dqk": dqk, "dv": dv}


@pytest.mark.parametrize(
    "case",
    [
        {"heads": 48},
        {"heads": 96},  # a multiple of 32 that does not divide 128
        {"topk": 48},
        {"dqk": 512},
        {"dtype": torch.float16},
        {"index_dtype": torch.int64},
        {"lse": "bad"},
    ],
    ids=str,
)
def test_refuses(case):
    tokens, heads, kv_rows, topk, dqk = (
        128,
        case.get("heads", 64),
        256,
        case.get("topk", 64),
        case.get("dqk", 576),
    )
    dtype = case.get("dtype", torch.bfloat16)
    q = torch.randn(tokens, heads, dqk, device="cuda", dtype=dtype)
    kv = torch.randn(kv_rows, 1, dqk, device="cuda", dtype=dtype)
    o = torch.randn(tokens, heads, 512, device="cuda", dtype=dtype)
    idx = torch.randint(0, kv_rows, (tokens, topk), device="cuda", dtype=case.get("index_dtype", torch.int32))
    lse = torch.zeros(tokens, heads + (1 if "lse" in case else 0), device="cuda")
    with pytest.raises(ValueError):
        bwd(q, kv, o, torch.randn_like(o), idx, lse)
    if any(k in case for k in ("heads", "topk", "dqk")):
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
