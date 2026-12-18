###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""RL attention on the FlyDSL backend (gfx950): accuracy, and the same bitwise guarantees as the
Triton backend (see test_rl_attention.py), within the FlyDSL limits (bf16, D 64 / 128, pages of 64
or 128). The FlyDSL backend has its own bits, so every comparison stays within it."""

import pytest
import torch

from primus_turbo.common import envs
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.ops.attention import flash_attn_varlen_func
from primus_turbo.pytorch.ops.attention.rl_attention import (
    create_block_mask,
    rl_flash_attn_varlen_func,
    rl_paged_attention_func,
)
from tests.pytorch.ops.test_rl_attention import (
    DEVICE,
    _bits_equal,
    _compile_check,
    _cu,
    _graph_decode_check,
    _interleave_pages,
    _mixed_mask,
    _paged,
    _sinks,
    _varlen,
)
from tests.pytorch.ref.rl_attention_ref import rl_attention_ref

pytestmark = pytest.mark.skipif(not is_gfx950(), reason="the FlyDSL RL forward is gfx950 only")

FLY = {"BACKEND": "FLYDSL"}
HEADS = [(32, 8, 128), (64, 8, 64), (8, 8, 128)]
LENS = [1, 77, 300, 129, 1024]
BF16 = torch.bfloat16


def _train(q, k, v, cu, max_len, cu_k=None, kernel_options=None, **kw):
    cu_k = cu if cu_k is None else cu_k
    return rl_flash_attn_varlen_func(
        q, k, v, cu, cu_k, max_len, max_len, kernel_options=kernel_options or FLY, **kw
    )


@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("window", [-1, 128])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_matches_reference(heads, window, with_sinks):
    hq, hkv, d = heads
    q, k, v, cu = _varlen(LENS, hq, hkv, d, BF16, seed=1)
    sinks = _sinks(hq, 1) if with_sinks else None
    out = _train(q, k, v, cu, 1024, window_left=window, sinks=sinks)
    if sinks is None:
        ref = rl_attention_ref(q, k, v, cu, cu, d**-0.5, window_left=window)
    else:
        pos = torch.cat([torch.arange(n) for n in LENS]).to(DEVICE)
        base = torch.repeat_interleave(cu[:-1], cu[1:] - cu[:-1])
        lo = base + (pos - window).clamp(min=0) if window >= 0 else base
        ref = rl_attention_ref(q, k, v, cu, cu, d**-0.5, lo, base + pos, sinks)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("heads", HEADS[:2])
def test_masks_match_reference(heads):
    hq, hkv, d = heads
    q, k, v, cu = _varlen(LENS, hq, hkv, d, BF16, seed=2)
    lo, hi, mask = _mixed_mask(LENS, seed=2)
    sinks = _sinks(hq, 2)
    out, lse = _train(q, k, v, cu, 1024, block_mask=mask, sinks=sinks, return_lse=True)
    ref = rl_attention_ref(q, k, v, cu, cu, d**-0.5, lo, hi, sinks)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    assert torch.all(out[lo > hi] == 0)
    nolse = _train(q, k, v, cu, 1024, block_mask=mask, return_lse=True)[1]
    assert torch.all(torch.isinf(nolse[lo > hi]) & (nolse[lo > hi] > 0))


@pytest.mark.parametrize("heads", HEADS[:2])
def test_large_logits_accuracy(heads):
    """Scores are scaled in fp32 after the MFMA, so logits in the hundreds stay accurate."""
    hq, hkv, d = heads
    n = 2048
    q, k, v, cu = _varlen([n], hq, hkv, d, BF16, seed=3)
    growth = (1 + 8 * torch.linspace(0, 1, n, device=DEVICE)).view(n, 1, 1)
    k = (k.float() * growth).to(BF16)
    out = _train(q, k, v, cu, n)
    ref = rl_attention_ref(q, k, v, cu, cu, d**-0.5)
    torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("heads", HEADS[:2])
@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("masked", [False, True])
def test_paged_and_builtin_equal_contiguous(heads, page, masked):
    """Paged, intervals and the built-in causal path give the same bits. Unused cache slots hold
    NaN, so reading past a sequence would show."""
    hq, hkv, d = heads
    q, k, v, cu = _varlen(LENS, hq, hkv, d, BF16, seed=4)
    mask = _mixed_mask(LENS, seed=4)[2] if masked else None
    contiguous = _train(q, k, v, cu, 1024, block_mask=mask)
    if not masked:
        # a different cu_seqlens_k object routes plain causal through the interval path
        assert _bits_equal(_train(q, k, v, cu, 1024, cu_k=cu.clone()), contiguous)
    k_cache, v_cache, block_table, seq_lens = _paged(k, v, cu, page)
    unused = torch.ones_like(k_cache, dtype=torch.bool)
    for s, n in enumerate(seq_lens.tolist()):
        for b in range((n + page - 1) // page):
            unused[block_table[s, b], : min(page, n - b * page)] = False
    k_cache[unused], v_cache[unused] = float("nan"), float("nan")
    paged = rl_paged_attention_func(
        q, k_cache, v_cache, cu, seq_lens, block_table, 1024, 1024, block_mask=mask, kernel_options=FLY
    )
    assert _bits_equal(paged, contiguous)


@pytest.mark.parametrize("heads", HEADS[:2])
@pytest.mark.parametrize("masked", [False, True])
def test_fused_qkv_views(heads, masked):
    """Q / K / V sliced from one fused QKV projection [T, (Hq + 2 Hkv) * D] are read in place and give
    the bits of contiguous copies, forward and backward."""
    from primus_turbo.pytorch.kernels.attention.rl_attention_flydsl_impl import _row_stride

    hq, hkv, d = heads
    total = sum(LENS)
    cu = _cu(LENS)
    gen = torch.Generator().manual_seed(23)
    qkv = torch.randn(total, (hq + 2 * hkv) * d, generator=gen).to(DEVICE, BF16).requires_grad_()
    q = qkv[:, : hq * d].unflatten(-1, (hq, d))
    k = qkv[:, hq * d : (hq + hkv) * d].unflatten(-1, (hkv, d))
    v = qkv[:, (hq + hkv) * d :].unflatten(-1, (hkv, d))
    assert _row_stride(q, d) == _row_stride(k, d) == _row_stride(v, d) == (hq + 2 * hkv) * d
    kw = {"block_mask": _mixed_mask(LENS, seed=23)[2]} if masked else {}
    dout = torch.randn(total, hq, d, generator=gen).to(DEVICE, BF16)
    strided = _train(q, k, v, cu, 1024, **kw)
    strided.backward(dout)
    leaves = [t.detach().contiguous().requires_grad_() for t in (q, k, v)]
    contiguous = _train(*leaves, cu, 1024, **kw)
    contiguous.backward(dout)
    assert _bits_equal(strided, contiguous)
    grads = torch.cat([t.grad.flatten(1) for t in leaves], dim=1)
    assert _bits_equal(qkv.grad, grads)


def test_strided_kv_layouts():
    """A paged cache holding K and V per token ([blocks, page, 2 Hkv, D]) is read in place; a layout
    the kernel cannot address (heads not packed) is copied. Both give the contiguous bits."""
    from primus_turbo.pytorch.kernels.attention.rl_attention_flydsl_impl import _row_stride

    hq, hkv, d = HEADS[0]
    q, k, v, cu = _varlen(LENS, hq, hkv, d, BF16, seed=24)
    want = _train(q, k, v, cu, 1024)
    k_cache, v_cache, block_table, seq_lens = _paged(k, v, cu, 64)
    kv_cache = torch.cat([k_cache, v_cache], dim=2)
    k_view, v_view = kv_cache[:, :, :hkv], kv_cache[:, :, hkv:]
    assert _row_stride(k_view, d) == _row_stride(v_view, d) == 2 * hkv * d
    paged = rl_paged_attention_func(
        q, k_view, v_view, cu, seq_lens, block_table, 1024, 1024, kernel_options=FLY
    )
    assert _bits_equal(paged, want)
    k_t = k.transpose(1, 2).contiguous().transpose(1, 2)  # [T, Hkv, D] with head stride 1
    assert _row_stride(k_t, d) is None
    assert _bits_equal(_train(q, k_t, v, cu, 1024), want)


@pytest.mark.parametrize("heads", HEADS[:2])
@pytest.mark.parametrize("split", [False, True])
def test_page_interleaved_kv_cache(heads, split):
    """K and V pages alternating in one buffer ([pages, 2, page, Hkv, D], a page stride of two
    pages) are read in place, prefill and split decode, with the contiguous bits."""
    from primus_turbo.pytorch.kernels.attention.rl_attention_flydsl_impl import _kv_with_stride

    hq, hkv, d = heads
    lens = [1, 1, 1] if split else LENS
    kv_lens = [3000, 1500, 1025] if split else LENS
    q = _varlen(lens, hq, hkv, d, BF16, seed=26)[0]
    _, k, v, cu_k = _varlen(kv_lens, hq, hkv, d, BF16, seed=27)
    k_cache, v_cache, block_table, seq_lens = _paged(k, v, cu_k, 64)
    k_view, v_view = _interleave_pages(k_cache, v_cache)
    k_in, v_in, row, page = _kv_with_stride(k_view, v_view, d)
    assert k_in is k_view and v_in is v_view and row == hkv * d and page == 2 * 64 * hkv * d
    args = (q, k_cache, v_cache, _cu(lens), seq_lens, block_table, max(lens), max(kv_lens))
    opts = {**FLY, "MODE": "split"} if split else FLY
    want = rl_paged_attention_func(*args, kernel_options=opts)
    got = rl_paged_attention_func(q, k_view, v_view, *args[3:], kernel_options=opts)
    assert _bits_equal(got, want)


@pytest.mark.parametrize("mode", ["auto", "split"])
def test_decode_graph_replay(mode):
    """One FlyDSL decode graph captured at max_seqlen_k = 8192 (eight 1024-key segments) serves
    steps of other lengths with the eager bits."""
    steps = [[1500, 3000, 200, 64], [1501, 8192, 1024, 1025], [65, 66, 67, 68]]
    _graph_decode_check(32, 8, 128, 64, 8192, steps, {**FLY, "MODE": mode}, seed=20)


@pytest.mark.parametrize("mode", ["fused", "split"])
def test_decode_steps_do_not_recompile(mode, monkeypatch):
    """Eager decode with a growing context passes a new max_seqlen_k (and batch) every step; those
    are runtime arguments, so after the first step no launch compiles again."""
    import flydsl.compiler as flyc

    compiles = []
    real = flyc.compile
    monkeypatch.setattr(flyc, "compile", lambda *a, **k: compiles.append(1) or real(*a, **k))
    _, k, v, cu_k = _varlen([4096] * 4, 32, 8, 128, BF16, seed=23)
    k_cache, v_cache, block_table, _ = _paged(k, v, cu_k, 64)
    q = _varlen([1] * 4, 32, 8, 128, BF16, seed=24)[0]

    def step(ctx, batch=4):
        seq_lens = torch.full((batch,), ctx, dtype=torch.int32, device=DEVICE)
        rl_paged_attention_func(
            q[:batch], k_cache, v_cache, _cu([1] * batch), seq_lens, block_table[:batch], 1, ctx,
            kernel_options={**FLY, "MODE": mode},
        )  # fmt: skip

    step(3000)
    first = len(compiles)
    for ctx in (3001, 3002, 4000, 4096):
        step(ctx)
    step(3500, batch=3)
    assert len(compiles) == first, f"{len(compiles) - first} compiles after the first step"


@pytest.mark.parametrize("mode", ["auto", "split"])
def test_masked_decode_graph_replay(mode):
    """FlyDSL: a captured graph whose sequence-position mask and window are built inside the call
    from buffers updated in place follows the live bounds on every replay."""
    steps = [[1500, 3000, 200, 64], [1501, 8192, 1024, 1025], [65, 66, 67, 68]]
    _graph_decode_check(
        32, 8, 128, 64, 8192, steps, {**FLY, "MODE": mode}, window_left=1000, seed=25, masked=True
    )


@pytest.mark.parametrize("heads", HEADS[:2])
def test_torch_compile_fullgraph(heads):
    """FlyDSL under torch.compile(fullgraph=True): paged out=, in-graph mask, training fwd + bwd."""
    _compile_check(FLY, *heads)


def test_masked_paged_under_inference_mode():
    """FlyDSL masked paged calls work under torch.inference_mode() (no version counters) with the
    bits of the same calls outside it."""
    lens = [3000, 70, 1300]
    _, k, v, cu_k = _varlen(lens, 32, 8, 128, BF16, seed=26)
    k_cache, v_cache, block_table, seq_lens = _paged(k, v, cu_k, 64, seed=26)
    q = _varlen([1] * len(lens), 32, 8, 128, BF16, seed=27)[0]
    rlo = torch.tensor([370, 0, 1000], dtype=torch.int32, device=DEVICE)
    rhi = torch.tensor(lens, dtype=torch.int32, device=DEVICE) - 1

    def run(q, seq_lens, rlo, rhi):
        cu_q = _cu([1] * len(lens))
        rel = create_block_mask(rlo, rhi, cu_seqlens_q=cu_q, seq_lens=seq_lens)
        glob = create_block_mask(rel.lo.clone(), rel.hi.clone())
        args = (q, k_cache, v_cache, cu_q, seq_lens, block_table, 1, max(lens))
        return [
            rl_paged_attention_func(*args, block_mask=m, window_left=w, kernel_options=FLY)
            for m in (rel, glob)
            for w in (-1, 500)
        ]

    want = run(q, seq_lens, rlo, rhi)
    with torch.inference_mode():
        got = run(q.clone(), seq_lens.clone(), rlo.clone(), rhi.clone())
    for i, (g, w) in enumerate(zip(got, want)):
        assert _bits_equal(g, w), f"call {i} under inference_mode"


def test_split_programs_bitwise():
    """Split programs per (sequence, KV head) only schedule work: one program walking every segment,
    uneven runs, one segment each and more programs than segments give the fused bits, for decode
    next to longer and shorter sequences (runs follow each sequence's own length)."""
    lens = [5000, 3, 1300, 129]
    _, k, v, cu_k = _varlen(lens, 32, 8, 128, BF16, seed=21)
    k_cache, v_cache, block_table, seq_lens = _paged(k, v, cu_k, 64)
    q = _varlen([1] * len(lens), 32, 8, 128, BF16, seed=22)[0]
    args = (q, k_cache, v_cache, _cu([1] * len(lens)), seq_lens, block_table, 1, max(lens))
    fused = rl_paged_attention_func(*args, kernel_options={**FLY, "MODE": "fused"})
    for programs in (1, 2, 3, 64):
        opts = {**FLY, "MODE": "split", "SPLIT_PROGRAMS": programs}
        assert _bits_equal(rl_paged_attention_func(*args, kernel_options=opts), fused), (
            f"SPLIT_PROGRAMS={programs}"
        )


@pytest.mark.parametrize("split", [False, True])
def test_paged_out_buffer(split):
    """out= on FlyDSL: a caller's padded buffer gets the returned bits; rows past the tokens are kept."""
    lens = [1, 1, 1, 1] if split else [1, 77, 300]
    kv_lens = [3000, 2100, 1500, 1025] if split else lens
    q = _varlen(lens, 32, 8, 128, BF16, seed=17)[0]
    _, k, v, cu_k = _varlen(kv_lens, 32, 8, 128, BF16, seed=18)
    k_cache, v_cache, block_table, seq_lens = _paged(k, v, cu_k, 64)
    args = (q, k_cache, v_cache, _cu(lens), seq_lens, block_table, max(lens), max(kv_lens))
    opts = {**FLY, "MODE": "split"} if split else FLY
    want = rl_paged_attention_func(*args, kernel_options=opts)
    buf = torch.full((q.shape[0] + 3, 32 * 128), 7.0, dtype=BF16, device=DEVICE)
    assert rl_paged_attention_func(*args, kernel_options=opts, out=buf) is buf
    assert _bits_equal(buf[: q.shape[0]].view_as(want), want)
    assert bool((buf[q.shape[0] :] == 7.0).all())


@pytest.mark.parametrize("heads", HEADS[:2])
def test_batch_and_launch_invariance(heads):
    hq, hkv, d = heads
    q, k, v, cu = _varlen([500], hq, hkv, d, BF16, seed=5)
    alone = _train(q, k, v, cu, 500)
    oq, ok, ov, _ = _varlen([700, 33], hq, hkv, d, BF16, seed=6)
    bq, bk, bv = (torch.cat([o[:700], x, o[700:]]) for o, x in ((oq, q), (ok, k), (ov, v)))
    batched = _train(bq, bk, bv, _cu([700, 500, 33]), 700)
    assert _bits_equal(batched[700:1200], alone)
    for block_m in (64, 128):
        assert _bits_equal(_train(q, k, v, cu, 500, kernel_options={**FLY, "BLOCK_M": block_m}), alone)


@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("window", [-1, 128])
@pytest.mark.parametrize("page", [64, 128])
def test_causal_rollout_matches_training(heads, window, page):
    """Paged prefill, then one token per step next to another decoding sequence (packed decode
    rows), against one training forward."""
    hq, hkv, d = heads
    prompt, total = 400, 440
    q, k, v, cu = _varlen([total], hq, hkv, d, BF16, seed=7)
    training = _train(q, k, v, cu, total, window_left=window)
    oq, ok, ov, _ = _varlen([700], hq, hkv, d, BF16, seed=8)
    k_cache, v_cache, block_table, _ = _paged(torch.cat([k, ok]), torch.cat([v, ov]), _cu([total, 700]), page)
    for t0, t1 in [(0, prompt)] + [(t, t + 1) for t in range(prompt, total)]:
        other = 200 + t0  # the other sequence (700 tokens) stays in range
        step_q = torch.cat([q[t0:t1], oq[other : other + 1]])
        seq_lens = torch.tensor([t1, other + 1], dtype=torch.int32, device=DEVICE)
        out = rl_paged_attention_func(
            step_q, k_cache, v_cache, _cu([t1 - t0, 1]), seq_lens, block_table, t1 - t0, max(t1, other + 1),
            window_left=window, kernel_options=FLY,
        )  # fmt: skip
        assert _bits_equal(out[: t1 - t0], training[t0:t1]), f"tokens [{t0}, {t1})"


@pytest.mark.parametrize("heads", HEADS[:2])
@pytest.mark.parametrize("window", [-1, 128])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_long_rollout_matches_training(heads, window, with_sinks):
    """Sequences longer than SEGMENT_SIZE: the training forward merges fixed 1024-key segments
    in-kernel; the rollout prefills, then decodes through split-KV programs (few sequences), alone
    and next to another long sequence. Every token must match."""
    hq, hkv, d = heads
    prompt, total = 2990, 3000
    q, k, v, cu = _varlen([total], hq, hkv, d, BF16, seed=13)
    sinks = _sinks(hq, 13) if with_sinks else None
    training = _train(q, k, v, cu, total, window_left=window, sinks=sinks)
    oq, ok, ov, _ = _varlen([4000], hq, hkv, d, BF16, seed=14)
    k_cache, v_cache, block_table, _ = _paged(torch.cat([k, ok]), torch.cat([v, ov]), _cu([total, 4000]), 64)
    for t0, t1 in [(0, prompt)] + [(t, t + 1) for t in range(prompt, total)]:
        for with_other in (False, True):
            other = 3000 + t0 - prompt
            step_q = torch.cat([q[t0:t1], oq[other : other + 1]]) if with_other else q[t0:t1]
            lens = [t1, other + 1] if with_other else [t1]
            q_lens = [t1 - t0, 1] if with_other else [t1 - t0]
            out = rl_paged_attention_func(
                step_q, k_cache, v_cache, _cu(q_lens), torch.tensor(lens, dtype=torch.int32, device=DEVICE),
                block_table[: len(lens)], t1 - t0, max(lens), window_left=window, sinks=sinks, kernel_options=FLY,
            )  # fmt: skip
            assert _bits_equal(out[: t1 - t0], training[t0:t1]), f"tokens [{t0}, {t1}) other={with_other}"


@pytest.mark.parametrize("heads", HEADS[:2])
@pytest.mark.parametrize("window", [-1, 128])
def test_bf16_score_scale(heads, window):
    """SCORE_SCALE=bf16 (stock scoring, Q pre-scaled in bf16): close to the reference on normal data,
    other bits than fp32, and its own rollout == training: chunked prefill (also split across
    programs), then decode alone, next to another sequence (packed rows) and split."""
    hq, hkv, d = heads
    opts = {**FLY, "SCORE_SCALE": "bf16"}
    prompt, total = 2950, 3000
    q, k, v, cu = _varlen([total], hq, hkv, d, BF16, seed=27)
    sinks = _sinks(hq, 27)
    training = _train(q, k, v, cu, total, window_left=window, sinks=sinks, kernel_options=opts)
    pos = torch.arange(total, device=DEVICE)
    lo = (pos - window).clamp(min=0) if window >= 0 else pos * 0
    ref = rl_attention_ref(q, k, v, cu, cu, d**-0.5, lo, pos, sinks)
    torch.testing.assert_close(training.float(), ref, atol=2e-2, rtol=2e-2)
    assert not _bits_equal(training, _train(q, k, v, cu, total, window_left=window, sinks=sinks))
    oq, ok, ov, _ = _varlen([3500], hq, hkv, d, BF16, seed=28)
    k_cache, v_cache, block_table, _ = _paged(torch.cat([k, ok]), torch.cat([v, ov]), _cu([total, 3500]), 64)
    steps = [(s, min(s + 1000, prompt), m) for s in range(0, prompt, 1000) for m in ("fused", "split")]
    steps += [(t, t + 1, m) for t in range(prompt, total, 7) for m in ("auto", "split")]
    for t0, t1, mode in steps:
        for with_other in (False, True):
            step_q = torch.cat([q[t0:t1], oq[3000 + t0 % 400 : 3001 + t0 % 400]]) if with_other else q[t0:t1]
            lens = [t1, 3001 + t0 % 400] if with_other else [t1]
            q_lens = [t1 - t0, 1] if with_other else [t1 - t0]
            out = rl_paged_attention_func(
                step_q, k_cache, v_cache, _cu(q_lens), torch.tensor(lens, dtype=torch.int32, device=DEVICE),
                block_table[: len(lens)], t1 - t0, max(lens), window_left=window, sinks=sinks,
                kernel_options={**opts, "MODE": mode},
            )  # fmt: skip
            assert _bits_equal(out[: t1 - t0], training[t0:t1]), (
                f"tokens [{t0}, {t1}) {mode} other={with_other}"
            )


@pytest.mark.parametrize("heads", HEADS[:2])
@pytest.mark.parametrize("masked", [False, True])
def test_exact_lse(heads, masked):
    """LSE=exact: the same output bits as LSE=fast, an LSE within fp32 rounding of the reference's
    (fast: off by the bf16 rounding of the probabilities), over sequences longer than a segment."""
    hq, hkv, d = heads
    lens = [3100, 333, 1]
    q, k, v, cu = _varlen(lens, hq, hkv, d, BF16, seed=30)
    sinks = _sinks(hq, 30)
    lo, hi, mask = _mixed_mask(lens, seed=30)
    if not masked:
        pos = torch.cat([torch.arange(n) for n in lens]).to(DEVICE)
        lo = torch.repeat_interleave(cu[:-1], cu[1:] - cu[:-1])
        hi, mask = lo + pos, None
    runs = {
        name: _train(q, k, v, cu, max(lens), block_mask=mask, sinks=sinks, return_lse=True,
                     kernel_options={**FLY, "LSE": name})
        for name in ("fast", "exact")
    }  # fmt: skip
    assert _bits_equal(runs["fast"][0], runs["exact"][0]), "LSE=exact changed the output"
    qr, kr, vr = (t.double() for t in (q, k, v))
    scores = torch.einsum("thd,shd->hts", qr, kr.repeat_interleave(hq // hkv, dim=1)) * d**-0.5
    keys = torch.arange(q.shape[0], device=DEVICE)
    seen = (keys[None, :] >= lo[:, None]) & (keys[None, :] <= hi[:, None])
    scores = scores.masked_fill(~seen[None], float("-inf"))
    want = torch.logaddexp(torch.logsumexp(scores, dim=-1), sinks.double()[:, None]).T
    errors = {name: (lse.double() - want).abs().max().item() for name, (_, lse) in runs.items()}
    assert errors["exact"] < 2e-5, errors
    assert errors["fast"] > 4 * errors["exact"], errors


def test_bf16_score_scale_is_flydsl_only():
    q, k, v, cu = _varlen([64], 8, 2, 128, BF16, seed=29)
    with pytest.raises(ValueError, match="SCORE_SCALE"):
        _train(q, k, v, cu, 64, kernel_options={"BACKEND": "TRITON", "SCORE_SCALE": "bf16"})
    with pytest.raises(ValueError, match="SCORE_SCALE"):
        _train(q, k, v, cu, 64, kernel_options={**FLY, "SCORE_SCALE": "fp16"})


@pytest.mark.parametrize("heads", HEADS[:2])
def test_segments_leave_short_sequences_unchanged(heads):
    """A batch with a long sequence runs the segmented build; a short sequence in it must keep the
    bits it has alone (one segment, no merge)."""
    hq, hkv, d = heads
    q, k, v, cu = _varlen([700], hq, hkv, d, BF16, seed=15)
    alone = _train(q, k, v, cu, 700)
    oq, ok, ov, _ = _varlen([3000], hq, hkv, d, BF16, seed=16)
    batched = _train(torch.cat([oq, q]), torch.cat([ok, k]), torch.cat([ov, v]), _cu([3000, 700]), 3000)
    assert _bits_equal(batched[3000:], alone)


@pytest.mark.parametrize("heads", HEADS[:2])
@pytest.mark.parametrize("chunk", [None, 37])
def test_masked_rollout_matches_training(heads, chunk):
    """A prompt with a bidirectional image span, prefilled whole or in 37-token chunks, then decode,
    with sinks, through flash_attn_varlen_func on both sides."""
    hq, hkv, d = heads
    prompt, total = 300, 330
    q, k, v, cu = _varlen([total], hq, hkv, d, BF16, seed=9)
    sinks = _sinks(hq, 9)
    lo = torch.zeros(total, dtype=torch.int32, device=DEVICE)
    hi = torch.arange(total, dtype=torch.int32, device=DEVICE)
    hi[40:200] = 199
    training = flash_attn_varlen_func(
        q, k, v, cu, cu, total, total, sink=sinks, block_mask=create_block_mask(lo, hi), kernel_options=FLY
    )
    k_cache, v_cache, block_table, _ = _paged(k, v, cu, 64)
    steps = [(0, prompt)] if chunk is None else [(s, min(s + chunk, prompt)) for s in range(0, prompt, chunk)]
    steps += [(t, t + 1) for t in range(prompt, total)]
    for t0, t1 in steps:
        keys = max(t1, int(hi[t0:t1].max()) + 1)
        out = flash_attn_varlen_func(
            q[t0:t1], k_cache, v_cache, _cu([t1 - t0]), None, t1 - t0, keys, sink=sinks,
            block_mask=create_block_mask(lo[t0:t1], hi[t0:t1]), kernel_options=FLY, block_table=block_table,
            seqused_k=torch.tensor([keys], dtype=torch.int32, device=DEVICE),
        )  # fmt: skip
        assert _bits_equal(out, training[t0:t1]), f"tokens [{t0}, {t1})"


@pytest.mark.parametrize("heads", HEADS[:2])
@pytest.mark.parametrize("masked", [False, True])
def test_backward(heads, masked):
    hq, hkv, d = heads
    lens = [33, 200, 129]
    q, k, v, cu = _varlen(lens, hq, hkv, d, BF16, seed=10)
    lo, hi, mask = _mixed_mask(lens, seed=10)
    sinks = _sinks(hq, 10)
    dout = torch.randn(q.shape[0], hq, d, generator=torch.Generator().manual_seed(11)).to(DEVICE, BF16)
    grads = []
    for _ in range(2):
        qq, kk, vv, ss = (t.clone().requires_grad_() for t in (q, k, v, sinks))
        _train(qq, kk, vv, cu, 200, block_mask=mask if masked else None, sinks=ss).backward(dout)
        grads.append((qq.grad, kk.grad, vv.grad, ss.grad))
    for a, b in zip(*grads):
        assert torch.equal(a, b), "backward is not deterministic"
    qr, kr, vr, sr = (t.float().clone().requires_grad_() for t in (q, k, v, sinks))
    if masked:
        ref = rl_attention_ref(qr, kr, vr, cu, cu, d**-0.5, lo, hi, sr)
    else:
        pos = torch.cat([torch.arange(n) for n in lens]).to(DEVICE)
        base = torch.repeat_interleave(cu[:-1], cu[1:] - cu[:-1])
        ref = rl_attention_ref(qr, kr, vr, cu, cu, d**-0.5, base, base + pos, sr)
    ref.backward(dout.float())
    for name, got, want in zip(("dq", "dk", "dv", "dsink"), grads[0], (qr.grad, kr.grad, vr.grad, sr.grad)):
        torch.testing.assert_close(got.float(), want, atol=5e-2, rtol=5e-2, msg=name)


def test_env_selects_flydsl():
    q, k, v, cu = _varlen([300], 32, 8, 128, BF16, seed=12)
    want = _train(q, k, v, cu, 300)
    saved = envs.PRIMUS_TURBO_RL_ATTN_KERNEL_OPTIONS
    try:
        envs.set_env("PRIMUS_TURBO_RL_ATTN_KERNEL_OPTIONS", "BACKEND=FLYDSL")
        got = rl_flash_attn_varlen_func(q, k, v, cu, cu, 300, 300)
    finally:
        envs.set_env("PRIMUS_TURBO_RL_ATTN_KERNEL_OPTIONS", saved)
    assert _bits_equal(got, want)


def test_rejects_unsupported():
    q, k, v, cu = _varlen([64], 8, 2, 128, torch.float16)
    with pytest.raises(ValueError, match="cannot handle"):
        _train(q, k, v, cu, 64)
    q, k, v, cu = _varlen([64], 8, 2, 256, BF16)
    with pytest.raises(ValueError, match="cannot handle"):
        _train(q, k, v, cu, 64)
    q, k, v, cu = _varlen([64], 8, 2, 128, BF16)
    k_cache, v_cache, block_table, seq_lens = _paged(k, v, cu, 16)
    with pytest.raises(ValueError, match="cannot handle"):
        rl_paged_attention_func(q, k_cache, v_cache, cu, seq_lens, block_table, 64, 64, kernel_options=FLY)


# ----------------------------------------------------------------------------- schedule knobs


def _knob_sets(decode):
    """Schedule-only kernel options; none may change the bits."""
    sets = [{"BLOCK_M": bm, "waves_per_eu": w} for bm in (64, 128) for w in (1, 2)]
    # The 32-row layout (32x32x16 MFMAs) against the 16-row default, and 16-row blocks of 32.
    sets += [{"WAVE_ROWS": 32}, {"WAVE_ROWS": 32, "BLOCK_M": 128}, {"WAVE_ROWS": 16, "BLOCK_M": 32}]
    if decode:
        sets += [{"MODE": "fused"}, {"MODE": "fused", "PACK": "off"}]
        sets += [{"MODE": "split", "SPLIT_PROGRAMS": k, "BLOCK_M": bm} for k in (1, 2, 4) for bm in (64, 128)]
        sets += [{"MODE": "split", "SPLIT_PROGRAMS": 2, "waves_per_eu": 2}]
    else:
        sets += [{"PACK": "on"}, {"PACK": "on", "BLOCK_M": 128}]
        # Unpacked prefill split programs (one query head per workgroup); training ignores MODE.
        sets += [{"MODE": "split", "SPLIT_PROGRAMS": k, "BLOCK_M": bm} for k in (1, 2, 4) for bm in (64, 128)]
        sets += [{"MODE": "split", "WAVE_ROWS": 32}, {"MODE": "split", "WAVE_ROWS": 16, "BLOCK_M": 32}]
    return sets


@pytest.mark.parametrize("heads", HEADS[:2])
def test_masked_prefill_split_matches_training(heads):
    """Masked chunked prefill of several sequences (one longer than three segments, one inside its
    first) split across programs gives the training forward's bits."""
    hq, hkv, d = heads
    lens = [3500, 700, 2100]
    q, k, v, cu = _varlen(lens, hq, hkv, d, BF16, seed=26)
    lo, hi, mask = _mixed_mask(lens, seed=26)
    training = _train(q, k, v, cu, max(lens), block_mask=mask)
    k_cache, v_cache, block_table, seq_lens = _paged(k, v, cu, 64)
    chunk = [(n - 300, n) for n in lens]
    rows = torch.cat([torch.arange(a, b, device=DEVICE) + int(cu[i]) for i, (a, b) in enumerate(chunk)])
    chunk_mask = create_block_mask(lo[rows], hi[rows])
    for opts in ({"MODE": "split"}, {"MODE": "split", "SPLIT_PROGRAMS": 3}, {"MODE": "fused"}):
        out = rl_paged_attention_func(
            q[rows], k_cache, v_cache, _cu([300] * len(lens)), seq_lens, block_table, 300, max(lens),
            block_mask=chunk_mask, kernel_options={**FLY, **opts},
        )  # fmt: skip
        assert _bits_equal(out, training[rows]), f"{opts}"


@pytest.mark.parametrize("heads", HEADS[:2])
def test_schedule_knobs_do_not_change_bits(heads):
    """Every schedule knob combination gives the training forward's bits for decode (3 segments,
    next to another sequence), chunked prefill, and the training forward itself."""
    hq, hkv, d = heads
    total = 3000
    q, k, v, cu = _varlen([total], hq, hkv, d, BF16, seed=17)
    sinks = _sinks(hq, 17)
    training = _train(q, k, v, cu, total, sinks=sinks)
    for opts in _knob_sets(decode=False):
        got = _train(q, k, v, cu, total, sinks=sinks, kernel_options={**FLY, **opts})
        assert _bits_equal(got, training), f"training with {opts}"
    oq, ok, ov, _ = _varlen([2600], hq, hkv, d, BF16, seed=18)
    k_cache, v_cache, block_table, _ = _paged(torch.cat([k, ok]), torch.cat([v, ov]), _cu([total, 2600]), 64)
    for t0, t1, decode in [(2999, 3000, True), (2963, 3000, False)]:
        step_q = torch.cat([q[t0:t1], oq[2599:2600]])
        seq_lens = torch.tensor([t1, 2600], dtype=torch.int32, device=DEVICE)
        for opts in [{}] + _knob_sets(decode):
            out = rl_paged_attention_func(
                step_q, k_cache, v_cache, _cu([t1 - t0, 1]), seq_lens, block_table, t1 - t0, total,
                sinks=sinks, kernel_options={**FLY, **opts},
            )  # fmt: skip
            assert _bits_equal(out[: t1 - t0], training[t0:t1]), f"tokens [{t0}, {t1}) with {opts}"
