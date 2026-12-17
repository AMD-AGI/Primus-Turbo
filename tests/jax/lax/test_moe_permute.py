###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Single-GPU tests of primus_turbo.jax.lax.moe permute_preprocess / permute / unpermute against a numpy /
jnp reference of the kernels' layout: rows grouped by expert (ascending), ascending token order inside a
group, groups at the offsets of the untruncated group sizes, rows >= capacity dropped."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from primus_turbo.jax.lax.moe import permute, permute_preprocess, unpermute

HIDDEN_SIZES = [2048, 2816, 7168]
EXPERTS_TOPK = [(8, 2), (8, 6), (8, 8), (16, 2), (16, 6), (16, 8)]
CAPACITY_KINDS = ["ample", "exact", "tight"]
NUM_TOKENS = 1237  # prime: not a multiple of the 512-token preprocessing tile or the hidden pack


# ----------------------------------------
# Inputs and reference
# ----------------------------------------
def _poison_allocator():
    """Fill free device memory with NaN so unwritten output bytes show up."""
    junk = jnp.full((256 * 2**20,), jnp.nan, jnp.bfloat16).block_until_ready()
    del junk


def _make_topk_idx(rng, num_tokens, num_experts, topk, out_of_range=False):
    """Distinct local experts per token, ~30% of slots -1, some fully unrouted tokens in the middle and an
    unrouted tail (as in a DeepEP receive buffer)."""
    idx = np.argsort(rng.random((num_tokens, num_experts)), axis=1)[:, :topk].astype(np.int32)
    idx[rng.random((num_tokens, topk)) < 0.3] = -1
    idx[rng.choice(num_tokens, size=max(1, num_tokens // 50), replace=False)] = -1
    idx[num_tokens - max(1, num_tokens // 20) :] = -1
    if out_of_range:  # ids outside [0, L) are unrouted too (moe_permute.cu: fill_s_tile_from_topk_idx)
        mask = rng.random((num_tokens, topk)) < 0.05
        idx[mask] = np.where(rng.random(mask.sum()) < 0.5, num_experts, -2)
    return idx


def _ref_layout(topk_idx, num_experts, capacity):
    """(src_token, src_k) of each kept row, group_sizes, overflow, routed-token count."""
    num_tokens, topk = topk_idx.shape
    valid = (topk_idx >= 0) & (topk_idx < num_experts)
    # A repeated expert in one token is one row, weighted by its first slot (multi-hot map).
    for k in range(1, topk):
        for j in range(k):
            valid[:, k] &= ~(valid[:, j] & (topk_idx[:, j] == topk_idx[:, k]))
    t, k = np.nonzero(valid)
    e = topk_idx[t, k].astype(np.int64)
    order = np.lexsort((t, e))  # expert-major, then token
    t, k, e = t[order], k[order], e[order]
    counts = np.bincount(e, minlength=num_experts)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    group_sizes = np.clip(capacity - offsets, 0, counts).astype(np.int32)
    n_kept = min(len(t), capacity)
    num_dispatched = int(valid.any(axis=1).sum())
    return t[:n_kept], k[:n_kept], group_sizes, len(t) > capacity, num_dispatched, len(t)


def _capacity(kind, total, num_tokens, topk):
    if kind == "ample":
        return num_tokens * topk
    if kind == "exact":
        return max(total, 1)
    assert kind == "tight"
    return max(total // 2 + 7, 1)  # cuts inside an expert group


def _ref_permute(tokens, probs, src_token, src_k, capacity):
    n = src_token.shape[0]
    rows = tokens.astype(jnp.float32)[src_token].astype(tokens.dtype)
    permuted = jnp.zeros((capacity, tokens.shape[1]), tokens.dtype).at[:n].set(rows)
    if probs is None:
        return permuted, None
    permuted_probs = (
        jnp.zeros((capacity,), jnp.float32).at[:n].set(probs.astype(jnp.float32)[src_token, src_k])
    )
    return permuted, permuted_probs


def _ref_unpermute(permuted, weights, src_token, num_tokens):
    n = src_token.shape[0]
    y = permuted[:n].astype(jnp.float32)
    if weights is not None:
        y = (y * weights[:n, None]).astype(permuted.dtype).astype(jnp.float32)
    return jax.ops.segment_sum(y, src_token, num_segments=num_tokens).astype(permuted.dtype)


def _inputs(seed, num_tokens, hidden, num_experts, topk, dtype=jnp.bfloat16, out_of_range=False):
    rng = np.random.default_rng(seed)
    topk_idx = _make_topk_idx(rng, num_tokens, num_experts, topk, out_of_range)
    tokens = jnp.asarray(rng.standard_normal((num_tokens, hidden)), dtype)
    probs = jnp.asarray(rng.random((num_tokens, topk)), jnp.float32)
    return topk_idx, tokens, probs


def _bits(x):
    return np.asarray(x).view(np.uint16)


def _assert_close(actual, expected, rtol, atol_scale):
    actual = np.asarray(actual, np.float32)
    expected = np.asarray(expected, np.float32)
    atol = atol_scale * max(float(np.abs(expected).max()), 1e-6)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


# ----------------------------------------
# Forward
# ----------------------------------------
def _check_forward(topk_idx, tokens, probs, num_experts, capacity):
    num_tokens = tokens.shape[0]
    src_token, src_k, ref_gs, ref_overflow, ref_dispatched, _ = _ref_layout(topk_idx, num_experts, capacity)
    n_kept = src_token.shape[0]

    @jax.jit
    def run(topk_idx, tokens, probs):
        row_id_map, group_sizes, overflow = permute_preprocess(topk_idx, num_experts, capacity)
        permuted, permuted_probs = permute(tokens, row_id_map, probs, capacity=capacity)
        out = unpermute(permuted, row_id_map, permuted_probs)
        out_unweighted = unpermute(permuted, row_id_map)
        return row_id_map, group_sizes, overflow, permuted, permuted_probs, out, out_unweighted

    _poison_allocator()
    row_id_map, group_sizes, overflow, permuted, permuted_probs, out, out_unweighted = run(
        jnp.asarray(topk_idx), tokens, probs
    )

    np.testing.assert_array_equal(np.asarray(group_sizes), ref_gs)
    assert bool(overflow) == ref_overflow
    assert int(np.asarray(group_sizes).sum()) == n_kept
    meta = np.asarray(row_id_map)[num_tokens]
    np.testing.assert_array_equal(meta[:3], [num_tokens, ref_dispatched, n_kept])
    np.testing.assert_array_equal(meta[3:], 0)

    # Kept rows: exact copies. Rows past the kept count: exactly zero.
    p_bits = _bits(permuted)
    np.testing.assert_array_equal(p_bits[:n_kept], _bits(tokens)[src_token])
    assert (p_bits[n_kept:] == 0).all(), "permuted rows past sum(group_sizes) not zero"
    pp = np.asarray(permuted_probs)
    np.testing.assert_array_equal(pp[:n_kept], np.asarray(probs)[src_token, src_k])
    assert (pp[n_kept:] == 0).all(), "permuted_probs past sum(group_sizes) not zero"

    # Unpermute: tokens with no kept row are exactly zero; others match the reference.
    ref_out = _ref_unpermute(permuted, permuted_probs, jnp.asarray(src_token), num_tokens)
    ref_out_unweighted = _ref_unpermute(permuted, None, jnp.asarray(src_token), num_tokens)
    no_row = np.ones(num_tokens, bool)
    no_row[src_token] = False
    assert (_bits(out)[no_row] == 0).all(), "unpermute rows of tokens without kept rows not zero"
    assert (_bits(out_unweighted)[no_row] == 0).all()
    _assert_close(out, ref_out, rtol=1e-2, atol_scale=1e-2)
    _assert_close(out_unweighted, ref_out_unweighted, rtol=1e-2, atol_scale=1e-2)
    return row_id_map


@pytest.mark.parametrize("hidden", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts,topk", EXPERTS_TOPK)
@pytest.mark.parametrize("cap_kind", CAPACITY_KINDS)
def test_permute_forward(hidden, num_experts, topk, cap_kind):
    topk_idx, tokens, probs = _inputs(hidden + 31 * num_experts + topk, NUM_TOKENS, hidden, num_experts, topk)
    total = _ref_layout(topk_idx, num_experts, 1 << 30)[-1]
    capacity = _capacity(cap_kind, total, NUM_TOKENS, topk)
    _check_forward(topk_idx, tokens, probs, num_experts, capacity)


@pytest.mark.parametrize("num_experts,topk", [(1, 1), (4, 2)])
def test_permute_forward_small_experts(num_experts, topk):
    """L == 1 with K == 1 takes unpermute_kernel_e1 (moe_permute.cu: unpermute_impl)."""
    topk_idx, tokens, probs = _inputs(5, NUM_TOKENS, 2048, num_experts, topk)
    total = _ref_layout(topk_idx, num_experts, 1 << 30)[-1]
    for kind in ("ample", "tight"):
        _check_forward(topk_idx, tokens, probs, num_experts, _capacity(kind, total, NUM_TOKENS, topk))


def test_permute_out_of_range_ids_and_fp16():
    topk_idx, tokens, probs = _inputs(7, NUM_TOKENS, 2816, 16, 6, dtype=jnp.float16, out_of_range=True)
    total = _ref_layout(topk_idx, 16, 1 << 30)[-1]
    _check_forward(topk_idx, tokens, probs, 16, _capacity("tight", total, NUM_TOKENS, 6))


def test_permute_multi_tile_preprocessing():
    """More 512-token tiles than CUs: the preprocessing kernel spills to row_id_map and walks several tiles
    per block (moe_permute.cu: single_tile == false)."""
    num_tokens, num_experts, topk = 300007, 16, 4
    topk_idx, tokens, probs = _inputs(11, num_tokens, 64, num_experts, topk)
    total = _ref_layout(topk_idx, num_experts, 1 << 30)[-1]
    for kind in ("exact", "tight"):
        _check_forward(topk_idx, tokens, probs, num_experts, _capacity(kind, total, num_tokens, topk))


def test_row_id_map_fully_defined():
    """Two calls over NaN-filled memory give bit-identical outputs (no stale bytes anywhere)."""
    topk_idx, tokens, probs = _inputs(3, NUM_TOKENS, 2048, 16, 6)
    total = _ref_layout(topk_idx, 16, 1 << 30)[-1]
    capacity = _capacity("tight", total, NUM_TOKENS, 6)

    @jax.jit
    def run(topk_idx, tokens, probs):
        row_id_map, group_sizes, overflow = permute_preprocess(topk_idx, 16, capacity)
        permuted, permuted_probs = permute(tokens, row_id_map, probs, capacity=capacity)
        return row_id_map, group_sizes, overflow, permuted, permuted_probs

    results = []
    for fill in (jnp.nan, 0.0):
        junk = jnp.full((256 * 2**20,), fill, jnp.bfloat16).block_until_ready()
        del junk
        results.append([np.asarray(r) for r in run(jnp.asarray(topk_idx), tokens, probs)])
    for a, b in zip(*results):
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))


# ----------------------------------------
# Round trip
# ----------------------------------------
@pytest.mark.parametrize("hidden", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts,topk", [(8, 2), (16, 8)])
def test_round_trip(hidden, num_experts, topk):
    """unpermute(permute(x), w) with weights normalized over each token's routed slots returns x for routed
    tokens (ample capacity) and zero for unrouted ones."""
    topk_idx, tokens, _ = _inputs(hidden + topk, NUM_TOKENS, hidden, num_experts, topk)
    valid = topk_idx >= 0
    w = np.where(valid, np.random.default_rng(0).random(topk_idx.shape) + 0.1, 0.0)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
    capacity = NUM_TOKENS * topk

    @jax.jit
    def run(topk_idx, tokens, probs):
        row_id_map, _, overflow = permute_preprocess(topk_idx, num_experts, capacity)
        permuted, permuted_probs = permute(tokens, row_id_map, probs, capacity=capacity)
        return unpermute(permuted, row_id_map, permuted_probs), overflow

    _poison_allocator()
    out, overflow = run(jnp.asarray(topk_idx), tokens, jnp.asarray(w, jnp.float32))
    assert not bool(overflow)
    routed = valid.any(axis=1)
    out = np.asarray(out, np.float32)
    x = np.asarray(tokens, np.float32)
    # Each weighted row is rounded to bf16 before the f32 sum.
    np.testing.assert_allclose(out[routed], x[routed], rtol=2e-2, atol=2e-2)
    assert (out[~routed] == 0).all()


# ----------------------------------------
# Gradients
# ----------------------------------------
@pytest.mark.parametrize("hidden", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts,topk", [(8, 2), (16, 6), (16, 8)])
@pytest.mark.parametrize("cap_kind", ["ample", "tight"])
def test_gradients(hidden, num_experts, topk, cap_kind):
    topk_idx, tokens, probs = _inputs(hidden * 3 + topk, NUM_TOKENS, hidden, num_experts, topk)
    total = _ref_layout(topk_idx, num_experts, 1 << 30)[-1]
    capacity = _capacity(cap_kind, total, NUM_TOKENS, topk)
    src_token, src_k, *_ = _ref_layout(topk_idx, num_experts, capacity)
    src_token, src_k = jnp.asarray(src_token), jnp.asarray(src_k)
    rng = np.random.default_rng(1)
    scale = jnp.asarray(rng.standard_normal((capacity, hidden)), jnp.bfloat16)  # stands in for the GEMM
    g = jnp.asarray(rng.standard_normal((NUM_TOKENS, hidden)), jnp.bfloat16)
    topk_idx = jnp.asarray(topk_idx)

    def loss(tokens, probs):
        row_id_map, _, _ = permute_preprocess(topk_idx, num_experts, capacity)
        permuted, permuted_probs = permute(tokens, row_id_map, probs, capacity=capacity)
        out = unpermute(permuted * scale, row_id_map, permuted_probs)
        return jnp.sum(out.astype(jnp.float32) * g.astype(jnp.float32))

    def loss_ref(tokens, probs):
        permuted, permuted_probs = _ref_permute(tokens, probs, src_token, src_k, capacity)
        out = _ref_unpermute(permuted * scale, permuted_probs, src_token, NUM_TOKENS)
        return jnp.sum(out.astype(jnp.float32) * g.astype(jnp.float32))

    _poison_allocator()
    d_tokens, d_probs = jax.jit(jax.grad(loss, argnums=(0, 1)))(tokens, probs)
    d_tokens_ref, d_probs_ref = jax.jit(jax.grad(loss_ref, argnums=(0, 1)))(tokens, probs)

    assert d_tokens.dtype == tokens.dtype and d_probs.dtype == jnp.float32
    _assert_close(d_tokens, d_tokens_ref, rtol=2e-2, atol_scale=1e-2)
    _assert_close(d_probs, d_probs_ref, rtol=2e-2, atol_scale=1e-2)
    # Slots with no kept row get exactly zero gradient.
    kept = np.zeros(topk_idx.shape, bool)
    kept[np.asarray(src_token), np.asarray(src_k)] = True
    assert (np.asarray(d_probs)[~kept] == 0).all()
    no_row = np.ones(NUM_TOKENS, bool)
    no_row[np.asarray(src_token)] = False
    assert (_bits(d_tokens)[no_row] == 0).all()


@pytest.mark.parametrize("cap_kind", ["ample", "tight"])
def test_gradients_unweighted(cap_kind):
    """permute without probs and unpermute without weights: grads w.r.t. tokens and the permuted rows."""
    num_experts, topk, hidden = 16, 6, 2816
    topk_idx, tokens, _ = _inputs(17, NUM_TOKENS, hidden, num_experts, topk)
    total = _ref_layout(topk_idx, num_experts, 1 << 30)[-1]
    capacity = _capacity(cap_kind, total, NUM_TOKENS, topk)
    src_token, src_k, *_ = _ref_layout(topk_idx, num_experts, capacity)
    src_token, src_k = jnp.asarray(src_token), jnp.asarray(src_k)
    rng = np.random.default_rng(2)
    scale = jnp.asarray(rng.standard_normal((capacity, hidden)), jnp.bfloat16)
    g = jnp.asarray(rng.standard_normal((NUM_TOKENS, hidden)), jnp.bfloat16)
    topk_idx = jnp.asarray(topk_idx)

    def loss(tokens, scale):
        row_id_map, _, _ = permute_preprocess(topk_idx, num_experts, capacity)
        permuted, permuted_probs = permute(tokens, row_id_map, capacity=capacity)
        assert permuted_probs is None
        out = unpermute(permuted * scale, row_id_map, num_tokens=NUM_TOKENS)
        return jnp.sum(out.astype(jnp.float32) * g.astype(jnp.float32))

    def loss_ref(tokens, scale):
        permuted, _ = _ref_permute(tokens, None, src_token, src_k, capacity)
        out = _ref_unpermute(permuted * scale, None, src_token, NUM_TOKENS)
        return jnp.sum(out.astype(jnp.float32) * g.astype(jnp.float32))

    _poison_allocator()
    grads = jax.jit(jax.grad(loss, argnums=(0, 1)))(tokens, scale)
    grads_ref = jax.jit(jax.grad(loss_ref, argnums=(0, 1)))(tokens, scale)
    for a, b in zip(grads, grads_ref):
        _assert_close(a, b, rtol=2e-2, atol_scale=1e-2)
    # d(scale) rows past the kept count: the kernel's gather writes zeros there.
    n_kept = src_token.shape[0]
    assert (_bits(grads[1])[n_kept:] == 0).all()


def test_unpermute_ignores_non_finite_tail():
    """Weighted unpermute never reads rows past sum(group_sizes); NaN there leaves outputs and gradients
    finite and the tail gradients exactly zero."""
    num_experts, topk, hidden = 8, 2, 2048
    topk_idx, tokens, probs = _inputs(23, NUM_TOKENS, hidden, num_experts, topk)
    capacity = NUM_TOKENS * topk
    n_kept = _ref_layout(topk_idx, num_experts, capacity)[0].shape[0]
    assert n_kept < capacity
    topk_idx = jnp.asarray(topk_idx)

    def loss(y, w):
        row_id_map, _, _ = permute_preprocess(topk_idx, num_experts, capacity)
        out = unpermute(y, row_id_map, w)
        return jnp.sum(out.astype(jnp.float32)), out

    rng = np.random.default_rng(4)
    y = np.asarray(rng.standard_normal((capacity, hidden)), np.float32)
    y[n_kept:] = np.nan
    w = np.asarray(rng.random(capacity), np.float32)
    w[n_kept:] = np.nan
    (d_y, d_w), out = jax.jit(jax.grad(loss, argnums=(0, 1), has_aux=True))(
        jnp.asarray(y, jnp.bfloat16), jnp.asarray(w)
    )
    assert np.isfinite(np.asarray(out, np.float32)).all()
    assert np.isfinite(np.asarray(d_y, np.float32)).all() and np.isfinite(np.asarray(d_w)).all()
    assert (_bits(d_y)[n_kept:] == 0).all() and (np.asarray(d_w)[n_kept:] == 0).all()


@partial(jax.jit, static_argnums=(1, 2))
def _preprocess_only(topk_idx, num_experts, capacity):
    return permute_preprocess(topk_idx, num_experts, capacity)


def test_overflow_flag_boundary():
    """overflow is set exactly when the routed pair count exceeds capacity."""
    topk_idx, _, _ = _inputs(29, NUM_TOKENS, 2048, 16, 8)
    total = _ref_layout(topk_idx, 16, 1 << 30)[-1]
    for capacity, expected in ((total, False), (total + 1, False), (total - 1, True), (1, True)):
        _, group_sizes, overflow = _preprocess_only(jnp.asarray(topk_idx), 16, capacity)
        assert bool(overflow) == expected, capacity
        np.testing.assert_array_equal(np.asarray(group_sizes), _ref_layout(topk_idx, 16, capacity)[2])
