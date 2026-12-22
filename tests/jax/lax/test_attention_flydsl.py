###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""flash_attn_varlen_flydsl (JAX, FlyDSL THD kernels) against a float32 reference: output and dq/dk/dv."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from primus_turbo.jax.core.utils import get_device_compute_capability
from primus_turbo.jax.lax import attention_flydsl as A

pytestmark = pytest.mark.skipif(
    get_device_compute_capability() != (9, 5), reason="FlyDSL varlen attention kernels are gfx950-only"
)


def _segments(kind, rows, seq, rng):
    """Per-row segment lengths (the last entry may be padding, which is a segment of its own)."""
    out = []
    for r in range(rows):
        if kind == "single":
            lens = [seq]
        elif kind == "equal":
            lens = [seq // 8] * 8
        elif kind == "tiny":
            lens = [1, 2, 3, 1, 127, 128, 129, 1]
            lens.append(seq - sum(lens))
        else:  # ragged, MaxText-like: 2..20 documents and a padding tail
            n = int(rng.integers(2, 21))
            cuts = np.sort(rng.choice(np.arange(1, seq - 64), n - 1, replace=False))
            lens = np.diff(np.concatenate([[0], cuts, [seq - int(rng.integers(0, 64))]])).tolist()
            if sum(lens) < seq:
                lens.append(seq - sum(lens))
        out.append([int(x) for x in lens if x > 0])
    return out


def _segment_ids(rows_lens, seq):
    """MaxText-style ids: 1..n per row, padding (the tail beyond the documents) keeps its own id."""
    ids = np.zeros((len(rows_lens), seq), np.int32)
    for r, lens in enumerate(rows_lens):
        pos = 0
        for i, n in enumerate(lens):
            ids[r, pos : pos + n] = i + 1
            pos += n
    return jnp.asarray(ids)


def _reference(q, k, v, do, seg_flat, scale):
    """float32 attention with a same-segment causal mask; returns out, dq, dk, dv."""
    hq, hkv = q.shape[1], k.shape[1]

    def attn(q, k, v):
        kf = jnp.repeat(k, hq // hkv, axis=1)
        vf = jnp.repeat(v, hq // hkv, axis=1)
        t = q.shape[0]
        pos = jnp.arange(t)
        mask = (seg_flat[:, None] == seg_flat[None, :]) & (pos[:, None] >= pos[None, :])

        def head(qh, kh, vh):
            s = (qh @ kh.T) * scale
            s = jnp.where(mask, s, -jnp.inf)
            return jax.nn.softmax(s, axis=-1) @ vh

        return jax.vmap(head, in_axes=(1, 1, 1), out_axes=1)(q, kf, vf)

    f32 = lambda x: x.astype(jnp.float32)
    out, vjp = jax.vjp(attn, f32(q), f32(k), f32(v))
    return (out,) + vjp(f32(do))


def _rel(x, ref):
    x, ref = np.asarray(x, np.float32), np.asarray(ref, np.float32)
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def _run(rows, seq, hq, hkv, d, kind, scale, slots_extra=4, seed=0):
    rng = np.random.default_rng(seed)
    lens = _segments(kind, rows, seq, rng)
    seg = _segment_ids(lens, seq)
    n_slots = sum(len(x) for x in lens) + slots_extra
    cu = A.segment_ids_to_cu_seqlens(seg, n_slots)
    expected = np.concatenate([[0], np.cumsum([n for row in lens for n in row])])
    np.testing.assert_array_equal(np.asarray(cu)[: len(expected)], expected)
    assert np.all(np.asarray(cu)[len(expected) :] == rows * seq)

    t = rows * seq
    key = jax.random.split(jax.random.PRNGKey(seed), 4)
    q = jax.random.normal(key[0], (t, hq, d), jnp.float32)
    if scale is not None:
        # A caller that bakes scale=1.0 pre-scales the query (MaxText: TE scale_factor=1.0 on q * head_dim**-0.5).
        q = q / math.sqrt(d)
    q = q.astype(jnp.bfloat16)
    k = jax.random.normal(key[1], (t, hkv, d), jnp.bfloat16)
    v = jax.random.normal(key[2], (t, hkv, d), jnp.bfloat16)
    do = jax.random.normal(key[3], (t, hq, d), jnp.bfloat16)
    sc = 1.0 / math.sqrt(d) if scale is None else scale

    fn = jax.jit(lambda q, k, v, cu: A.flash_attn_varlen_flydsl(q, k, v, cu, seq, scale))
    out, vjp = jax.vjp(lambda q, k, v: fn(q, k, v, cu), q, k, v)
    dq, dk, dv = vjp(do)
    # segment index per token, from the same cu (slot order = token order)
    seg_flat = jnp.searchsorted(cu[1:], jnp.arange(t), side="right")
    ref = _reference(q, k, v, do, seg_flat, sc)
    return {name: _rel(x, r) for name, x, r in zip(("out", "dq", "dk", "dv"), (out, dq, dk, dv), ref)}


@pytest.mark.parametrize("hq,hkv,d", [(32, 8, 128), (32, 4, 128), (16, 16, 128), (16, 4, 64), (64, 8, 128)])
@pytest.mark.parametrize("kind", ["ragged", "equal", "single", "tiny"])
@pytest.mark.parametrize("scale", [None, 1.0])
def test_varlen_matches_reference(hq, hkv, d, kind, scale):
    err = _run(2, 2048, hq, hkv, d, kind, scale)
    for name, e in err.items():
        assert e < 1e-2, f"{name} relative error {e:.4f}"


def _clear_bwd_caches():
    # the backward plan reads its env settings once per shape
    A._bwd_plan.cache_clear()
    for f in (A._dkdv_kernel, A._dkdv_items_kernel, A._dqred_kernel, A._odo_kernel):
        f.cache_clear()


def test_band_groups(monkeypatch):
    """A workspace budget smaller than the band axis walks the bands in groups (fp32 carry between them)."""
    import primus_turbo.common.envs as envs

    monkeypatch.setitem(envs._cache, "PRIMUS_FLYDSL_ATTN_WSQ_BUDGET_GB", 0.5)
    _clear_bwd_caches()
    plan = A._bwd_plan(2 * 4096, 2 * 20 + 4, 4096, 32, 8, 128, 1.0)
    assert plan["band_span"] and plan["n_groups"] > 1, plan
    err = _run(2, 4096, 32, 8, 128, "ragged", 1.0, seed=3)
    _clear_bwd_caches()
    for name, e in err.items():
        assert e < 1e-2, f"{name} relative error {e:.4f}"


def test_fp32_workspaces(monkeypatch):
    """fp32 dQ partials and dK/dV slots round each gradient once: no worse than bf16 ones, and dK/dV clearly closer."""
    import primus_turbo.common.envs as envs

    err = {}
    for f32 in (False, True):
        monkeypatch.setitem(envs._cache, "PRIMUS_FLYDSL_ATTN_DQ_F32", f32)
        monkeypatch.setitem(envs._cache, "PRIMUS_FLYDSL_ATTN_DKV_F32", f32)
        _clear_bwd_caches()
        err[f32] = _run(2, 4096, 32, 8, 128, "ragged", 1.0, seed=5)
    _clear_bwd_caches()
    assert err[True]["out"] == err[False]["out"]
    assert err[True]["dq"] <= err[False]["dq"], err
    for name in ("dk", "dv"):  # q_split > 1 here, so dK/dV have slots to sum
        assert err[True][name] < 0.95 * err[False][name], (name, err)


def test_work_list_limits():
    """The int32 work-list encodings bound segments / q blocks / kv tiles; past them the dense grids run."""
    from primus_turbo.flydsl.attention import flash_attn_bwd as B
    from primus_turbo.flydsl.attention import flash_attn_fwd as F

    assert A._fwd_items_fit(F.ITEM_SEG_LIMIT, 8192, 32, 128)
    assert not A._fwd_items_fit(F.ITEM_SEG_LIMIT + 1, 8192, 32, 128)
    assert A._fwd_items_fit(8, 64 * F.ITEM_QBLOCK_LIMIT, 32, 64)  # d64: BLOCK_M 64
    assert not A._fwd_items_fit(8, 64 * F.ITEM_QBLOCK_LIMIT + 1, 32, 64)
    assert not A._fwd_items_fit(8, 8192, F.ITEM_HEAD_LIMIT + 1, 128)
    plan = dict(B=B, band_span=0, n_bands=1 << B._ITEM_TILE_BITS, q_split=1 << B._ITEM_SPLIT_BITS)
    assert A._bwd_items_fit(plan, B._ITEM_SEG_LIMIT)
    assert not A._bwd_items_fit(plan, B._ITEM_SEG_LIMIT + 1)
    assert not A._bwd_items_fit(dict(plan, n_bands=plan["n_bands"] + 1), 8)
    # kv tiles count per band group
    assert A._bwd_items_fit(dict(plan, n_bands=plan["n_bands"] + 1, band_span=64), 8)
    assert not A._bwd_items_fit(dict(plan, q_split=2 * plan["q_split"]), 8)


def test_many_segment_slots():
    """More segment slots than the forward work list encodes: the forward takes the dense grid, same results."""
    from primus_turbo.flydsl.attention import flash_attn_fwd as F

    extra = F.ITEM_SEG_LIMIT + 8
    assert not A._fwd_items_fit(extra, 2048, 32, 128)
    err = _run(2, 2048, 32, 8, 128, "ragged", 1.0, slots_extra=extra, seed=7)
    for name, e in err.items():
        assert e < 1e-2, f"{name} relative error {e:.4f}"


def test_needs_compile_only(monkeypatch):
    """Older FlyDSL (no flyc.compile(..., compile_only=True)) would launch on the compile stand-ins: declined."""
    monkeypatch.setattr(A, "flydsl_compile_only_supported", lambda: False)
    reason = A.unsupported_reason((8, 32, 128), (8, 8, 128), jnp.bfloat16)
    assert reason is not None and "0.5.1" in reason


def test_unsupported():
    assert A.unsupported_reason((8, 40, 128), (8, 8, 128), jnp.bfloat16) is not None  # GQA group 5
    assert A.unsupported_reason((8, 8, 256), (8, 8, 256), jnp.bfloat16) is not None
    assert A.unsupported_reason((8, 8, 128), (8, 8, 128), jnp.float16) is not None
    assert A.unsupported_reason((8, 32, 128), (8, 8, 128), jnp.bfloat16) is None
