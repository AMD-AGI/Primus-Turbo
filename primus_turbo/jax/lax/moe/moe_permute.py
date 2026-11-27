###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Expert-sorted permute / unpermute of MoE tokens on one device (HIP kernels, XLA FFI).

Typical use after a DeepEP dispatch (``recv_topk_idx`` holds local expert ids, ``-1`` elsewhere)::

    row_id_map, group_sizes, overflow = permute_preprocess(recv_topk_idx, num_local_experts, capacity)
    x_sorted, w_sorted = permute(recv_x, row_id_map, recv_topk_weights, capacity=capacity)
    y_sorted = grouped_gemm(x_sorted, w, group_sizes)
    y = unpermute(y_sorted, row_id_map, w_sorted)  # sum_k weight_k * y_k per token

Layout (from ``permute_preprocessing_kernel`` in csrc/kernels/moe_permute/moe_permute.cu):

- One permuted row per (token ``t``, top-k slot ``k``) with ``0 <= topk_idx[t, k] < L``; other ids are
  unrouted. A token listing the same expert twice gets one row (the kernel builds a multi-hot map), whose
  weight is that of the first such slot.
- Rows are grouped by expert in ascending expert order; inside a group, rows are in ascending token order.
- Groups are placed at the offsets of the *untruncated* group sizes; pairs whose row would be ``>= capacity``
  are dropped and ``overflow`` is set. So the kept rows are the first ``capacity`` rows of the full
  expert-major layout: experts are filled in order, the expert crossing ``capacity`` keeps its lowest token
  indices, later experts keep nothing. ``group_sizes[e] = clip(capacity - offset[e], 0, count[e])``.
- ``permute`` writes rows ``[0, sum(group_sizes))`` and zeroes rows ``[sum(group_sizes), capacity)`` of
  both outputs. ``unpermute`` writes every token row (zero for tokens with no kept row).

``capacity`` given to ``permute`` and the number of rows given to ``unpermute`` must equal the
``capacity`` given to ``permute_preprocess`` for the same ``row_id_map`` (the kernels address rows up to
it without bounds checks). Shapes are static; use inside ``jax.jit`` / ``shard_map`` on one device's
data. ``row_id_map`` and ``group_sizes`` are integer outputs and carry no gradient.
"""

from functools import partial
from typing import Optional, Tuple

import jax
import jax.numpy as jnp

from primus_turbo.jax.primitive.moe.moe_permute import (
    META_KEPT_ROWS,
    moe_permute_p,
    moe_permute_preprocess_p,
    moe_unpermute_p,
)

__all__ = ["permute_preprocess", "permute", "unpermute"]


def _empty_f32():
    return jnp.zeros((0,), jnp.float32)


def _num_tokens(row_id_map) -> int:
    return int(row_id_map.shape[0]) - 1


def _kept_rows_mask(row_id_map, num_rows: int):
    """[num_rows] bool: True for the rows permute writes (row < sum(group_sizes))."""
    kept = row_id_map[_num_tokens(row_id_map), META_KEPT_ROWS]
    return jnp.arange(num_rows, dtype=jnp.int32) < kept


def _check_tokens(x, name: str):
    if x.ndim != 2 or x.dtype not in (jnp.bfloat16, jnp.float16):
        raise ValueError(f"{name} must be a bfloat16/float16 2D array, got {x.dtype}{tuple(x.shape)}")
    if x.shape[1] % 8 != 0:
        raise ValueError(f"{name}.shape[1] must be a multiple of 8, got {x.shape[1]}")


# ----------------------------------------
# Preprocess
# ----------------------------------------
def permute_preprocess(
    topk_idx: jax.Array, num_local_experts: int, capacity: int
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Build the permutation of ``topk_idx`` ([R, K] local expert ids, other values unrouted).

    Returns:
        row_id_map: int32 [R + 1, 2 * num_local_experts + 1], opaque; pass to ``permute`` / ``unpermute``.
        group_sizes: int32 [num_local_experts], kept rows per expert (sum <= capacity).
        overflow: bool scalar, True if any routed (token, expert) pair was dropped for capacity.
    """
    if topk_idx.ndim != 2:
        raise ValueError(f"topk_idx must be 2D [num_tokens, num_topk], got {tuple(topk_idx.shape)}")
    if topk_idx.shape[0] < 1 or topk_idx.shape[1] < 1:
        raise ValueError(f"topk_idx must be non-empty, got {tuple(topk_idx.shape)}")
    if not 1 <= int(num_local_experts) < 512:
        raise ValueError(f"num_local_experts must be in [1, 511], got {num_local_experts}")
    if not 1 <= int(capacity) < 2**31:
        raise ValueError(f"capacity must be in [1, 2^31), got {capacity}")
    row_id_map, group_sizes, overflow, _ = moe_permute_preprocess_p.bind(
        topk_idx.astype(jnp.int32), num_local_experts=int(num_local_experts), capacity=int(capacity)
    )
    return row_id_map, group_sizes, overflow


# ----------------------------------------
# Permute
# ----------------------------------------
def _permute_impl(tokens, probs, row_id_map, capacity):
    return moe_permute_p.bind(tokens, probs, row_id_map, capacity=capacity)


def _unpermute_impl(permuted, permuted_probs, row_id_map, num_topk):
    return moe_unpermute_p.bind(
        permuted, permuted_probs, row_id_map, num_tokens=_num_tokens(row_id_map), num_topk=num_topk
    )


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _permute(tokens, row_id_map, capacity):
    return _permute_impl(tokens, _empty_f32(), row_id_map, capacity)[0]


def _permute_fwd(tokens, row_id_map, capacity):
    return _permute_impl(tokens, _empty_f32(), row_id_map, capacity)[0], row_id_map


def _permute_bwd(capacity, row_id_map, g):
    # Transpose of a row gather: sum the cotangent rows of each token (unweighted).
    d_tokens, _ = _unpermute_impl(g, _empty_f32(), row_id_map, 0)
    return d_tokens, None


_permute.defvjp(_permute_fwd, _permute_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _permute_with_probs(tokens, probs, row_id_map, capacity, num_topk):
    del num_topk
    return tuple(_permute_impl(tokens, probs, row_id_map, capacity))


def _permute_with_probs_fwd(tokens, probs, row_id_map, capacity, num_topk):
    del num_topk
    return tuple(_permute_impl(tokens, probs, row_id_map, capacity)), row_id_map


def _permute_with_probs_bwd(capacity, num_topk, row_id_map, cts):
    g, g_probs = cts
    # d_probs[t, k] = g_probs[row of (t, k)], 0 where (t, k) has no kept row.
    d_tokens, d_probs = _unpermute_impl(g, g_probs.astype(jnp.float32), row_id_map, num_topk)
    return d_tokens, d_probs, None


_permute_with_probs.defvjp(_permute_with_probs_fwd, _permute_with_probs_bwd)


def permute(
    tokens: jax.Array,
    row_id_map: jax.Array,
    probs: Optional[jax.Array] = None,
    capacity: Optional[int] = None,
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """Gather ``tokens`` [R, H] (bf16/fp16) into expert-sorted rows.

    Args:
        probs: optional [R, K] routing weights aligned with ``topk_idx``; gathered (as float32) per row.
        capacity: number of output rows M; must equal ``permute_preprocess``'s ``capacity``.

    Returns:
        permuted [M, H] (rows past ``sum(group_sizes)`` are zero) and permuted_probs float32 [M]
        (zero past ``sum(group_sizes)``), or None without ``probs``.
    """
    if capacity is None:
        raise ValueError("permute: capacity (the permute_preprocess capacity) is required")
    _check_tokens(tokens, "tokens")
    if tokens.shape[0] != _num_tokens(row_id_map):
        raise ValueError(
            f"tokens has {tokens.shape[0]} rows, row_id_map was built for {_num_tokens(row_id_map)} tokens"
        )
    capacity = int(capacity)
    if probs is None:
        return _permute(tokens, row_id_map, capacity), None
    if probs.ndim != 2 or probs.shape[0] != tokens.shape[0]:
        raise ValueError(f"probs must be [num_tokens, num_topk], got {tuple(probs.shape)}")
    permuted, permuted_probs = _permute_with_probs(
        tokens, probs.astype(jnp.float32), row_id_map, capacity, int(probs.shape[1])
    )
    return permuted, permuted_probs


# ----------------------------------------
# Unpermute
# ----------------------------------------
@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _unpermute(permuted, row_id_map, capacity):
    del capacity
    return _unpermute_impl(permuted, _empty_f32(), row_id_map, 0)[0]


def _unpermute_fwd(permuted, row_id_map, capacity):
    del capacity
    return _unpermute_impl(permuted, _empty_f32(), row_id_map, 0)[0], row_id_map


def _unpermute_bwd(capacity, row_id_map, g):
    # Transpose of the per-token row sum: gather the token cotangent to each kept row (tail rows zero).
    d_permuted, _ = _permute_impl(g, _empty_f32(), row_id_map, capacity)
    return d_permuted, None


_unpermute.defvjp(_unpermute_fwd, _unpermute_bwd)


def _weight_rows(permuted, weights):
    return (permuted.astype(jnp.float32) * weights[:, None]).astype(permuted.dtype)


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _unpermute_weighted(permuted, weights, row_id_map, capacity):
    del capacity
    return _unpermute_impl(_weight_rows(permuted, weights), _empty_f32(), row_id_map, 0)[0]


def _unpermute_weighted_fwd(permuted, weights, row_id_map, capacity):
    del capacity
    out = _unpermute_impl(_weight_rows(permuted, weights), _empty_f32(), row_id_map, 0)[0]
    return out, (permuted, weights, row_id_map)


def _unpermute_weighted_bwd(capacity, res, g):
    permuted, weights, row_id_map = res
    g_rows, _ = _permute_impl(g, _empty_f32(), row_id_map, capacity)  # [M, H], tail rows zero
    g_rows = g_rows.astype(jnp.float32)
    # Rows the kernel never reads get exactly zero gradient, even if permuted / weights hold
    # non-finite values there (e.g. an unwritten grouped-GEMM tail).
    kept = _kept_rows_mask(row_id_map, permuted.shape[0])
    d_permuted = jnp.where(kept[:, None], g_rows * weights[:, None], 0.0).astype(permuted.dtype)
    d_weights = jnp.where(kept, jnp.sum(g_rows * permuted.astype(jnp.float32), axis=-1), 0.0)
    return d_permuted, d_weights, None


_unpermute_weighted.defvjp(_unpermute_weighted_fwd, _unpermute_weighted_bwd)


def unpermute(
    permuted: jax.Array,
    row_id_map: jax.Array,
    permuted_probs: Optional[jax.Array] = None,
    num_tokens: Optional[int] = None,
) -> jax.Array:
    """Per-token sum of its kept rows: ``out[t] = sum_rows w[row] * permuted[row]`` -> [R, H].

    ``permuted`` [M, H] bf16/fp16 with M the preprocessing capacity; ``permuted_probs`` optional [M] weights
    (``w = 1`` without). The weighting ``w * permuted`` is an XLA elementwise op rounded to the input dtype;
    the kernel then accumulates each token's rows in float32 and rounds once. Rows past ``sum(group_sizes)``
    are never read. Tokens with no kept row come back as zeros.
    """
    _check_tokens(permuted, "permuted")
    if num_tokens is not None and int(num_tokens) != _num_tokens(row_id_map):
        raise ValueError(f"num_tokens={num_tokens} but row_id_map was built for {_num_tokens(row_id_map)}")
    capacity = int(permuted.shape[0])
    if permuted_probs is None:
        return _unpermute(permuted, row_id_map, capacity)
    if permuted_probs.shape != (capacity,):
        raise ValueError(f"permuted_probs must be [{capacity}], got {tuple(permuted_probs.shape)}")
    return _unpermute_weighted(permuted, permuted_probs.astype(jnp.float32), row_id_map, capacity)
