###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primitives for the HIP MoE permute / unpermute kernels (csrc/jax/moe_permute/moe_permute.cpp).

``row_id_map`` is int32 ``[R + 1, 2L + 1]``: rows ``[0, R)`` are the kernels' per-token layout, row ``R``
holds metadata (number of token rows, routed-token count, kept-row count). Treat it as opaque.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import xla

from primus_turbo.jax.primitive import ABSTRACT_EVAL_TABLE, IMPL_TABLE, LOWERING_TABLE

# Indices into the metadata row row_id_map[R].
META_NUM_ROWS = 0
META_NUM_DISPATCHED = 1
META_KEPT_ROWS = 2

# ----------------------------------------
# Step-1: Primitive Define
# ----------------------------------------
moe_permute_preprocess_p = Primitive("moe_permute_preprocess")
moe_permute_preprocess_p.multiple_results = True
moe_permute_p = Primitive("moe_permute")
moe_permute_p.multiple_results = True
moe_unpermute_p = Primitive("moe_unpermute")
moe_unpermute_p.multiple_results = True

# ----------------------------------------
# Step-2: Impl
# ----------------------------------------
IMPL_TABLE[moe_permute_preprocess_p] = partial(xla.apply_primitive, moe_permute_preprocess_p)
IMPL_TABLE[moe_permute_p] = partial(xla.apply_primitive, moe_permute_p)
IMPL_TABLE[moe_unpermute_p] = partial(xla.apply_primitive, moe_unpermute_p)


# ----------------------------------------
# Step-3: Abstract eval
# ----------------------------------------
def _num_local_experts(row_id_map, num_tokens: int) -> int:
    assert row_id_map.ndim == 2 and row_id_map.dtype == jnp.int32, "row_id_map must be int32 2D"
    rows, width = row_id_map.shape
    assert rows == num_tokens + 1 and width >= 3 and width % 2 == 1, (
        f"row_id_map must be [num_tokens + 1, 2L + 1] with num_tokens={num_tokens}, got {row_id_map.shape}"
    )
    return (width - 1) // 2


def _preprocess_abstract_eval(topk_idx, *, num_local_experts: int, capacity: int):
    assert topk_idx.ndim == 2 and topk_idx.dtype == jnp.int32, "topk_idx must be int32 [R, K]"
    assert 1 <= num_local_experts < 512, f"num_local_experts must be in [1, 511], got {num_local_experts}"
    assert 1 <= capacity < 2**31, f"capacity must be in [1, 2^31), got {capacity}"
    num_tokens = topk_idx.shape[0]
    num_l = num_local_experts
    return (
        ShapedArray((num_tokens + 1, 2 * num_l + 1), jnp.int32),  # row_id_map
        ShapedArray((num_l,), jnp.int32),  # group_sizes
        ShapedArray((), jnp.bool_),  # overflow
        ShapedArray((2 * num_l + 2,), jnp.int32),  # workspace (int64 tokens_per_expert + flag)
    )


def _permute_abstract_eval(tokens, probs, row_id_map, *, capacity: int):
    assert tokens.ndim == 2 and tokens.dtype in (jnp.bfloat16, jnp.float16), "tokens must be bf16/fp16 2D"
    num_tokens, hidden = tokens.shape
    assert hidden % 8 == 0, f"hidden must be a multiple of 8, got {hidden}"
    assert capacity >= 1, f"capacity must be >= 1, got {capacity}"
    _num_local_experts(row_id_map, num_tokens)
    assert probs.dtype == jnp.float32, "probs must be float32"
    if probs.size > 0:
        assert probs.ndim == 2 and probs.shape[0] == num_tokens, "probs must be [num_tokens, num_topk]"
        permuted_probs = ShapedArray((capacity,), jnp.float32)
    else:
        permuted_probs = ShapedArray((0,), jnp.float32)
    return ShapedArray((capacity, hidden), tokens.dtype), permuted_probs


def _unpermute_abstract_eval(permuted, permuted_probs, row_id_map, *, num_tokens: int, num_topk: int):
    assert permuted.ndim == 2, "permuted must be 2D"
    assert permuted.dtype in (jnp.bfloat16, jnp.float16), "permuted must be bf16/fp16"
    rows, hidden = permuted.shape
    assert hidden % 8 == 0, f"hidden must be a multiple of 8, got {hidden}"
    _num_local_experts(row_id_map, num_tokens)
    assert permuted_probs.dtype == jnp.float32, "permuted_probs must be float32"
    if permuted_probs.size > 0:
        assert permuted_probs.shape == (rows,), "permuted_probs must be [rows]"
        assert num_topk >= 1, "num_topk must be >= 1 to unpermute probs"
        probs = ShapedArray((num_tokens, num_topk), jnp.float32)
    else:
        probs = ShapedArray((0,), jnp.float32)
    return ShapedArray((num_tokens, hidden), permuted.dtype), probs


ABSTRACT_EVAL_TABLE[moe_permute_preprocess_p] = _preprocess_abstract_eval
ABSTRACT_EVAL_TABLE[moe_permute_p] = _permute_abstract_eval
ABSTRACT_EVAL_TABLE[moe_unpermute_p] = _unpermute_abstract_eval

# ----------------------------------------
# Step-4: JIT Lowering
# ----------------------------------------
LOWERING_TABLE[moe_permute_preprocess_p] = jax.ffi.ffi_lowering("moe_permute_preprocess")
LOWERING_TABLE[moe_permute_p] = jax.ffi.ffi_lowering("moe_permute")
LOWERING_TABLE[moe_unpermute_p] = jax.ffi.ffi_lowering("moe_unpermute")

__all__ = ["moe_permute_preprocess_p", "moe_permute_p", "moe_unpermute_p"]
