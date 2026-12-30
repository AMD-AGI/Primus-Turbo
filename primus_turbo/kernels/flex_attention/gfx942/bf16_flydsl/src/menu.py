###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The masks and score mods this Cell runs, a fixed menu. A mask has two forms, as main's dual
mods: the ``@triton.jit`` predicate that the block-list builder (``classify_blocks``) evaluates
per tile, and the FlyDSL function that the kernels trace and evaluate per element of a partly
kept block. The score mods are FlyDSL functions only (``mods.py``).

A Triton predicate with a parameter is generated as source with the value written in
(``flex_attention_jit_utils.build_jit``), once per value; nothing is built at import.
"""

import functools

import flydsl.expr as fx
import triton

from . import mods
from .flex_attention_jit_utils import build_jit, literal_tag


@triton.jit
def causal_mask_triton(b, h, q_idx, kv_idx):
    """``kv_idx <= q_idx`` (top-left aligned)."""
    return q_idx >= kv_idx


@functools.lru_cache(maxsize=None)
def sliding_window_mask_triton(window_left: int, window_right: int):
    left, right = int(window_left), int(window_right)
    name = f"sliding_window_mask_{literal_tag(left)}_{literal_tag(right)}"
    src = f"""
@triton.jit
def {name}(b, h, q_idx, kv_idx):
    rel = q_idx - kv_idx
    return (rel <= {left}) & (rel >= {-right})
"""
    return build_jit(src, name, name)


@functools.lru_cache(maxsize=None)
def document_causal_mask_triton(seqlen: int):
    """``doc[b, q_idx] == doc[b, kv_idx]`` and ``kv_idx <= q_idx``; ``doc`` int32 ``[B, seqlen]``."""
    S = int(seqlen)
    name = f"document_causal_mask_{S}"
    src = f"""
@triton.jit
def {name}(b, h, q_idx, kv_idx, DOC):
    q_doc = tl.load(DOC + b * {S} + q_idx, mask=q_idx < {S}, other=-1)
    kv_doc = tl.load(DOC + b * {S} + kv_idx, mask=kv_idx < {S}, other=-2)
    return (q_doc == kv_doc) & (q_idx >= kv_idx)
"""
    return build_jit(src, name, name)


def document_causal_mask(batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
    """The FlyDSL form: the kernels clamp the indices into the sequence before a mod reads."""
    docs = fx.slice(aux_tensors[0], (batch_idx, None))
    return (fx.Int32(docs[q_idx]) == fx.Int32(docs[kv_idx])) & (kv_idx <= q_idx)


def mask_forms(kind, params, seqlen):
    """``(triton predicate, FlyDSL function)`` of a menu mask."""
    if kind == "causal":
        return causal_mask_triton, mods.causal_mask
    if kind == "sliding_window":
        left, right = params
        return sliding_window_mask_triton(left, right), mods.make_sliding_window_mask(left, right)
    return document_causal_mask_triton(seqlen), document_causal_mask


def fast_path(kind, params):
    """The kernels' own causal / window path of a mask, ``(causal, left, right)``, or None."""
    if kind == "causal":
        return (True, -1, -1)
    if kind == "sliding_window":
        left, right = params
        return (right == 0, left, right)
    return None
