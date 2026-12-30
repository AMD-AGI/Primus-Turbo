###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The masks and score mods this Cell runs: a fixed menu, each a ``@triton.jit`` function that
the kernels inline at compile time (Triton specializes a kernel on the JIT function passed as a
``tl.constexpr`` argument).

A mod with a parameter is generated as source with the value written in as a literal
(``flex_attention_jit_utils.build_jit``): Triton keys its compiled kernels partly on a JIT
function's source, so closures over different values would share one binary. Every function is
made once per value (``functools.lru_cache``) and only on first use.

Signatures (main's ``flex_attention_masks`` / ``flex_attention_mods``):

    mask_mod(b, h, q_idx, kv_idx [, *aux]) -> keep
    score_mod(score, b, h, q_idx, kv_idx [, *aux]) -> score      (score already times the scale)
    score_mod_bwd(dscore, score, b, h, q_idx, kv_idx) -> dscore
    score_grad_hook(dscore, valid, b, h, q_idx, kv_idx, GRAD, *aux)   (stores the aux gradient)

Under varlen the indices are sequence-local and ``b`` is the sequence index.
"""

import functools

import triton

from .flex_attention_jit_utils import build_jit, literal_tag

# ---------------------------------------------------------------- masks


@triton.jit
def causal_mask(b, h, q_idx, kv_idx):
    """Keep keys at or before the query: ``kv_idx <= q_idx`` (top-left aligned)."""
    return q_idx >= kv_idx


@functools.lru_cache(maxsize=None)
def sliding_window_mask(window_left: int, window_right: int):
    """Keep keys with ``q_idx - window_left <= kv_idx <= q_idx + window_right``."""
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
def document_causal_mask(seqlen: int):
    """Causal inside a document: ``doc[b, q_idx] == doc[b, kv_idx]`` and ``kv_idx <= q_idx``, with
    ``doc`` the int32 ``[B, seqlen]`` document ids (the one aux tensor). Indices run past the
    sequence end in the last tile, so the loads are guarded."""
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


# Built-in mask -> (causal, window_left, window_right) of the kernels' dedicated path, which needs
# no block lists. Only for equal query / key lengths (top-left and bottom-right then agree).
def fast_path(kind, params):
    if kind == "causal":
        return (True, -1, -1)
    if kind == "sliding_window":
        left, right = params
        return (right == 0, left, right)
    return None


# ---------------------------------------------------------------- score mods


@triton.jit
def identity_score_mod_bwd(dscore, score, b, h, q_idx, kv_idx):
    """VJP of any additive score_mod (``score + f(b, h, q_idx, kv_idx)``)."""
    return dscore


@functools.lru_cache(maxsize=None)
def make_softcap_score_mod(softcap: float):
    """``(score_mod, score_mod_bwd)`` for logit softcapping, ``cap * tanh(score / cap)``."""
    cap = float(softcap)
    tag = literal_tag(cap)
    fwd_name, bwd_name = f"softcap_score_mod_{tag}", f"softcap_score_mod_bwd_{tag}"
    src = f"""
@triton.jit
def {fwd_name}(score, b, h, q_idx, kv_idx):
    return {cap!r} * libdevice.tanh(score * {1.0 / cap!r})


@triton.jit
def {bwd_name}(dscore, score, b, h, q_idx, kv_idx):
    t = libdevice.tanh(score * {1.0 / cap!r})
    return dscore * (1.0 - t * t)
"""
    return build_jit(src, (fwd_name, bwd_name), f"softcap_{tag}")


@functools.lru_cache(maxsize=None)
def make_rel_bias_mods(num_heads: int, rel_extent: int):
    """``(score_mod, score_grad_hook)`` for ``rel_logits`` ``[T, num_heads, rel_extent]``.

    Both take the aux tensors ``(rel_logits, cu_seqlens)``: ``b`` is the sequence index under
    varlen, so ``cu_seqlens[b]`` turns the sequence-local ``q_idx`` into the packed row. Rows past
    the sequence end are masked so they never touch another sequence's rows.
    """
    H, RE = int(num_heads), int(rel_extent)
    mod_name, hook_name = f"rel_bias_score_mod_{H}_{RE}", f"rel_bias_grad_hook_{H}_{RE}"
    src = f"""
@triton.jit
def _rel_offsets_{H}_{RE}(b, h, q_idx, kv_idx, CU_SEQLENS):
    seq_start = tl.load(CU_SEQLENS + b)
    seq_end = tl.load(CU_SEQLENS + b + 1)
    rd = q_idx - kv_idx
    row = (seq_start + q_idx).to(tl.int64)
    keep = (rd >= 0) & (rd < {RE}) & (row < seq_end)
    return row * {H * RE} + h * {RE} + rd, keep


@triton.jit
def {mod_name}(score, b, h, q_idx, kv_idx, REL, CU_SEQLENS):
    offset, keep = _rel_offsets_{H}_{RE}(b, h, q_idx, kv_idx, CU_SEQLENS)
    return score + tl.load(REL + offset, mask=keep, other=0.0).to(tl.float32)


@triton.jit
def {hook_name}(dscore, valid, b, h, q_idx, kv_idx, DREL, REL, CU_SEQLENS):
    offset, keep = _rel_offsets_{H}_{RE}(b, h, q_idx, kv_idx, CU_SEQLENS)
    tl.store(DREL + offset, dscore.to(DREL.dtype.element_ty), mask=keep & valid)
"""
    return build_jit(src, (mod_name, hook_name), f"rel_bias_{H}_{RE}")


__all__ = [
    "causal_mask",
    "document_causal_mask",
    "fast_path",
    "identity_score_mod_bwd",
    "make_rel_bias_mods",
    "make_softcap_score_mod",
    "sliding_window_mask",
]
