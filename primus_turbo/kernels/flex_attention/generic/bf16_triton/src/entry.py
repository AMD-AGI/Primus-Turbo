###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Flex attention on main's Triton kernels: a menu of masks and score mods, the forward (with
split-KV) and the deterministic backward.

Three entries; the caller owns every tensor and the mask context:

    prepare(mask, *, batch, heads, seqlen_q, seqlen_k, ...) -> FlexMask
    forward(q, k, v, out, lse, *, scale, mask=None, score_mod=None, num_splits=1, ...)
    backward(dout, q, k, v, out, lse, dq, dk, dv, *, scale, mask=None, score_mod=None, ...)

``mask`` of ``prepare`` names one of the menu: ``("causal",)``, ``("sliding_window", left,
right)`` or ``("document", doc_ids)``. The context it returns holds what the kernels read for it
(block lists, or the flags of the kernels' causal / window path); the caller keeps it as long as
it runs calls with that mask and drops it to release it. Nothing is cached between calls here
except what Triton compiles and tunes.

``score_mod`` of ``forward`` / ``backward`` names one of ``("softcap", cap)`` and ``("rel_bias",
rel_logits)``; ``None`` is none.

Dense calls: q ``[B, Sq, Hq, D]``, k ``[B, Sk, Hk, D]``, v ``[B, Sk, Hk, Dv]``, out ``[B, Sq, Hq,
Dv]`` (any strides with a unit stride in the last dimension: a ``[B, H, S, D]`` tensor's
``transpose(1, 2)`` is fine), lse ``[B, Hq, Sq]`` fp32 contiguous. Varlen calls (``cu_seqlens_q``
and ``cu_seqlens_k`` given): q ``[Tq, Hq, D]``, k / v ``[Tk, Hk, D]``, out ``[Tq, Hq, Dv]``, lse
``[Hq, Tq]``. lse is the natural log.

The kernel modules build their tuning tables from the GPU at import, so they are imported on the
first call, not with this module.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from . import mods

DTYPES = (torch.bfloat16, torch.float16)
# The claimed ranges (manifest shapes); every bound is a test case.
MAX_BATCH = 64
MAX_HEADS = 128
MAX_SEQLEN = 16384
# (dqk, dv) pairs the tests cover (supports.py says the same)
HEAD_DIM_PAIRS = ((32, 32), (64, 64), (96, 96), (128, 128), (192, 128), (256, 256))
BLOCK_SIZES = (64, 128)  # of the block lists
MAX_SPLITS = 16
MAX_REL_EXTENT = 512  # RE of rel_bias
_DEFAULT_FWD_BLOCK, _DEFAULT_BWD_BLOCK = 128, 64  # main's untuned choice for a block-sparse mask
MASKS = ("causal", "sliding_window", "document")
SCORE_MODS = ("softcap", "rel_bias")


_KERNELS = []


def _kernels():
    """The kernel modules, imported on the first call (they read the GPU when imported)."""
    if not _KERNELS:
        from . import (
            flex_attention_block_mask_utils,
            flex_attention_bwd_kernel,
            flex_attention_combine_kernel,
            flex_attention_fwd_kernel,
        )

        _KERNELS[:] = (
            flex_attention_block_mask_utils,
            flex_attention_fwd_kernel,
            flex_attention_bwd_kernel,
            flex_attention_combine_kernel,
        )
    return _KERNELS


def _fail(message):
    raise ValueError(f"flex_attention/generic/bf16_triton: {message}")


# ---------------------------------------------------------------- the mask context


@dataclass(frozen=True)
class FlexMask:
    """What ``prepare`` built for one mask at one shape: the Triton mask_mod, its aux tensors,
    and per pass either the fast path (``*_plan`` None: the kernels' causal / window flags) or
    the block lists. Batch / head dims of 1 are broadcast."""

    kind: str
    params: tuple
    batch: int
    heads: int
    seqlen_q: int
    seqlen_k: int
    cu_seqlens_q: Optional[torch.Tensor]
    cu_seqlens_k: Optional[torch.Tensor]
    device: torch.device
    mask_mod: object
    aux: tuple
    fast: Optional[Tuple[bool, int, int]]
    forward_plan: object
    dq_plan: object
    dkdv_plan: object

    @property
    def varlen(self):
        return self.cu_seqlens_q is not None


def _int(value, what, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        _fail(f"{what} must be an int in [{low}, {high}], got {value!r}")
    return value


def _cu_seqlens(cu_q, cu_k, device):
    if (cu_q is None) != (cu_k is None):
        _fail("give both cu_seqlens_q and cu_seqlens_k, or neither")
    if cu_q is None:
        return
    for name, t in (("cu_seqlens_q", cu_q), ("cu_seqlens_k", cu_k)):
        if not isinstance(t, torch.Tensor) or t.dtype != torch.int32 or t.dim() != 1 or not t.is_contiguous():
            _fail(f"{name} must be a contiguous 1-D int32 tensor")
        if t.device != device:
            _fail(f"{name} must be on {device}")
    if cu_q.numel() != cu_k.numel() or not 2 <= cu_q.numel() <= MAX_BATCH + 1:
        _fail(
            f"cu_seqlens_q and cu_seqlens_k must hold 2 to {MAX_BATCH + 1} offsets, one more than the sequences"
        )


def prepare(
    mask,
    *,
    batch,
    heads,
    seqlen_q,
    seqlen_k,
    device=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    forward_block=None,
    backward_block=None,
):
    """The mask context of ``mask`` for calls of ``batch`` sequences, ``heads`` query heads and
    ``seqlen_q`` x ``seqlen_k`` (under varlen: the number of sequences and the longest ones).

    ``forward_block`` / ``backward_block``: ``None`` runs the kernels' causal / window path where
    the mask has one (causal and sliding window with ``seqlen_q == seqlen_k``, or under varlen with
    one ``cu_seqlens`` tensor for both sides) and otherwise block lists at 128 (forward) and 64
    (backward), main's untuned choice; 64 or 128 runs that pass on block lists of that size."""
    if isinstance(mask, str):
        mask = (mask,)
    if not isinstance(mask, tuple) or not mask or mask[0] not in MASKS:
        _fail(f"mask must be one of {MASKS} as a tuple, got {mask!r}")
    kind, params = mask[0], tuple(mask[1:])
    _int(batch, "batch", 1, MAX_BATCH)
    _int(heads, "heads", 1, MAX_HEADS)
    _int(seqlen_q, "seqlen_q", 1, MAX_SEQLEN)
    _int(seqlen_k, "seqlen_k", 1, MAX_SEQLEN)
    for name, size in (("forward_block", forward_block), ("backward_block", backward_block)):
        if size is not None and size not in BLOCK_SIZES:
            _fail(f"{name} must be None or one of {BLOCK_SIZES}, got {size!r}")
    device = torch.device(device if device is not None else "cuda", torch.cuda.current_device())
    if device.type != "cuda":
        _fail("the mask context is for a GPU")
    _cu_seqlens(cu_seqlens_q, cu_seqlens_k, device)
    varlen = cu_seqlens_q is not None
    if varlen and cu_seqlens_q.numel() - 1 != batch:
        _fail(f"batch {batch} must be the number of sequences of cu_seqlens ({cu_seqlens_q.numel() - 1})")

    aux, mask_batch = (), 1
    if kind == "causal":
        if params:
            _fail("('causal',) takes no parameter")
        mask_mod = mods.causal_mask
    elif kind == "sliding_window":
        if len(params) != 2:
            _fail("('sliding_window', left, right) takes two ints")
        left = _int(params[0], "window left", 0, MAX_SEQLEN)
        right = _int(params[1], "window right", 0, MAX_SEQLEN)
        mask_mod = mods.sliding_window_mask(left, right)
    else:
        if varlen:
            _fail("the document mask is for dense calls (varlen already keeps sequences apart)")
        if len(params) != 1 or not isinstance(params[0], torch.Tensor):
            _fail("('document', doc_ids) takes an int32 [batch, seqlen] tensor")
        doc = params[0]
        if seqlen_q != seqlen_k:
            _fail("the document mask needs seqlen_q == seqlen_k")
        if doc.dtype != torch.int32 or tuple(doc.shape) != (batch, seqlen_q) or not doc.is_contiguous():
            _fail(f"doc_ids must be a contiguous int32 [{batch}, {seqlen_q}] tensor")
        if doc.device != device or doc.requires_grad:
            _fail(f"doc_ids must be on {device} and need no gradient")
        mask_mod, aux, mask_batch, params = mods.document_causal_mask(seqlen_q), (doc,), batch, ()

    fast = mods.fast_path(kind, params)
    if fast is not None and not (cu_seqlens_q is cu_seqlens_k if varlen else seqlen_q == seqlen_k):
        fast = None
    fwd_block = forward_block or (None if fast else _DEFAULT_FWD_BLOCK)
    bwd_block = backward_block or (None if fast else _DEFAULT_BWD_BLOCK)

    plans = {}
    if fwd_block or bwd_block:
        utils = _kernels()[0]
        plan_batch = batch if varlen else mask_batch
        for size in {s for s in (fwd_block, bwd_block) if s}:
            categories = utils.classify_blocks(
                mask_mod,
                plan_batch,
                1,
                -(-seqlen_q // size),
                -(-seqlen_k // size),
                (size, size),
                device,
                q_len=seqlen_q,
                kv_len=seqlen_k,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                aux_tensors=aux,
            )
            plans[size] = utils.BlockPlan.from_categories(categories, (size, size), sync_free=varlen)
    dq_plan = dkdv_plan = None
    if bwd_block:
        # the backward reads one combined list per direction (main's backward_block_plans)
        dq_plan = plans[bwd_block].combined()
        dkdv_plan = dq_plan.transposed()
    return FlexMask(
        kind=kind,
        params=params,
        batch=batch if varlen else mask_batch,
        heads=1,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        device=device,
        mask_mod=mask_mod,
        aux=aux,
        fast=fast,
        forward_plan=plans.get(fwd_block),
        dq_plan=dq_plan,
        dkdv_plan=dkdv_plan,
    )


# ---------------------------------------------------------------- checks of a call


_OUTPUTS = ("out", "dq", "dk", "dv")


def _check_tensor(name, t, dims, dtype, device):
    """An input may be expanded (zero strides: main's kernels read them right); an output may not."""
    # the common case in a few cheap reads: this runs for every tensor of every call
    if (
        isinstance(t, torch.Tensor)
        and t.dtype is dtype
        and t.dim() == dims
        and t.get_device() == device.index
    ):
        strides = t.stride()
        if strides[-1] == 1 and (0 not in strides or name not in _OUTPUTS) and t.numel():
            return
    if not isinstance(t, torch.Tensor):
        _fail(f"{name} must be a tensor")
    if t.dim() != dims:
        _fail(f"{name} must be {dims}-D, got {tuple(t.shape)}")
    if t.dtype != dtype:
        _fail(f"{name} must be {dtype}, got {t.dtype}")
    if t.device != device:
        _fail(f"{name} must be on {device}, got {t.device}")
    if t.numel() == 0:
        _fail(f"{name} is empty")
    if t.stride(-1) != 1:
        _fail(f"{name} needs a unit stride in its last dimension")
    if name in _OUTPUTS and any(s == 0 for s, n in zip(t.stride(), t.shape) if n > 1):
        _fail(f"{name} has a zero stride: an output's elements may not overlap")


def _check_call(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, extra=()):
    """The geometry of a call: ``(varlen, batch, heads_q, heads_k, seqlen_q, seqlen_k, dqk, dv)``."""
    if not isinstance(q, torch.Tensor) or q.dtype not in DTYPES:
        _fail(f"q must be a bfloat16 or float16 tensor, got {getattr(q, 'dtype', type(q))}")
    if q.get_device() != torch.cuda.current_device():
        _fail("the tensors must be on the current GPU")
    device, dtype = q.device, q.dtype
    _cu_seqlens(cu_seqlens_q, cu_seqlens_k, device)
    varlen = cu_seqlens_q is not None
    dims = 3 if varlen else 4
    for name, t in (("q", q), ("k", k), ("v", v), ("out", out), *extra):
        _check_tensor(name, t, dims, dtype, device)
    if varlen:
        (tq, hq, dqk), (tk, hk, dk_), (tv, hv, dv) = q.shape, k.shape, v.shape
        batch = cu_seqlens_q.numel() - 1
        sq = _int(max_seqlen_q, "max_seqlen_q", 1, MAX_SEQLEN)
        sk = _int(max_seqlen_k, "max_seqlen_k", 1, MAX_SEQLEN)
        if tk != tv:
            _fail("k and v must hold the same tokens")
        lse_shape = (hq, tq)
        out_shape = (tq, hq, dv)
    else:
        (b, sq, hq, dqk), (bk, sk, hk, dk_), (bv, sv, hv, dv) = q.shape, k.shape, v.shape
        if not b == bk == bv or sk != sv:
            _fail(f"q {tuple(q.shape)}, k {tuple(k.shape)} and v {tuple(v.shape)} do not agree")
        if max_seqlen_q or max_seqlen_k:
            _fail("max_seqlen_q / max_seqlen_k are for varlen calls")
        batch = _int(b, "batch", 1, MAX_BATCH)
        _int(sq, "seqlen_q", 1, MAX_SEQLEN)
        _int(sk, "seqlen_k", 1, MAX_SEQLEN)
        lse_shape = (b, hq, sq)
        out_shape = (b, sq, hq, dv)
    if dqk != dk_ or hk != hv:
        _fail(f"q {tuple(q.shape)}, k {tuple(k.shape)} and v {tuple(v.shape)} do not agree")
    _int(hq, "heads of q", 1, MAX_HEADS)
    if hq % hk:
        _fail(f"the heads of q ({hq}) must be a multiple of those of k ({hk})")
    if (dqk, dv) not in HEAD_DIM_PAIRS:
        _fail(f"head dims (dqk {dqk}, dv {dv}) must be one of {HEAD_DIM_PAIRS}")
    if tuple(out.shape) != out_shape:
        _fail(f"out must be {out_shape}, got {tuple(out.shape)}")
    if not isinstance(lse, torch.Tensor) or lse.dtype != torch.float32 or lse.device != device:
        _fail("lse must be a float32 tensor on the device of q")
    if tuple(lse.shape) != lse_shape or not lse.is_contiguous():
        _fail(f"lse must be a contiguous {lse_shape} tensor")
    return varlen, batch, hq, hk, sq, sk, dqk, dv


def _check_mask(mask, varlen, batch, hq, sq, sk, cu_seqlens_q, cu_seqlens_k, device):
    if mask is None:
        return
    if not isinstance(mask, FlexMask):
        _fail("mask must be None or the FlexMask that prepare() returned")
    if mask.device != device or mask.varlen != varlen:
        _fail("the mask context was prepared for another device or layout")
    if varlen:
        if mask.cu_seqlens_q is not cu_seqlens_q or mask.cu_seqlens_k is not cu_seqlens_k:
            _fail("the mask context was prepared for other cu_seqlens tensors")
    elif mask.batch not in (1, batch):
        _fail(f"the mask context was prepared for batch {mask.batch}, the call has {batch}")
    if (mask.seqlen_q, mask.seqlen_k) != (sq, sk):
        _fail(f"the mask context was prepared for {mask.seqlen_q} x {mask.seqlen_k}, the call is {sq} x {sk}")


def _score_mod(score_mod, varlen, hq, tq, cu_seqlens_q, device, *, backward):
    """``(score_mod, score_mod_bwd, aux, hook, rel)``: the Triton functions of a menu score mod."""
    if score_mod is None:
        return None, None, [], None, None
    if not isinstance(score_mod, tuple) or not score_mod or score_mod[0] not in SCORE_MODS:
        _fail(f"score_mod must be None or one of {SCORE_MODS} as a tuple, got {score_mod!r}")
    if score_mod[0] == "softcap":
        if (
            len(score_mod) != 2
            or not isinstance(score_mod[1], (int, float))
            or isinstance(score_mod[1], bool)
        ):
            _fail("('softcap', cap) takes one number")
        cap = float(score_mod[1])
        if not (math.isfinite(cap) and cap > 0):
            _fail(f"softcap must be positive and finite, got {cap}")
        fwd, bwd = mods.make_softcap_score_mod(cap)
        return fwd, bwd, [], None, None
    if len(score_mod) != 2 or not isinstance(score_mod[1], torch.Tensor):
        _fail("('rel_bias', rel_logits) takes one tensor")
    rel = score_mod[1]
    if not varlen:
        _fail("rel_bias is for varlen calls (its rows are the packed query tokens)")
    if rel.dtype != torch.float32 or rel.dim() != 3 or tuple(rel.shape[:2]) != (tq, hq):
        _fail(f"rel_logits must be a float32 [{tq}, {hq}, RE] tensor")
    if not rel.is_contiguous() or rel.device != device or not 1 <= rel.shape[2] <= MAX_REL_EXTENT:
        _fail(f"rel_logits must be contiguous, on {device}, with 1 <= RE <= {MAX_REL_EXTENT}")
    fwd, hook = mods.make_rel_bias_mods(hq, rel.shape[2])
    return fwd, mods.identity_score_mod_bwd, [rel.detach(), cu_seqlens_q], hook, rel


def _scale(scale):
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        _fail(f"scale must be a positive finite number, got {scale!r}")
    return float(scale)


# ---------------------------------------------------------------- the entries


def forward(
    q,
    k,
    v,
    out,
    lse,
    *,
    scale,
    mask=None,
    score_mod=None,
    num_splits=1,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
):
    """Fill ``out`` and ``lse`` (natural log). ``num_splits`` > 1 splits the key loop across
    programs and combines the partials (dense calls without block lists)."""
    scale = _scale(scale)
    varlen, batch, hq, hk, sq, sk, dqk, dv = _check_call(
        q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
    )
    _check_mask(mask, varlen, batch, hq, sq, sk, cu_seqlens_q, cu_seqlens_k, q.device)
    _int(num_splits, "num_splits", 1, MAX_SPLITS)
    sm, _, aux, _, _ = _score_mod(score_mod, varlen, hq, q.shape[0], cu_seqlens_q, q.device, backward=False)
    plan = None if mask is None else mask.forward_plan
    if num_splits > 1 and (varlen or plan is not None):
        _fail("num_splits > 1 is for dense calls without block lists (no mask, or causal / window path)")
    _, fwd_kernel, _, combine_kernel = _kernels()
    causal, window = False, (-1, -1)
    if mask is not None and plan is None:
        causal, window = mask.fast[0], mask.fast[1:]
    if plan is not None:
        plan = plan.expand(batch, hq)
    # flex_attention_impl.flex_attention_forward_impl of main
    out_partial = lse_partial = None
    kernel_out = out
    if num_splits > 1:
        out_partial = torch.empty(num_splits, batch, sq, hq, dv, dtype=torch.float32, device=q.device)
        lse_partial = torch.empty(num_splits, batch, hq, sq, dtype=torch.float32, device=q.device)
        # the kernel writes each split with the output's strides, so they must match a contiguous
        # partial; combine_splits then writes out honouring its strides
        if not out.is_contiguous():
            kernel_out = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    fwd_kernel.attention_forward_prefill_triton_impl(
        q,
        k,
        v,
        kernel_out,
        lse,
        scale,
        causal,
        window[0],
        window[1],
        "thd" if varlen else "bshd",
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        True,  # use_exp2
        score_mod=sm,
        mask_mod=None if plan is None else mask.mask_mod,
        block_sparse=plan,
        num_splits=num_splits,
        out_partial=out_partial,
        lse_partial=lse_partial,
        aux_tensors=aux,
        mask_aux_tensors=() if plan is None else mask.aux,
    )
    if num_splits > 1:
        combine_kernel.combine_splits(out_partial, lse_partial, out, lse)


def backward(
    dout,
    q,
    k,
    v,
    out,
    lse,
    dq,
    dk,
    dv,
    *,
    scale,
    mask=None,
    score_mod=None,
    dlse=None,
    score_grad=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
):
    """Fill ``dq``, ``dk``, ``dv`` from ``out`` / ``lse`` of the forward of the same call; ``dlse``
    (like ``lse``) adds the gradient of the returned lse. With ``("rel_bias", rel_logits)``,
    ``score_grad`` (float32, like ``rel_logits``) receives the gradient of ``rel_logits``.
    Deterministic: every output tile is written by one program, without atomics."""
    scale = _scale(scale)
    extra = (("dout", dout), ("dq", dq), ("dk", dk), ("dv", dv))
    varlen, batch, hq, hk, sq, sk, dqk, dv_ = _check_call(
        q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, extra
    )
    for name, t, like in (("dout", dout, out), ("dq", dq, q), ("dk", dk, k), ("dv", dv, v)):
        if t.shape != like.shape:
            _fail(f"{name} must have the shape of {'out' if name == 'dout' else name[1:]}")
    _check_mask(mask, varlen, batch, hq, sq, sk, cu_seqlens_q, cu_seqlens_k, q.device)
    sm, sm_bwd, aux, hook, rel = _score_mod(
        score_mod, varlen, hq, q.shape[0], cu_seqlens_q, q.device, backward=True
    )
    if score_grad is not None:
        if rel is None:
            _fail("score_grad is the gradient of rel_logits: it needs score_mod ('rel_bias', rel_logits)")
        if mask is None:
            # main's non-causal backward writes NaN to dQ when the gradient hook runs (gfx950: every
            # configuration of its table; gfx942: four of nine)
            _fail("score_grad needs a mask: the backward without one cannot run the gradient hook")
        if (
            not isinstance(score_grad, torch.Tensor)
            or score_grad.shape != rel.shape
            or score_grad.dtype != torch.float32
            or score_grad.device != q.device
            or not score_grad.is_contiguous()
        ):
            _fail("score_grad must be a contiguous float32 tensor like rel_logits")
    if dlse is not None:
        if not isinstance(dlse, torch.Tensor) or dlse.shape != lse.shape or dlse.dtype != torch.float32:
            _fail("dlse must be a float32 tensor like lse")
        if dlse.device != q.device:
            _fail(f"dlse must be on {q.device}")
        dlse = dlse.contiguous()
    _, _, bwd_kernel, _ = _kernels()
    causal, window = False, (-1, -1)
    bs_dq = bs_dkdv = None
    if mask is not None and mask.dq_plan is None:
        causal, window = mask.fast[0], mask.fast[1:]
    elif mask is not None:
        bs_dq, bs_dkdv = mask.dq_plan.expand(batch, hq), mask.dkdv_plan.expand(batch, hq)
    if score_grad is not None:
        score_grad.zero_()  # the hook stores where a (query, key) pair has a bias entry
    else:
        hook = None
    # flex_attention_impl.flex_attention_backward_impl of main
    delta = torch.zeros_like(lse)
    bwd_kernel.attention_backward_triton_impl(
        do=dout,
        q=q,
        k=k,
        v=v,
        o=out,
        softmax_lse=lse,
        dq=dq,
        dk=dk,
        dv=dv,
        delta=delta,
        sm_scale=scale,
        causal=causal,
        layout="thd" if varlen else "bshd",
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q if varlen else q.shape[1],
        max_seqlen_k=max_seqlen_k if varlen else k.shape[1],
        use_exp2=True,
        window_size_left=window[0],
        window_size_right=window[1],
        score_mod=sm,
        mask_mod=None if bs_dq is None else mask.mask_mod,
        score_mod_bwd=sm_bwd,
        block_sparse_dkdv=bs_dkdv,
        block_sparse_dq=bs_dq,
        aux_tensors=aux,
        mask_aux_tensors=() if bs_dq is None else mask.aux,
        score_grad_hook=hook,
        score_grad=score_grad,
        dlse=dlse,
    )
