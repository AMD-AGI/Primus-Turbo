###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Flex attention on main's FlyDSL kernels: a menu of masks and score mods, the forward (with
split-KV) and the deterministic backward (separate dQ and dK / dV kernels, no atomics).

Three entries; the caller owns every tensor and the mask context:

    prepare(mask, *, batch, heads, seqlen_q, seqlen_k, ...) -> FlexMask
    forward(q, k, v, out, lse, *, scale, mask=None, score_mod=None, num_splits=1, ...)
    backward(dout, q, k, v, out, lse, dq, dk, dv, *, scale, mask=None, score_mod=None, ...)

``mask`` of ``prepare`` names one of the menu: ``("causal",)``, ``("sliding_window", left,
right)`` or ``("document", doc_ids)``. A causal or window mask over equal lengths (under varlen:
one ``cu_seqlens`` tensor for both sides) runs the kernels' causal / local path; any other runs
the mask's FlyDSL form per element over block lists of 128 x 128 (dense) or over every block
(varlen), as main's FlyDSL backend does. The context holds those lists; the caller keeps it as
long as it runs calls with that mask and drops it to release it.

``score_mod``: ``("softcap", cap)`` or ``("rel_bias", rel_logits)``; ``None`` is none.

Dense calls: q ``[B, Sq, Hq, D]``, k ``[B, Sk, Hk, D]``, v ``[B, Sk, Hk, Dv]``, out ``[B, Sq, Hq,
Dv]`` (any strides with a unit stride in the last dimension), lse ``[B, Hq, Sq]`` fp32
contiguous. Varlen calls (``cu_seqlens_q`` and ``cu_seqlens_k``): q ``[Tq, Hq, D]``, k / v
``[Tk, Hk, D]``, out ``[Tq, Hq, Dv]``, lse ``[Hq, Tq]``. lse is the natural log.

A compiled kernel is kept per static configuration (dtype, head dims, GQA ratio, flags, mods),
as main's backend keeps them; nothing else outlives a call. The kernel modules are imported on
the first call, not with this module.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch

DTYPES = (torch.bfloat16, torch.float16)
# The claimed ranges (manifest shapes); every bound is a test case.
MAX_BATCH = 64
MAX_HEADS = 128
MAX_SEQLEN = 16384
# (dqk, dv) pairs the tests cover (supports.py says the same)
HEAD_DIM_PAIRS = ((64, 64), (128, 128), (192, 128))
SPARSE_BLOCK = 128  # main's FlyDSL backend runs block lists of this size only
MAX_SPLITS = 16
MAX_REL_EXTENT = 512  # RE of rel_bias
MAX_AUX_TENSORS = 4
MASKS = ("causal", "sliding_window", "document")
SCORE_MODS = ("softcap", "rel_bias")

_FORWARDS: dict = {}
_BACKWARDS: dict = {}


def _fail(message):
    raise ValueError(f"flex_attention FlyDSL Cell: {message}")


_MODULES = []


def _flydsl():
    """The kernel modules, imported on the first call."""
    if not _MODULES:
        from . import flash_bwd, flash_fwd, flex_attention_block_mask_utils, menu, mods, torch_utils

        _MODULES[:] = (flash_fwd, flash_bwd, flex_attention_block_mask_utils, menu, mods, torch_utils)
    return _MODULES


# ---------------------------------------------------------------- the mask context


@dataclass(frozen=True)
class FlexMask:
    """What ``prepare`` built for one mask at one shape: the kernels' flags and window for the
    causal / local path, or the mask's FlyDSL form with its aux tensors and, dense, the block
    lists in both orders (query-major for the forward and dQ, key-major for dK / dV)."""

    kind: str
    params: tuple
    batch: int
    seqlen_q: int
    seqlen_k: int
    cu_seqlens_q: Optional[torch.Tensor]
    cu_seqlens_k: Optional[torch.Tensor]
    device: torch.device
    flags: dict
    window: tuple
    mask_fly: object
    aux: tuple
    lists: object  # BlockSparseTensors [mask batch, 1, M, N] or None
    lists_kv: object  # their key-major transpose or None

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


def prepare(mask, *, batch, heads, seqlen_q, seqlen_k, device=None, cu_seqlens_q=None, cu_seqlens_k=None):
    """The mask context of ``mask`` for calls of ``batch`` sequences, ``heads`` query heads and
    ``seqlen_q`` x ``seqlen_k`` (under varlen: the number of sequences and the longest ones)."""
    if isinstance(mask, str):
        mask = (mask,)
    if not isinstance(mask, tuple) or not mask or mask[0] not in MASKS:
        _fail(f"mask must be one of {MASKS} as a tuple, got {mask!r}")
    kind, params = mask[0], tuple(mask[1:])
    _int(batch, "batch", 1, MAX_BATCH)
    _int(heads, "heads", 1, MAX_HEADS)
    _int(seqlen_q, "seqlen_q", 1, MAX_SEQLEN)
    _int(seqlen_k, "seqlen_k", 1, MAX_SEQLEN)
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
    elif kind == "sliding_window":
        if len(params) != 2:
            _fail("('sliding_window', left, right) takes two ints")
        params = (
            _int(params[0], "window left", 0, MAX_SEQLEN),
            _int(params[1], "window right", 0, MAX_SEQLEN),
        )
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
        aux, mask_batch, params = (doc,), batch, ()
    _, _, block_utils, menu, _, torch_utils = _flydsl()
    fast = menu.fast_path(kind, params)
    if fast is not None and not (cu_seqlens_q is cu_seqlens_k if varlen else seqlen_q == seqlen_k):
        fast = None
    flags, window, mask_fly, lists, lists_kv = {}, (-1, -1), None, None, None
    if fast is not None:
        # flex_attention_flydsl_impl._mask_setup of main
        causal, left, right = fast
        if causal and left < 0:
            flags = {"is_causal": True}
        elif left >= 0 or right >= 0:
            flags, window = {"is_local": True}, (left, 0 if causal else right)
    else:
        mask_triton, mask_fly = menu.mask_forms(kind, params, seqlen_k)
        if not varlen:
            size = SPARSE_BLOCK
            categories = block_utils.classify_blocks(
                mask_triton, mask_batch, 1, -(-seqlen_q // size), -(-seqlen_k // size), (size, size), device,
                q_len=seqlen_q, kv_len=seqlen_k, aux_tensors=aux,
            )  # fmt: skip
            plan = block_utils.BlockPlan.from_categories(categories, (size, size))
            lists = torch_utils.BlockSparseTensors(
                plan.mask_block_cnt,
                plan.mask_block_idx,
                plan.full_block_cnt,
                plan.full_block_idx,
                (size, size),
            )
            lists_kv = torch_utils.transpose(lists, plan.num_kv_blocks)
    return FlexMask(
        kind=kind,
        params=params,
        batch=batch if varlen else mask_batch,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        device=device,
        flags=flags,
        window=window,
        mask_fly=mask_fly,
        aux=aux,
        lists=lists,
        lists_kv=lists_kv,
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
        lse_shape, out_shape = (hq, tq), (tq, hq, dv)
    else:
        (b, sq, hq, dqk), (bk, sk, hk, dk_), (bv, sv, hv, dv) = q.shape, k.shape, v.shape
        if not b == bk == bv or sk != sv:
            _fail(f"q {tuple(q.shape)}, k {tuple(k.shape)} and v {tuple(v.shape)} do not agree")
        if max_seqlen_q or max_seqlen_k:
            _fail("max_seqlen_q / max_seqlen_k are for varlen calls")
        batch = _int(b, "batch", 1, MAX_BATCH)
        _int(sq, "seqlen_q", 1, MAX_SEQLEN)
        _int(sk, "seqlen_k", 1, MAX_SEQLEN)
        lse_shape, out_shape = (b, hq, sq), (b, sq, hq, dv)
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


def _check_mask(mask, varlen, batch, sq, sk, cu_seqlens_q, cu_seqlens_k, device):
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


def _score_mod(score_mod, varlen, hq, tq, cu_seqlens_q, device):
    """``(name, score_mod, score_mod_bwd, hook, aux, rel)`` of a menu score mod (FlyDSL forms)."""
    if score_mod is None:
        return None, None, None, None, (), None
    mods = _flydsl()[4]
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
        fwd, bwd = mods.make_softcap_mods(cap)
        return ("softcap", cap), fwd, bwd, None, (), None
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
    name = ("rel_bias", hq, rel.shape[2])
    return name, fwd, mods.identity_score_mod_bwd, hook, (rel.detach(), cu_seqlens_q), rel


def _scale(scale):
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        _fail(f"scale must be a positive finite number, got {scale!r}")
    return float(scale)


# flex_attention_flydsl_impl of main: each mod sees only its own aux tensors (score_mod's first)
def _with_aux_slice(mod, lo, hi, is_mask):
    if mod is None:
        return None
    if is_mask:
        return lambda b, h, q_idx, kv_idx, seqlen, aux: mod(b, h, q_idx, kv_idx, seqlen, aux[lo:hi])
    return lambda s, b, h, q_idx, kv_idx, seqlen, aux: mod(s, b, h, q_idx, kv_idx, seqlen, aux[lo:hi])


def _with_aux_slice_bwd(mod, lo, hi):
    if mod is None:
        return None
    return lambda g, s, b, h, q_idx, kv_idx, seqlen, aux: mod(g, s, b, h, q_idx, kv_idx, seqlen, aux[lo:hi])


def _with_aux_slice_hook(hook, lo, hi):
    if hook is None:
        return None
    return lambda g, ok, b, h, q_idx, kv_idx, seqlen, aux: hook(
        g, ok, b, h, q_idx, kv_idx, seqlen, aux[lo:hi]
    )


def _static(q, k, v, varlen, hq, hk, mask, n_aux):
    static = dict(
        dtype="bf16" if q.dtype == torch.bfloat16 else "fp16",
        head_dim=q.shape[-1],
        head_dim_v=v.shape[-1],
        qhead_per_kvhead=hq // hk,
        varlen_q=varlen,
        varlen_k=varlen,
        num_aux_tensors=n_aux,
    )
    if mask is not None:
        static.update(mask.flags)
    return static


def _expand(bst, batch, heads):
    def expand(t):
        return None if t is None else t.expand(batch, heads, *t.shape[2:])

    return bst._replace(
        mask_block_cnt=expand(bst.mask_block_cnt),
        mask_block_idx=expand(bst.mask_block_idx),
        full_block_cnt=expand(bst.full_block_cnt),
        full_block_idx=expand(bst.full_block_idx),
    )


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
    _check_mask(mask, varlen, batch, sq, sk, cu_seqlens_q, cu_seqlens_k, q.device)
    _int(num_splits, "num_splits", 1, MAX_SPLITS)
    name, sm, _, _, score_aux, _ = _score_mod(score_mod, varlen, hq, q.shape[0], cu_seqlens_q, q.device)
    mask_fly = None if mask is None else mask.mask_fly
    mask_aux = () if mask_fly is None else mask.aux
    lists = None if mask is None else mask.lists
    if num_splits > 1 and (varlen or mask_fly is not None):
        _fail("num_splits > 1 is for dense calls on the causal / local path or without a mask")
    flash_fwd = _flydsl()[0]
    aux = tuple(score_aux) + tuple(mask_aux)
    n_score, n_aux = len(score_aux), len(aux)
    static = _static(q, k, v, varlen, hq, hk, mask, n_aux)
    split = num_splits > 1
    key = (
        tuple(sorted(static.items())),
        name,
        None if mask_fly is None else (mask.kind, mask.params),
        n_score,
        lists is not None,
        lists is not None and lists.full_block_cnt is not None,
        split,
    )
    fwd = _FORWARDS.get(key)
    if fwd is None:
        fwd = flash_fwd.FlashAttentionForward(
            **static,
            score_mod=_with_aux_slice(sm, 0, n_score, False),
            mask_mod=_with_aux_slice(mask_fly, n_score, n_aux, True),
            block_sparse=lists is not None,
            has_full_blocks=lists is not None and lists.full_block_cnt is not None,
            sparse_block_size=(SPARSE_BLOCK, SPARSE_BLOCK) if lists is not None else None,
            split_kv=split,
        )
        _FORWARDS[key] = fwd
    kwargs = {}
    if varlen:
        kwargs = dict(cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, max_seqlen_q=max_seqlen_q)
    if lists is not None:
        kwargs["block_sparse_tensors"] = _expand(lists, batch, hq)
    window = (-1, -1) if mask is None else mask.window
    fwd(
        q, k, v, scale, out=out, lse=lse, window_left=window[0], window_right=window[1],
        aux_tensors=aux, num_splits=num_splits, **kwargs,
    )  # fmt: skip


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
    ``score_grad`` (float32, like ``rel_logits``) receives the gradient of ``rel_logits``."""
    scale = _scale(scale)
    extra = (("dout", dout), ("dq", dq), ("dk", dk), ("dv", dv))
    varlen, batch, hq, hk, sq, sk, dqk, dv_ = _check_call(
        q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, extra
    )
    for name_, t, like in (("dout", dout, out), ("dq", dq, q), ("dk", dk, k), ("dv", dv, v)):
        if t.shape != like.shape:
            _fail(f"{name_} must have the shape of {'out' if name_ == 'dout' else name_[1:]}")
    _check_mask(mask, varlen, batch, sq, sk, cu_seqlens_q, cu_seqlens_k, q.device)
    name, sm, sm_bwd, hook, score_aux, rel = _score_mod(
        score_mod, varlen, hq, q.shape[0], cu_seqlens_q, q.device
    )
    if score_grad is not None:
        if rel is None:
            _fail("score_grad is the gradient of rel_logits: it needs score_mod ('rel_bias', rel_logits)")
        if (
            not isinstance(score_grad, torch.Tensor)
            or score_grad.shape != rel.shape
            or score_grad.dtype != torch.float32
            or score_grad.device != q.device
            or not score_grad.is_contiguous()
        ):
            _fail("score_grad must be a contiguous float32 tensor like rel_logits")
    else:
        hook = None
    if dlse is not None:
        if not isinstance(dlse, torch.Tensor) or dlse.shape != lse.shape or dlse.dtype != torch.float32:
            _fail("dlse must be a float32 tensor like lse")
        if dlse.device != q.device:
            _fail(f"dlse must be on {q.device}")
        dlse = dlse.contiguous()
    flash_bwd = _flydsl()[1]
    mask_fly = None if mask is None else mask.mask_fly
    mask_aux = () if mask_fly is None else mask.aux
    lists = None if mask is None else mask.lists
    aux = tuple(score_aux) + tuple(mask_aux)
    n_score, n_aux = len(score_aux), len(aux)
    static = _static(q, k, v, varlen, hq, hk, mask, n_aux)
    key = (
        tuple(sorted(static.items())),
        name,
        None if mask_fly is None else (mask.kind, mask.params),
        n_score,
        lists is not None,
        lists is not None and lists.full_block_cnt is not None,
        hook is not None,
    )
    bwd = _BACKWARDS.get(key)
    if bwd is None:
        bwd = flash_bwd.FlashAttentionBackward(
            **static,
            score_mod=_with_aux_slice(sm, 0, n_score, False),
            score_mod_bwd=_with_aux_slice_bwd(sm_bwd, 0, n_score),
            mask_mod=_with_aux_slice(mask_fly, n_score, n_aux, True),
            block_sparse=lists is not None,
            has_full_blocks=lists is not None and lists.full_block_cnt is not None,
            sparse_block_size=(SPARSE_BLOCK, SPARSE_BLOCK) if lists is not None else None,
            score_grad_hook=_with_aux_slice_hook(hook, 0, n_score),
        )
        _BACKWARDS[key] = bwd
    kwargs = {}
    if varlen:
        kwargs = dict(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )
    if lists is not None:
        kwargs["block_sparse_tensors"] = _expand(lists, batch, hq)
        kwargs["block_sparse_tensors_kv"] = _expand(mask.lists_kv, batch, hq)
    if score_grad is not None:
        score_grad.zero_()  # the hook stores where a (query, key) pair has a bias entry
    window = (-1, -1) if mask is None else mask.window
    bwd(
        q, k, v, out, dout, lse, scale, dlse=dlse, window_left=window[0], window_right=window[1],
        aux_tensors=aux, dq=dq, dk=dk, dv=dv, score_grad=score_grad, **kwargs,
    )  # fmt: skip
