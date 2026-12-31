###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Mega MoE stages on the gfx1250 kernels (``primus_turbo.flydsl.mega.gfx1250.bf16``).

Same contracts as the gfx950 stage1 / stage2 compositions. The GEMMs read the weights as stored:
NT for the forward, NN (``b_nn``) for the dgrads. The wgrads run in pool order, ordered so the result
lands in the weight's own layout. The dispatched operand (dy in the dispatch token buffer, x in the
second receive buffer of ``x_redispatch_kernel``) is copied into pool order through the pool's row
table for the shared grouped variable-K kernel and its tuned tables; shapes that kernel does not
serve run the Mega variable-K kernel, which reads the operand through the row table itself.

The post-norm stage2 (:func:`stage2_post_norm_forward` / :func:`stage2_post_norm_backward`) serves a model whose
expert output is ``p * RMSNorm(round((act @ w2^T) * (1 + w)))`` (Muse Spark's latent MoE): the routing weight cannot
ride the activation there, as :func:`stage2_forward` takes it, because the norm would cancel it. Its stage2 is the
unweighted activation, the L2 grouped GEMM over the pool, the norm with the routing weight per pool row and the
combine alone; the norm's backward gives the routing-weight gradient stage1 combines. With an fp32 ``main_grad``,
dW1 / dW2 accumulate through the generic gfx1250 variable-K (:func:`stage1_backward_fp32_accum`), merged across
micro-batches and stored by a step's first write under Primus-Turbo's gradient-buffer ownership, as the grouped GEMM
experts' wgrad is.

``w1`` / ``w2`` may each be a sequence of weight segments holding consecutive experts (e.g. this
rank's own experts and its replica slots, see ``dispatch_gemm_nt_gfx1250``): every GEMM reads them in
place, and a wgrad goes into one output per segment (``dw*_out`` a sequence of the segments'
``main_grad``) or comes back split by segment. Only the Mega variable-K kernel writes one output per
segment, so a wgrad added into the segments' ``main_grad`` runs it.
"""

from typing import Optional

import torch
import triton

from primus_turbo.common.logger import logger
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_dispatch import (
    grouped_gemm_bf16_nn,
    grouped_gemm_bf16_nt,
    grouped_gemm_bf16_variable_k,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.dispatch_gemm_kernel import (
    dispatch_gemm_nt_gfx1250,
    dispatch_post_norm_dgrad_fits,
    dispatch_post_norm_dgrad_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_combine_kernel import (
    combine_only_gfx1250,
    gemm_combine_nt_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.variable_k import (
    grouped_gemm_bf16_variable_k_accum_supported,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.variable_k import (
    grouped_gemm_bf16_variable_k_flydsl_kernel as _variable_k,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.x_redispatch_kernel import (
    get_dispatch_push,
    get_x_redispatch,
)
from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import (
    DispatchHandle,
    finish_dispatch_prologue,
    run_dispatch_prologue,
)
from primus_turbo.flydsl.mega.gfx1250.swiglu_kernel import (
    swiglu_backward_flydsl_kernel,
    swiglu_flydsl_kernel,
)
from primus_turbo.flydsl.mega.gfx1250.symm_buffer import (
    BLOCK_M,
    get_symm_buffer_for_mega_moe,
)
from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.kernels.fused_mega_moe.mega_moe_bias_impl import (
    fc1_bias_backward,
    fc2_bias_backward,
)
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
    GroupedGEMMVariableKFlyDSLBackend,
)
from primus_turbo.pytorch.ops.wgrad_merge import merge_group, merge_padded_rows
from primus_turbo.triton.moe.mega_post_expert_norm_kernel import (
    mega_post_norm_bwd_kernel,
)

# the tiles take K in whole k-tiles of 128, or of 64 when 128 does not divide it, at least two
_MIN_TILE_K = 64


def _wgrad_by_segment(dW: torch.Tensor, w):
    """dW for ``w`` (one tensor or its segments): converted to the weight dtype, split by segment."""
    if isinstance(w, torch.Tensor):
        return dW.to(w.dtype)
    return [part.to(s.dtype) for part, s in zip(dW.split([s.shape[0] for s in w]), w)]


def gfx1250_supports(w1: torch.Tensor, w2: torch.Tensor, layout: str = "nt") -> bool:
    """Whether the gfx1250 stages serve these ``[E, 2I, H]`` / ``[E, H, I]`` weights."""
    hidden, inter = w1.shape[2], w2.shape[2]
    return layout == "nt" and all(k % _MIN_TILE_K == 0 and k >= 2 * _MIN_TILE_K for k in (hidden, inter))


def wgrad_accum_supported(w: torch.Tensor) -> bool:
    """Whether the wgrad of this ``[E, out, in]`` expert weight can accumulate straight into a bf16
    ``main_grad`` (whole output tiles at any routing; see ``variable_k``'s ``accumulate``)."""
    return grouped_gemm_bf16_variable_k_accum_supported(w.shape[1], w.shape[2])


def _wgrad(a, b, handle, out, gathered):
    """``dW[e] = a_pool[e].T @ b_pool[e]`` over each expert's routed pool rows, added into ``out`` when given.
    The ``gathered`` operand (``"a"`` or ``"b"``) is indexed by recv token, the other one is in pool order."""
    prefix, counts = handle.num_tokens_per_expert_prefix, handle.num_tokens_per_expert
    rows = handle.pool_row_to_recv_token.numel() - BLOCK_M
    shared = GroupedGEMMVariableKFlyDSLBackend
    one_out = out is None or isinstance(out, torch.Tensor)
    if one_out and 0 < rows and counts.numel() <= shared.MAX_G_GFX1250:
        src = a if gathered == "a" else b
        # padding rows hold an out-of-range sentinel; masked_k keeps the kernel off them, so any row will do
        row = handle.pool_row_to_recv_token[:rows].clamp(0, src.shape[0] - 1)
        pooled = src.index_select(0, row)
        pa, pb = (pooled, b[:rows].contiguous()) if gathered == "a" else (a[:rows].contiguous(), pooled)
        args = (pa, pb, counts, prefix, True, False, False, None)
        kw = dict(inplace_add_to_out=out is not None, out=out)
        if shared.can_handle(*args, **kw):
            return shared.execute(*args, **kw)
    reason = "a main_grad per weight segment" if not one_out else "a shape the shared kernel does not serve"
    logger.debug(
        f"mega MoE wgrad: [{a.shape[1]}, {b.shape[1]}] over {counts.numel()} experts runs the Mega "
        f"variable-K kernel, not the shared one ({reason})",
        once=True,
    )
    index = {f"{gathered}_index": handle.pool_row_to_recv_token}
    return _variable_k(a, b, prefix, masked_k=counts, out=out, accumulate=int(out is not None), **index)


def _pool_wgrad(out, held):
    """The wgrad of the held micro-batches ``(a, b, prefix, counts)`` (pool order) as one GEMM over all their routed
    rows, into the fp32 ``out``: stored by a step's first write under the gradient-buffer ownership, else added."""
    if len(held) == 1:
        a, b, offs, lens = held[0]
    else:
        a, b, lens, offs = merge_padded_rows(held, BLOCK_M)
    overwrite = grad_ownership.first_write_stores(out, allow_overwrite=True)
    grouped_gemm_bf16_variable_k(a, b, offs, masked_k=lens, out=out, accumulate=2 if overwrite else 1)
    if overwrite:
        grad_ownership.record_overwrite(out, first_write=True)


def _fp32_wgrad(a, b, handle, out):
    """``out[e] += a_pool[e].T @ b_pool[e]`` over expert e's routed rows, ``out`` an fp32 weight ``main_grad``, as the
    grouped GEMM experts' fused wgrad writes it: several micro-batches' writes run as one GEMM
    (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``), which reads and writes ``out`` once for all of them."""
    write = (a, b, handle.num_tokens_per_expert_prefix, handle.num_tokens_per_expert)
    merge = merge_group()
    held = [write]
    if merge > 1:
        held = grad_ownership.merge_writes(out, (a.detach(), b.detach(), *write[2:]), _pool_wgrad, merge)
        if held is None:
            return
    _pool_wgrad(out, held)


def _split_slots(handle, n_own):
    """The handle cut at the first slot expert: ``(own groups, slot groups)``. Both keep the pool's absolute
    row offsets, so the slot groups run on the whole operands with the sliced tables."""
    prefix, counts = handle.num_tokens_per_expert_prefix, handle.num_tokens_per_expert
    own = handle._replace(
        num_tokens_per_expert_prefix=prefix[: n_own + 1], num_tokens_per_expert=counts[:n_own]
    )
    return own, prefix[n_own:], counts[n_own:]


def _wgrad_slots(a, b, handle, prefix, counts, gathered, out, accumulate):
    """The slot experts' ``dW`` into the fp32 gradient slots ``out``: overwritten, or added into when
    ``accumulate`` (a later micro-batch of the same weight generation)."""
    index = {f"{gathered}_index": handle.pool_row_to_recv_token}
    return _variable_k(
        a, b, prefix, masked_k=counts, out=out, fp32_out=1, accumulate=int(accumulate), **index
    )


def _wgrad_balanced(a, b, handle, out, gathered, w, slot_grad):
    """``_wgrad`` over all experts, or with ``slot_grad = (gradient slots, accumulate, own share)`` over the
    own experts that stay, with the slot experts' share written into the gradient slots and the own tokens
    of each lent expert into the fp32 ``own share`` buffer, or straight into an fp32 ``main_grad`` (the own
    ``dW`` rows of a lent expert are zero)."""
    if slot_grad is None:
        return _wgrad(a, b, handle, out, gathered)
    slots_out, accumulate, (share_out, share_prefix, share_counts, kept_counts, share_accumulate) = slot_grad
    own, prefix, counts = _split_slots(handle, w[0].shape[0])
    if slots_out is not None:  # None: no slot of this rank holds an expert
        _wgrad_slots(a, b, handle, prefix, counts, gathered, slots_out, accumulate)
    if share_counts is not None:
        _wgrad_slots(a, b, handle, share_prefix, share_counts, gathered, share_out, share_accumulate)
    return _wgrad(a, b, own._replace(num_tokens_per_expert=kept_counts), out, gathered)


def stage1_forward(x, w1, group, topk_idx, topk_weights, prologue=None, balance_push=None):
    """dispatch + L1 GEMM. Returns ``(l1_out, dispatch_weights, handle)``. ``prologue``: the dispatch prologue of
    these routing weights, launched ahead (:func:`launch_run_dispatch_prologue`), else it runs here."""
    if prologue is None:
        handle, dispatch_weights = run_dispatch_prologue(x, w1, group, topk_idx, topk_weights)
    else:
        if prologue.num_tokens != x.shape[0] or prologue.symm.hidden != x.shape[1]:
            raise ValueError(
                f"the launched dispatch prologue is for {prologue.num_tokens} x {prologue.symm.hidden} tokens, "
                f"got x of shape {tuple(x.shape)}"
            )
        handle, dispatch_weights = finish_dispatch_prologue(prologue)
    return dispatch_gemm_nt_gfx1250(x, w1, handle, balance=balance_push), dispatch_weights, handle


def stage2_forward(
    l1_out: torch.Tensor,
    w2: torch.Tensor,
    handle: DispatchHandle,
    topk_idx: torch.Tensor,
    dispatch_weights: torch.Tensor,
    activation=None,
    fc1_bias: Optional[torch.Tensor] = None,
    fc2_bias: Optional[torch.Tensor] = None,
    balance_push=None,
) -> torch.Tensor:
    """Routing-weighted activation (fc1 bias inside) + L2 GEMM + combine (fc2 bias inside) + reduce."""
    act = swiglu_flydsl_kernel(
        l1_out,
        num_tile_blocks=handle.num_tile_blocks,
        scale=dispatch_weights,
        activation=activation,
        bias=fc1_bias,
        tile_to_expert=handle.tile_to_expert,
    )
    return gemm_combine_nt_gfx1250(
        act, w2, handle, topk_idx, bias=fc2_bias, bias_scale=dispatch_weights, balance=balance_push
    )


def stage2_backward(
    grad_y: torch.Tensor,
    l1_out: torch.Tensor,
    dispatch_weights: torch.Tensor,
    w2: torch.Tensor,
    handle: DispatchHandle,
    activation=None,
    fc1_bias: Optional[torch.Tensor] = None,
    fc2_bias: Optional[torch.Tensor] = None,
    dw2_out: Optional[torch.Tensor] = None,
    balance=None,
    slot_grad=None,
):
    """dispatch dy + L2 dgrad + activation backward + dW2 (+ the bias grads).

    With ``balance`` (the forward's ``BalancePush`` with ``is_first`` False) ``w2`` is the segments
    ``[own, slots]`` the forward read, and ``handle`` is the forward's: the slot tiles read the slot
    weights once W2's ticket is in. ``slot_grad`` is ``(fp32 gradient slots, accumulate)``: the slot
    experts' dW2 goes there and dW2 comes back for the own experts only.

    Returns ``(grad_l1, grad_gate, dW2, d_fc1_bias, d_fc2_bias)``, a bias grad None without its bias.
    With ``dw2_out`` (bf16, w2's shape, e.g. its ``main_grad``; one per segment) dW2 is added into it and
    returned as None."""
    dy = grad_y.contiguous().to(torch.bfloat16)
    grad_act = dispatch_gemm_nt_gfx1250(dy, w2, handle, b_nn=True, balance=balance)
    grad_l1, grad_gate, act_weighted = swiglu_backward_flydsl_kernel(
        grad_act,
        l1_out,
        scale=dispatch_weights,
        return_gate=True,
        return_act_w=True,
        num_tile_blocks=handle.num_tile_blocks,
        activation=activation,
        bias=fc1_bias,
        tile_to_expert=handle.tile_to_expert,
    )
    # the dispatched dy lives in the symm buffer until the next dispatch into it
    token_buffer = get_symm_buffer_for_mega_moe().dispatch_token_buffer
    # dW2[e] = dy_pool[e].T @ act_w[e] -> [E, hidden, inter]
    dW2 = _wgrad_balanced(token_buffer, act_weighted, handle, dw2_out, "a", w2, slot_grad)
    d_fc2_bias = (
        None
        if fc2_bias is None
        else fc2_bias_backward(token_buffer, handle, dispatch_weights, fc2_bias, grad_gate)
    )
    d_fc1_bias = None if fc1_bias is None else fc1_bias_backward(grad_l1, handle, fc1_bias.dtype)
    return (
        grad_l1,
        grad_gate,
        None if dw2_out is not None else _wgrad_by_segment(dW2, w2 if slot_grad is None else w2[0]),
        d_fc1_bias,
        d_fc2_bias,
    )


def stage1_backward(
    grad_l1, saved_x, w1, handle, topk_idx, grad_gate, dw1_out=None, balance=None, slot_grad=None
):
    """L1 dgrad + combine + reduce with the routing-weight gradient, then dW1.

    Returns ``(dx, grad_topk_weights [tokens, topk], dW1)``. With ``dw1_out`` (bf16, w1's shape, e.g.
    its ``main_grad``; one per segment) dW1 is added into it and returned as None. ``balance`` is as in
    ``stage2_backward``: ``w1`` is ``[own, slots]``, ``topk_idx`` the forward's physical routes and ``slot_grad``
    takes the slot experts' dW1."""
    # dW1 reads x again, at every rank: peer copies on a side stream land it in a second receive
    # buffer while the L1 dgrad + combine below runs, instead of a dispatch exposed after it
    x_redispatch = get_x_redispatch(get_symm_buffer_for_mega_moe())
    x_redispatch.push(saved_x.contiguous())
    dx, grad_topk_weights = gemm_combine_nt_gfx1250(
        grad_l1, w1, handle, topk_idx, grad_gate=grad_gate, b_nn=True, balance=balance
    )
    # dW1[e] = grad_l1[e].T @ x_pool[e] -> [E, 2 * inter, hidden]
    x_recv = x_redispatch.wait()
    dW1 = _wgrad_balanced(grad_l1, x_recv, handle, dw1_out, "b", w1, slot_grad)
    dW1 = None if dw1_out is not None else _wgrad_by_segment(dW1, w1 if slot_grad is None else w1[0])
    return dx, grad_topk_weights, dW1


# backward launch: rows per tile capped so a tile stays near 4096 elements, programs per CU for the dw partials
_BWD_TILE_ELEMS = 4096
_MAX_BWD_ROWS = 4
_BWD_PROGRAMS_PER_CU = 4


def _norm_launch(hidden: int):
    block = triton.next_power_of_2(hidden)
    return block, max(1, min(_MAX_BWD_ROWS, _BWD_TILE_ELEMS // block)), max(1, min(16, block // 256))


def stage2_post_norm_forward(
    l1_out: torch.Tensor,
    w2: torch.Tensor,
    handle: DispatchHandle,
    topk_idx: torch.Tensor,
    dispatch_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    activation=None,
    overlap: bool = True,
):
    """Activation + L2 GEMM + combine, the post norm with the routing weight applied per row in the combine's fold.
    With ``overlap`` the GEMM and the combine are one launch (``gemm_combine_nt_gfx1250``), whose combine folds and
    sends each pool block once its tiles are done, as the standard stage2 does; without, the L2 output comes from
    the standalone grouped GEMM first and the combine runs after it (``combine_only_gfx1250``).

    Returns ``(y [tokens, hidden], act, l2, rstd)``: ``act`` (the unweighted activation, dW2's operand), ``l2``
    (the L2 output before the norm) and ``rstd`` (per pool row) for :func:`stage2_post_norm_backward`."""
    act = swiglu_flydsl_kernel(
        l1_out, num_tile_blocks=handle.num_tile_blocks, scale=None, activation=activation
    )
    # the combine's fold normalizes and weights each routed row as it reads it, once, and keeps its rstd
    post_norm = (norm_weight.contiguous(), dispatch_weights, float(eps))
    if overlap:
        y, l2, rstd = gemm_combine_nt_gfx1250(act, w2, handle, topk_idx, post_norm=post_norm)
    else:
        l2 = grouped_gemm_bf16_nt(act, w2, handle.num_tokens_per_expert_prefix)
        y, l2, rstd = combine_only_gfx1250(l2, handle, topk_idx, post_norm=post_norm)
    return y, act, l2, rstd


def _post_norm_backward_rows(
    token_buffer, l2, rstd, dispatch_weights, norm_weight, handle, need_norm_weight_grad
):
    """The norm's backward over the pool rows, in Triton, once dy has landed in ``token_buffer``.
    Returns ``(dl2, grad_gate, d_norm_weight)``."""
    rows, hidden = l2.shape
    num_recv = token_buffer.shape[0]
    dl2 = torch.empty_like(l2)
    grad_gate = torch.empty(rows, dtype=torch.float32, device=l2.device)
    n_prog = max(
        1, min(rows, _BWD_PROGRAMS_PER_CU * torch.cuda.get_device_properties(l2.device).multi_processor_count)
    )
    dwp = None
    if need_norm_weight_grad:
        dwp = (torch.empty if rows else torch.zeros)((n_prog, hidden), dtype=torch.float32, device=l2.device)
    if rows:
        block, block_t, warps = _norm_launch(hidden)
        mega_post_norm_bwd_kernel[(n_prog,)](
            l2,
            norm_weight.contiguous(),
            dispatch_weights,
            handle.pool_row_to_recv_token,
            token_buffer,
            rstd,
            dl2,
            grad_gate,
            dwp if need_norm_weight_grad else rstd,
            rows,
            num_recv,
            hidden,
            triton.cdiv(triton.cdiv(rows, block_t), n_prog),
            l2.stride(0),
            token_buffer.stride(0),
            dl2.stride(0),
            BLOCK_T=block_t,
            BLOCK_H=block,
            HAS_DW=need_norm_weight_grad,
            num_warps=warps,
        )
    d_norm_weight = dwp.sum(0).to(norm_weight.dtype) if need_norm_weight_grad else None
    return dl2, grad_gate, d_norm_weight


# The fused post-norm backward pays the norm's backward in its dgrad tiles; it beats the separate steps only with
# many local experts (balanced routing: -0.05 ms at 64 experts per GPU, +0.18 / +0.26 / +0.21 ms at 32 / 16 / 8).
# A rule on the local expert count alone gives every rank the same path without exchanging anything: ranks taking
# different paths left the Mega state inconsistent and a later launch deadlocked, and agreeing on a data-dependent
# choice cost a device sync per backward.
_POST_NORM_FUSED_DGRAD_MIN_LOCAL_EXPERTS = 64


def stage2_post_norm_backward(
    grad_y: torch.Tensor,
    l1_out: torch.Tensor,
    act: torch.Tensor,
    l2: torch.Tensor,
    rstd: torch.Tensor,
    dispatch_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    w2: torch.Tensor,
    handle: DispatchHandle,
    activation=None,
    need_norm_weight_grad: bool = True,
    dw2_out: Optional[torch.Tensor] = None,
    overlap: bool = True,
):
    """dy dispatch + post-norm backward + L2 dgrad + activation backward + dW2. With ``overlap`` and at least
    ``_POST_NORM_FUSED_DGRAD_MIN_LOCAL_EXPERTS`` local experts, the dispatch, the norm's backward (in the dgrad tiles)
    and the dgrad are one launch, so the dispatch hides behind the dgrad as in the standard stage2; otherwise the
    dispatch, the norm's backward in Triton and the dgrad run one after another. The choice depends on the expert
    count alone, so every rank takes the same path with no exchange.

    Returns ``(grad_l1, grad_gate, dW2, d_norm_weight)``: ``grad_gate`` (f32 per pool row) is the routing-weight
    gradient stage1's backward combines into ``grad_topk_weights``. With ``dw2_out`` (bf16, w2's shape) dW2 is
    added into it and returned as None."""
    dy = grad_y.contiguous().to(torch.bfloat16)
    prefix, counts = handle.num_tokens_per_expert_prefix, handle.num_tokens_per_expert
    fused = (
        overlap
        and w2.shape[0] >= _POST_NORM_FUSED_DGRAD_MIN_LOCAL_EXPERTS
        and dispatch_post_norm_dgrad_fits(w2.shape[2], dy.device)
    )
    if fused:
        grad_act, dl2, grad_gate, d_norm_weight = dispatch_post_norm_dgrad_gfx1250(
            dy, handle, l2, rstd, dispatch_weights, norm_weight, w2, need_norm_weight_grad
        )
    else:
        dl2, grad_gate, d_norm_weight = _post_norm_backward_rows(
            get_dispatch_push(get_symm_buffer_for_mega_moe()).bf16(dy),
            l2,
            rstd,
            dispatch_weights,
            norm_weight,
            handle,
            need_norm_weight_grad,
        )
        grad_act = grouped_gemm_bf16_nn(dl2, w2, prefix)
    grad_l1 = swiglu_backward_flydsl_kernel(
        grad_act, l1_out, handle.num_tile_blocks, scale=None, activation=activation
    )
    # dW2[e] = dl2[e].T @ act[e] -> [E, hidden, inter], over expert e's routed rows only
    if dw2_out is not None and dw2_out.dtype == torch.float32:
        _fp32_wgrad(dl2, act, handle, dw2_out)
        return grad_l1, grad_gate, None, d_norm_weight
    dW2 = _variable_k(dl2, act, prefix, masked_k=counts, out=dw2_out, accumulate=int(dw2_out is not None))
    return grad_l1, grad_gate, None if dw2_out is not None else dW2.to(w2.dtype), d_norm_weight


def stage1_backward_fp32_accum(grad_l1, saved_x, w1, handle, topk_idx, grad_gate, dw1_out):
    """:func:`fused_mega_moe_gfx1250_impl.stage1_backward` with dW1 added into an fp32 ``dw1_out``.

    The bf16 Mega variable-K accumulates into bf16 only; the generic gfx1250 variable-K accumulates into fp32 but
    reads its operands in pool order, so the redispatched x is gathered into pool order first (padding rows take
    an arbitrary row: the per-expert counts leave them out of the contraction). Returns ``(dx, grad_topk_weights)``.
    """
    x_redispatch = get_x_redispatch(get_symm_buffer_for_mega_moe())
    x_redispatch.push(saved_x.contiguous())
    dx, grad_topk_weights = gemm_combine_nt_gfx1250(
        grad_l1, w1, handle, topk_idx, grad_gate=grad_gate, b_nn=True
    )
    x_recv = x_redispatch.wait()
    rows = grad_l1.shape[0]
    idx = handle.pool_row_to_recv_token[:rows].clamp_max(x_recv.shape[0] - 1).long()
    x_pool = x_recv.index_select(0, idx)
    # dW1[e] = grad_l1[e].T @ x_pool[e] -> [E, 2 * inter, hidden]
    _fp32_wgrad(grad_l1, x_pool, handle, dw1_out)
    return dx, grad_topk_weights
