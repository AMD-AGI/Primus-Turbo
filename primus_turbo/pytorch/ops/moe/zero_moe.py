###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroMoE: the expert part of an MoE layer under expert parallelism, as one autograd op built from
parts that each do one thing:

    ZeroEP dispatch -> grouped GEMM (fc1) -> gated activation -> grouped GEMM (fc2) -> ZeroEP combine

The tokens and the partial sums move on the SDMA copy engines (``ZeroEPPool``), so the GEMMs keep the
compute units; nothing here fuses communication into a GEMM kernel. What the op adds to calling the
parts one after another is the order of its backward: the combine of the input gradient is posted as
soon as the fc1 input gradient exists, and both weight gradients run while the engines move it.

Any hidden / intermediate size the grouped GEMM takes, any number of ranks and experts ZeroEP takes,
any activation: a ``GLUActivation``, or a callable ``(fc1_out [rows, 2I], probs [rows, 1]) -> [rows, I]``
written in differentiable torch ops (its backward is autograd's).
"""

from typing import Callable, Optional, Union

import torch
from torch.distributed import ProcessGroup

from primus_turbo.flydsl.utils.glu_activation import GLUActivation
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.kernels.gemm.gemm_impl import gemm_impl
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import grouped_gemm_impl
from primus_turbo.pytorch.kernels.moe.zero_ep_impl import ZeroEPPool
from primus_turbo.pytorch.ops.activation import swiglu_with_probs
from primus_turbo.pytorch.ops.grouped_gemm import _bgrad_grouped_gemm_impl_wrapper
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum

__all__ = ["GLUActivation", "zero_moe"]

Activation = Union[None, GLUActivation, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]


def _clamp_st(v: torch.Tensor, lo, hi) -> torch.Tensor:
    """``v.clamp(lo, hi)`` whose gradient passes on the bounds too."""
    inside = torch.ones_like(v, dtype=torch.bool)
    if lo is not None:
        inside &= v >= lo
    if hi is not None:
        inside &= v <= hi
    return torch.where(inside, v, v.detach().clamp(lo, hi))


def _activate(fc1_out: torch.Tensor, probs: torch.Tensor, activation: Activation) -> torch.Tensor:
    """The gated activation times the routing prob of each row; differentiable in both."""
    if activation is None:  # SiLU-SwiGLU, Turbo's fused kernel
        return swiglu_with_probs(fc1_out, probs, None)
    if not isinstance(activation, GLUActivation):
        return activation(fc1_out, probs)
    a = activation
    gate, up = fc1_out.float().chunk(2, dim=-1)
    if a.gate_tanh_bound is not None:
        gate_lin = a.gate_tanh_bound * torch.tanh(gate / a.gate_tanh_bound)
    else:
        if a.gate_clamp_lo is not None or a.gate_clamp_hi is not None:
            gate = _clamp_st(gate, a.gate_clamp_lo, a.gate_clamp_hi)
        gate_lin = gate
    if a.up_tanh_bound is not None:
        up = a.up_tanh_bound * torch.tanh(up / a.up_tanh_bound)
    elif a.up_clamp is not None:
        up = _clamp_st(up, -a.up_clamp, a.up_clamp)
    return (gate_lin * torch.sigmoid(a.alpha * gate) * (up + a.glu_offset) * probs).to(fc1_out.dtype)


def _gemm(a, w, lens, offs, transpose_w: bool):
    """Rows of expert e times ``w[e]ᵀ`` (``transpose_w``) or ``w[e]``."""
    if w.size(0) == 1:
        if a.size(0) == 0:
            return a.new_zeros(0, w.size(1) if transpose_w else w.size(2))
        return gemm_impl(
            a, False, w[0], transpose_w, a.dtype, False, default_backend=BackendType.HIPBLASLT.value
        )
    return grouped_gemm_impl(
        a,
        w,
        lens,
        offs,
        trans_a=False,
        trans_b=transpose_w,
        num_cu=None,
        default_backend=BackendType.TRITON.value,
        maybe_pre_sync=transpose_w,
    )


def _wgrad(a, grad, w, lens, offs, accum: bool, main_grad):
    """d/dw of ``_gemm(a, w, transpose_w=True)``: ``gradᵀ a`` per expert, [E, out, in]."""
    if a.size(0) == 0:
        return _get_dummy_wgrad(w.shape, w.dtype) if accum else torch.zeros_like(w)
    return _bgrad_grouped_gemm_impl_wrapper(
        a,
        grad,
        lens,
        offs,
        trans_a=True,
        trans_b=False,
        trans_c=True,
        num_cu=None,
        default_backend=BackendType.TRITON.value,
        inplace_add_to_out=accum,
        out=main_grad,
    )


def _rows_to_experts(lens: torch.Tensor) -> torch.Tensor:
    return torch.repeat_interleave(torch.arange(lens.numel(), device=lens.device), lens)


class ZeroMoEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, topk_weights, w1, w2, fc1_bias, fc2_bias, topk_idx, pool, activation, pattern):
        t = pool.dispatch(x, topk_idx, topk_weights)
        recv = pool.wait(t)
        probs = pool.permuted_probs(t).unsqueeze(-1)
        lens, offs = recv.group_lens, recv.group_offs
        rows = _rows_to_experts(lens) if fc1_bias is not None or fc2_bias is not None else None

        fc1 = _gemm(recv.x, w1, lens, offs, True)
        if fc1_bias is not None:
            fc1 = (fc1.float() + fc1_bias[rows]).to(fc1.dtype)
        with torch.no_grad():
            h = _activate(fc1, probs, activation)
        fc2 = _gemm(h, w2, lens, offs, True)
        if fc2_bias is not None:
            fc2 = (fc2.float() + fc2_bias[rows] * probs).to(fc2.dtype)
        pool.combine_post(fc2, t, weighted=False)
        y = pool.combine_final(t)

        if not any(ctx.needs_input_grad):
            pool.release(t)
            return y
        ctx.pool, ctx.transfer, ctx.activation = pool, t, activation
        ctx.accum1, ctx.main_grad1 = _setup_fused_grad_accum(w1, pattern)
        ctx.accum2, ctx.main_grad2 = _setup_fused_grad_accum(w2, pattern)
        ctx.has_bias = (fc1_bias is not None, fc2_bias is not None)
        ctx.save_for_backward(recv.x, fc1, h, probs, lens, offs, w1, w2, fc2_bias)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        pool, t = ctx.pool, ctx.transfer
        x_recv, fc1, h, probs, lens, offs, w1, w2, fc2_bias = ctx.saved_tensors
        if grad_y is None:
            pool.release(t)
            return (None,) * 10
        # the output gradient of every (token, k), at the row its token went to
        g = pool.replay(grad_y.to(pool.dtype).contiguous(), t)
        g_fc2 = pool.wait(g).x
        rows = _rows_to_experts(lens) if any(ctx.has_bias) else None

        g_h = _gemm(g_fc2, w2, lens, offs, False)
        with torch.enable_grad():
            fc1_leaf, probs_leaf = fc1.detach().requires_grad_(), probs.detach().requires_grad_()
            g_fc1, g_probs = torch.autograd.grad(
                _activate(fc1_leaf, probs_leaf, ctx.activation), (fc1_leaf, probs_leaf), g_h
            )
        g_probs = g_probs.float().reshape(-1)
        if ctx.has_bias[1]:
            g_probs = g_probs + (g_fc2.float() * fc2_bias[rows]).sum(-1)
        g_fc1 = g_fc1.to(fc1.dtype).contiguous()
        g_x_recv = _gemm(g_fc1, w1, lens, offs, False)

        # The input gradient starts back to its tokens; the weight gradients run meanwhile.
        pool.combine_post(g_x_recv, g, weighted=False, grad_permuted_probs=g_probs.contiguous())
        g_w2 = (
            _wgrad(h, g_fc2, w2, lens, offs, ctx.accum2, ctx.main_grad2) if ctx.needs_input_grad[3] else None
        )
        g_w1 = (
            _wgrad(x_recv, g_fc1, w1, lens, offs, ctx.accum1, ctx.main_grad1)
            if ctx.needs_input_grad[2]
            else None
        )
        g_b1 = g_b2 = None
        if ctx.has_bias[0] and ctx.needs_input_grad[4]:
            g_b1 = torch.zeros(w1.size(0), w1.size(1), dtype=torch.float32, device=fc1.device)
            g_b1.index_add_(0, rows, g_fc1.float())
        if ctx.has_bias[1] and ctx.needs_input_grad[5]:
            g_b2 = torch.zeros(w2.size(0), w2.size(1), dtype=torch.float32, device=fc1.device)
            g_b2.index_add_(0, rows, g_fc2.float() * probs)
        g_x, g_topk_weights = pool.combine_final(g)
        pool.release(g, t)
        return g_x, g_topk_weights, g_w1, g_w2, g_b1, g_b2, None, None, None, None


def zero_moe(
    group: ProcessGroup,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    activation: Activation = None,
    fc1_bias: Optional[torch.Tensor] = None,
    fc2_bias: Optional[torch.Tensor] = None,
    max_tokens: Optional[int] = None,
    fuse_wgrad_accum_pattern: Optional[str] = None,
    pool: Optional[ZeroEPPool] = None,
) -> torch.Tensor:
    """``y[t] = sum_k p[t, k] (act(x[t] @ w1[e]ᵀ + fc1_bias[e]) @ w2[e]ᵀ + fc2_bias[e])``, ``e = topk_idx[t, k]``,
    with the experts spread over the ranks of ``group``: this rank owns experts
    ``[rank * E_local, (rank + 1) * E_local)``.

    Args:
        x: [T, H] bf16; topk_idx: [T, K] global expert ids (-1: no expert); topk_weights: [T, K].
        w1: [E_local, 2I, H], the gate rows then the up rows; w2: [E_local, H, I].
        activation: None for SiLU-SwiGLU, a ``GLUActivation``, or a callable ``(fc1_out, probs) -> h``.
        fc1_bias: [E_local, 2I], fc2_bias: [E_local, H], fp32 (Megatron's TEGroupedMLP semantics).
        max_tokens: the largest T of any call on this group and shape (default: this call's), which
            sizes the shared ``ZeroEPPool``; or pass the ``pool``.
        fuse_wgrad_accum_pattern: as the grouped GEMM's ``fuse_bgrad_accum_pattern``.

    Differentiable in x, topk_weights, the weights and the biases. A forward that needs gradients
    holds its dispatch in the pool until its backward. Returns [T, H] bf16.
    """
    assert x.dim() == 2 and w1.dim() == 3 and w2.dim() == 3, "x [T, H], w1 [E, 2I, H], w2 [E, H, I]"
    assert w1.size(2) == x.size(1) == w2.size(1) and w1.size(1) == 2 * w2.size(2) and w1.size(0) == w2.size(0)
    if pool is None:
        pool = ZeroEPPool.get(
            group,
            num_experts=w1.size(0) * group.size(),
            num_topk=topk_idx.size(-1),
            hidden=x.size(1),
            max_tokens=max_tokens or x.size(0),
            dtype=x.dtype,
        )
    return ZeroMoEFunction.apply(
        x,
        topk_weights.float(),
        w1,
        w2,
        fc1_bias,
        fc2_bias,
        topk_idx.to(torch.int64),
        pool,
        activation,
        fuse_wgrad_accum_pattern,
    )
