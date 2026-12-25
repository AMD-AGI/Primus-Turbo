###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Single-pass backward of the Wan AdaLN LayerNorm family, [B, S, H] layout (bf16 activations, fp32 per-batch modulation).

Wan's transformer block runs three LayerNorms per block (diffusers ``WanTransformerBlock.forward``):

  norm1:  y = LN(x.float()) * (1 + scale) + shift                    -> self-attention input
  norm2:  h2 = (h1.float() + attn * gate).bf16 ; n2 = LN(h2.float(); gamma, beta).bf16   -> cross-attention input
  norm3:  y = LN(x.float()) * (1 + c_scale) + c_shift                -> FFN input

Inductor compiles each backward into two passes over the activations (the per-batch column reductions dscale / dshift /
dgate and the per-row reductions of dx do not mix-order-fuse), and the norm2 chain additionally materialises two activation-sized fp32
tensors. Here a program owns one batch element, a slice of S (strided over S) and all of H, so the row reductions of dx and
the column reductions share one read of grad_output and x; per-slice fp32 partials are reduced in a fixed order by a second
tiny kernel. The design follows the single-pass backward of ``adaln_ln_modulate_kernel.py`` (Flux, S-major layout), adapted to
[B, S, H] and extended with (a) an optional residual gradient added to dx in registers (norm3: the residual path's gradient
arrives at the same tensor) and (b) the norm2 variant: LayerNorm with weight/bias, the gated-residual gradients
(d attn = dh2 * gate, dgate = sum_t dh2 * attn) and dgamma / dbeta in the same pass.

Numerics follow the compiled path: fp32 math, a single bf16 rounding at the dx / d-attn stores (Inductor does not round
between the fused backward ops); partial sums are regrouped, so dscale / dshift / dgate / dgamma / dbeta differ from the
two-kernel path at fp32 summation-order level.

Operators (``primus_turbo::adaln_ln_bwd_bsh``, ``primus_turbo::ln2_gate_bwd_bsh``) are registered with fake implementations
so torch.compile traces through them. The forward expressions are left to the caller (plain torch ops that Inductor keeps
fused with their neighbours); ``AdaLNModulate`` (optionally aliasing its input) / ``LNGatedResidual`` are thin autograd functions
whose backward calls these operators.

Row-chunked variants (``adaln_modulate_bsh_rows_alias``, ``adaln_modulate_bsh_rows_split``; operator
``primus_turbo::adaln_ln_bwd_bsh_rows``): the same forward and operand contract as ``adaln_modulate_bsh_alias``, with a
backward of another shape, for the Flux blocks' [B, S, H] streams. A program owns ``rows`` consecutive rows of one batch
element and computes dx, dscale and dshift together, the per-chunk column sums being reduced in a fixed order by a second
tiny kernel, where the slice backward above takes one row per step and ``NS = 64`` slices of S per batch element. The partial
buffers are an eighth of a bf16 activation at 32 rows per chunk (S = 256) instead of one activation's worth, and the rows of a
chunk are pipelined. What the slice backward does not have: ``adaln_modulate_bsh_rows_split`` returns the modulated stream
twice, for a stream with two consumers (the single block's attention and MLP projections), and the backward adds their two
gradients in registers; ``res_rows=T`` returns the residual alias as the two views ``x[:, :T]`` and ``x[:, T:]`` (a stream
that is the concatenation of two, as the single block's text and image tokens), whose two gradients come to the backward as
they are, so a caller whose two residual streams are consumed separately never joins them into one [B, S, H] tensor.
Numerics: fp32 math, one bf16 rounding at the dx store; dscale / dshift differ from the slice backward at the level of fp32
summation order.
"""

import torch

from primus_turbo.pytorch.kernels.normalization.adaln_ln_modulate_bwd_bsh_impl import (
    NS_LN2,
    NS_LN_MOD,
    adaln_check_bsh,
    adaln_check_cuda,
    adaln_check_mod,
    adaln_check_ns,
)
from primus_turbo.pytorch.kernels.normalization.adaln_ln_modulate_bwd_bsh_rows_impl import (
    ROWS_CHOICES,
    adaln_rows_check,
    default_rows,
)

__all__ = [
    "adaln_modulate_bsh",
    "adaln_modulate_bsh_alias",
    "adaln_modulate_bsh_rows_alias",
    "adaln_modulate_bsh_rows_split",
    "ln_gated_residual_bsh",
]


class AdaLNModulate(torch.autograd.Function):
    """y = (LN(x.float()) * scale_p1 + shift).to(x.dtype); the backward is the single-pass operator.

    ``scale_p1`` is (1 + scale), computed by the caller. With ``alias=True`` the function also returns ``x`` itself as a
    second output; consumers of that output (the residual path) send their gradient into the same backward call, which
    then adds it to dx in registers (norm3: Inductor's compiled backward fuses exactly this add).
    """

    @staticmethod
    def forward(ctx, x, scale_p1, shift, eps, ns, alias):
        adaln_check_bsh(x, "AdaLNModulate")
        adaln_check_mod(scale_p1, x, "AdaLNModulate.scale")
        adaln_check_mod(shift, x, "AdaLNModulate.shift")
        adaln_check_ns(ns, "AdaLNModulate")
        adaln_check_cuda(x, "AdaLNModulate")
        H = x.shape[2]
        out, mean, rstd = torch.native_layer_norm(x.float(), (H,), None, None, eps)
        y = (out * scale_p1 + shift).to(x.dtype)
        ctx.save_for_backward(x, mean, rstd, scale_p1)
        ctx.ns = ns
        ctx.alias = alias
        if alias:
            return y, x.view_as(x)
        return y

    @staticmethod
    def backward(ctx, gy, galias=None):
        x, mean, rstd, scale_p1 = ctx.saved_tensors
        r = galias if ctx.alias else None
        dx, dscale, dshift = torch.ops.primus_turbo.adaln_ln_bwd_bsh(gy, x, r, mean, rstd, scale_p1, ctx.ns)
        return dx, dscale, dshift, None, None, None


class LNGatedResidual(torch.autograd.Function):
    """h2 = (h1.float() + attn * gate).to(h1.dtype); n2 = LN(h2.float(); gamma, beta).to(h1.dtype). Returns (h2, n2).

    The gradient of h2 from the cross-attention residual path arrives as ``gh2`` and is added to the LayerNorm gradient in
    registers; the backward returns dh1 (= dh2), d attn (= dh2 * gate), dgate, dgamma, dbeta in one pass. ``beta`` may be
    None (LayerNorm without bias; no dbeta).
    """

    @staticmethod
    def forward(ctx, h1, attn, gate, gamma, beta, eps, ns):
        adaln_check_bsh(h1, "LNGatedResidual")
        B, S, H = h1.shape
        if attn.shape != h1.shape or not attn.is_floating_point():
            raise ValueError(
                f"LNGatedResidual: attn must be a floating-point tensor of h1's shape {tuple(h1.shape)}, "
                f"got {tuple(attn.shape)} {attn.dtype}"
            )
        adaln_check_mod(gate, h1, "LNGatedResidual.gate")
        if gamma is None:
            raise ValueError("LNGatedResidual: gamma is required (beta may be None)")
        for name, t in (("attn", attn), ("gamma", gamma), ("beta", beta)):
            if t is not None and t.device != h1.device:
                raise ValueError(f"LNGatedResidual: {name} must be on {h1.device}, got device {t.device}")
        for name, t in (("gamma", gamma), ("beta", beta)):
            if t is not None and (t.shape != (H,) or not t.is_floating_point()):
                raise ValueError(
                    f"LNGatedResidual: {name} must be a floating-point [H] = [{H}] tensor, "
                    f"got {tuple(t.shape)} {t.dtype}"
                )
        adaln_check_ns(ns, "LNGatedResidual")
        adaln_check_cuda(h1, "LNGatedResidual")
        h2 = (h1.float() + attn * gate).to(h1.dtype)
        out, mean, rstd = torch.native_layer_norm(
            h2.float(), (H,), gamma.float(), beta.float() if beta is not None else None, eps
        )
        n2 = out.to(h1.dtype)
        ctx.save_for_backward(h2, attn, gate, gamma, mean, rstd)
        ctx.ns = ns
        ctx.beta_dtype = beta.dtype if beta is not None else None
        return h2, n2

    @staticmethod
    def backward(ctx, gh2, gn2):
        h2, attn, gate, gamma, mean, rstd = ctx.saved_tensors
        dh, da, dgate, dgamma, dbeta = torch.ops.primus_turbo.ln2_gate_bwd_bsh(
            gn2, gh2, h2, attn, mean, rstd, gamma, gate, ctx.ns
        )
        dbeta = dbeta.to(ctx.beta_dtype) if ctx.beta_dtype is not None else None
        return dh, da, dgate, dgamma.to(gamma.dtype), dbeta, None, None


def _as_b1h(t, x):
    """A [B, H] modulation tensor as [B, 1, H] (a view, so its gradient comes back as [B, H]); others unchanged."""
    if isinstance(t, torch.Tensor) and x.dim() == 3 and t.shape == (x.shape[0], x.shape[2]):
        return t.unsqueeze(1)
    return t


def adaln_modulate_bsh(x, scale_p1, shift, eps=1e-6, ns=None):
    """``(LayerNorm(x.float()) * scale_p1 + shift).to(x.dtype)`` without LayerNorm weights (adaLN modulation, the Wan
    norm1 / norm3 pattern), with a single-pass Triton backward. The forward is plain torch ops.

    Args:
        x: ``[B, S, H]`` contiguous BF16 CUDA tensor, ``H <= 8192``.
        scale_p1: ``(1 + scale)``, FP32 ``[B, 1, H]`` or ``[B, H]`` on x's device; its gradient has the same shape.
        shift: FP32 ``[B, 1, H]`` or ``[B, H]`` on x's device; its gradient has the same shape.
        eps: LayerNorm epsilon.
        ns: programs per batch element along S in the backward, a positive int (None: the tuned default).
    """
    ns = NS_LN_MOD if ns is None else ns
    return AdaLNModulate.apply(x, _as_b1h(scale_p1, x), _as_b1h(shift, x), eps, ns, False)


def adaln_modulate_bsh_alias(x, scale_p1, shift, eps=1e-6, ns=None):
    """``adaln_modulate_bsh`` that also returns ``x`` itself: ``(y, x_alias)``.

    Use ``x_alias`` for the residual path; its gradient is then added to dx inside the backward kernel instead of by a
    separate accumulation. Arguments as in ``adaln_modulate_bsh``.
    """
    ns = NS_LN_MOD if ns is None else ns
    return AdaLNModulate.apply(x, _as_b1h(scale_p1, x), _as_b1h(shift, x), eps, ns, True)


def ln_gated_residual_bsh(h1, attn, gate, gamma, beta, eps=1e-6, ns=None):
    """Gated residual + affine LayerNorm (the Wan norm2 pattern), with a single-pass Triton backward.

    Returns ``(h2, n2)`` with ``h2 = (h1.float() + attn * gate).to(h1.dtype)`` and
    ``n2 = LayerNorm(h2.float(); gamma, beta).to(h1.dtype)``. The forward is plain torch ops.

    Args:
        h1: ``[B, S, H]`` contiguous BF16 CUDA tensor, ``H <= 8192``.
        attn: floating-point tensor of h1's shape on h1's device.
        gate: FP32 ``[B, 1, H]`` or ``[B, H]`` on h1's device; its gradient has the same shape.
        gamma: ``[H]`` LayerNorm weight.
        beta: ``[H]`` LayerNorm bias, or None.
        eps: LayerNorm epsilon.
        ns: programs per batch element along S in the backward, a positive int (None: the tuned default).
    """
    ns = NS_LN2 if ns is None else ns
    return LNGatedResidual.apply(h1, attn, _as_b1h(gate, h1), gamma, beta, eps, ns)


# ---------------------------------------------------------------------------------------------------------------------
# row-chunked variants
# ---------------------------------------------------------------------------------------------------------------------


def _check_res_rows(x, res_rows, alias):
    if res_rows is None:
        return
    if (
        isinstance(res_rows, bool)
        or not isinstance(res_rows, int)
        or not alias
        or not 0 < res_rows < x.shape[1]
    ):
        raise ValueError(
            f"AdaLNModulateRows: res_rows must be None or an int with 0 < res_rows < S (S = {x.shape[1]}) and is for the "
            f"residual alias (adaln_modulate_bsh_rows_alias / _split), got {res_rows!r}"
        )


def _chunk_rows(x, rows):
    """``rows``, or the shape-aware default (an ``x`` that is not [B, S, H] is left to the operand checks)."""
    if rows is not None:
        return rows
    return default_rows(x.shape[0], x.shape[1], x.device) if x.dim() == 3 else ROWS_CHOICES[-1]


class AdaLNModulateRows(torch.autograd.Function):
    """y = (LN(x.float()) * scale_p1 + shift).to(x.dtype); the backward is the row-chunked operator.

    ``scale_p1`` is (1 + scale), computed by the caller. With ``split=True`` the function returns ``y`` and a second
    alias ``y.view_as(y)`` (one per consumer of the modulated stream): autograd then hands the two consumers' gradients
    to the backward separately and the kernel sums them in registers, where a single ``y`` would make the caller's
    graph sum them in a kernel of its own. With ``alias=True`` the function also returns ``x`` itself as the last output,
    whose gradient the backward adds to dx in registers; with ``res_rows=T`` (0 < T < S) that output is two: the views
    ``x[:, :T]`` and ``x[:, T:]``, each with its own gradient.
    """

    @staticmethod
    def forward(ctx, x, scale_p1, shift, eps, rows, alias, split, res_rows):
        adaln_rows_check(x, scale_p1, shift, rows, "AdaLNModulateRows")
        _check_res_rows(x, res_rows, alias)
        adaln_check_cuda(x, "AdaLNModulateRows")
        H = x.shape[2]
        out, mean, rstd = torch.native_layer_norm(x.float(), (H,), None, None, eps)
        y = (out * scale_p1 + shift).to(x.dtype)
        ctx.save_for_backward(x, mean, rstd, scale_p1)
        ctx.rows = rows
        ctx.alias = alias
        ctx.split = split
        ctx.res_rows = res_rows
        outs = [y]
        if split:
            outs.append(y.view_as(y))
        if alias and res_rows:
            outs += [x[:, :res_rows], x[:, res_rows:]]
        elif alias:
            outs.append(x.view_as(x))
        return tuple(outs) if len(outs) > 1 else y

    @staticmethod
    def backward(ctx, *grads):
        x, mean, rstd, scale_p1 = ctx.saved_tensors
        gy = grads[0]
        gy2 = grads[1] if ctx.split else None
        if ctx.alias and ctx.res_rows:
            r, r2 = grads[-2], grads[-1]
        else:
            r, r2 = (grads[-1] if ctx.alias else None), None
        dx, dscale, dshift = torch.ops.primus_turbo.adaln_ln_bwd_bsh_rows(
            gy, x, r, mean, rstd, scale_p1, ctx.rows, gy2, r2
        )
        return dx, dscale, dshift, None, None, None, None, None


def adaln_modulate_bsh_rows_alias(x, scale_p1, shift, eps=1e-6, rows=None, res_rows=None):
    """``adaln_modulate_bsh_alias`` with the row-chunked backward: ``(y, x_alias)``, ``y = (LayerNorm(x.float()) * scale_p1
    + shift).to(x.dtype)`` and ``x`` itself for the residual path, whose gradient is added to dx inside the backward kernel.
    With ``res_rows=T`` the result is ``(y, x[:, :T], x[:, T:])``: use each part for its own residual path (a stream that is
    two concatenated streams); the backward takes their two gradients as they come, where one alias makes the caller's graph
    join them into one [B, S, H] tensor first. The aliases are views of ``x`` (and ``y_b`` of ``y``): do not modify them in
    place, autograd refuses a view of a custom Function's output modified in place and ``x`` is saved for the backward.

    Args:
        x: ``[B, S, H]`` contiguous BF16 CUDA tensor, ``H <= 8192``.
        scale_p1: ``(1 + scale)``, FP32 ``[B, 1, H]`` or ``[B, H]`` on x's device; its gradient has the same shape.
        shift: FP32 ``[B, 1, H]`` or ``[B, H]`` on x's device; its gradient has the same shape.
        eps: LayerNorm epsilon.
        rows: rows per program in the backward, a positive even int (None: ``default_rows(B, S, x.device)``, the largest
            chunk that still gives one program per compute unit of x's device).
        res_rows: ``None`` or ``0 < T < S``, see above.
    """
    return AdaLNModulateRows.apply(
        x, _as_b1h(scale_p1, x), _as_b1h(shift, x), eps, _chunk_rows(x, rows), True, False, res_rows
    )


def adaln_modulate_bsh_rows_split(x, scale_p1, shift, eps=1e-6, rows=None, res_rows=None):
    """``adaln_modulate_bsh_rows_alias`` for a modulated stream with two consumers: ``(y_a, y_b, x_alias)`` with ``y_b`` an
    alias of ``y_a`` (same values and storage). Feed one consumer with each: the backward sums their two gradients in
    registers (``dy = dy_a + dy_b``) instead of the caller's graph summing them in a separate pass over [B, S, H]. With
    ``res_rows=T`` the residual alias is two views, ``(y_a, y_b, x[:, :T], x[:, T:])``. Arguments as in
    ``adaln_modulate_bsh_rows_alias``.
    """
    return AdaLNModulateRows.apply(
        x, _as_b1h(scale_p1, x), _as_b1h(shift, x), eps, _chunk_rows(x, rows), True, True, res_rows
    )
