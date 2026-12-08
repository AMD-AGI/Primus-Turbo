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

__all__ = ["adaln_modulate_bsh", "adaln_modulate_bsh_alias", "ln_gated_residual_bsh"]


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
