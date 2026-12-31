###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Custom ops of the fused LayerNorm + modulate (``ln_modulate``): ``layer_norm(x) * (1 + scale) + shift`` for
``x`` ``[S, B, H]`` and ``[B, H]`` scale and shift, LayerNorm without affine parameters.

Origin: the forward kernel and the two-kernel backward are Primus's existing LayerNorm + AdaLN-modulate Triton
kernels (the Flux diffusion module's ``fused_ln_modulate``), moved here from Primus; the single-pass
backward, the two-term ``ln_modulate_backward2`` and the strided scale / shift read are additions.

Interface: the torch ops below with an int ``opts`` bitmask are the interface a framework such as Primus calls
(one compiled custom op covers every variant, and an int traces stably under ``torch.compile``); end users call
:func:`primus_turbo.pytorch.ops.normalization.ln_modulate`, which builds ``opts`` from keyword arguments. The
op names carry no ``_impl`` suffix because they are the torch-level interface frameworks call, named like
``primus_turbo::dit_qk_norm_rope`` / ``dit_qk_norm_rope_backward`` (the ``*_fwd_impl`` names of ``adaln_modulate``
are private ops behind an ``autograd.Function``); here the ops themselves carry the autograd registration.

Two registrations of the same kernels (``primus_turbo.triton.normalization.ln_modulate_kernel``):

* ``primus_turbo::ln_modulate``, ``..._backward``, ``..._backward2``: ``torch.library.custom_op``, opaque to
  Inductor, so the op is never fused into or decomposed with its neighbours (``layer_norm`` decomposed by
  Inductor sums in another order);
* ``primus_turbo::ln_modulate_v2``, ``..._backward_v2``: ``torch.library.triton_op``, which Inductor can see
  through.

``opts`` selects options of the same arithmetic, as an int so that it traces:

* ``LN_MODULATE_STRIDED``: read scale and shift where they are (they are chunks of one modulation GEMM output,
  rows 2H / 3H / 6H apart) instead of copying them contiguous. Same values.
* ``LN_MODULATE_SINGLE_PASS``: the backward as one pass over the gradient and x (rows wider than 4096 take the
  two-kernel backward). dx matches the two-kernel path bit for bit in BF16; the fp32 sums of dscale
  and dshift are grouped by 16 sequence slices (so they are regrouped, not bit-identical).

``ln_modulate_backward2(grad_a, grad_b, ...)`` is ``ln_modulate_backward(grad_a + grad_b, ...)`` with the sum
done while loading (a graph pass can rewrite an add feeding the backward into it).
"""

from typing import Tuple

import torch
import triton
from torch.library import triton_op, wrap_triton

from primus_turbo.triton.normalization.ln_modulate_kernel import (
    _ln_modulate_bwd_dscale_dshift_kernel,
    _ln_modulate_bwd_dx_kernel,
    _ln_modulate_bwd_reduce_partials_kernel,
    _ln_modulate_bwd_single_pass_kernel,
    _ln_modulate_fwd_kernel,
)

LN_MODULATE_STRIDED = 1
LN_MODULATE_SINGLE_PASS = 2
_OPTS_ALL = LN_MODULATE_STRIDED | LN_MODULATE_SINGLE_PASS

# Rows wider than this take the eager formula (the forward kernel keeps a row in registers).
LN_MODULATE_MAX_H = 8192
# The single-pass backward splits S this many ways: its grid is (B, NS), and for a batch of a few tens 16
# slices give enough programs to fill the GPU.
_BWD_NS = 16
# Two fp32 accumulators of BLOCK_H live in registers for the whole single-pass kernel, so wider rows take the
# two-kernel backward.
_BWD_SINGLE_PASS_MAX_BLOCK_H = 4096
_MAX_INDEX = 2**31  # the kernels index with 32-bit integers

_TRITON_DTYPE = {
    torch.float16: triton.language.float16,
    torch.bfloat16: triton.language.bfloat16,
    torch.float32: triton.language.float32,
}


def _identity(kernel):
    return kernel


def _span(t: torch.Tensor) -> int:
    """Elements from t's first to one past its last addressed element."""
    return 1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride()) if n > 0) if t.numel() else 0


def check_opts(opts: int) -> None:
    if opts & ~_OPTS_ALL:
        raise ValueError(f"ln_modulate: unknown option bits {opts & ~_OPTS_ALL:#x} in opts={opts}")


def _kernel_path(x: torch.Tensor, scale: torch.Tensor) -> bool:
    """Operands the kernels take: x 3-D, scale 2-D, H within the forward kernel's row limit."""
    return x.dim() == 3 and scale.dim() == 2 and x.shape[-1] <= LN_MODULATE_MAX_H


def _check_operands(x: torch.Tensor, *mods: torch.Tensor) -> None:
    if x.dtype not in _TRITON_DTYPE:
        raise ValueError(f"ln_modulate: x dtype {x.dtype} is not supported (fp16, bf16 or fp32)")
    B, H = x.shape[1], x.shape[2]
    for t in mods:
        if tuple(t.shape) != (B, H):
            raise ValueError(
                f"ln_modulate: scale / shift must be [B, H] = [{B}, {H}] for x {list(x.shape)}, got "
                f"{list(t.shape)} (expand a broadcast scale first)"
            )
        if t.device != x.device or t.dtype not in _TRITON_DTYPE:
            raise ValueError(f"ln_modulate: scale / shift {t.dtype} on {t.device}, x on {x.device}")
        if _span(t) >= _MAX_INDEX:
            raise ValueError("ln_modulate: scale / shift span 2^31 elements or more")
    if x.numel() >= _MAX_INDEX:
        raise ValueError("ln_modulate: x has 2^31 elements or more (32-bit kernel indexing)")


def _mods_for_kernel(scale: torch.Tensor, shift: torch.Tensor, opts: int):
    """scale / shift as the kernels read them: in place with ``LN_MODULATE_STRIDED`` when both have a unit last
    stride and one row stride, else contiguous copies."""
    if not (opts & LN_MODULATE_STRIDED) or (
        scale.stride(-1) != 1 or shift.stride(-1) != 1 or scale.stride(0) != shift.stride(0)
    ):
        return scale.contiguous(), shift.contiguous()
    return scale, shift


def _fwd_eager(x, scale, shift, eps):
    out, mean, rstd = torch.ops.aten.native_layer_norm(x, [x.shape[-1]], None, None, eps)
    return (out * (1 + scale) + shift).to(x.dtype), mean.flatten().float(), rstd.flatten().float()


def _fwd(wrap, x, scale, shift, eps, opts):
    check_opts(opts)
    if not _kernel_path(x, scale):
        return _fwd_eager(x, scale, shift, eps)
    _check_operands(x, scale, shift)
    x = x.contiguous()
    scale, shift = _mods_for_kernel(scale, shift, opts)
    S, B, H = x.shape
    out = torch.empty_like(x)
    mean = torch.empty(S * B, dtype=torch.float32, device=x.device)
    rstd = torch.empty(S * B, dtype=torch.float32, device=x.device)
    wrap(_ln_modulate_fwd_kernel)[(S * B,)](
        x,
        scale,
        shift,
        out,
        mean,
        rstd,
        S,
        B,
        H,
        eps,
        H,
        scale.stride(0),
        BLOCK_H=triton.next_power_of_2(H),
        OUT_DTYPE=_TRITON_DTYPE[x.dtype],
    )
    return out, mean, rstd


def _fwd_fake(x, scale, shift, eps, opts=0):
    M = x.numel() // x.shape[-1]
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty(M, dtype=torch.float32, device=x.device),
        torch.empty(M, dtype=torch.float32, device=x.device),
    )


def _bwd_eager(grad_output, x, mean, rstd, scale):
    grad_output = grad_output.to(x.dtype)
    mean_r = mean.view(*x.shape[:-1], 1)
    rstd_r = rstd.view(*x.shape[:-1], 1)
    x_hat = (x.float() - mean_r) * rstd_r
    d_x_hat = grad_output.float() * (1 + scale.float())
    c1 = (x_hat * d_x_hat).mean(dim=-1, keepdim=True)
    c2 = d_x_hat.mean(dim=-1, keepdim=True)
    d_x = (rstd_r * (d_x_hat - c2 - x_hat * c1)).to(x.dtype)
    reduce_dims = list(range(grad_output.dim() - scale.dim()))
    dscale = grad_output.float() * x_hat
    dshift = grad_output.float()
    if reduce_dims:  # sum(dim=[]) would reduce every dim, not none
        dscale, dshift = dscale.sum(dim=reduce_dims), dshift.sum(dim=reduce_dims)
    dscale, dshift = dscale.to(scale.dtype), dshift.to(scale.dtype)
    return d_x, dscale, dshift


def _single_pass(x: torch.Tensor, opts: int) -> bool:
    return bool(opts & LN_MODULATE_SINGLE_PASS) and (
        triton.next_power_of_2(x.shape[-1]) <= _BWD_SINGLE_PASS_MAX_BLOCK_H
    )


def _bwd(wrap, grad_output, x, mean, rstd, scale, opts, grad2=None):
    """dx, dscale, dshift. A scale held in another dtype than x takes the eager formula, which rounds its
    gradient once, to scale's dtype."""
    check_opts(opts)
    kernel_ok = _kernel_path(x, scale) and scale.dtype == x.dtype
    if grad2 is not None and not (kernel_ok and _single_pass(x, opts)):
        grad_output, grad2 = grad_output + grad2, None  # only the single pass sums while loading
    if not kernel_ok:
        return _bwd_eager(grad_output, x, mean, rstd, scale)
    _check_operands(x, scale)
    if tuple(grad_output.shape) != tuple(x.shape) or grad_output.device != x.device:
        raise ValueError(f"ln_modulate backward: grad_output {list(grad_output.shape)} != x {list(x.shape)}")
    S, B, H = x.shape
    for name, t in (("mean", mean), ("rstd", rstd)):
        if t.numel() != S * B or t.dtype != torch.float32 or t.device != x.device or not t.is_contiguous():
            raise ValueError(
                f"ln_modulate backward: {name} must be the forward's {S * B} contiguous fp32 values"
            )
    grad_output = grad_output.to(x.dtype).contiguous()
    x = x.contiguous()
    scale = scale if opts & LN_MODULATE_STRIDED and scale.stride(-1) == 1 else scale.contiguous()
    out_dtype = _TRITON_DTYPE[x.dtype]
    BLOCK_H = triton.next_power_of_2(H)
    dx = torch.empty_like(x)
    dscale = torch.empty((B, H), dtype=x.dtype, device=x.device)
    dshift = torch.empty((B, H), dtype=x.dtype, device=x.device)
    if _single_pass(x, opts):
        g2 = None if grad2 is None else grad2.to(x.dtype).contiguous()
        partials = torch.empty(2, B * _BWD_NS * H, device=x.device, dtype=torch.float32)
        wrap(_ln_modulate_bwd_single_pass_kernel)[(B, _BWD_NS)](
            grad_output,
            g2 if g2 is not None else grad_output,
            x,
            mean,
            rstd,
            scale,
            dx,
            partials[0],
            partials[1],
            S,
            B,
            H,
            scale.stride(0),
            BLOCK_H=BLOCK_H,
            NS=_BWD_NS,
            OUT_DTYPE=out_dtype,
            HAS_G2=g2 is not None,
            num_warps=4,
        )
        wrap(_ln_modulate_bwd_reduce_partials_kernel)[(B, triton.cdiv(H, 1024))](
            partials[0], partials[1], dscale, dshift, H, NS=_BWD_NS, BLOCK=1024, OUT_DTYPE=out_dtype
        )
        return dx, dscale, dshift
    XBLOCK, RBLOCK = 256, 8
    wrap(_ln_modulate_bwd_dscale_dshift_kernel)[(triton.cdiv(B * H, XBLOCK),)](
        grad_output,
        x,
        mean,
        rstd,
        dscale,
        dshift,
        S,
        B,
        H,
        XBLOCK=XBLOCK,
        RBLOCK=RBLOCK,
        OUT_DTYPE=out_dtype,
    )
    wrap(_ln_modulate_bwd_dx_kernel)[(S * B,)](
        grad_output,
        x,
        mean,
        rstd,
        scale,
        dx,
        S,
        B,
        H,
        scale.stride(0),
        BLOCK_H=BLOCK_H,
        OUT_DTYPE=out_dtype,
    )
    return dx, dscale, dshift


def _bwd_fake(x, scale):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty(scale.shape, dtype=scale.dtype, device=scale.device),
        torch.empty(scale.shape, dtype=scale.dtype, device=scale.device),
    )


def _setup_context(ctx, inputs, output):
    x, scale, _shift, _eps, *rest = (
        inputs  # ``opts`` is absent from ``inputs`` when the caller left its default
    )
    ctx.opts = rest[0] if rest else 0
    ctx.n_inputs = len(inputs)
    _out, mean, rstd = output
    ctx.save_for_backward(x, mean, rstd, scale)


# ------------------------------------------------------------------------------------------ opaque custom ops
@torch.library.custom_op("primus_turbo::ln_modulate", mutates_args=(), device_types="cuda")
def ln_modulate_op(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float, opts: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(layer_norm(x) * (1 + scale) + shift, mean, rstd)``, mean and rstd FP32 ``[S * B]`` for the backward."""
    return _fwd(_identity, x, scale, shift, eps, opts)


ln_modulate_op.register_fake(_fwd_fake)


@torch.library.custom_op("primus_turbo::ln_modulate_backward", mutates_args=(), device_types="cuda")
def ln_modulate_backward_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    scale: torch.Tensor,
    opts: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dx, dscale, dshift)`` of ``ln_modulate_op``."""
    return _bwd(_identity, grad_output, x, mean, rstd, scale, opts)


@ln_modulate_backward_op.register_fake
def _ln_modulate_backward_fake(grad_output, x, mean, rstd, scale, opts=0):
    return _bwd_fake(x, scale)


def _backward(ctx, grad_output, _grad_mean, _grad_rstd):
    x, mean, rstd, scale = ctx.saved_tensors
    dx, dscale, dshift = ln_modulate_backward_op(grad_output, x, mean, rstd, scale, ctx.opts)
    return (dx, dscale, dshift) + (None,) * (ctx.n_inputs - 3)


ln_modulate_op.register_autograd(_backward, setup_context=_setup_context)


@torch.library.custom_op("primus_turbo::ln_modulate_backward2", mutates_args=(), device_types="cuda")
def ln_modulate_backward2_op(
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    scale: torch.Tensor,
    opts: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``ln_modulate_backward(grad_a + grad_b, ...)`` with the sum done while loading.

    For a norm output with two consumers (a Flux single block's QKV and MLP), autograd adds two gradients
    before the backward; a graph pass can rewrite that add and the backward into this op. Bit-identical: the
    single-pass kernel rounds the sum to the storage dtype first, as the separate add stores it. Without the
    single-pass backward (``LN_MODULATE_SINGLE_PASS``) it adds first.
    """
    return _bwd(_identity, grad_a, x, mean, rstd, scale, opts, grad2=grad_b)


@ln_modulate_backward2_op.register_fake
def _ln_modulate_backward2_fake(grad_a, grad_b, x, mean, rstd, scale, opts=0):
    return _bwd_fake(x, scale)


# --------------------------------------------------------------------------------------- Inductor-visible ops
@triton_op("primus_turbo::ln_modulate_v2", mutates_args=())
def ln_modulate_transparent_op(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float, opts: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``ln_modulate_op`` as a ``triton_op``: Inductor sees the kernels."""
    return _fwd(wrap_triton, x, scale, shift, eps, opts)


ln_modulate_transparent_op.register_fake(_fwd_fake)


@triton_op("primus_turbo::ln_modulate_backward_v2", mutates_args=())
def ln_modulate_backward_transparent_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    scale: torch.Tensor,
    opts: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``ln_modulate_backward_op`` as a ``triton_op``."""
    return _bwd(wrap_triton, grad_output, x, mean, rstd, scale, opts)


@ln_modulate_backward_transparent_op.register_fake
def _ln_modulate_backward_transparent_fake(grad_output, x, mean, rstd, scale, opts=0):
    return _bwd_fake(x, scale)


def _backward_transparent(ctx, grad_output, _grad_mean, _grad_rstd):
    x, mean, rstd, scale = ctx.saved_tensors
    dx, dscale, dshift = ln_modulate_backward_transparent_op(grad_output, x, mean, rstd, scale, ctx.opts)
    return (dx, dscale, dshift) + (None,) * (ctx.n_inputs - 3)


ln_modulate_transparent_op.register_autograd(_backward_transparent, setup_context=_setup_context)
