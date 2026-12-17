###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch helpers, ``torch.library`` operators (``primus_turbo::adaln_ln_bwd_bsh``, ``primus_turbo::ln2_gate_bwd_bsh``, with fake
implementations so torch.compile traces through them) and input checks of the Wan AdaLN LayerNorm-family backward."""

from typing import Optional, Tuple

import torch
import triton

from primus_turbo.triton.normalization.adaln_ln_modulate_bwd_bsh_kernel import (
    adaln_ln2_gate_bwd_kernel,
    adaln_ln_mod_bwd_kernel,
    adaln_reduce_partials_kernel,
)

# Tuned launch defaults: norm1 / norm3 4 warps x 64 slices, norm2 + gate 16 warps x 32 slices.
NS_LN_MOD = 64
NS_LN2 = 32
NUM_WARPS_LN_MOD = 4
NUM_WARPS_LN2 = 16
# A program holds a whole row of H in registers (BLOCK_H = next_power_of_2(H)), so H is capped.
H_MAX = 8192


def _block_h(H):
    bh = triton.next_power_of_2(H)
    if bh > H_MAX:
        raise ValueError(f"adaln_ln_modulate_bwd_bsh: H={H} exceeds {H_MAX}")
    return bh


def _reduce(p, groups, nsum, H, shape):
    # allocated in its final shape (``groups * H`` elements), so the operators return no views
    out = torch.empty(shape, dtype=torch.float32, device=p.device)
    BLOCK = 1024
    adaln_reduce_partials_kernel[(groups, triton.cdiv(H, BLOCK))](p, out, nsum, H, BLOCK=BLOCK, num_warps=4)
    return out


def _rows(t, B, H):
    """[B, 1, H] (or [B, H]) as a [B, H] view or copy with unit stride along H, as the kernels address it."""
    t2 = t.reshape(B, H)
    return t2 if t2.stride(1) == 1 else t2.contiguous()


# ------------------------------------------------------------------------------------------- operators
@torch.library.custom_op("primus_turbo::adaln_ln_bwd_bsh", mutates_args=(), device_types="cuda")
def _adaln_ln_bwd_impl(
    g: torch.Tensor,
    x: torch.Tensor,
    r: Optional[torch.Tensor],
    mean: torch.Tensor,
    rstd: torch.Tensor,
    scale: torch.Tensor,
    ns: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S, H = x.shape
    g = g.contiguous()
    x = x.contiguous()
    r = r.contiguous() if r is not None else None
    dx = torch.empty((B, S, H), dtype=x.dtype, device=x.device)
    dscale_p = torch.empty((B, ns, H), dtype=torch.float32, device=x.device)
    dshift_p = torch.empty_like(dscale_p)
    scale2 = _rows(scale, B, H)
    adaln_ln_mod_bwd_kernel[(B, ns)](
        g,
        x,
        r if r is not None else g,
        mean,
        rstd,
        scale2,
        dx,
        dscale_p,
        dshift_p,
        S,
        H,
        scale2.stride(0),
        BLOCK_H=_block_h(H),
        NS=ns,
        HAS_R=r is not None,
        num_warps=NUM_WARPS_LN_MOD,
    )
    dscale = _reduce(dscale_p, B, ns, H, (B, 1, H))
    dshift = _reduce(dshift_p, B, ns, H, (B, 1, H))
    return dx, dscale, dshift


@_adaln_ln_bwd_impl.register_fake
def _adaln_ln_bwd_fake(g, x, r, mean, rstd, scale, ns):
    B, S, H = x.shape
    return (
        x.new_empty((B, S, H)),
        x.new_empty((B, 1, H), dtype=torch.float32),
        x.new_empty((B, 1, H), dtype=torch.float32),
    )


@torch.library.custom_op("primus_turbo::ln2_gate_bwd_bsh", mutates_args=(), device_types="cuda")
def _ln2_gate_bwd_impl(
    g: torch.Tensor,
    r: Optional[torch.Tensor],
    x: torch.Tensor,
    a: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    gamma: torch.Tensor,
    gate: torch.Tensor,
    ns: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S, H = x.shape
    g = g.contiguous()
    r = r.contiguous() if r is not None else None
    x = x.contiguous()
    a = a.contiguous()
    gamma = gamma.contiguous()
    dh = torch.empty((B, S, H), dtype=x.dtype, device=x.device)
    da = torch.empty((B, S, H), dtype=a.dtype, device=a.device)
    dgate_p = torch.empty((B, ns, H), dtype=torch.float32, device=x.device)
    dgamma_p = torch.empty_like(dgate_p)
    dbeta_p = torch.empty_like(dgate_p)
    gate2 = _rows(gate, B, H)
    adaln_ln2_gate_bwd_kernel[(B, ns)](
        g,
        r if r is not None else g,
        x,
        a,
        mean,
        rstd,
        gamma,
        gate2,
        dh,
        da,
        dgate_p,
        dgamma_p,
        dbeta_p,
        S,
        H,
        gate2.stride(0),
        BLOCK_H=_block_h(H),
        NS=ns,
        HAS_R=r is not None,
        num_warps=NUM_WARPS_LN2,
    )
    dgate = _reduce(dgate_p, B, ns, H, (B, 1, H))
    dgamma = _reduce(dgamma_p, 1, B * ns, H, (H,))
    dbeta = _reduce(dbeta_p, 1, B * ns, H, (H,))
    return dh, da, dgate, dgamma, dbeta


@_ln2_gate_bwd_impl.register_fake
def _ln2_gate_bwd_fake(g, r, x, a, mean, rstd, gamma, gate, ns):
    B, S, H = x.shape
    f32 = dict(dtype=torch.float32)
    return (
        x.new_empty((B, S, H)),
        a.new_empty((B, S, H)),
        x.new_empty((B, 1, H), **f32),
        x.new_empty((H,), **f32),
        x.new_empty((H,), **f32),
    )


# ------------------------------------------------------------------------------------------- autograd glue
def adaln_check_bsh(x, name):
    if x.dim() != 3 or x.dtype != torch.bfloat16:
        raise ValueError(f"{name}: expected a bf16 [B, S, H] tensor, got {tuple(x.shape)} {x.dtype}")
    if not x.is_contiguous():
        raise ValueError(f"{name}: x must be contiguous")
    if x.shape[2] > H_MAX:
        raise ValueError(f"{name}: H={x.shape[2]} exceeds the supported maximum of {H_MAX}")


def adaln_check_cuda(x, name):
    """The backward operators exist for CUDA tensors only (operands are checked to be on ``x``'s device)."""
    if not x.is_cuda:
        raise ValueError(f"{name}: expected CUDA tensors, got device {x.device}")


def adaln_check_mod(t, x, name):
    """``t`` must be an fp32 [B, 1, H] tensor on ``x``'s device (callers reshape a [B, H] one first)."""
    B, _, H = x.shape
    if t.dtype != torch.float32 or t.shape != (B, 1, H):
        raise ValueError(
            f"{name}: expected an fp32 [B, 1, H] = [{B}, 1, {H}] modulation tensor, got {tuple(t.shape)} {t.dtype}"
        )
    if t.device != x.device:
        raise ValueError(f"{name}: expected a tensor on {x.device}, got device {t.device}")


def adaln_check_ns(ns, name):
    if isinstance(ns, bool) or not isinstance(ns, int) or ns < 1:
        raise ValueError(
            f"{name}: ns (programs per batch element along S) must be a positive int, got {ns!r}"
        )
