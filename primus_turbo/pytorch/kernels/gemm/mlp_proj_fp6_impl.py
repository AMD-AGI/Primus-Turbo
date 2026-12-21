###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 MLP plus a second linear on a second input, summed: the custom ops behind ``mlp_proj_fp6``.

A transformer single block (Flux) projects ``cat([o, gelu(fc1(x) + b1)])`` with one out-projection whose input is the
attention output ``o`` next to the MLP's activation. Because ``cat([o, a]) @ W.T = o @ W[:, :Ko].T + a @ W[:, Ko:].T``,
the projection is two GEMMs on two packed operands that accumulate into one result, and the concatenation, and with it
the full-width activation tensor, never has to exist. The composition is the one of ``mlp_fp6`` (fc1, the bias and the
tanh GELU folded into the packer of fc2's operand) plus the attention half::

    fwd  fc1 :  y1                          = gemm(x_row, w1_row)            contract K   (no bias; x_row is packed by the caller)
         act :  act_row, act_col            = pack(gelu_tanh(y1 + b1))       BIAS_GELU prologue
         fc2 :  out_m                       = gemm(act_row, w2_row)          contract F   (w2 = W[:, Ko:])
         prj :  out_o                       = gemm(o_row, wo_row)            contract Ko  (wo = W[:, :Ko])
    bwd  pack:  g_row, g_col                = pack(grad_out)                 shared by fc2 and prj when their roles agree
         fc2 :  grad_act                    = gemm(g_row, w2_col)            contract H
                grad_w2                     = gemm(g_col, act_col)           contract M
         prj :  grad_o                      = gemm(g_row, wo_col)            contract H
                grad_wo                     = gemm(g_col, o_col)             contract M
         act :  g1_row, g1_col, b1_col_sum  = pack(gelu_tanh'(y1 + b1) * grad_act)   BIAS_GELU_BACKWARD prologue
         fc1 :  grad_x                      = gemm(g1_row, w1_col)           contract F
                grad_w1                     = gemm(g1_col, x_col)            contract M

The out-projection's weight is two operands, ``wo [H, Ko]`` (the columns that see the attention output) and ``w2 [H, F]``
(the columns that see the activation): the caller holds them as two parameters, so no copy of either half is needed for
the packers and the two weight gradients stay two tensors (no concatenation). The op returns the two partial outputs, and
the caller sums them (so that a compiler can fuse the sum with the consumer).

``x`` is packed by the caller, not by the op (``mlp_proj_fp6_pack_x``): the pack is a plain call of the packer in the
caller's graph, so a compiler can share it with the other linears that read the same ``x`` (a fused q/k/v projection
packs the same tensor in the same layouts), which it cannot do for a pack inside an opaque custom op. The forward takes
the row pack, which fc1 reads; the column pack, which only fc1's wgrad reads, stays with the caller, which hands it to
the backward.

Each GEMM runs in the layout its plan gives it (``mxfp6_linear_plan`` for fc1, fc2 and the attention half, made by the
caller). The three ops' plans travel as one string each, ``"fwd,dgrad,wgrad"``, as in ``mlp_fp6_impl``.

The weight gradients (fc1's, fc2's and the attention half's) and fc1's bias gradient can go into caller-owned buffers
instead of being returned: the gradient buffers a framework accumulates into, e.g. Megatron's ``main_grad``. The backward
op mutates nothing. For a weight whose gradient goes to a buffer (``w1_to_main_grad`` / ``w_o_to_main_grad`` /
``w_2_to_main_grad``) it skips the wgrad GEMM and returns the packs that GEMM reads; ``mxfp6_wgrad_into_`` (one call and
one mutated buffer per weight, as in ``mlp_fp6_impl``) then runs it into the buffer, and ``mlp_fp6_bgrad_into_`` writes the
bias gradient the backward op returns. When fc2 and the attention half read the output gradient in the same pack
layouts the backward packs it once (``mlp_proj_fp6_shares_grad_pack``), and a custom op may not return one tensor twice,
so then the one pack comes back in fc2's slot and serves both weights.

The bodies are plain functions (``_mlp_proj_fp6_fwd`` / ``_mlp_proj_fp6_bwd``) so that they are testable off-GPU with the
packers and the GEMM stubbed; the custom ops are thin wrappers with fakes.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import MXFP6_TILE_SIZE, ScalingGranularity
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import gemm_fp6_impl
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import _empty, _fc1_bias_grad, _roles
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6_PAIR_LAYOUTS,
    MXFP6Prologue,
    mxfp6_pack_sizes,
    mxfp6_pair_pack_error,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_pair_dual,
    quantize_mxfp6_row,
)

__all__ = [
    "mlp_proj_fp6_bwd_impl",
    "mlp_proj_fp6_fwd_impl",
    "mlp_proj_fp6_pack_x",
    "mlp_proj_fp6_pair_pack_error",
    "mlp_proj_fp6_shape_error",
    "mlp_proj_fp6_shares_grad_pack",
]

_MX = ScalingGranularity.MX_BLOCKWISE.value

# what the forward returns after its two outputs when the backward is not wanted / what it saves: y1 (bf16), then the
# column packs of the activation, o, w1, w2 and wo as (packed, scale) pairs (uint8); x's column pack is the caller's
_N_SAVED_BLOBS = 10


def mlp_proj_fp6_shape_error(
    x: torch.Tensor, w1: torch.Tensor, o: torch.Tensor, w_o: torch.Tensor, w_2: torch.Tensor
) -> Optional[str]:
    """Why ``x [M, K]``, ``w1 [F, K]``, ``o [M, Ko]``, ``w_o [H, Ko]`` and ``w_2 [H, F]`` do not fit the op, or None: 2-D
    operands that chain, and M, K, F, H and Ko multiples of 256 (each is an output dimension of one of the GEMMs)."""
    if x.ndim != 2 or w1.ndim != 2 or o.ndim != 2 or w_o.ndim != 2 or w_2.ndim != 2:
        return (
            "expected 2D x [M, K], w1 [F, K], o [M, Ko], w_o [H, Ko] and w_2 [H, F], got "
            f"{x.ndim}D, {w1.ndim}D, {o.ndim}D, {w_o.ndim}D and {w_2.ndim}D"
        )
    if w1.shape[1] != x.shape[1]:
        return f"K mismatch: x is {tuple(x.shape)} and w1 is {tuple(w1.shape)} (expected [F, K])"
    if o.shape[0] != x.shape[0]:
        return f"M mismatch: x is {tuple(x.shape)} and o is {tuple(o.shape)} (expected [M, Ko])"
    if w_o.shape[1] != o.shape[1]:
        return f"Ko mismatch: o is {tuple(o.shape)} and w_o is {tuple(w_o.shape)} (expected [H, Ko])"
    if w_2.shape[1] != w1.shape[0]:
        return f"F mismatch: w1 is {tuple(w1.shape)} and w_2 is {tuple(w_2.shape)} (expected [H, F])"
    if w_o.shape[0] != w_2.shape[0]:
        return f"H mismatch: w_o is {tuple(w_o.shape)} and w_2 is {tuple(w_2.shape)} (expected the same H)"
    dims = (
        ("M", x.shape[0]),
        ("K", x.shape[1]),
        ("F", w1.shape[0]),
        ("H", w_o.shape[0]),
        ("Ko", o.shape[1]),
    )
    misaligned = {name: dim for name, dim in dims if dim % MXFP6_TILE_SIZE}
    if misaligned:
        return (
            f"M, K, F, H and Ko must be multiples of {MXFP6_TILE_SIZE} (each is an output dimension of one of the "
            "GEMMs), got " + ", ".join(f"{name}={dim}" for name, dim in misaligned.items())
        )
    return None


def mlp_proj_fp6_pair_pack_error(
    m: int, f: int, ko: int, fc2_layouts: str, proj_layouts: str
) -> Optional[str]:
    """Why the forward cannot pack ``o [M, Ko]`` and the activation ``[M, F]`` with one launch
    (``merged_act_pack``), or None: the pair packer writes one pair of layouts, ``MXFP6_PAIR_LAYOUTS`` (MXFP6 rows for a
    tilescale forward, MXFP4 columns for the wgrad of an MXFP4 backward), so both linears must read their activation
    operand in it, and the packer has its shape contract."""
    r2, rp = _roles(fc2_layouts), _roles(proj_layouts)
    for name, roles in (("fc2", r2), ("the attention half", rp)):
        if (roles.a_k, roles.a_m) != MXFP6_PAIR_LAYOUTS:
            return (
                f"{name} reads its activation operand in layouts {(roles.a_k, roles.a_m)}, but the pair packer "
                f"writes {MXFP6_PAIR_LAYOUTS} (an MXFP6 forward in tilescale layout with an MXFP4 backward)"
            )
    return mxfp6_pair_pack_error(m, ko, f)


def mlp_proj_fp6_pack_x(x: torch.Tensor, fc1_layouts: str, want_grad: bool):
    """``(x_row, x_row_s, x_col, x_col_s)``: x's packs for fc1, in the layouts of ``fc1_layouts``. The forward op reads the
    row pack (fc1's A, contracting K); the column pack (contracting M) is what fc1's wgrad reads, so it is made only when
    ``want_grad`` (else ``None``) and the caller keeps it for the backward. These are the packer calls ``gemm_fp6`` makes
    for the same tensor in the same layouts, here in the caller's graph so that a compiler can share the pack with
    another linear of ``x`` (module docstring)."""
    r1 = _roles(fc1_layouts)
    if want_grad:
        return quantize_mxfp6_dual(x, r1.a_k, r1.a_m)
    return (*quantize_mxfp6_row(x, r1.a_k), None, None)


def mlp_proj_fp6_shares_grad_pack(fc2_layouts: str, proj_layouts: str) -> bool:
    """Whether the backward packs ``grad_out`` once for fc2 and the attention half: both read it in the same pack
    layouts (the plans of two linears with the same M and H do, in practice). The pack is then returned in fc2's slot
    only (a custom op may not return one tensor twice) and the caller uses it for the attention half too."""
    r2, rp = _roles(fc2_layouts), _roles(proj_layouts)
    return (rp.g_n, rp.g_m) == (r2.g_n, r2.g_m)


def _unsaved(like: torch.Tensor):
    """What ``mlp_proj_fp6_fwd_impl`` returns after its two outputs when the backward is not wanted: eleven empty
    tensors (each its own: a custom op may not return one tensor twice)."""
    return (
        like.new_empty((0,), dtype=torch.bfloat16),
        *(like.new_empty((0,), dtype=torch.uint8) for _ in range(_N_SAVED_BLOBS)),
    )


def _mlp_proj_fp6_fwd(
    x_row: torch.Tensor,
    x_row_s: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2: torch.Tensor,
    o: torch.Tensor,
    wo: torch.Tensor,
    fc1_layouts: str,
    fc2_layouts: str,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int],
    merged_act_pack: bool = False,
):
    """Body of ``mlp_proj_fp6_fwd_impl``. ``want_grad=False`` skips the column packs of o and the weights (only the
    backward reads them) and returns empty tensors in place of the saved ones; the activation's fused packer has no
    row-only mode, so it still packs both directions. ``x`` is not an operand: ``x_row`` / ``x_row_s`` are its row pack
    (``mlp_proj_fp6_pack_x``), and ``M`` and ``K`` come from ``o`` and ``w1``.

    ``merged_act_pack`` (with ``want_grad``) packs ``o`` in the launch of the activation's pack, after fc1, instead of
    in a launch of its own before it: ``quantize_mxfp6_pair_dual``, whose eight blobs are those of the two packers it
    replaces. With ``want_grad`` it is refused unless both linears read their activation operand in the layouts that
    packer writes (``mlp_proj_fp6_pair_pack_error``); without the backward the option does nothing, is not checked, and
    the two packs stay two (``o`` is packed in one direction)."""
    m, k = o.shape[0], w1.shape[1]
    f, h, ko = w1.shape[0], w2.shape[0], o.shape[1]
    r1, r2, rp = _roles(fc1_layouts), _roles(fc2_layouts), _roles(proj_layouts)
    out_dtype = torch.bfloat16  # the A6W6 GEMM writes bf16
    merged = merged_act_pack and want_grad
    if merged:
        problem = mlp_proj_fp6_pair_pack_error(m, f, ko, fc2_layouts, proj_layouts)
        if problem is not None:
            raise ValueError(f"mlp_proj_fp6: merged_act_pack is not available: {problem}")

    if want_grad:
        w1_row, w1_row_s, w1_col, w1_col_s = quantize_mxfp6_dual(w1, r1.b_k, r1.b_n)
        w2_row, w2_row_s, w2_col, w2_col_s = quantize_mxfp6_dual(w2, r2.b_k, r2.b_n)
        if not merged:
            o_row, o_row_s, o_col, o_col_s = quantize_mxfp6_dual(o, rp.a_k, rp.a_m)
        wo_row, wo_row_s, wo_col, wo_col_s = quantize_mxfp6_dual(wo, rp.b_k, rp.b_n)
    else:
        w1_row, w1_row_s = quantize_mxfp6_row(w1, r1.b_k)
        w2_row, w2_row_s = quantize_mxfp6_row(w2, r2.b_k)
        o_row, o_row_s = quantize_mxfp6_row(o, rp.a_k)
        wo_row, wo_row_s = quantize_mxfp6_row(wo, rp.b_k)

    y1 = gemm_fp6_impl(
        x_row, x_row_s, w1_row, w1_row_s, m, f, k, out_dtype, _MX, None, r1.layouts[0], default_backend
    )
    if merged:
        o_row, o_row_s, o_col, o_col_s, a_row, a_row_s, a_col, a_col_s = quantize_mxfp6_pair_dual(
            o, y1, b1, r2.a_k, r2.a_m
        )
    else:
        a_row, a_row_s, a_col, a_col_s, _ = quantize_mxfp6_fused_dual(
            y1, None, b1, MXFP6Prologue.BIAS_GELU, False, r2.a_k, r2.a_m
        )
    out_m = gemm_fp6_impl(
        a_row, a_row_s, w2_row, w2_row_s, m, h, f, out_dtype, _MX, None, r2.layouts[0], default_backend
    )
    out_o = gemm_fp6_impl(
        o_row, o_row_s, wo_row, wo_row_s, m, h, ko, out_dtype, _MX, None, rp.layouts[0], default_backend
    )
    if not want_grad:
        return out_m, out_o, *_unsaved(o)
    return (
        out_m,
        out_o,
        y1,
        a_col,
        a_col_s,
        o_col,
        o_col_s,
        w1_col,
        w1_col_s,
        w2_col,
        w2_col_s,
        wo_col,
        wo_col_s,
    )


def _mlp_proj_fp6_bwd(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    o_col: torch.Tensor,
    o_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w2_col: torch.Tensor,
    w2_col_s: torch.Tensor,
    wo_col: torch.Tensor,
    wo_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    fc2_layouts: str,
    proj_layouts: str,
    k: int,
    ko: int,
    want_b1_grad: bool,
    default_backend: Optional[int],
    triton_colsum: bool = False,
    w1_to_main_grad: bool = False,
    w_o_to_main_grad: bool = False,
    w_2_to_main_grad: bool = False,
):
    """Body of ``mlp_proj_fp6_bwd_impl``; returns ``(grad_x, grad_w1, grad_b1, grad_o, grad_wo, grad_w2, g1_col,
    g1_col_s, gp_col, gp_col_s, g2_col, g2_col_s)``, ``grad_b1`` empty unless ``want_b1_grad``. A weight gradient whose
    ``*_to_main_grad`` is set is empty and the packs its wgrad GEMM reads come back in its place (``g1_*`` for w1,
    ``gp_*`` for w_o, ``g2_*`` for w_2); the packs of a weight that is not sent there are empty, except that with a
    shared output-gradient pack (``mlp_proj_fp6_shares_grad_pack``) w_o's pack is ``g2_*`` and ``gp_*`` stays empty.
    ``grad_out`` is the gradient of the sum of the two partial outputs, so it is both halves' output gradient: it is
    packed once when fc2 and the attention half read it in the same pack layouts and twice otherwise."""
    m, f = y1.shape
    h = grad_out.shape[1]
    r1, r2, rp = _roles(fc1_layouts), _roles(fc2_layouts), _roles(proj_layouts)
    out_dtype = torch.bfloat16
    shared = mlp_proj_fp6_shares_grad_pack(fc2_layouts, proj_layouts)

    def wgrad(g_col, g_col_s, b_col, b_col_s, n, kk, layout, to_main_grad, send_packs):
        """The weight gradient (or, to a buffer, none), and the packs when they are to be returned (each call
        its own empty tensors: a custom op may not return one tensor twice)."""
        grad = (
            _empty(grad_out, out_dtype)
            if to_main_grad
            else gemm_fp6_impl(
                g_col, g_col_s, b_col, b_col_s, n, kk, m, out_dtype, _MX, None, layout, default_backend
            )
        )
        packs = (g_col, g_col_s) if send_packs else (_empty(grad_out), _empty(grad_out))
        return grad, *packs

    g2_row, g2_row_s, g2_col, g2_col_s = quantize_mxfp6_dual(grad_out, r2.g_n, r2.g_m)
    if shared:
        gp_row, gp_row_s, gp_col, gp_col_s = g2_row, g2_row_s, g2_col, g2_col_s
    else:
        gp_row, gp_row_s, gp_col, gp_col_s = quantize_mxfp6_dual(grad_out, rp.g_n, rp.g_m)

    grad_act = gemm_fp6_impl(
        g2_row, g2_row_s, w2_col, w2_col_s, m, f, h, out_dtype, _MX, None, r2.layouts[1], default_backend
    )
    grad_w2, g2_pack, g2_pack_s = wgrad(
        g2_col,
        g2_col_s,
        a_col,
        a_col_s,
        h,
        f,
        r2.layouts[2],
        w_2_to_main_grad,
        w_2_to_main_grad or (w_o_to_main_grad and shared),
    )
    grad_o = gemm_fp6_impl(
        gp_row, gp_row_s, wo_col, wo_col_s, m, ko, h, out_dtype, _MX, None, rp.layouts[1], default_backend
    )
    grad_wo, gp_pack, gp_pack_s = wgrad(
        gp_col,
        gp_col_s,
        o_col,
        o_col_s,
        h,
        ko,
        rp.layouts[2],
        w_o_to_main_grad,
        w_o_to_main_grad and not shared,
    )
    # gelu_tanh'(y1 + b1) * grad_act, packed without being assembled; the column sums are fc1's bias gradient
    g1_row, g1_row_s, g1_col, g1_col_s, b1_partials = quantize_mxfp6_fused_dual(
        y1, grad_act, b1, MXFP6Prologue.BIAS_GELU_BACKWARD, want_b1_grad, r1.g_n, r1.g_m
    )
    grad_x = gemm_fp6_impl(
        g1_row, g1_row_s, w1_col, w1_col_s, m, k, f, out_dtype, _MX, None, r1.layouts[1], default_backend
    )
    grad_w1, g1_pack, g1_pack_s = wgrad(
        g1_col, g1_col_s, x_col, x_col_s, f, k, r1.layouts[2], w1_to_main_grad, w1_to_main_grad
    )
    grad_b1 = (
        _fc1_bias_grad(b1_partials, out_dtype, triton_colsum) if want_b1_grad else _empty(grad_out, out_dtype)
    )
    return (
        grad_x,
        grad_w1,
        grad_b1,
        grad_o,
        grad_wo,
        grad_w2,
        g1_pack,
        g1_pack_s,
        gp_pack,
        gp_pack_s,
        g2_pack,
        g2_pack_s,
    )


@torch.library.custom_op("primus_turbo::mlp_proj_fp6_fwd_impl", mutates_args=(), device_types="cuda")
def mlp_proj_fp6_fwd_impl(
    x_row: torch.Tensor,
    x_row_s: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2: torch.Tensor,
    o: torch.Tensor,
    wo: torch.Tensor,
    fc1_layouts: str,
    fc2_layouts: str,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int] = None,
    merged_act_pack: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """The two partial outputs ``out_m [M, H] = gelu_tanh(x @ w1.T + b1) @ w2.T`` and ``out_o [M, H] = o @ wo.T`` on
    MXFP6 operands (``w1 [F, K]``, ``b1 [F]``, ``w2 [H, F]``, ``o [M, Ko]``, ``wo [H, Ko]``, all bf16 and contiguous;
    ``x [M, K]`` as its row pack ``x_row`` / ``x_row_s`` from ``mlp_proj_fp6_pack_x``), with the activation never written to
    HBM. Their sum is the out-projection of ``cat([o, act])``.

    Returns ``(out_m, out_o, y1, a_col, a_col_s, o_col, o_col_s, w1_col, w1_col_s, w2_col, w2_col_s, wo_col, wo_col_s)``:
    the outputs, then what the backward reads: ``y1 [M, F]`` (fc1's output without the bias) and the column packs of the
    activation, o and the three weights (x's column pack is the caller's). With ``want_grad=False`` those are empty.
    ``fc1_layouts`` / ``fc2_layouts`` / ``proj_layouts``: each linear's ``"fwd,dgrad,wgrad"`` GEMM layouts
    (``join_mlp_fp6_layouts``) for fc1, fc2 and the attention half; ``default_backend``: as for ``gemm_fp6_impl``;
    ``merged_act_pack``: pack ``o`` and the activation with one launch (``_mlp_proj_fp6_fwd``)."""
    return _mlp_proj_fp6_fwd(
        x_row,
        x_row_s,
        w1,
        b1,
        w2,
        o,
        wo,
        fc1_layouts,
        fc2_layouts,
        proj_layouts,
        want_grad,
        default_backend,
        merged_act_pack,
    )


@mlp_proj_fp6_fwd_impl.register_fake
def _mlp_proj_fp6_fwd_impl_fake(
    x_row: torch.Tensor,
    x_row_s: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2: torch.Tensor,
    o: torch.Tensor,
    wo: torch.Tensor,
    fc1_layouts: str,
    fc2_layouts: str,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int] = None,
    merged_act_pack: bool = False,
):
    # Arithmetic only: sizes of the blobs, as the packers' fakes give them (the merged pack's are the same).
    m, k = o.shape[0], w1.shape[1]
    f, h, ko = w1.shape[0], w2.shape[0], o.shape[1]
    r1, r2, rp = _roles(fc1_layouts), _roles(fc2_layouts), _roles(proj_layouts)

    def blobs(rows: int, contraction: int, layout: str):
        packed, scale = mxfp6_pack_sizes(rows, contraction, layout)
        return o.new_empty((packed,), dtype=torch.uint8), o.new_empty((scale,), dtype=torch.uint8)

    # The A6W6 GEMMs write bf16 whatever the dtype of the operands the caller passed (the body's ``out_dtype``).
    out_m, out_o = o.new_empty((m, h), dtype=torch.bfloat16), o.new_empty((m, h), dtype=torch.bfloat16)
    if not want_grad:
        return out_m, out_o, *_unsaved(o)
    return (
        out_m,
        out_o,
        o.new_empty((m, f), dtype=torch.bfloat16),
        *blobs(f, m, r2.a_m),  # the activation, contracting M
        *blobs(ko, m, rp.a_m),  # o, contracting M
        *blobs(k, f, r1.b_n),  # w1 [F, K], contracting F
        *blobs(f, h, r2.b_n),  # w2 [H, F], contracting H
        *blobs(ko, h, rp.b_n),  # wo [H, Ko], contracting H
    )


@torch.library.custom_op("primus_turbo::mlp_proj_fp6_bwd_impl", mutates_args=(), device_types="cuda")
def mlp_proj_fp6_bwd_impl(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    o_col: torch.Tensor,
    o_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w2_col: torch.Tensor,
    w2_col_s: torch.Tensor,
    wo_col: torch.Tensor,
    wo_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    fc2_layouts: str,
    proj_layouts: str,
    k: int,
    ko: int,
    want_b1_grad: bool,
    default_backend: Optional[int] = None,
    triton_colsum: bool = False,
    w1_to_main_grad: bool = False,
    w_o_to_main_grad: bool = False,
    w_2_to_main_grad: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Backward of ``mlp_proj_fp6_fwd_impl`` from ``grad_out [M, H]`` (bf16, contiguous: the gradient of the sum of
    the two partial outputs) and what the forward saved. Returns ``(grad_x [M, K], grad_w1 [F, K], grad_b1 [F],
    grad_o [M, Ko], grad_wo [H, Ko], grad_w2 [H, F], g1_col, g1_col_s, gp_col, gp_col_s, g2_col, g2_col_s)``;
    ``grad_b1`` is empty unless ``want_b1_grad``, in which case it is the column sum of fc1's output gradient, from the
    fused packer's fp32 partials (a different summation order than an eager reduction; ``triton_colsum`` finishes
    them with one Triton column sum instead of two eager kernels). ``k`` and ``ko`` are the input widths of fc1 and of
    the attention half (the blobs carry no shape).

    It mutates nothing. With ``w1_to_main_grad`` (``w_o_to_main_grad``, ``w_2_to_main_grad``) the weight's gradient is
    not computed: its return value is empty, and the packs of the output gradient that the wgrad GEMM reads are
    returned for ``mxfp6_wgrad_into_``, which runs that GEMM into the weight's ``main_grad`` (``g1_*`` for w1, ``gp_*``
    for w_o, ``g2_*`` for w_2; ``x_col``, ``o_col``, ``a_col`` and their scales are what the caller saved). The packs
    of a weight that is not sent there are empty; when fc2 and the attention half share the output-gradient pack
    (``mlp_proj_fp6_shares_grad_pack``) w_o's is returned as ``g2_*`` (``gp_*`` empty)."""
    return _mlp_proj_fp6_bwd(
        grad_out,
        y1,
        x_col,
        x_col_s,
        a_col,
        a_col_s,
        o_col,
        o_col_s,
        w1_col,
        w1_col_s,
        w2_col,
        w2_col_s,
        wo_col,
        wo_col_s,
        b1,
        fc1_layouts,
        fc2_layouts,
        proj_layouts,
        k,
        ko,
        want_b1_grad,
        default_backend,
        triton_colsum,
        w1_to_main_grad,
        w_o_to_main_grad,
        w_2_to_main_grad,
    )


@mlp_proj_fp6_bwd_impl.register_fake
def _mlp_proj_fp6_bwd_impl_fake(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    o_col: torch.Tensor,
    o_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w2_col: torch.Tensor,
    w2_col_s: torch.Tensor,
    wo_col: torch.Tensor,
    wo_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    fc2_layouts: str,
    proj_layouts: str,
    k: int,
    ko: int,
    want_b1_grad: bool,
    default_backend: Optional[int] = None,
    triton_colsum: bool = False,
    w1_to_main_grad: bool = False,
    w_o_to_main_grad: bool = False,
    w_2_to_main_grad: bool = False,
):
    m, f = y1.shape
    h = grad_out.shape[1]
    bf16 = torch.bfloat16  # the gradients are bf16 as in the body, whatever the dtype of grad_out
    r1, r2, rp = _roles(fc1_layouts), _roles(fc2_layouts), _roles(proj_layouts)
    shared = mlp_proj_fp6_shares_grad_pack(fc2_layouts, proj_layouts)

    def packs(on: bool, rows: int, layout: str):
        if not on:
            return grad_out.new_empty((0,), dtype=torch.uint8), grad_out.new_empty((0,), dtype=torch.uint8)
        packed, scale = mxfp6_pack_sizes(rows, m, layout)
        return grad_out.new_empty((packed,), dtype=torch.uint8), grad_out.new_empty(
            (scale,), dtype=torch.uint8
        )

    # A gradient sent to a buffer is empty and its packs are returned, as in the body.
    return (
        grad_out.new_empty((m, k), dtype=bf16),
        grad_out.new_empty((0,) if w1_to_main_grad else (f, k), dtype=bf16),
        grad_out.new_empty((f,) if want_b1_grad else (0,), dtype=bf16),
        grad_out.new_empty((m, ko), dtype=bf16),
        grad_out.new_empty((0,) if w_o_to_main_grad else (h, ko), dtype=bf16),
        grad_out.new_empty((0,) if w_2_to_main_grad else (h, f), dtype=bf16),
        *packs(w1_to_main_grad, f, r1.g_m),
        *packs(w_o_to_main_grad and not shared, h, rp.g_m),
        *packs(w_2_to_main_grad or (w_o_to_main_grad and shared), h, r2.g_m),
    )
