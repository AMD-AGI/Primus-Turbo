###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W6 branch of ``linear_act_fp6``: one linear ``x @ w.T`` whose last output columns are an activation the op does not
apply (a ``PendingActivation``), on MXFP6 (E2M3) operands, the backward in the formats of the plan
(``Float6QuantConfig(default_backend=FLYDSL_HYBRID, dgrad_format=E2M1_X2, wgrad_format=E2M1_X2)`` plans ``tilescale,fp4,fp4``).

It is the producer half of ``fp6_halves`` on the A6W6 kernel set (``fp6_a6w6_kernel_set``, which holds every kernel call) with
its activation pending and ``produce_bwd_two_source``, for ONE plan over the weight's width ``N`` (a transformer single block's
``linear1``: the QKV rows and the MLP's input rows held as one parameter)::

    fwd  w   : w_row, w_col             = pack(w)                       the weight's pack, both directions
         x   : x_row, x_col             = pack(x)                       the activation dual: row pack + wgrad col pack
         out : out [M, N]               = gemm(x_row, w_row)            ONE GEMM over all N, bias-free
    bwd  both sources, one pack:
               g_row, g_col, b1_parts   = pack([grad_head | gelu_tanh'(pre + b1) * grad_act])   BIAS_GELU_BACKWARD on the
                                                                        second leg, ONE joined pack (two launches), both read in place
               grad_x                   = gemm(g_row, w_col)            ONE dgrad over all N (contract N)
               grad_w [N, K]            = gemm(g_col, x_col)            ONE wgrad, contract M
               grad_b1 [F]              = sum of b1_parts               the packer's fp32 column-sum partials

The A6W6 GEMM has no bias epilogue: the bias of the activation (``b1``) is added, with the GELU, by the consumer's pack
(``mlp_proj_fp6`` over the ``PendingActivation``), and again by the dGELU pack here; the saved output is the bias-free ``out``,
as in the unsplit op. The head's columns take no bias in the op (a framework adds its head bias, an attention's QKV bias,
outside it). The output ``[M, N]`` is the head ``[:, :N - F]`` and the pre-activation ``[:, N - F:]``.

Operands: ``x [M, K]`` bf16 and contiguous, the weight ``[N, K]`` bf16 and contiguous (or a pre-quantized weight,
``MXFP6PrequantizedWeight``, built for that ``N``), M, N, F and K multiples of 256, on one CUDA device; the head's width
``N - F`` and ``F`` must be what the joined gradient pack takes (``grad_joined_pack_error``: tilescale layouts).

Numerics, against today's two linears (the head's and the activation's) with their two dgrads and a bf16 add: the forward bytes
of each output element are those of the separate linear (one GEMM over the whole N, whose rows are the separate GEMMs' rows),
and the packs of ``x`` and of the weight are the same blocks; the backward differs: one dgrad over K = N accumulates the head's and the
activation's contraction in fp32 and rounds once, where two dgrads each round to bf16 and are added. This is the one numerics
change of the op (opt-in with the op).

The bodies are plain functions (``_linear_act_fp6_a6w6_fwd`` / ``_linear_act_fp6_a6w6_bwd``) so that CPU tests can call them
with the packers and the GEMMs stubbed; the custom ops are thin wrappers with fakes.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import MXFP6_TILE_SIZE
from primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set import (
    A6W6KernelSet,
    _roles,
    grad_joined_pack_error,
)
from primus_turbo.pytorch.kernels.gemm.fp6_halves import (
    ProducerSaved,
    produce_bwd_two_source,
    produce_fwd,
)
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import ActKind, ActLeg
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import _empty
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    _packer_operand,
    mxfp6_pack_sizes,
)

__all__ = [
    "linear_act_fp6_a6w6_bwd_impl",
    "linear_act_fp6_a6w6_fwd_impl",
    "linear_act_fp6_a6w6_shape_error",
]

# what the forward returns after ``out``: x's column pack and the weight's, as (packed, scale) pairs (uint8)
_N_SAVED_BLOBS = 4


def linear_act_fp6_a6w6_shape_error(
    x: torch.Tensor, w: torch.Tensor, act_features: Optional[int] = None
) -> Optional[str]:
    """Why ``x [M, K]``, the weight ``[N, K]`` and ``act_features`` (the width of the activation, the last ``act_features`` of
    ``N``) do not fit the A6W6 op, or None. ``act_features=None`` leaves it out. Pure metadata: nothing here reads an address or
    a layout plan (the packers' own checks follow)."""
    if x.ndim != 2 or w.ndim != 2:
        return f"expected 2D x [M, K] and weight [N, K], got {x.ndim}D and {w.ndim}D"
    for name, t in (("x", x), ("weight", w)):
        if t.dtype != torch.bfloat16:
            return f"operands must be bf16, got {name}={t.dtype}"
        if t.device != x.device:
            return f"operands must share one device, got x on {x.device} and {name} on {t.device}"
        if not t.is_contiguous():
            return f"x and the weight must be contiguous ({name} is not)"
    m, k = x.shape
    if w.shape[1] != k:
        return f"K mismatch: x is {tuple(x.shape)} and weight is {tuple(w.shape)} (expected [N, K])"
    n = w.shape[0]
    if n <= 0 or n % MXFP6_TILE_SIZE:
        return f"the weight's N must be a positive multiple of {MXFP6_TILE_SIZE}, got weight {tuple(w.shape)}"
    if m <= 0 or m % MXFP6_TILE_SIZE:
        return f"M must be a positive multiple of {MXFP6_TILE_SIZE} (the packs cover whole tiles), got M={m}"
    if k <= 0 or k % MXFP6_TILE_SIZE:
        return f"K must be a positive multiple of {MXFP6_TILE_SIZE}, got K={k}"
    if act_features is not None:
        if act_features <= 0 or act_features >= n:
            return f"act_features must be in (0, N) with N={n}, got {act_features}"
        if act_features % MXFP6_TILE_SIZE:
            return f"act_features must be a multiple of {MXFP6_TILE_SIZE}, got {act_features}"
    return None


def _check_fwd(x, w, layouts: str) -> None:
    err = linear_act_fp6_a6w6_shape_error(x, w)
    if err is not None:
        raise ValueError(f"A6W6 linear with a pending activation (Float6QuantConfig MXFP6 forward): {err}")
    _roles(layouts)  # a malformed plan raises here, naming the plan


def _unsaved(like: torch.Tensor):
    """What ``linear_act_fp6_a6w6_fwd_impl`` returns after ``out`` when the backward is not wanted: four empty tensors (each
    its own: a custom op may not return one tensor twice)."""
    return tuple(like.new_empty((0,), dtype=torch.uint8) for _ in range(_N_SAVED_BLOBS))


def _linear_act_fp6_a6w6_fwd(
    x: torch.Tensor,
    w: torch.Tensor,
    layouts: str,
    want_grad: bool,
    default_backend: Optional[int],
):
    """Body of ``linear_act_fp6_a6w6_fwd_impl``. ``want_grad=False`` skips the column packs and returns empty tensors in their place."""
    _check_fwd(x, w, layouts)
    m, k = x.shape
    n = w.shape[0]
    ks = A6W6KernelSet(layouts, m=m, n=n, k=k, default_backend=default_backend)
    # this op's launch order: the weight, then x (the halves take packed operands and fix no order)
    w_op = ks.pack_weight(w, want_bwd=want_grad)
    (x_op,) = ks.pack_act((ActLeg(x, ActKind.NONE, None),), joined=False, want_col=want_grad)
    # no activation asked of the GEMM: its output is the head and the (bias-free) pre-activation
    leg, produced = produce_fwd(
        ks, x_op, w_op, None, act=ActKind.NONE, alone=False, n=n, k=k, want_grad=want_grad
    )
    if produced is None:
        return leg.t, *_unsaved(x)
    return leg.t, *ks.saved(produced.x_col), *ks.save_weight(w, w_op)


def _check_bwd(
    grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s, b1, layouts: str, k: int, act_features: int
) -> None:
    """Raise ``ValueError`` unless ``grad_head [M, N - F]``, ``grad_act [M, F]``, the saved ``out [M, N]`` and the saved packs
    (the blobs carry no shape) fit one forward. The saved output is bf16; a gradient is any floating-point dtype (the body converts
    one that is not bf16, as the consumer's ``mlp_proj_fp6`` does with the gradient it takes)."""
    if any(t.ndim != 2 for t in (grad_head, grad_act, out)):
        raise ValueError("A6W6 linear backward: the gradients and the saved output must be 2D")
    if out.dtype != torch.bfloat16:
        raise ValueError(f"A6W6 linear backward: the saved output must be bf16, got {out.dtype}")
    if not (grad_head.is_floating_point() and grad_act.is_floating_point()):
        raise ValueError(
            "A6W6 linear backward: the gradients must be floating-point, got "
            f"{[t.dtype for t in (grad_head, grad_act)]}"
        )
    if any(t.dtype != torch.uint8 for t in (x_col, x_col_s, w_col, w_col_s)):
        raise ValueError("A6W6 linear backward: the saved packs are the forward's uint8 bytes")
    if not out.is_contiguous():
        raise ValueError("A6W6 linear backward: the saved output must be contiguous")
    m, n = out.shape
    f = act_features
    if tuple(grad_head.shape) != (m, n - f) or tuple(grad_act.shape) != (m, f):
        raise ValueError(
            f"A6W6 linear backward: grad_head is {tuple(grad_head.shape)} and grad_act {tuple(grad_act.shape)}, which are not "
            f"the [M, N - F] and [M, F] of the saved output {tuple(out.shape)} with act_features={f}"
        )
    if b1 is not None and tuple(b1.shape) != (f,):
        raise ValueError(f"A6W6 linear backward: b1 must be [F] = [{f}], got {tuple(b1.shape)}")
    for name, dim in (("M", m), ("N", n), ("F", f), ("K", k)):
        if dim <= 0 or dim % MXFP6_TILE_SIZE:
            raise ValueError(
                f"A6W6 linear backward: {name} must be a positive multiple of {MXFP6_TILE_SIZE}, got {dim}"
            )
    why = grad_joined_pack_error(layouts, m, n - f, f)
    if why is not None:
        raise ValueError(f"A6W6 linear backward: {why}")
    r = _roles(layouts)
    for name, blob, rows, contraction, layout in (
        ("x_col", x_col, k, m, r.a_m),
        ("w_col", w_col, k, n, r.b_n),
    ):
        want = mxfp6_pack_sizes(rows, contraction, layout)[0]
        if blob.numel() != want:
            raise ValueError(
                f"A6W6 linear backward: {name} has {blob.numel()} bytes, the {layout!r} pack of "
                f"[{rows}, {contraction}] has {want}"
            )


def _linear_act_fp6_a6w6_bwd(
    grad_head: torch.Tensor,
    grad_act: torch.Tensor,
    out: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    layouts: str,
    k: int,
    act_features: int,
    want_b1_grad: bool,
    default_backend: Optional[int],
    triton_colsum: bool,
    wgrad_to_main_grad: bool,
):
    """Body of ``linear_act_fp6_a6w6_bwd_impl``; returns ``(grad_x, grad_w, grad_b1, g_col, g_col_s)``: ``grad_w`` empty and
    the gradient's column pack returned in its place with ``wgrad_to_main_grad``, ``grad_b1`` empty unless ``want_b1_grad``."""
    _check_bwd(grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s, b1, layouts, k, act_features)
    m, n = out.shape
    ks = A6W6KernelSet(
        layouts,
        m=m,
        n=n,
        k=k,
        default_backend=default_backend,
        triton_colsum=triton_colsum,
        two_source_grad_pack=True,
    )
    # the packer reads each source in place at its own row stride; a source it cannot read so (a column stride other than 1, an odd
    # row stride or base) is copied here, inside the op: the address is not readable on a traced tensor, and the caller (the autograd
    # backward) must not look at a gradient's strides itself: torch.compile would then copy every gradient (``Function.backward``)
    grad_head, grad_act = (
        g if g.dtype == torch.bfloat16 else g.to(torch.bfloat16) for g in (grad_head, grad_act)
    )
    grad_head, grad_act = _packer_operand(grad_head), _packer_operand(grad_act)
    saved = ProducerSaved(out, b1, ks.restore((x_col, x_col_s)))
    grad_x, dw, grad_b1 = produce_bwd_two_source(
        ks,
        grad_head,
        grad_act,
        saved,
        (w_col, w_col_s),
        act=ActKind.GELU_TANH,
        act_features=act_features,
        want_bias_grad=want_b1_grad,
        defer_wgrad=wgrad_to_main_grad,
    )
    if wgrad_to_main_grad:
        grad_w, g_col, g_col_s = _empty(out, torch.bfloat16), dw.q, dw.s
    else:
        grad_w, g_col, g_col_s = dw, _empty(out), _empty(out)
    return (
        grad_x,
        grad_w,
        grad_b1 if want_b1_grad else _empty(out, torch.bfloat16),
        g_col,
        g_col_s,
    )


@torch.library.custom_op("primus_turbo::linear_act_fp6_a6w6_fwd_impl", mutates_args=(), device_types="cuda")
def linear_act_fp6_a6w6_fwd_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    layouts: str,
    want_grad: bool,
    default_backend: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``out [M, N] = x @ w.T`` on MXFP6 operands (``x [M, K]`` and the weight ``[N, K]``, bf16; or a pre-quantized weight): ONE
    GEMM over the weight, bias-free (module docstring).

    Returns ``(out, x_col, x_col_s, w_col, w_col_s)``: the output, then what the backward reads: the column packs (uint8) of
    ``x`` and of the weight. With ``want_grad=False`` those four are empty. ``layouts``: the ``"fwd,dgrad,wgrad"`` GEMM
    layouts (``join_mlp_fp6_layouts``) of the linear over ``[M, N, K]``; ``default_backend``: as for ``gemm_fp6_impl``."""
    return _linear_act_fp6_a6w6_fwd(x, w, layouts, want_grad, default_backend)


@linear_act_fp6_a6w6_fwd_impl.register_fake
def _linear_act_fp6_a6w6_fwd_impl_fake(x, w, layouts, want_grad, default_backend=None):
    _check_fwd(x, w, layouts)
    m, k = x.shape
    n = w.shape[0]
    out = x.new_empty((m, n), dtype=torch.bfloat16)  # the A6W6 GEMM writes bf16
    if not want_grad:
        return out, *_unsaved(x)
    r = _roles(layouts)

    def blobs(rows: int, contraction: int, layout: str):
        packed, scale = mxfp6_pack_sizes(rows, contraction, layout)
        return x.new_empty((packed,), dtype=torch.uint8), x.new_empty((scale,), dtype=torch.uint8)

    return out, *blobs(k, m, r.a_m), *blobs(k, n, r.b_n)


@torch.library.custom_op("primus_turbo::linear_act_fp6_a6w6_bwd_impl", mutates_args=(), device_types="cuda")
def linear_act_fp6_a6w6_bwd_impl(
    grad_head: torch.Tensor,
    grad_act: torch.Tensor,
    out: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    layouts: str,
    k: int,
    act_features: int,
    want_b1_grad: bool,
    default_backend: Optional[int] = None,
    triton_colsum: bool = False,
    wgrad_to_main_grad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of ``linear_act_fp6_a6w6_fwd_impl`` from ``grad_head [M, N - F]`` and ``grad_act [M, F]`` (bf16, or any other
    floating-point dtype, which is converted to bf16 here, as ``mlp_proj_fp6`` converts the gradient it takes; any strides: a
    gradient with unit column stride is read in place at its row stride, as the consumer's input gradient and an attention's q/k/v
    gradient are; any other is copied here), the saved ``out [M, N]`` and the saved column packs.
    ``act_features`` is F, the width of the activation (the last F columns of ``out``) and ``b1 [F]`` its bias (or None); ``k``
    the input width (the blobs carry no shape).

    Returns ``(grad_x [M, K], grad_w [N, K], grad_b1 [F], g_col, g_col_s)`` in bf16 and uint8: the gradient of the
    weight, ``grad_b1`` the column sum of ``gelu_tanh'(pre + b1) * grad_act`` from the
    packer's fp32 partials (empty unless ``want_b1_grad``; ``triton_colsum`` finishes them with one Triton column sum). With
    ``wgrad_to_main_grad`` the weight gradient is not computed: ``grad_w`` is empty and the gradient's column pack ``g_col`` /
    ``g_col_s`` is returned for ``mxfp6_wgrad_into_``, which runs that GEMM into the weight's ``main_grad``. It mutates nothing."""
    return _linear_act_fp6_a6w6_bwd(
        grad_head,
        grad_act,
        out,
        x_col,
        x_col_s,
        w_col,
        w_col_s,
        b1,
        layouts,
        k,
        act_features,
        want_b1_grad,
        default_backend,
        triton_colsum,
        wgrad_to_main_grad,
    )


@linear_act_fp6_a6w6_bwd_impl.register_fake
def _linear_act_fp6_a6w6_bwd_impl_fake(
    grad_head,
    grad_act,
    out,
    x_col,
    x_col_s,
    w_col,
    w_col_s,
    b1,
    layouts,
    k,
    act_features,
    want_b1_grad,
    default_backend=None,
    triton_colsum=False,
    wgrad_to_main_grad=False,
):
    _check_bwd(grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s, b1, layouts, k, act_features)
    m, n = out.shape
    bf16 = torch.bfloat16
    if wgrad_to_main_grad:
        packed, scale = mxfp6_pack_sizes(n, m, _roles(layouts).g_m)
        g_col, g_col_s = (out.new_empty((size,), dtype=torch.uint8) for size in (packed, scale))
    else:
        g_col, g_col_s = out.new_empty((0,), dtype=torch.uint8), out.new_empty((0,), dtype=torch.uint8)
    return (
        out.new_empty((m, k), dtype=bf16),
        out.new_empty((0,) if wgrad_to_main_grad else (n, k), dtype=bf16),
        out.new_empty((act_features,) if want_b1_grad else (0,), dtype=bf16),
        g_col,
        g_col_s,
    )
