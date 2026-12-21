###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The joined (unsplit) A6W6 form of ``mlp_proj_fp6``: ``linear(cat([o, gelu_tanh(linear(x, w1, b1))], 1), w_o)`` on MXFP6
(E2M3) operands with the out-projection as ONE GEMM over its whole input width, K = Ko + F, instead of the two GEMMs of
``mlp_proj_fp6_impl`` (the attention half over Ko, the activation half over F) that the caller sums.

It is the joined-consumer composition of ``fp6_halves`` on the A6W6 kernel set (``fp6_a6w6_kernel_set``, which holds every
kernel call) with ``merged_legs`` on: a producer (fc1, its GELU pending) and a consumer over the two legs ``[o | activation]``
with one weight ``w_o [H, Ko + F]``::

    fwd  fc1 :  y1                          = gemm(x_row, w1_row)                 contract K (no bias; x_row is the caller's pack)
         cat :  cat_row, cat_col            = pack([o | gelu_tanh(y1 + b1)])      ONE pack, BIAS_GELU on the second leg
         prj :  out                         = gemm(cat_row, wo_row)               ONE GEMM, contract Ko + F
    bwd  pack:  g_row, g_col                = pack(grad_out)                      one read of grad_out
         prj :  [grad_o | grad_act]         = gemm(g_row, wo_col)                 contract H: one [M, Ko + F] result, two column views
                grad_wo                     = gemm(g_col, cat_col)                contract M: one [H, Ko + F] gradient
         act :  g1_row, g1_col, b1_col_sum  = pack(gelu_tanh'(y1 + b1) * grad_act)   BIAS_GELU_BACKWARD, grad_act read in place
         fc1 :  grad_x                      = gemm(g1_row, w1_col)                contract F
                grad_w1                     = gemm(g1_col, x_col)                 contract M

Neither the concatenation nor the activation is written to HBM, and no copy of an operand the packers can read in place is made
(an ``o`` view with an unaligned base or a row stride that is not a multiple of 8 elements is copied first): the joined
pack reads ``o`` and fc1's output in place (``quantize_mxfp6_pair_dual(joined=True)``, ONE launch, when the projection's layouts are
``MXFP6_PAIR_LAYOUTS`` and the shape fits its contract; else ``quantize_mxfp6_joined_dual``, two launches, any tilescale
layouts), and the dGELU pack reads ``grad_act``, a column view of the projection's input gradient, with its row stride. The
bytes of every pack are those of ``quantize_mxfp6_dual`` of the concatenated matrix (the pack tests of those packers),
except that the FlyDSL pair kernel (``MXFP6_PAIR_LAYOUTS``) can pack a row-direction group that holds several infinities
to other code bytes (the scales and the column pack are equal).

Numerics, where this op differs from ``mlp_proj_fp6_impl`` (the same packs, the same quantization of every operand):

* **One accumulation over Ko + F.** The split op rounds ``out_m`` (the activation's half) and ``out_o`` (the attention half)
  to bf16 each and sums them in bf16; here the GEMM accumulates both halves in fp32 and rounds once. The forward output
  therefore differs from the split op's by the bf16 rounding of its two partial sums, which is the only difference of the
  forward (the packs are the same bytes per element). The dgrad GEMM contracts H and the wgrad GEMM contracts M for every
  output column in both forms; they differ at most by the GEMM's tile order for a different N.
* **The weight gradient is one ``[H, Ko + F]`` tensor**, whose first ``Ko`` columns are the attention half's; ``grad_o`` is a
  column view of the projection's input gradient (row stride ``Ko + F``, unit column stride), not a copy. So the whole
  ``[M, Ko + F]`` buffer stays alive until the consumer of ``grad_o`` (the attention backward) releases it, where the split
  form frees the activation's gradient after its dGELU pack: about ``M * F * 2`` bytes more while that block's attention
  backward runs.
* The pre-activation saved for the backward is ``y1`` without the bias (the dGELU pack adds ``b1`` itself), as in the split op.
* fc1's bias gradient is finished as in the split op (the packer's fp32 partials, ``.sum(0)`` or ``triton_colsum``).

A weight gradient is returned, or, with ``w1_to_main_grad`` / ``w_o_to_main_grad`` (``fuse_bgrad_accum_pattern="megatron"``), not
computed here: the backward op returns the packs of the gradients its wgrad GEMMs read and the caller runs each into the weight's
``main_grad`` with ``mxfp6_wgrad_into_`` (``mlp_proj_fp6``'s Function). A pre-quantized weight (``MXFP6PrequantizedWeight``) is
packed by being read: ``w1`` as ``[F, K]`` planes and ``w_o`` as ``[H, Ko + F]`` planes. ``b_out`` is added by the caller outside
the op, as for the split form.

The consumer of a pending activation (``mlp_proj_fp6_joined_act_{fwd,bwd}_impl``, below) is the same projection with fc1 somewhere
else: ``linear_act_fp6`` made the pre-activation (a column view of its output, bias-free) and hands it, with ``b1``, as a
``PendingActivation``; the joined pack applies ``b1`` and the GELU to it in place, and the backward returns ``grad_cat [M, Ko + F]``,
which the caller cuts into ``o``'s gradient and the activation's.

Operands: ``x [M, K]`` (as its row pack, ``mlp_proj_fp6_pack_x``), ``w1 [F, K]``, ``o [M, Ko]``, ``w_o [H, Ko + F]`` bf16,
``b1 [F]`` bf16 or ``None``; M, K, F, H and Ko multiples of 256, the plans' tilescale layouts for the projection
(``joined_pack_error`` says why a shape or a layout cannot be packed). The bodies are plain functions
(``_mlp_proj_fp6_joined_fwd`` / ``_mlp_proj_fp6_joined_bwd``) so that CPU tests can call them with the packers and the GEMM
stubbed; the custom ops are thin wrappers with fakes.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import MXFP6_TILE_SIZE
from primus_turbo.pytorch.core.pending_activation import (
    PendingActivation,
    register_pending_consumer,
)
from primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set import (
    A6W6KernelSet,
    _roles,
    joined_pack_error,
)
from primus_turbo.pytorch.kernels.gemm.fp6_halves import (
    ConsumerSaved,
    ProducerSaved,
    consume_bwd,
    consume_fwd,
    produce_bwd,
    produce_fwd,
)
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import (
    ActKind,
    ActLeg,
    ActOperand,
    Packed,
)
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import _empty
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    _packer_operand,
    mxfp6_pack_sizes,
)

__all__ = [
    "mlp_proj_fp6_joined_act_bwd_impl",
    "mlp_proj_fp6_joined_act_fwd_impl",
    "mlp_proj_fp6_joined_act_shape_error",
    "mlp_proj_fp6_joined_bwd_impl",
    "mlp_proj_fp6_joined_fwd_impl",
    "mlp_proj_fp6_joined_shape_error",
]

# what the forward returns after ``out`` when the backward is not wanted: y1 (bf16), then the column packs of ``[o | activation]``,
# w1 and w_o as (packed, scale) pairs (uint8); x's column pack is the caller's
_N_SAVED_BLOBS = 6


def mlp_proj_fp6_joined_shape_error(x_shape, w1_shape, o_shape, w_o_shape) -> Optional[str]:
    """Why ``x [M, K]``, ``w1 [F, K]``, ``o [M, Ko]`` and ``w_o [H, Ko + F]`` (given by their shapes) do not fit the op, or
    None: 2-D operands that chain, M, K, F, H and Ko positive multiples of 256 (each is a dimension of one of the GEMMs and of
    the packs)."""
    x_shape, w1_shape, o_shape, w_o_shape = (tuple(s) for s in (x_shape, w1_shape, o_shape, w_o_shape))
    if any(len(s) != 2 for s in (x_shape, w1_shape, o_shape, w_o_shape)):
        return (
            "expected 2D x [M, K], w1 [F, K], o [M, Ko] and w_o [H, Ko + F], got "
            f"{len(x_shape)}D, {len(w1_shape)}D, {len(o_shape)}D and {len(w_o_shape)}D"
        )
    if w1_shape[1] != x_shape[1]:
        return f"K mismatch: x is {x_shape} and w1 is {w1_shape} (expected [F, K])"
    if o_shape[0] != x_shape[0]:
        return f"M mismatch: x is {x_shape} and o is {o_shape} (expected [M, Ko])"
    if w_o_shape[1] != o_shape[1] + w1_shape[0]:
        return (
            f"Ko + F mismatch: o is {o_shape}, w1 is {w1_shape} and w_o is {w_o_shape} "
            "(expected w_o [H, Ko + F], the whole out-projection weight)"
        )
    dims = (("M", x_shape[0]), ("K", x_shape[1]), ("F", w1_shape[0]), ("H", w_o_shape[0]), ("Ko", o_shape[1]))
    misaligned = {name: dim for name, dim in dims if dim <= 0 or dim % MXFP6_TILE_SIZE}
    if misaligned:
        return f"M, K, F, H and Ko must be positive multiples of {MXFP6_TILE_SIZE}, got " + ", ".join(
            f"{name}={dim}" for name, dim in misaligned.items()
        )
    return None


def _check_fwd(x_row, w1, b1, o, w_o, fc1_layouts: str, proj_layouts: str) -> None:
    """Raise ``ValueError`` unless the operands fit the forward and the projection's joined pack can pack ``[o | activation]``."""
    m, k = o.shape[0] if o.ndim == 2 else -1, w1.shape[1] if w1.ndim == 2 else -1
    problem = mlp_proj_fp6_joined_shape_error((m, k), w1.shape, o.shape, w_o.shape)
    if problem is not None:
        raise ValueError(f"mlp_proj_fp6 (joined): {problem}")
    f, ko = w1.shape[0], o.shape[1]
    if b1 is not None and tuple(b1.shape) != (f,):
        raise ValueError(f"mlp_proj_fp6 (joined): b1 must be [F] = [{f}], got {tuple(b1.shape)}")
    want = mxfp6_pack_sizes(m, k, _roles(fc1_layouts).a_k)[0]
    if x_row.numel() != want:
        raise ValueError(
            f"mlp_proj_fp6 (joined): x_row has {x_row.numel()} bytes, the pack of x [{m}, {k}] has {want}"
        )
    problem = joined_pack_error(proj_layouts, m, ko, f)
    if problem is not None:
        raise ValueError(f"mlp_proj_fp6 (joined): {problem}")


def _unsaved(like: torch.Tensor):
    """What ``mlp_proj_fp6_joined_fwd_impl`` returns after ``out`` when the backward is not wanted: seven empty tensors (each
    its own: a custom op may not return one tensor twice)."""
    return (
        like.new_empty((0,), dtype=torch.bfloat16),
        *(like.new_empty((0,), dtype=torch.uint8) for _ in range(_N_SAVED_BLOBS)),
    )


def _mlp_proj_fp6_joined_fwd(
    x_row: torch.Tensor,
    x_row_s: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o: torch.Tensor,
    fc1_layouts: str,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int],
):
    """Body of ``mlp_proj_fp6_joined_fwd_impl``. ``want_grad=False`` skips the weights' column packs and returns empty tensors in
    place of the saved ones; the joined pack has no row-only mode, so it still writes the column pack of ``[o | activation]``
    (dropped). ``x`` is not an operand: ``x_row`` / ``x_row_s`` are its row pack (``mlp_proj_fp6_pack_x``)."""
    _check_fwd(x_row, w1, b1, o, w_o, fc1_layouts, proj_layouts)
    # the joined packers read in place and refuse a view they cannot read; the split form copies it
    o = _packer_operand(o)
    m, k = o.shape[0], w1.shape[1]
    f, h, ko = w1.shape[0], w_o.shape[0], o.shape[1]
    ks1 = A6W6KernelSet(fc1_layouts, m=m, n=f, k=k, default_backend=default_backend)
    ksj = A6W6KernelSet(proj_layouts, m=m, n=h, k=ko + f, default_backend=default_backend, merged_legs=True)
    # This op's launch order: both weights, fc1, then the one pack of [o | activation] and the one GEMM; x is packed by the caller.
    x_op = ActOperand(Packed(x_row, x_row_s), None)
    w1_op = ks1.pack_weight(w1, want_bwd=want_grad)
    wo_op = ksj.pack_weight(w_o, want_bwd=want_grad)
    act_leg, produced = produce_fwd(
        ks1, x_op, w1_op, b1, act=ActKind.GELU_TANH, alone=False, n=f, k=k, want_grad=want_grad
    )
    out, consumed = consume_fwd(
        ksj, (ActLeg(o, ActKind.NONE, None), act_leg), wo_op, n=h, want_grad=want_grad
    )
    if consumed is None:
        return out, *_unsaved(o)
    return (
        out,
        produced.pre,
        *ksj.saved(consumed.a_col),
        *ks1.save_weight(w1, w1_op),
        *ksj.save_weight(w_o, wo_op),
    )


def _check_bwd(
    grad_out, y1, cat_col, cat_col_s, w1_col, w1_col_s, wo_col, wo_col_s, fc1_layouts, proj_layouts, k, ko
) -> None:
    """Raise ``ValueError`` unless ``grad_out [M, H]``, the saved ``y1 [M, F]`` and the saved packs are one forward's, in
    the sizes the plans give them (the blobs carry no shape)."""
    if grad_out.ndim != 2 or y1.ndim != 2:
        raise ValueError("mlp_proj_fp6 (joined) backward: grad_out and y1 must be 2D")
    if grad_out.dtype != torch.bfloat16 or y1.dtype != torch.bfloat16:
        raise ValueError(
            f"mlp_proj_fp6 (joined) backward: grad_out and y1 must be bf16, got {grad_out.dtype} and {y1.dtype}"
        )
    m, f = y1.shape
    h = grad_out.shape[1]
    if grad_out.shape[0] != m:
        raise ValueError(
            f"mlp_proj_fp6 (joined) backward: grad_out is {tuple(grad_out.shape)} and y1 {tuple(y1.shape)}: not one forward's"
        )
    for name, dim in (("M", m), ("K", k), ("F", f), ("H", h), ("Ko", ko)):
        if dim <= 0 or dim % MXFP6_TILE_SIZE:
            raise ValueError(
                f"mlp_proj_fp6 (joined) backward: {name} must be a positive multiple of {MXFP6_TILE_SIZE}, got {dim}"
            )
    r1, rj = _roles(fc1_layouts), _roles(proj_layouts)
    for name, blob, rows, contraction, layout in (
        ("cat_col", cat_col, ko + f, m, rj.a_m),
        ("w1_col", w1_col, k, f, r1.b_n),
        ("wo_col", wo_col, ko + f, h, rj.b_n),
    ):
        want = mxfp6_pack_sizes(rows, contraction, layout)[0]
        if blob.numel() != want:
            raise ValueError(
                f"mlp_proj_fp6 (joined) backward: {name} has {blob.numel()} bytes, the {layout!r} pack of "
                f"[{rows}, {contraction}] has {want}"
            )
    for name, blob in (
        ("cat_col_s", cat_col_s),
        ("w1_col_s", w1_col_s),
        ("wo_col_s", wo_col_s),
        ("cat_col", cat_col),
        ("w1_col", w1_col),
        ("wo_col", wo_col),
    ):
        if blob.dtype != torch.uint8:
            raise ValueError(f"mlp_proj_fp6 (joined) backward: {name} must be the forward's uint8 bytes")


def _mlp_proj_fp6_joined_bwd(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    wo_col: torch.Tensor,
    wo_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    proj_layouts: str,
    k: int,
    ko: int,
    want_b1_grad: bool,
    default_backend: Optional[int],
    triton_colsum: bool = False,
    w1_to_main_grad: bool = False,
    w_o_to_main_grad: bool = False,
):
    """Body of ``mlp_proj_fp6_joined_bwd_impl``; returns ``(grad_x, grad_w1, grad_b1, grad_o, grad_wo, g1_col, g1_col_s, gj_col,
    gj_col_s)``, ``grad_b1`` empty unless ``want_b1_grad``, ``grad_o`` a column view of the projection's input gradient. A
    weight sent to ``main_grad`` has an empty gradient and its output gradient's column pack comes back in its place."""
    _check_bwd(
        grad_out, y1, cat_col, cat_col_s, w1_col, w1_col_s, wo_col, wo_col_s, fc1_layouts, proj_layouts, k, ko
    )
    m, f = y1.shape
    h = grad_out.shape[1]
    ks1 = A6W6KernelSet(
        fc1_layouts, m=m, n=f, k=k, default_backend=default_backend, triton_colsum=triton_colsum
    )
    ksj = A6W6KernelSet(proj_layouts, m=m, n=h, k=ko + f, default_backend=default_backend, merged_legs=True)
    # the projection: [grad_o | grad_act] contracts H (one GEMM, two column views of its result: no copy, the packers read any
    # row stride), grad_wo contracts M
    (grad_o, grad_act), grad_wo = consume_bwd(
        ksj,
        grad_out,
        ConsumerSaved(ksj.restore((cat_col, cat_col_s))),
        (wo_col, wo_col_s),
        widths=(ko, f),
        defer_wgrad=w_o_to_main_grad,
    )
    # gelu_tanh'(y1 + b1) * grad_act packed without being assembled (grad_act read in place); its column sums are fc1's bias
    # gradient; then fc1
    grad_x, grad_w1, grad_b1 = produce_bwd(
        ks1,
        grad_act,
        ProducerSaved(y1, b1, ks1.restore((x_col, x_col_s))),
        (w1_col, w1_col_s),
        act=ActKind.GELU_TANH,
        want_bias_grad=want_b1_grad,
        defer_wgrad=w1_to_main_grad,
    )
    return (
        grad_x,
        _empty(grad_out, torch.bfloat16) if w1_to_main_grad else grad_w1,
        grad_b1 if want_b1_grad else _empty(grad_out, torch.bfloat16),
        grad_o,
        _empty(grad_out, torch.bfloat16) if w_o_to_main_grad else grad_wo,
        *_deferred_packs(grad_w1 if w1_to_main_grad else None, grad_out),
        *_deferred_packs(grad_wo if w_o_to_main_grad else None, grad_out),
    )


def _deferred_packs(packed, like: torch.Tensor):
    """The ``(blob, scale)`` of the gradient column pack a weight sent to ``main_grad`` returns in place of its gradient, or two
    empty tensors for a weight that is not."""
    if packed is None:
        return _empty(like), _empty(like)
    return packed.q, packed.s


@torch.library.custom_op("primus_turbo::mlp_proj_fp6_joined_fwd_impl", mutates_args=(), device_types="cuda")
def mlp_proj_fp6_joined_fwd_impl(
    x_row: torch.Tensor,
    x_row_s: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o: torch.Tensor,
    fc1_layouts: str,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """``out [M, H] = cat([o, gelu_tanh(x @ w1.T + b1)], 1) @ w_o.T`` on MXFP6 operands (``w1 [F, K]``, ``b1 [F]``, ``o [M, Ko]``,
    ``w_o [H, Ko + F]``, all bf16; ``x [M, K]`` as its row pack ``x_row`` / ``x_row_s`` from ``mlp_proj_fp6_pack_x``): the
    projection is ONE GEMM over Ko + F, and neither the concatenation nor the activation is written to HBM.

    Returns ``(out, y1, cat_col, cat_col_s, w1_col, w1_col_s, wo_col, wo_col_s)``: the output, then what the backward reads:
    ``y1 [M, F]`` (fc1's output without the bias) and the column packs of ``[o | activation]``, ``w1`` and ``w_o`` (x's column
    pack is the caller's). With ``want_grad=False`` those are empty. ``fc1_layouts`` / ``proj_layouts``: the ``"fwd,dgrad,wgrad"``
    GEMM layouts (``join_mlp_fp6_layouts``) of fc1 and of the projection over Ko + F; ``default_backend``: as for
    ``gemm_fp6_impl``."""
    return _mlp_proj_fp6_joined_fwd(
        x_row, x_row_s, w1, b1, o, w_o, fc1_layouts, proj_layouts, want_grad, default_backend
    )


@mlp_proj_fp6_joined_fwd_impl.register_fake
def _mlp_proj_fp6_joined_fwd_impl_fake(
    x_row: torch.Tensor,
    x_row_s: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o: torch.Tensor,
    fc1_layouts: str,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int] = None,
):
    # Arithmetic only: sizes of the blobs, as the packers' fakes give them.
    _check_fwd(x_row, w1, b1, o, w_o, fc1_layouts, proj_layouts)
    m, k = o.shape[0], w1.shape[1]
    f, h, ko = w1.shape[0], w_o.shape[0], o.shape[1]
    r1, rj = _roles(fc1_layouts), _roles(proj_layouts)

    def blobs(rows: int, contraction: int, layout: str):
        packed, scale = mxfp6_pack_sizes(rows, contraction, layout)
        return o.new_empty((packed,), dtype=torch.uint8), o.new_empty((scale,), dtype=torch.uint8)

    # The A6W6 GEMMs write bf16 whatever the dtype of the operands the caller passed.
    out = o.new_empty((m, h), dtype=torch.bfloat16)
    if not want_grad:
        return out, *_unsaved(o)
    return (
        out,
        o.new_empty((m, f), dtype=torch.bfloat16),
        *blobs(ko + f, m, rj.a_m),  # [o | activation], contracting M
        *blobs(k, f, r1.b_n),  # w1 [F, K], contracting F
        *blobs(ko + f, h, rj.b_n),  # w_o [H, Ko + F], contracting H
    )


@torch.library.custom_op("primus_turbo::mlp_proj_fp6_joined_bwd_impl", mutates_args=(), device_types="cuda")
def mlp_proj_fp6_joined_bwd_impl(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    wo_col: torch.Tensor,
    wo_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    proj_layouts: str,
    k: int,
    ko: int,
    want_b1_grad: bool,
    default_backend: Optional[int] = None,
    triton_colsum: bool = False,
    w1_to_main_grad: bool = False,
    w_o_to_main_grad: bool = False,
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
]:
    """Backward of ``mlp_proj_fp6_joined_fwd_impl`` from ``grad_out [M, H]`` (bf16, contiguous) and what the forward saved.
    Returns ``(grad_x [M, K], grad_w1 [F, K], grad_b1 [F], grad_o [M, Ko], grad_wo [H, Ko + F], g1_col, g1_col_s, gj_col,
    gj_col_s)``: the gradients in bf16 and the gradient packs in uint8. ``grad_b1`` is empty unless ``want_b1_grad``, in which
    case it is the column sum of fc1's output gradient, from the fused packer's fp32 partials (``triton_colsum`` finishes
    them with one Triton column sum). ``grad_o`` is a column view of the projection's input gradient (row stride ``Ko + F``,
    unit column stride): the ``[M, Ko + F]`` buffer behind it lives until ``grad_o`` is released. ``k`` and ``ko`` are the
    input widths of fc1 and of the attention leg (the blobs carry no shape). With ``w1_to_main_grad`` (``w_o_to_main_grad``) the weight's gradient is not computed: its return value is empty and the
    pack of the output gradient that its wgrad GEMM reads (``g1_col`` / ``g1_col_s`` for w1, ``gj_col`` / ``gj_col_s`` for w_o;
    ``x_col`` and ``cat_col`` are what the caller saved) is returned for ``mxfp6_wgrad_into_``; the packs of a weight not sent
    there are empty. It mutates nothing."""
    return _mlp_proj_fp6_joined_bwd(
        grad_out,
        y1,
        x_col,
        x_col_s,
        cat_col,
        cat_col_s,
        w1_col,
        w1_col_s,
        wo_col,
        wo_col_s,
        b1,
        fc1_layouts,
        proj_layouts,
        k,
        ko,
        want_b1_grad,
        default_backend,
        triton_colsum,
        w1_to_main_grad,
        w_o_to_main_grad,
    )


@mlp_proj_fp6_joined_bwd_impl.register_fake
def _mlp_proj_fp6_joined_bwd_impl_fake(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    wo_col: torch.Tensor,
    wo_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    proj_layouts: str,
    k: int,
    ko: int,
    want_b1_grad: bool,
    default_backend: Optional[int] = None,
    triton_colsum: bool = False,
    w1_to_main_grad: bool = False,
    w_o_to_main_grad: bool = False,
):
    _check_bwd(
        grad_out, y1, cat_col, cat_col_s, w1_col, w1_col_s, wo_col, wo_col_s, fc1_layouts, proj_layouts, k, ko
    )
    m, f = y1.shape
    h = grad_out.shape[1]
    bf16 = torch.bfloat16  # the gradients are bf16 as in the body, whatever the dtype of grad_out
    r1, rj = _roles(fc1_layouts), _roles(proj_layouts)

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
        # the real grad_o: a column view of the projection's [M, Ko + F] input gradient
        grad_out.new_empty_strided((m, ko), (ko + f, 1), dtype=bf16),
        grad_out.new_empty((0,) if w_o_to_main_grad else (h, ko + f), dtype=bf16),
        *packs(w1_to_main_grad, f, r1.g_m),
        *packs(w_o_to_main_grad, h, rj.g_m),
    )


# ── the consumer of a pending activation ─────────────────────────────────────────────────────────────────────

# what the consumer's forward returns after ``out`` when the backward is not wanted: the column packs of ``[o | activation]`` and of
# w_o as (packed, scale) pairs (uint8)
_N_SAVED_ACT_BLOBS = 4


def mlp_proj_fp6_joined_act_shape_error(o_shape, act_shape, w_o_shape) -> Optional[str]:
    """Why ``o [M, Ko]``, the pre-activation ``act [M, F]`` and ``w_o [H, Ko + F]`` (given by their shapes) do not fit the
    consumer, or None: 2-D operands that chain, M, F, H and Ko positive multiples of 256."""
    o_shape, act_shape, w_o_shape = (tuple(s) for s in (o_shape, act_shape, w_o_shape))
    if any(len(s) != 2 for s in (o_shape, act_shape, w_o_shape)):
        return (
            "expected 2D o [M, Ko], act [M, F] and w_o [H, Ko + F], got "
            f"{len(o_shape)}D, {len(act_shape)}D and {len(w_o_shape)}D"
        )
    if act_shape[0] != o_shape[0]:
        return f"M mismatch: o is {o_shape} and act is {act_shape} (expected [M, F])"
    if w_o_shape[1] != o_shape[1] + act_shape[1]:
        return (
            f"Ko + F mismatch: o is {o_shape}, act is {act_shape} and w_o is {w_o_shape} "
            "(expected w_o [H, Ko + F], the whole out-projection weight)"
        )
    dims = (("M", o_shape[0]), ("F", act_shape[1]), ("H", w_o_shape[0]), ("Ko", o_shape[1]))
    misaligned = {name: dim for name, dim in dims if dim <= 0 or dim % MXFP6_TILE_SIZE}
    if misaligned:
        return f"M, F, H and Ko must be positive multiples of {MXFP6_TILE_SIZE}, got " + ", ".join(
            f"{name}={dim}" for name, dim in misaligned.items()
        )
    return None


def _check_act_fwd(o, act, bias, w_o, proj_layouts: str) -> None:
    """Raise ``ValueError`` unless the operands fit the consumer's forward and the projection's joined pack can pack
    ``[o | activation]``. ``o`` and ``act`` need a unit column stride (any row stride: the packers read them in place)."""
    problem = mlp_proj_fp6_joined_act_shape_error(o.shape, act.shape, w_o.shape)
    if problem is not None:
        raise ValueError(f"mlp_proj_fp6 (joined, pending activation): {problem}")
    for name, t in (("o", o), ("act", act)):
        if t.stride(1) != 1:
            raise ValueError(
                f"mlp_proj_fp6 (joined, pending activation): {name} needs a unit column stride (any row stride: the pack "
                f"reads it in place), got strides {tuple(t.stride())}"
            )
        if t.dtype != torch.bfloat16:
            raise ValueError(
                f"mlp_proj_fp6 (joined, pending activation): operands must be bf16, got {name}={t.dtype}"
            )
    if w_o.dtype != torch.bfloat16:
        raise ValueError(f"mlp_proj_fp6 (joined, pending activation): w_o must be bf16, got {w_o.dtype}")
    f, ko = act.shape[1], o.shape[1]
    if bias is not None and (tuple(bias.shape) != (f,) or bias.dtype != torch.bfloat16):
        raise ValueError(
            f"mlp_proj_fp6 (joined, pending activation): the activation's bias must be bf16 [F] = [{f}], got "
            f"{bias.dtype} {tuple(bias.shape)}"
        )
    problem = joined_pack_error(proj_layouts, o.shape[0], ko, f)
    if problem is not None:
        raise ValueError(f"mlp_proj_fp6 (joined, pending activation): {problem}")


def _unsaved_act(like: torch.Tensor):
    """What ``mlp_proj_fp6_joined_act_fwd_impl`` returns after ``out`` when the backward is not wanted: four empty tensors (each its
    own: a custom op may not return one tensor twice)."""
    return tuple(like.new_empty((0,), dtype=torch.uint8) for _ in range(_N_SAVED_ACT_BLOBS))


def _mlp_proj_fp6_joined_act_fwd(
    o: torch.Tensor,
    act: torch.Tensor,
    bias: Optional[torch.Tensor],
    w_o: torch.Tensor,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int],
):
    """Body of ``mlp_proj_fp6_joined_act_fwd_impl``. ``want_grad=False`` skips w_o's column pack and returns empty tensors in place of
    the saved ones; the joined pack has no row-only mode, so it still writes the column pack of ``[o | activation]`` (dropped)."""
    _check_act_fwd(o, act, bias, w_o, proj_layouts)
    m, ko, f, h = o.shape[0], o.shape[1], act.shape[1], w_o.shape[0]
    ksj = A6W6KernelSet(proj_layouts, m=m, n=h, k=ko + f, default_backend=default_backend, merged_legs=True)
    # the packers read both legs in place; one they cannot read so (an odd row stride or base) is copied here, in the op body
    o, act = _packer_operand(o), _packer_operand(act)
    wo_op = ksj.pack_weight(w_o, want_bwd=want_grad)
    out, consumed = consume_fwd(
        ksj,
        (ActLeg(o, ActKind.NONE, None), ActLeg(act, ActKind.GELU_TANH, bias)),
        wo_op,
        n=h,
        want_grad=want_grad,
    )
    if consumed is None:
        return out, *_unsaved_act(o)
    return out, *ksj.saved(consumed.a_col), *ksj.save_weight(w_o, wo_op)


def _check_act_bwd(
    grad_out, cat_col, cat_col_s, wo_col, wo_col_s, proj_layouts: str, ko: int, f: int
) -> None:
    """Raise ``ValueError`` unless ``grad_out [M, H]`` and the saved packs are one forward's, in the sizes the plan gives them
    (the blobs carry no shape)."""
    if grad_out.ndim != 2:
        raise ValueError("mlp_proj_fp6 (joined, pending activation) backward: grad_out must be 2D")
    if grad_out.dtype != torch.bfloat16:
        raise ValueError(
            f"mlp_proj_fp6 (joined, pending activation) backward: grad_out must be bf16, got {grad_out.dtype}"
        )
    m, h = grad_out.shape
    for name, dim in (("M", m), ("H", h), ("Ko", ko), ("F", f)):
        if dim <= 0 or dim % MXFP6_TILE_SIZE:
            raise ValueError(
                f"mlp_proj_fp6 (joined, pending activation) backward: {name} must be a positive multiple of "
                f"{MXFP6_TILE_SIZE}, got {dim}"
            )
    rj = _roles(proj_layouts)
    for name, blob, rows, contraction, layout in (
        ("cat_col", cat_col, ko + f, m, rj.a_m),
        ("wo_col", wo_col, ko + f, h, rj.b_n),
    ):
        want = mxfp6_pack_sizes(rows, contraction, layout)[0]
        if blob.numel() != want:
            raise ValueError(
                f"mlp_proj_fp6 (joined, pending activation) backward: {name} has {blob.numel()} bytes, the {layout!r} pack of "
                f"[{rows}, {contraction}] has {want}"
            )
    for name, blob in (
        ("cat_col", cat_col),
        ("cat_col_s", cat_col_s),
        ("wo_col", wo_col),
        ("wo_col_s", wo_col_s),
    ):
        if blob.dtype != torch.uint8:
            raise ValueError(
                f"mlp_proj_fp6 (joined, pending activation) backward: {name} must be the forward's uint8 bytes"
            )


def _mlp_proj_fp6_joined_act_bwd(
    grad_out: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    wo_col: torch.Tensor,
    wo_col_s: torch.Tensor,
    proj_layouts: str,
    ko: int,
    f: int,
    default_backend: Optional[int],
    w_o_to_main_grad: bool,
):
    """Body of ``mlp_proj_fp6_joined_act_bwd_impl``; returns ``(grad_cat, grad_wo, g_col, g_col_s)``."""
    _check_act_bwd(grad_out, cat_col, cat_col_s, wo_col, wo_col_s, proj_layouts, ko, f)
    m, h = grad_out.shape
    ksj = A6W6KernelSet(proj_layouts, m=m, n=h, k=ko + f, default_backend=default_backend, merged_legs=True)
    # one input gradient over the whole Ko + F width: the caller cuts the legs' column views from it (the pack that follows reads
    # the activation's in place at its row stride)
    (grad_cat,), dw = consume_bwd(
        ksj,
        grad_out,
        ConsumerSaved(ksj.restore((cat_col, cat_col_s))),
        (wo_col, wo_col_s),
        widths=(ko + f,),
        defer_wgrad=w_o_to_main_grad,
    )
    if w_o_to_main_grad:
        return grad_cat, _empty(grad_out, torch.bfloat16), dw.q, dw.s
    return grad_cat, dw, _empty(grad_out), _empty(grad_out)


@torch.library.custom_op(
    "primus_turbo::mlp_proj_fp6_joined_act_fwd_impl", mutates_args=(), device_types="cuda"
)
def mlp_proj_fp6_joined_act_fwd_impl(
    o: torch.Tensor,
    act: torch.Tensor,
    bias: Optional[torch.Tensor],
    w_o: torch.Tensor,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``out [M, H] = cat([o, gelu_tanh(act + bias)], 1) @ w_o.T`` on MXFP6 operands (``o [M, Ko]``, the pre-activation ``act
    [M, F]`` -- a column block of a producer's output, any row stride -- ``bias [F]`` or None, ``w_o [H, Ko + F]``, all bf16;
    ``w_o`` may be a pre-quantized weight): the projection is ONE GEMM over Ko + F, and neither the concatenation nor the
    activation is written to HBM. ``act`` may be a ``PendingActivation`` of the A6W6 recipe (its own bias goes in the slot, so
    ``bias`` must be None then).

    Returns ``(out, cat_col, cat_col_s, wo_col, wo_col_s)``: the output, then what the backward reads: the column packs of
    ``[o | activation]`` and of ``w_o``. With ``want_grad=False`` those are empty. ``proj_layouts``: the ``"fwd,dgrad,wgrad"`` GEMM
    layouts (``join_mlp_fp6_layouts``) of the projection over Ko + F; ``default_backend``: as for ``gemm_fp6_impl``."""
    return _mlp_proj_fp6_joined_act_fwd(o, act, bias, w_o, proj_layouts, want_grad, default_backend)


@mlp_proj_fp6_joined_act_fwd_impl.register_fake
def _mlp_proj_fp6_joined_act_fwd_impl_fake(o, act, bias, w_o, proj_layouts, want_grad, default_backend=None):
    _check_act_fwd(o, act, bias, w_o, proj_layouts)
    m, ko, f, h = o.shape[0], o.shape[1], act.shape[1], w_o.shape[0]
    rj = _roles(proj_layouts)
    out = o.new_empty((m, h), dtype=torch.bfloat16)  # the A6W6 GEMM writes bf16
    if not want_grad:
        return out, *_unsaved_act(o)

    def blobs(rows: int, contraction: int, layout: str):
        packed, scale = mxfp6_pack_sizes(rows, contraction, layout)
        return o.new_empty((packed,), dtype=torch.uint8), o.new_empty((scale,), dtype=torch.uint8)

    return out, *blobs(ko + f, m, rj.a_m), *blobs(ko + f, h, rj.b_n)


@torch.library.custom_op(
    "primus_turbo::mlp_proj_fp6_joined_act_bwd_impl", mutates_args=(), device_types="cuda"
)
def mlp_proj_fp6_joined_act_bwd_impl(
    grad_out: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    wo_col: torch.Tensor,
    wo_col_s: torch.Tensor,
    proj_layouts: str,
    ko: int,
    f: int,
    default_backend: Optional[int] = None,
    w_o_to_main_grad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of ``mlp_proj_fp6_joined_act_fwd_impl`` from ``grad_out [M, H]`` (bf16, contiguous) and the saved column packs.
    Returns ``(grad_cat [M, Ko + F], grad_wo [H, Ko + F], g_col, g_col_s)``: ``grad_cat``'s first Ko columns are ``o``'s gradient and
    its last F the activation's, which the caller cuts as column views (row stride Ko + F, unit column stride). With
    ``w_o_to_main_grad`` the weight gradient is not computed: ``grad_wo`` is empty and the gradient's column pack is returned in
    ``g_col`` / ``g_col_s`` for ``mxfp6_wgrad_into_``. It mutates nothing."""
    return _mlp_proj_fp6_joined_act_bwd(
        grad_out, cat_col, cat_col_s, wo_col, wo_col_s, proj_layouts, ko, f, default_backend, w_o_to_main_grad
    )


@mlp_proj_fp6_joined_act_bwd_impl.register_fake
def _mlp_proj_fp6_joined_act_bwd_impl_fake(
    grad_out,
    cat_col,
    cat_col_s,
    wo_col,
    wo_col_s,
    proj_layouts,
    ko,
    f,
    default_backend=None,
    w_o_to_main_grad=False,
):
    _check_act_bwd(grad_out, cat_col, cat_col_s, wo_col, wo_col_s, proj_layouts, ko, f)
    m, h = grad_out.shape
    bf16 = torch.bfloat16
    if w_o_to_main_grad:
        packed, scale = mxfp6_pack_sizes(h, m, _roles(proj_layouts).g_m)
        g_col, g_col_s = (grad_out.new_empty((size,), dtype=torch.uint8) for size in (packed, scale))
    else:
        g_col = grad_out.new_empty((0,), dtype=torch.uint8)
        g_col_s = grad_out.new_empty((0,), dtype=torch.uint8)
    return (
        grad_out.new_empty((m, ko + f), dtype=bf16),
        grad_out.new_empty((0,) if w_o_to_main_grad else (h, ko + f), dtype=bf16),
        g_col,
        g_col_s,
    )


def _pending_act_fwd(
    o: torch.Tensor,
    act: PendingActivation,
    bias: Optional[torch.Tensor],
    w_o: torch.Tensor,
    proj_layouts: str,
    want_grad: bool,
    default_backend: Optional[int] = None,
):
    """``mlp_proj_fp6_joined_act_fwd_impl`` called with a ``PendingActivation`` (``PendingActivation.__torch_dispatch__``): check it,
    then the op again with its pre-activation and its bias in the slots (a custom op, whatever traces it)."""
    if act.kind is not ActKind.GELU_TANH:
        raise ValueError(
            f"A6W6 out-projection: the pending activation's kind is {act.kind.name}, not GELU_TANH (a NONE one is the "
            "gradient carrier of a backward, not an activation to consume)"
        )
    if act.tag != A6W6KernelSet.name:
        raise ValueError(
            f"A6W6 out-projection: the PendingActivation was produced under recipe {act.tag!r}, this op runs "
            f"{A6W6KernelSet.name!r}"
        )
    if bias is not None:
        raise ValueError(
            "A6W6 out-projection: the bias of a PendingActivation is its own (the producer's GEMM adds none, this op's pack adds "
            "it); the call's bias slot must be None"
        )
    return mlp_proj_fp6_joined_act_fwd_impl(
        o, act.pre_view(), act.bias, w_o, proj_layouts, want_grad, default_backend
    )


register_pending_consumer(torch.ops.primus_turbo.mlp_proj_fp6_joined_act_fwd_impl.default, _pending_act_fwd)
