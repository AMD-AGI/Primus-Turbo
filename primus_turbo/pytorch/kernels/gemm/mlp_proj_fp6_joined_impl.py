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

No weight gradient goes to ``main_grad`` here (the weight gradient is returned): ``mlp_proj_fp6`` refuses
``fuse_bgrad_accum_pattern`` and ``wgrad_overwrite`` for this form. ``b_out`` is added by the caller outside the op, as for the
split form.

Operands: ``x [M, K]`` (as its row pack, ``mlp_proj_fp6_pack_x``), ``w1 [F, K]``, ``o [M, Ko]``, ``w_o [H, Ko + F]`` bf16,
``b1 [F]`` bf16 or ``None``; M, K, F, H and Ko multiples of 256, the plans' tilescale layouts for the projection
(``joined_pack_error`` says why a shape or a layout cannot be packed). The bodies are plain functions
(``_mlp_proj_fp6_joined_fwd`` / ``_mlp_proj_fp6_joined_bwd``) so that CPU tests can call them with the packers and the GEMM
stubbed; the custom ops are thin wrappers with fakes.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import MXFP6_TILE_SIZE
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
):
    """Body of ``mlp_proj_fp6_joined_bwd_impl``; returns ``(grad_x, grad_w1, grad_b1, grad_o, grad_wo)``, ``grad_b1`` empty
    unless ``want_b1_grad``, ``grad_o`` a column view of the projection's input gradient."""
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
    )
    return (
        grad_x,
        grad_w1,
        grad_b1 if want_b1_grad else _empty(grad_out, torch.bfloat16),
        grad_o,
        grad_wo,
    )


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of ``mlp_proj_fp6_joined_fwd_impl`` from ``grad_out [M, H]`` (bf16, contiguous) and what the forward saved.
    Returns ``(grad_x [M, K], grad_w1 [F, K], grad_b1 [F], grad_o [M, Ko], grad_wo [H, Ko + F])`` in bf16; ``grad_b1`` is
    empty unless ``want_b1_grad``, in which case it is the column sum of fc1's output gradient, from the fused packer's fp32
    partials (``triton_colsum`` finishes them with one Triton column sum). ``grad_o`` is a column view of the projection's
    input gradient (row stride ``Ko + F``, unit column stride): the ``[M, Ko + F]`` buffer behind it lives until ``grad_o``
    is released. ``k`` and ``ko`` are the input widths of fc1 and of the attention leg (the blobs carry no shape). It
    mutates nothing."""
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
):
    _check_bwd(
        grad_out, y1, cat_col, cat_col_s, w1_col, w1_col_s, wo_col, wo_col_s, fc1_layouts, proj_layouts, k, ko
    )
    m, f = y1.shape
    h = grad_out.shape[1]
    bf16 = torch.bfloat16  # the gradients are bf16 as in the body, whatever the dtype of grad_out
    return (
        grad_out.new_empty((m, k), dtype=bf16),
        grad_out.new_empty((f, k), dtype=bf16),
        grad_out.new_empty((f,) if want_b1_grad else (0,), dtype=bf16),
        # the real grad_o: a column view of the projection's [M, Ko + F] input gradient
        grad_out.new_empty_strided((m, ko), (ko + f, 1), dtype=bf16),
        grad_out.new_empty((h, ko + f), dtype=bf16),
    )
