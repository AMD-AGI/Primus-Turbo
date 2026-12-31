###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 branch of ``mlp_proj_fp6``: ``linear(cat([o, gelu_tanh(linear(x, w1, b1))], 1), w_o)`` on MXFP6 (E2M3)
activations x MXFP4 (E2M1) weights, MXFP4 backward, with the out-projection as ONE GEMM over its whole input width.

``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)``
names the recipe and ``mlp_proj_fp6`` runs it on the two custom ops below; nothing else calls them. Every operand is
rotated with the block-diagonal 16-point Hadamard along its contraction axis (as in ``gemm_fp6_a6w4_impl``, whose packers,
GEMMs and operand rules this module shares). ``w_o`` is the out-projection's whole weight ``[H, Ko + F]`` (the form
``mlp_proj_fp6`` takes with ``w_2=None``), so the projection is one GEMM with K = Ko + F::

    fwd  x   : aq, sa, x_col, x_col_s   = pack(x)                       the activation dual: row pack + wgrad col pack
         fc1 : preact                   = bf16(bf16(x @ w1.T) + b1)     one GEMM, b1 in its bias epilogue
         cat : aq2, sa2, cat_col, cat_col_s = pack([o | gelu_tanh(preact)])   one launch, no bias, neither the cat nor the
                                                                         activation is written
         prj : out                      = gemm_a6w4(aq2, pack(w_o))     ONE GEMM, contract Ko + F
    bwd  prj : g_row, g_col             = pack4(grad_out)               the dual pack: one read of grad_out
               [grad_o | grad_act]      = gemm_fp4(g_row, pack4(w_o^T)) contract H; one [M, Ko + F] result, two column slices
               grad_w_o                 = gemm_fp4(g_col, cat_col)      contract M
         act : r1, r1s, c1, c1s, grad_b1 = pack4(gelu_tanh'(preact) * grad_act), and its column sums   (dGELU pack)
         fc1 : grad_x                   = gemm_fp4(r1, pack4(w1^T))     contract F
               grad_w1                  = gemm_fp4(c1, x_col)           contract M

The op is the joined-consumer composition of ``fp6_halves`` on the A6W4 kernel set (``fp6_a6w4_kernel_set``, which holds every
kernel call): a producer (fc1, its activation pending: the consumer joins it with ``o``, so the GEMM's epilogue does not
make its packs) and a consumer over the two legs ``[o | activation]`` (one joined operand, one accumulation, one weight).
The forward GEMMs are ``gemm_a6w4_kernel_tuned.gemm_a6w4`` and the packers those of ``mxfp4_h16_quant_kernel`` and
``a6w4_quant``, called with every option an argument: no environment variable selects a kernel on this path. The backward
GEMMs are the ones ``gemm_fp6`` runs under the same recipe (``gemm_fp6_a6w4_impl._mxfp4_gemm``). Like those, the kernel
modules are imported by name when an op first runs, so importing this module loads no FlyDSL kernel. This module keeps what
belongs to the op: the operand checks, the order the operands are packed in (both weights, then x), the two custom ops with
their fakes, and the flat tuple of tensors the forward returns for the backward.

``merged_act_pack`` is the one launch option, ``A6W4KernelSet(merged_legs=...)``: ``True`` packs both legs in one launch
(``flydsl_quant_a6w4_act_dual_legs_merged``), ``False`` in one launch per leg (``flydsl_quant_a6w4_act_dual_legs``); the
bytes are the same (a bitwise gate in the tests).

Numerics, where this op differs from ``gemm_fp6`` -> bias -> GELU -> cat -> ``gemm_fp6`` under the same recipe
(``mlp_proj_fp6``'s A6W6 branch saves ``y1 = x @ w1.T`` without the bias; this branch does not):

* **The saved pre-activation is the biased one.** The dGELU pack takes no bias input, so the forward saves
  ``preact = bf16(bf16(x @ w1.T) + b1)``, the tensor the backward differentiates, not ``y1``. The GEMM's bias epilogue
  rounds like a separate bf16 add, so this is the unfused chain's own ``bias`` output, bit for bit.
* **The K split of the A6W6 branch is gone.** ``mlp_proj_fp6``'s A6W6 branch sums two bf16 GEMMs (the attention half and the
  activation half). Here the projection is one accumulation over Ko + F, and the weight gradient comes back as one
  ``[H, Ko + F]`` tensor, whose first ``Ko`` columns are the attention half's.
* **``grad_o`` is a view.** It is the first ``Ko`` columns of the projection's ``[M, Ko + F]`` input gradient (row stride
  ``Ko + F``, unit column stride), not a copy; the activation's half is the dGELU pack's input and is dropped after it.
* **fc1's bias gradient is not run-to-run deterministic.** The dGELU pack accumulates the column sums with f32 atomics
  (four shards), so two calls on the same inputs can differ in the last bf16 place of a few elements; each is within the
  bf16 rounding of the f32 column sum of the GELU backward. Every other output is deterministic.
* The projection's bias ``b_out`` is added by the caller outside these ops, as for the A6W6 branch.

Operands: ``x [M, K]``, ``w1 [F, K]``, ``o [M, Ko]``, ``w_o [H, Ko + F]`` bf16 and contiguous, ``b1 [F]`` bf16 or ``None``,
on one CUDA device; M and H multiples of 256, K, F and Ko multiples of 1024 (each linear is a ``gemm_fp6`` A6W4 linear: N a
multiple of 256, K of 1024, and the legs pack needs Ko + F a multiple of 1024 with legs multiples of 256). M is not padded.
The weights are packed inside the op on every call and the backward packs their column direction again, as ``gemm_fp6``
does under this recipe; the backward saves the weights themselves (the caller's tensors, no copy) and not their packs.

A pre-quantized weight (``gemm_fp6_a6w4_prequant_impl.MXFP6A6W4PrequantizedWeight``: the packs of an FSDP2 gather or of the planes
of a flat bucket, no bf16 copy) is served by two more ops, ``mlp_proj_fp6_a6w4_planes_{fwd,bwd}_impl``: the weight's dispatch routes
``mlp_proj_fp6_a6w4_{fwd,bwd}_impl`` to them with the weights' packs as plain uint8 tensors (``w1q [F, K/2]``, ``w1s [F*K/32]``, ``w_oq
[H, (Ko + F)/2]``, ``w_os [H*(Ko + F)/32]`` for the forward; ``w1_col [K, F/2]``, ``w1_col_s [K, F/32]``, ``w_o_col [Ko + F, H/2]``,
``w_o_col_s [Ko + F, H/32]`` for the backward), so a compiled graph holds ops that have fakes. Both bodies run the same composition as the plain ones,
on the same kernel set, with the weights' ``WeightOperand`` built from the bytes: no weight pack launches (the plain forward launches two, the
plain backward two more), and the result is the bytes of the plain op on the bf16 weight, since the packs are the same bytes. Both weights must be
pre-quantized: a call that mixes them with a bf16 weight is refused by the dispatch.

The bodies are plain functions (``_mlp_proj_fp6_a6w4_fwd`` / ``_mlp_proj_fp6_a6w4_bwd`` and the ``_planes`` ones) so that CPU tests
can call them with the packers and the GEMMs stubbed; the custom ops are thin wrappers with fakes.

**The consumer of a pending activation** (``mlp_proj_fp6_a6w4_act_{fwd,bwd}_impl``, at the end of the module): the same
consumer half over ``[o | gelu_tanh(act)]`` with the producer somewhere else (``linear_act_fp6``: its GEMM wrote the biased
pre-activation ``act [M, F]``, a column block of a wider output, any row stride). The forward packs the projection weight and
then ``[o | act]`` in one launch (``merged_act_pack``) or one per leg, with no bias and neither the cat nor the activation
written, and runs ONE GEMM over Ko + F; the backward is the projection's half of the one above (dual pack of ``grad_out``,
one MXFP4 GEMM into ``[M, Ko + F]``, ``grad_w_o`` over M) and returns the whole ``[M, Ko + F]`` input gradient (a custom
op's outputs may not alias, so the column views ``grad_o`` and the activation's gradient are cut from it by the autograd
function). The op takes ``act`` as the pre-activation tensor; given a ``PendingActivation`` there, its dispatch checks it (kind
GELU_TANH, produced under this recipe, no bias: fc1's is in the GEMM's epilogue) and calls the op again with
``act.pre_view()``, so a compiler sees this one custom op and never re-derives the GELU from its pieces.

A pre-quantized ``w_o`` (``MXFP6A6W4PrequantizedWeight``) is served by ``mlp_proj_fp6_a6w4_act_planes_{fwd,bwd}_impl``, the consumer's
counterparts of the ``_planes`` ops above: the weight's dispatch routes ``mlp_proj_fp6_a6w4_act_{fwd,bwd}_impl`` to them with its packs as plain
uint8 tensors (``w_oq [H, (Ko + F)/2]`` and ``w_os [H*(Ko + F)/32]`` for the forward, ``w_o_col [Ko + F, H/2]`` and ``w_o_col_s [Ko + F, H/32]`` for
the backward). The bodies run the consumer composition with the weight's ``WeightOperand`` built from the bytes (no weight pack launches), and a
``PendingActivation`` is taken by them as by the plain op.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.pending_activation import (
    PendingActivation,
    register_pending_consumer,
)
from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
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
    Packed,
    WeightOperand,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl import (
    A6W4_K_ALIGN,
    A6W4_M_ALIGN,
    A6W4_N_ALIGN,
)

__all__ = [
    "mlp_proj_fp6_a6w4_act_bwd_impl",
    "mlp_proj_fp6_a6w4_act_fwd_impl",
    "mlp_proj_fp6_a6w4_act_planes_bwd_impl",
    "mlp_proj_fp6_a6w4_act_planes_fwd_impl",
    "mlp_proj_fp6_a6w4_act_planes_shape_error",
    "mlp_proj_fp6_a6w4_act_shape_error",
    "mlp_proj_fp6_a6w4_bwd_impl",
    "mlp_proj_fp6_a6w4_fwd_impl",
    "mlp_proj_fp6_a6w4_planes_bwd_impl",
    "mlp_proj_fp6_a6w4_planes_fwd_impl",
    "mlp_proj_fp6_a6w4_planes_shape_error",
    "mlp_proj_fp6_a6w4_shape_error",
]


def mlp_proj_fp6_a6w4_shape_error(
    x: torch.Tensor, w1: torch.Tensor, b1: Optional[torch.Tensor], o: torch.Tensor, w_o: torch.Tensor
) -> Optional[str]:
    """Why ``x [M, K]``, ``w1 [F, K]``, ``b1 [F]``, ``o [M, Ko]`` and ``w_o [H, Ko + F]`` do not fit the A6W4 op, or None."""
    if x.ndim != 2 or w1.ndim != 2 or o.ndim != 2 or w_o.ndim != 2:
        return (
            "expected 2D x [M, K], w1 [F, K], o [M, Ko] and w_o [H, Ko + F], got "
            f"{x.ndim}D, {w1.ndim}D, {o.ndim}D and {w_o.ndim}D"
        )
    for name, t in (("x", x), ("w1", w1), ("o", o), ("w_o", w_o)):
        if t.dtype != torch.bfloat16:
            return f"operands must be bf16, got {name}={t.dtype}"
        if t.device != x.device:
            return f"operands must share one device, got x on {x.device} and {name} on {t.device}"
        if not t.is_contiguous():
            return f"x, w1, o and w_o must be contiguous ({name} is not)"
    if w1.shape[1] != x.shape[1]:
        return f"K mismatch: x is {tuple(x.shape)} and w1 is {tuple(w1.shape)} (expected [F, K])"
    if o.shape[0] != x.shape[0]:
        return f"M mismatch: x is {tuple(x.shape)} and o is {tuple(o.shape)} (expected [M, Ko])"
    if w_o.shape[1] != o.shape[1] + w1.shape[0]:
        return (
            f"Ko + F mismatch: o is {tuple(o.shape)}, w1 is {tuple(w1.shape)} and w_o is {tuple(w_o.shape)} "
            "(expected w_o [H, Ko + F], the whole out-projection weight)"
        )
    m, k = x.shape
    f, ko, h = w1.shape[0], o.shape[1], w_o.shape[0]
    return _dims_error(m, k, f, ko, h) or _bias_error(b1, f, x)


def _dims_error(m: int, k: int, f: int, ko: int, h: int) -> Optional[str]:
    """Why ``M``, ``K``, ``F``, ``Ko`` and ``H`` do not fit the A6W4 op's tiles, or None."""
    if m <= 0 or m % A6W4_M_ALIGN:
        return f"M must be a positive multiple of {A6W4_M_ALIGN} (the packs cover whole tiles), got M={m}"
    if h <= 0:
        return f"H must be a positive multiple of {A6W4_N_ALIGN} (the out-projection's N), got H={h}"
    if k <= 0 or f <= 0 or ko <= 0:
        return (
            f"K, F and Ko must be positive multiples of {A6W4_K_ALIGN} (each linear: K a multiple of {A6W4_K_ALIGN}; the "
            f"out-projection's K is Ko + F), got K={k} F={f} Ko={ko}"
        )
    if h % A6W4_N_ALIGN:
        return f"H must be a multiple of {A6W4_N_ALIGN} (the out-projection's N), got H={h}"
    if k % A6W4_K_ALIGN or f % A6W4_K_ALIGN or ko % A6W4_K_ALIGN:
        return (
            f"K, F and Ko must be multiples of {A6W4_K_ALIGN} (each linear: K a multiple of {A6W4_K_ALIGN}; the "
            f"out-projection's K is Ko + F), got K={k} F={f} Ko={ko}"
        )
    return None


def _bias_error(b1: Optional[torch.Tensor], f: int, x: torch.Tensor) -> Optional[str]:
    if b1 is not None:
        if b1.ndim != 1 or b1.shape[0] != f:
            return f"b1 must be [F] = [{f}], got {tuple(b1.shape)}"
        if b1.dtype != torch.bfloat16 or b1.device != x.device or not b1.is_contiguous():
            return (
                f"b1 must be a contiguous bf16 tensor on the operands' device, got {b1.dtype} on {b1.device}"
            )
    return None


def mlp_proj_fp6_a6w4_planes_shape_error(
    x: torch.Tensor,
    w1q: torch.Tensor,
    w1s: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_oq: torch.Tensor,
    w_os: torch.Tensor,
) -> Optional[str]:
    """Why ``x [M, K]``, the forward packs of a pre-quantized ``w1 [F, K]`` (``w1q`` uint8 ``[F, K/2]``, ``w1s`` uint8
    ``[F*K/32]``: the two outputs of ``a6w4_quant.quant_w_a6w4``), ``b1 [F]``, ``o [M, Ko]`` and the packs of a pre-quantized
    ``w_o [H, Ko + F]`` (``w_oq`` ``[H, (Ko + F)/2]``, ``w_os`` ``[H*(Ko + F)/32]``) do not fit the A6W4 op, or None."""
    if x.ndim != 2 or o.ndim != 2 or w1q.ndim != 2 or w_oq.ndim != 2:
        return (
            "expected 2D x [M, K], o [M, Ko], w1q [F, K/2] and w_oq [H, (Ko + F)/2], got "
            f"{x.ndim}D, {o.ndim}D, {w1q.ndim}D and {w_oq.ndim}D"
        )
    for name, t in (("x", x), ("o", o)):
        if t.dtype != torch.bfloat16:
            return f"operands must be bf16, got {name}={t.dtype}"
    for name, t in (("w1q", w1q), ("w1s", w1s), ("w_oq", w_oq), ("w_os", w_os)):
        if t.dtype != torch.uint8:
            return f"the weights' packs must be uint8, got {name}={t.dtype}"
    for name, t in (("x", x), ("o", o), ("w1q", w1q), ("w1s", w1s), ("w_oq", w_oq), ("w_os", w_os)):
        if t.device != x.device:
            return f"operands must share one device, got x on {x.device} and {name} on {t.device}"
        if not t.is_contiguous():
            return f"x, o and the weights' packs must be contiguous ({name} is not)"
    m, k = x.shape
    f, ko, h = w1q.shape[0], o.shape[1], w_oq.shape[0]
    if tuple(w1q.shape) != (f, k // 2) or k % 2 or w1s.numel() != f * k // 32:
        return (
            f"K mismatch: x is {tuple(x.shape)}, w1q is {tuple(w1q.shape)} (expected [F, K/2]) and w1s has {w1s.numel()} "
            f"elements (expected F*K/32 = {f * k // 32})"
        )
    if o.shape[0] != m:
        return f"M mismatch: x is {tuple(x.shape)} and o is {tuple(o.shape)} (expected [M, Ko])"
    kp = ko + f
    if tuple(w_oq.shape) != (h, kp // 2) or kp % 2 or w_os.numel() != h * kp // 32:
        return (
            f"Ko + F mismatch: o is {tuple(o.shape)}, w1q is {tuple(w1q.shape)}, w_oq is {tuple(w_oq.shape)} (expected "
            f"[H, (Ko + F)/2]) and w_os has {w_os.numel()} elements (expected H*(Ko + F)/32 = {h * kp // 32})"
        )
    return _dims_error(m, k, f, ko, h) or _bias_error(b1, f, x)


def _check(
    x: torch.Tensor, w1: torch.Tensor, b1: Optional[torch.Tensor], o: torch.Tensor, w_o: torch.Tensor
) -> None:
    err = mlp_proj_fp6_a6w4_shape_error(x, w1, b1, o, w_o)
    if err is not None:
        raise ValueError(
            f"A6W4 MLP with out-projection (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}"
        )


def _check_planes(x, w1q, w1s, b1, o, w_oq, w_os) -> None:
    err = mlp_proj_fp6_a6w4_planes_shape_error(x, w1q, w1s, b1, o, w_oq, w_os)
    if err is not None:
        raise ValueError(
            "A6W4 MLP with out-projection on pre-quantized weights (Float6QuantConfig fprop_weight_format=E2M1_X2): "
            f"{err}"
        )


def _unsaved(like: torch.Tensor):
    """What ``mlp_proj_fp6_a6w4_fwd_impl`` returns after ``out`` when the backward is not wanted: five empty tensors (each
    its own: a custom op may not return one tensor twice)."""
    return (
        like.new_empty((0,), dtype=torch.bfloat16),
        *(like.new_empty((0,), dtype=torch.uint8) for _ in range(4)),
    )


def _mlp_proj_fp6_a6w4_fwd(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
):
    """Body of ``mlp_proj_fp6_a6w4_fwd_impl``. ``want_grad=False`` skips x's column pack and returns empty tensors in place
    of the saved ones (the legs pack still writes the column pack of ``[o | activation]``: it has no row-only mode)."""
    _check(x, w1, b1, o, w_o)
    ks = A6W4KernelSet(merged_legs=merged_act_pack)
    # This recipe's launch order: both weights, then x (the halves take packed operands and fix no order). The weights'
    # backward operands are packed in the backward, from the caller's own tensors (what this set's ``save_weight`` returns),
    # so the op returns nothing for them: the autograd function keeps its inputs.
    w1_op = ks.pack_weight(w1, want_bwd=False)
    w_o_op = ks.pack_weight(w_o, want_bwd=False)
    return _fwd_on_packed_weights(ks, x, w1_op, b1, o, w_o_op, w1.shape[0], w_o.shape[0], want_grad)


def _mlp_proj_fp6_a6w4_fwd_planes(
    x: torch.Tensor,
    w1q: torch.Tensor,
    w1s: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_oq: torch.Tensor,
    w_os: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
):
    """Body of ``mlp_proj_fp6_a6w4_planes_fwd_impl``: ``_mlp_proj_fp6_a6w4_fwd`` on the weights' forward packs (nothing packs a
    weight)."""
    _check_planes(x, w1q, w1s, b1, o, w_oq, w_os)
    ks = A6W4KernelSet(merged_legs=merged_act_pack)
    return _fwd_on_packed_weights(
        ks,
        x,
        WeightOperand(Packed(w1q, w1s), None),
        b1,
        o,
        WeightOperand(Packed(w_oq, w_os), None),
        w1q.shape[0],
        w_oq.shape[0],
        want_grad,
    )


def _fwd_on_packed_weights(
    ks: A6W4KernelSet,
    x: torch.Tensor,
    w1_op: WeightOperand,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o_op: WeightOperand,
    f: int,
    h: int,
    want_grad: bool,
):
    """The forward from the weights' forward operands: what the plain body does after it has packed the weights, and all a
    pre-quantized weight's body does."""
    (x_op,) = ks.pack_act((ActLeg(x, ActKind.NONE, None),), joined=False, want_col=want_grad)
    # fc1 with b1 in the GEMM's bias epilogue (it rounds like a separate bf16 add): the leg is the biased pre-activation, which
    # the backward saves; the consumer packs [o | gelu_tanh(preact)] (no bias: it is in preact) and runs ONE GEMM over Ko + F
    leg, produced = produce_fwd(
        ks,
        x_op,
        w1_op,
        b1,
        act=ActKind.GELU_TANH,
        alone=False,
        n=f,
        k=x.shape[1],
        want_grad=want_grad,
    )
    out, consumed = consume_fwd(ks, (ActLeg(o, ActKind.NONE, None), leg), w_o_op, n=h, want_grad=want_grad)
    if consumed is None:
        return out, *_unsaved(x)
    return out, produced.pre, *ks.saved(produced.x_col), *ks.saved(consumed.a_col)


def _check_bwd(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1: torch.Tensor,
    w_o: torch.Tensor,
) -> None:
    """Raise ``ValueError`` unless ``grad_out [M, H]``, the saved ``preact [M, F]`` and packs, and ``w1 [F, K]``,
    ``w_o [H, Ko + F]`` fit one forward."""
    if any(t.ndim != 2 for t in (grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1, w_o)):
        raise ValueError("A6W4 MLP backward: every operand must be 2D")
    if grad_out.dtype != torch.bfloat16 or preact.dtype != torch.bfloat16:
        raise ValueError(
            f"A6W4 MLP backward: grad_out and preact must be bf16, got {grad_out.dtype} and {preact.dtype}"
        )
    if w1.dtype != torch.bfloat16 or w_o.dtype != torch.bfloat16:
        raise ValueError(f"A6W4 MLP backward: w1 and w_o must be bf16, got {w1.dtype} and {w_o.dtype}")
    if any(t.dtype != torch.uint8 for t in (x_col, x_col_s, cat_col, cat_col_s)):
        raise ValueError("A6W4 MLP backward: the saved packs are the forward's uint8 bytes")
    if not all(t.is_contiguous() for t in (grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1, w_o)):
        raise ValueError("A6W4 MLP backward: every operand must be contiguous")
    m, f = preact.shape
    h, kp, k = w_o.shape[0], w_o.shape[1], w1.shape[1]
    if tuple(w1.shape) != (f, k) or tuple(grad_out.shape) != (m, h) or kp <= f:
        raise ValueError(
            f"A6W4 MLP backward: grad_out is {tuple(grad_out.shape)}, preact {tuple(preact.shape)}, w1 "
            f"{tuple(w1.shape)} and w_o {tuple(w_o.shape)}, which are not one forward's shapes "
            "(w_o is [H, Ko + F], the whole out-projection weight)"
        )
    _check_bwd_alignment_and_packs(m, h, k, f, kp, x_col, x_col_s, cat_col, cat_col_s)


def _check_bwd_alignment_and_packs(
    m: int, h: int, k: int, f: int, kp: int, x_col, x_col_s, cat_col, cat_col_s
) -> None:
    """The backward's tile rules and the saved packs' shapes for one forward's ``M, H, K, F, Ko + F``."""
    if m <= 0:
        raise ValueError(
            f"A6W4 MLP backward: M must be a positive multiple of {A6W4_M_ALIGN} (the packs cover whole tiles), got M={m}"
        )
    if h <= 0:
        raise ValueError(
            f"A6W4 MLP backward: H must be a positive multiple of {A6W4_N_ALIGN} (the out-projection's N), got H={h}"
        )
    if k <= 0 or f <= 0:
        raise ValueError(
            f"A6W4 MLP backward: K, F and Ko must be positive multiples of {A6W4_K_ALIGN} (each linear: K a multiple of "
            f"{A6W4_K_ALIGN}; the out-projection's K is Ko + F), got K={k} F={f} Ko={kp - f}"
        )
    if (
        m % A6W4_M_ALIGN
        or h % A6W4_N_ALIGN
        or k % A6W4_K_ALIGN
        or f % A6W4_K_ALIGN
        or (kp - f) % A6W4_K_ALIGN
    ):
        raise ValueError(
            f"A6W4 MLP backward: M must be a multiple of {A6W4_M_ALIGN}, H of {A6W4_N_ALIGN} and K, F and Ko = "
            f"{kp - f} of {A6W4_K_ALIGN}, got M={m} H={h} K={k} F={f}"
        )
    want = {
        "x_col": (x_col, (k, m // 2)),
        "x_col_s": (x_col_s, (k, m // 32)),
        "cat_col": (cat_col, (kp, m // 2)),
        "cat_col_s": (cat_col_s, (kp, m // 32)),
    }
    for name, (t, shape) in want.items():
        if tuple(t.shape) != shape:
            raise ValueError(
                f"A6W4 MLP backward: {name} must be {shape} for M={m} K={k} F={f} Ko + F={kp}, got {tuple(t.shape)}"
            )


def _check_bwd_planes(
    grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1_col, w1_col_s, w_o_col, w_o_col_s
) -> None:
    """Raise ``ValueError`` unless ``grad_out [M, H]``, the saved ``preact [M, F]`` and packs, and the dgrad packs of a
    pre-quantized ``w1 [F, K]`` (``w1_col`` ``[K, F/2]``, ``w1_col_s`` ``[K, F/32]``) and ``w_o [H, Ko + F]`` (``w_o_col``
    ``[Ko + F, H/2]``, ``w_o_col_s`` ``[Ko + F, H/32]``, all uint8) fit one forward."""
    packs = (x_col, x_col_s, cat_col, cat_col_s, w1_col, w1_col_s, w_o_col, w_o_col_s)
    if any(t.ndim != 2 for t in (grad_out, preact, *packs)):
        raise ValueError("A6W4 MLP backward: every operand must be 2D")
    if grad_out.dtype != torch.bfloat16 or preact.dtype != torch.bfloat16:
        raise ValueError(
            f"A6W4 MLP backward: grad_out and preact must be bf16, got {grad_out.dtype} and {preact.dtype}"
        )
    if any(t.dtype != torch.uint8 for t in packs):
        raise ValueError("A6W4 MLP backward: the saved packs and the weights' dgrad packs are uint8 bytes")
    if not all(t.is_contiguous() for t in (grad_out, preact, *packs)):
        raise ValueError("A6W4 MLP backward: every operand must be contiguous")
    m, f = preact.shape
    k, kp, h = w1_col.shape[0], w_o_col.shape[0], w_o_col.shape[1] * 2
    if (
        tuple(grad_out.shape) != (m, h)
        or kp <= f
        or tuple(w1_col.shape) != (k, f // 2)
        or tuple(w1_col_s.shape) != (k, f // 32)
        or tuple(w_o_col.shape) != (kp, h // 2)
        or tuple(w_o_col_s.shape) != (kp, h // 32)
    ):
        raise ValueError(
            f"A6W4 MLP backward: grad_out is {tuple(grad_out.shape)}, preact {tuple(preact.shape)}, w1's dgrad pack "
            f"{tuple(w1_col.shape)} and {tuple(w1_col_s.shape)} and w_o's {tuple(w_o_col.shape)} and "
            f"{tuple(w_o_col_s.shape)}, which are not one forward's shapes (w_o is [H, Ko + F], the whole out-projection weight)"
        )
    _check_bwd_alignment_and_packs(m, h, k, f, kp, x_col, x_col_s, cat_col, cat_col_s)


def _mlp_proj_fp6_a6w4_bwd(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1: torch.Tensor,
    w_o: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Body of ``mlp_proj_fp6_a6w4_bwd_impl``; returns ``(grad_x, grad_w1, grad_b1, grad_o, grad_w_o)``."""
    _check_bwd(grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1, w_o)
    return _bwd_on_saved_weights(
        grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, (w1,), (w_o,), w_o.shape[1]
    )


def _bwd_on_saved_weights(grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1_saved, w_o_saved, kp: int):
    """The backward from what ``save_weight`` returns for each weight (the weight itself, or the two bytes tensors of a
    pre-quantized weight's dgrad pack); ``kp`` is ``Ko + F``."""
    ks = A6W4KernelSet()
    f = preact.shape[1]
    # the projection: [grad_o | grad_act] contracts H (one GEMM, two column views of its result: no copy, the packer reads any
    # row stride), grad_w_o contracts M
    (grad_o, grad_act), grad_w_o = consume_bwd(
        ks, grad_out, ConsumerSaved(ks.restore((cat_col, cat_col_s))), w_o_saved, widths=(kp - f, f)
    )
    # gelu_tanh'(preact) * grad_act packed without being assembled (the column sums are fc1's bias gradient), then fc1
    saved = ProducerSaved(preact, None, ks.restore((x_col, x_col_s)))
    grad_x, grad_w1, grad_b1 = produce_bwd(ks, grad_act, saved, w1_saved, act=ActKind.GELU_TANH)
    return grad_x, grad_w1, grad_b1, grad_o, grad_w_o


def _mlp_proj_fp6_a6w4_bwd_planes(
    grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1_col, w1_col_s, w_o_col, w_o_col_s
):
    """Body of ``mlp_proj_fp6_a6w4_planes_bwd_impl``: ``_mlp_proj_fp6_a6w4_bwd`` with the weights' dgrad packs as they arrived
    (nothing packs a weight); returns ``(grad_x, grad_w1, grad_b1, grad_o, grad_w_o)``."""
    _check_bwd_planes(
        grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1_col, w1_col_s, w_o_col, w_o_col_s
    )
    return _bwd_on_saved_weights(
        grad_out,
        preact,
        x_col,
        x_col_s,
        cat_col,
        cat_col_s,
        (w1_col, w1_col_s),
        (w_o_col, w_o_col_s),
        w_o_col.shape[0],
    )


@torch.library.custom_op("primus_turbo::mlp_proj_fp6_a6w4_fwd_impl", mutates_args=(), device_types="cuda")
def mlp_proj_fp6_a6w4_fwd_impl(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``out [M, H] = cat([o, gelu_tanh(x @ w1.T + b1)], 1) @ w_o.T`` with ``x [M, K]``, ``o [M, Ko]``, ``w_o [H, Ko + F]``
    and the weights in the A6W4 recipe (all bf16; module docstring): the projection is one GEMM, and neither the
    concatenation nor the activation is written to HBM. ``merged_act_pack`` packs ``[o | activation]`` in one launch.

    Returns ``(out, preact, x_col, x_col_s, cat_col, cat_col_s)``: the output, then what the backward reads: ``preact [M, F]``
    (fc1's output with ``b1`` added, bf16) and the MXFP4 col packs, as bytes, of x (``[K, M/2]``, ``[K, M/32]``) and of
    ``[o | activation]`` (``[Ko + F, M/2]``, ``[Ko + F, M/32]``). With ``want_grad=False`` those five are empty."""
    return _mlp_proj_fp6_a6w4_fwd(x, w1, b1, o, w_o, merged_act_pack, want_grad)


@mlp_proj_fp6_a6w4_fwd_impl.register_fake
def _mlp_proj_fp6_a6w4_fwd_impl_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_o: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
):
    _check(x, w1, b1, o, w_o)
    m, k = x.shape
    f, h, kp = w1.shape[0], w_o.shape[0], w_o.shape[1]
    out = x.new_empty((m, h))
    if not want_grad:
        return out, *_unsaved(x)
    return (
        out,
        x.new_empty((m, f)),
        x.new_empty((k, m // 2), dtype=torch.uint8),
        x.new_empty((k, m // 32), dtype=torch.uint8),
        x.new_empty((kp, m // 2), dtype=torch.uint8),
        x.new_empty((kp, m // 32), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::mlp_proj_fp6_a6w4_bwd_impl", mutates_args=(), device_types="cuda")
def mlp_proj_fp6_a6w4_bwd_impl(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1: torch.Tensor,
    w_o: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of ``mlp_proj_fp6_a6w4_fwd_impl`` from ``grad_out [M, H]`` (bf16, contiguous), what the forward saved and the
    weights. Returns ``(grad_x [M, K], grad_w1 [F, K], grad_b1 [F], grad_o [M, Ko], grad_w_o [H, Ko + F])`` in bf16.
    ``grad_b1`` is the column sum of fc1's output gradient, finished by the dGELU pack with f32 atomics (not deterministic
    run to run: module docstring). ``grad_o`` is a column view of the projection's input gradient (row stride ``Ko + F``,
    unit column stride). All five are computed whatever the caller needs, as for the A6W6 branch."""
    return _mlp_proj_fp6_a6w4_bwd(grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1, w_o)


@mlp_proj_fp6_a6w4_bwd_impl.register_fake
def _mlp_proj_fp6_a6w4_bwd_impl_fake(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1: torch.Tensor,
    w_o: torch.Tensor,
):
    _check_bwd(grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1, w_o)
    m, f = preact.shape
    h, kp, k = w_o.shape[0], w_o.shape[1], w1.shape[1]
    bf16 = torch.bfloat16
    return (
        grad_out.new_empty((m, k), dtype=bf16),
        grad_out.new_empty((f, k), dtype=bf16),
        grad_out.new_empty((f,), dtype=bf16),
        grad_out.new_empty_strided(
            (m, kp - f), (kp, 1), dtype=bf16
        ),  # the real grad_o: a column view of [M, Ko + F]
        grad_out.new_empty((h, kp), dtype=bf16),
    )


@torch.library.custom_op(
    "primus_turbo::mlp_proj_fp6_a6w4_planes_fwd_impl", mutates_args=(), device_types="cuda"
)
def mlp_proj_fp6_a6w4_planes_fwd_impl(
    x: torch.Tensor,
    w1q: torch.Tensor,
    w1s: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_oq: torch.Tensor,
    w_os: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``mlp_proj_fp6_a6w4_fwd_impl`` for pre-quantized weights: ``w1q`` (uint8 ``[F, K/2]``) and ``w1s`` (uint8 ``[F*K/32]``) are the
    bytes of ``a6w4_quant.quant_w_a6w4(w1)``, ``w_oq`` ``[H, (Ko + F)/2]`` and ``w_os`` ``[H*(Ko + F)/32]`` those of
    ``quant_w_a6w4(w_o)``, typically views of the gathered planes of a pre-quantized weight
    (``gemm_fp6_a6w4_prequant_impl``). Same outputs as the plain op."""
    return _mlp_proj_fp6_a6w4_fwd_planes(x, w1q, w1s, b1, o, w_oq, w_os, merged_act_pack, want_grad)


@mlp_proj_fp6_a6w4_planes_fwd_impl.register_fake
def _mlp_proj_fp6_a6w4_planes_fwd_impl_fake(
    x: torch.Tensor,
    w1q: torch.Tensor,
    w1s: torch.Tensor,
    b1: Optional[torch.Tensor],
    o: torch.Tensor,
    w_oq: torch.Tensor,
    w_os: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
):
    _check_planes(x, w1q, w1s, b1, o, w_oq, w_os)
    m, k = x.shape
    f, h, kp = w1q.shape[0], w_oq.shape[0], w_oq.shape[1] * 2
    out = x.new_empty((m, h))
    if not want_grad:
        return out, *_unsaved(x)
    return (
        out,
        x.new_empty((m, f)),
        x.new_empty((k, m // 2), dtype=torch.uint8),
        x.new_empty((k, m // 32), dtype=torch.uint8),
        x.new_empty((kp, m // 2), dtype=torch.uint8),
        x.new_empty((kp, m // 32), dtype=torch.uint8),
    )


@torch.library.custom_op(
    "primus_turbo::mlp_proj_fp6_a6w4_planes_bwd_impl", mutates_args=(), device_types="cuda"
)
def mlp_proj_fp6_a6w4_planes_bwd_impl(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w_o_col: torch.Tensor,
    w_o_col_s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``mlp_proj_fp6_a6w4_bwd_impl`` for pre-quantized weights: ``w1_col`` (uint8 ``[K, F/2]``) and ``w1_col_s`` (``[K, F/32]``) are
    the bytes of ``flydsl_quant_mxfp4_h16_col(w1)``, ``w_o_col`` ``[Ko + F, H/2]`` and ``w_o_col_s`` ``[Ko + F, H/32]`` those of
    ``flydsl_quant_mxfp4_h16_col(w_o)``. Returns ``(grad_x, grad_w1, grad_b1, grad_o, grad_w_o)`` as the plain op does
    (``grad_o`` a column view of the projection's input gradient)."""
    return _mlp_proj_fp6_a6w4_bwd_planes(
        grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1_col, w1_col_s, w_o_col, w_o_col_s
    )


@mlp_proj_fp6_a6w4_planes_bwd_impl.register_fake
def _mlp_proj_fp6_a6w4_planes_bwd_impl_fake(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w_o_col: torch.Tensor,
    w_o_col_s: torch.Tensor,
):
    _check_bwd_planes(
        grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1_col, w1_col_s, w_o_col, w_o_col_s
    )
    m, f = preact.shape
    k, kp, h = w1_col.shape[0], w_o_col.shape[0], w_o_col.shape[1] * 2
    bf16 = torch.bfloat16
    return (
        grad_out.new_empty((m, k), dtype=bf16),
        grad_out.new_empty((f, k), dtype=bf16),
        grad_out.new_empty((f,), dtype=bf16),
        grad_out.new_empty_strided(
            (m, kp - f), (kp, 1), dtype=bf16
        ),  # the real grad_o: a column view of [M, Ko + F]
        grad_out.new_empty((h, kp), dtype=bf16),
    )


# ── the consumer of a pending activation ─────────────────────────────────────────────────────────────────────


def mlp_proj_fp6_a6w4_act_shape_error(o: torch.Tensor, act: torch.Tensor, w_o: torch.Tensor) -> Optional[str]:
    """Why ``o [M, Ko]``, the pre-activation ``act [M, F]`` (a column block of a wider output: any row stride, unit column
    stride) and ``w_o [H, Ko + F]`` do not fit the A6W4 consumer, or None."""
    if o.ndim != 2 or act.ndim != 2 or w_o.ndim != 2:
        return f"expected 2D o [M, Ko], act [M, F] and w_o [H, Ko + F], got {o.ndim}D, {act.ndim}D and {w_o.ndim}D"
    for name, t in (("o", o), ("act", act), ("w_o", w_o)):
        if t.dtype != torch.bfloat16:
            return f"operands must be bf16, got {name}={t.dtype}"
        if t.device != o.device:
            return f"operands must share one device, got o on {o.device} and {name} on {t.device}"
    if not (o.is_contiguous() and w_o.is_contiguous()):
        return "o and w_o must be contiguous"
    if act.stride(1) != 1:
        return f"act needs a unit column stride (any row stride: the pack reads it in place), got strides {act.stride()}"
    if act.shape[0] != o.shape[0]:
        return f"M mismatch: o is {tuple(o.shape)} and act is {tuple(act.shape)} (expected [M, F])"
    if w_o.shape[1] != o.shape[1] + act.shape[1]:
        return (
            f"Ko + F mismatch: o is {tuple(o.shape)}, act is {tuple(act.shape)} and w_o is {tuple(w_o.shape)} "
            "(expected w_o [H, Ko + F], the whole out-projection weight)"
        )
    return _act_dims_error(o.shape[0], o.shape[1], act.shape[1], w_o.shape[0])


def _act_dims_error(m: int, ko: int, f: int, h: int) -> Optional[str]:
    """Why ``M``, ``Ko``, ``F`` and ``H`` do not fit the consumer's tiles, or None."""
    if m <= 0 or m % A6W4_M_ALIGN:
        return f"M must be a positive multiple of {A6W4_M_ALIGN} (the packs cover whole tiles), got M={m}"
    if h <= 0:
        return f"H must be a positive multiple of {A6W4_N_ALIGN} (the out-projection's N), got H={h}"
    if h % A6W4_N_ALIGN:
        return f"H must be a multiple of {A6W4_N_ALIGN} (the out-projection's N), got H={h}"
    if f <= 0 or ko <= 0:
        return (
            f"F and Ko must be positive multiples of {A6W4_K_ALIGN} (the out-projection's K is Ko + F, its legs are Ko and F), "
            f"got F={f} Ko={ko}"
        )
    if f % A6W4_K_ALIGN or ko % A6W4_K_ALIGN:
        return (
            f"F and Ko must be multiples of {A6W4_K_ALIGN} (the out-projection's K is Ko + F, its legs are Ko and F), "
            f"got F={f} Ko={ko}"
        )
    return None


def mlp_proj_fp6_a6w4_act_planes_shape_error(
    o: torch.Tensor, act: torch.Tensor, w_oq: torch.Tensor, w_os: torch.Tensor
) -> Optional[str]:
    """Why ``o [M, Ko]``, the pre-activation ``act [M, F]`` (any row stride, unit column stride) and the forward pack of a pre-quantized
    ``w_o [H, Ko + F]`` (``w_oq`` uint8 ``[H, (Ko + F)/2]``, ``w_os`` uint8 ``[H*(Ko + F)/32]``) do not fit the A6W4 consumer, or None."""
    if o.ndim != 2 or act.ndim != 2 or w_oq.ndim != 2:
        return (
            "expected 2D o [M, Ko], act [M, F] and w_oq [H, (Ko + F)/2], got "
            f"{o.ndim}D, {act.ndim}D and {w_oq.ndim}D"
        )
    for name, t in (("o", o), ("act", act)):
        if t.dtype != torch.bfloat16:
            return f"operands must be bf16, got {name}={t.dtype}"
    for name, t in (("w_oq", w_oq), ("w_os", w_os)):
        if t.dtype != torch.uint8:
            return f"the weight's packs must be uint8, got {name}={t.dtype}"
    for name, t in (("act", act), ("w_oq", w_oq), ("w_os", w_os)):
        if t.device != o.device:
            return f"operands must share one device, got o on {o.device} and {name} on {t.device}"
    if not (o.is_contiguous() and w_oq.is_contiguous() and w_os.is_contiguous()):
        return "o and the weight's packs must be contiguous"
    if act.stride(1) != 1:
        return f"act needs a unit column stride (any row stride: the pack reads it in place), got strides {act.stride()}"
    m, ko, f = o.shape[0], o.shape[1], act.shape[1]
    h, kp = w_oq.shape[0], w_oq.shape[1] * 2
    if act.shape[0] != m:
        return f"M mismatch: o is {tuple(o.shape)} and act is {tuple(act.shape)} (expected [M, F])"
    if kp != ko + f or w_os.numel() != h * kp // 32:
        return (
            f"Ko + F mismatch: o is {tuple(o.shape)}, act is {tuple(act.shape)}, w_oq is {tuple(w_oq.shape)} (expected "
            f"[H, (Ko + F)/2]) and w_os has {w_os.numel()} elements (expected H*(Ko + F)/32 = {h * kp // 32})"
        )
    return _act_dims_error(m, ko, f, h)


def _check_act_planes(o, act, w_oq, w_os) -> None:
    err = mlp_proj_fp6_a6w4_act_planes_shape_error(o, act, w_oq, w_os)
    if err is not None:
        raise ValueError(
            "A6W4 out-projection of a pending activation on a pre-quantized weight (Float6QuantConfig "
            f"fprop_weight_format=E2M1_X2): {err}"
        )


def _check_act(o: torch.Tensor, act: torch.Tensor, w_o: torch.Tensor) -> None:
    err = mlp_proj_fp6_a6w4_act_shape_error(o, act, w_o)
    if err is not None:
        raise ValueError(
            f"A6W4 out-projection of a pending activation (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}"
        )


def _unsaved_act(like: torch.Tensor):
    """What ``mlp_proj_fp6_a6w4_act_fwd_impl`` returns after ``out`` without a backward: two empty tensors."""
    return tuple(like.new_empty((0,), dtype=torch.uint8) for _ in range(2))


def _mlp_proj_fp6_a6w4_act_fwd(
    o: torch.Tensor, act: torch.Tensor, w_o: torch.Tensor, merged_act_pack: bool, want_grad: bool
):
    """Body of ``mlp_proj_fp6_a6w4_act_fwd_impl``. ``want_grad=False`` returns empty tensors in place of the saved pack (the legs
    pack still writes the column pack of ``[o | activation]``: it has no row-only mode)."""
    _check_act(o, act, w_o)
    ks = A6W4KernelSet(merged_legs=merged_act_pack)
    w_o_op = ks.pack_weight(w_o, want_bwd=False)
    return _act_fwd_on_packed_weight(ks, o, act, w_o_op, w_o.shape[0], want_grad)


def _mlp_proj_fp6_a6w4_act_fwd_planes(
    o: torch.Tensor,
    act: torch.Tensor,
    w_oq: torch.Tensor,
    w_os: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
):
    """Body of ``mlp_proj_fp6_a6w4_act_planes_fwd_impl``: ``_mlp_proj_fp6_a6w4_act_fwd`` on the weight's forward pack (nothing packs the
    weight)."""
    _check_act_planes(o, act, w_oq, w_os)
    ks = A6W4KernelSet(merged_legs=merged_act_pack)
    return _act_fwd_on_packed_weight(
        ks, o, act, WeightOperand(Packed(w_oq, w_os), None), w_oq.shape[0], want_grad
    )


def _act_fwd_on_packed_weight(
    ks: A6W4KernelSet,
    o: torch.Tensor,
    act: torch.Tensor,
    w_o_op: WeightOperand,
    h: int,
    want_grad: bool,
):
    """The consumer's forward from the weight's forward operand: what the plain body does after it has packed the weight."""
    out, consumed = consume_fwd(
        ks,
        (ActLeg(o, ActKind.NONE, None), ActLeg(act, ActKind.GELU_TANH, None)),
        w_o_op,
        n=h,
        want_grad=want_grad,
    )
    if consumed is None:
        return out, *_unsaved_act(o)
    return out, *ks.saved(consumed.a_col)


def _check_act_bwd(
    grad_out: torch.Tensor, cat_col: torch.Tensor, cat_col_s: torch.Tensor, w_o: torch.Tensor
) -> None:
    """Raise ``ValueError`` unless ``grad_out [M, H]``, the saved column pack of ``[o | activation]`` and ``w_o [H, Ko + F]`` fit
    one forward."""
    if any(t.ndim != 2 for t in (grad_out, cat_col, cat_col_s, w_o)):
        raise ValueError("A6W4 out-projection backward: every operand must be 2D")
    if grad_out.dtype != torch.bfloat16 or w_o.dtype != torch.bfloat16:
        raise ValueError(
            f"A6W4 out-projection backward: grad_out and w_o must be bf16, got {grad_out.dtype} and {w_o.dtype}"
        )
    if not all(t.is_contiguous() for t in (grad_out, cat_col, cat_col_s, w_o)):
        raise ValueError("A6W4 out-projection backward: every operand must be contiguous")
    if tuple(w_o.shape)[0] != grad_out.shape[1]:
        raise ValueError(
            f"A6W4 out-projection backward: grad_out is {tuple(grad_out.shape)} and w_o {tuple(w_o.shape)}, which are not one "
            "forward's shapes (w_o is [H, Ko + F], the whole out-projection weight)"
        )
    _check_act_bwd_packs(grad_out, cat_col, cat_col_s, w_o.shape[1])


def _check_act_bwd_planes(
    grad_out: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w_o_col: torch.Tensor,
    w_o_col_s: torch.Tensor,
) -> None:
    """Raise ``ValueError`` unless ``grad_out [M, H]``, the saved column pack of ``[o | activation]`` and the dgrad pack of a pre-quantized
    ``w_o [H, Ko + F]`` (``w_o_col`` uint8 ``[Ko + F, H/2]``, ``w_o_col_s`` uint8 ``[Ko + F, H/32]``) fit one forward."""
    if any(t.ndim != 2 for t in (grad_out, cat_col, cat_col_s, w_o_col, w_o_col_s)):
        raise ValueError("A6W4 out-projection backward: every operand must be 2D")
    if grad_out.dtype != torch.bfloat16:
        raise ValueError(f"A6W4 out-projection backward: grad_out must be bf16, got {grad_out.dtype}")
    if any(t.dtype != torch.uint8 for t in (w_o_col, w_o_col_s)):
        raise ValueError("A6W4 out-projection backward: the weight's dgrad pack is uint8 bytes")
    if not all(t.is_contiguous() for t in (grad_out, cat_col, cat_col_s, w_o_col, w_o_col_s)):
        raise ValueError("A6W4 out-projection backward: every operand must be contiguous")
    kp, h = w_o_col.shape[0], w_o_col.shape[1] * 2
    if grad_out.shape[1] != h or tuple(w_o_col_s.shape) != (kp, h // 32):
        raise ValueError(
            f"A6W4 out-projection backward: grad_out is {tuple(grad_out.shape)}, w_o's dgrad pack {tuple(w_o_col.shape)} and "
            f"{tuple(w_o_col_s.shape)}, which are not one forward's shapes (w_o_col [Ko + F, H/2], w_o_col_s [Ko + F, H/32])"
        )
    _check_act_bwd_packs(grad_out, cat_col, cat_col_s, kp)


def _check_act_bwd_packs(
    grad_out: torch.Tensor, cat_col: torch.Tensor, cat_col_s: torch.Tensor, kp: int
) -> None:
    """The tile rules and the saved pack's shapes for one forward's ``M, H`` (``grad_out``'s) and ``Ko + F = kp``."""
    if any(t.dtype != torch.uint8 for t in (cat_col, cat_col_s)):
        raise ValueError("A6W4 out-projection backward: the saved pack is the forward's uint8 bytes")
    m, h = grad_out.shape
    if m <= 0:
        raise ValueError(
            f"A6W4 out-projection backward: M must be a positive multiple of {A6W4_M_ALIGN} (the packs cover whole tiles), got M={m}"
        )
    if h <= 0:
        raise ValueError(
            f"A6W4 out-projection backward: H must be a positive multiple of {A6W4_N_ALIGN} (the out-projection's N), got H={h}"
        )
    if kp <= 0:
        raise ValueError(
            f"A6W4 out-projection backward: Ko + F must be a positive multiple of {A6W4_K_ALIGN} (the out-projection's K is "
            f"Ko + F, its legs are Ko and F), got Ko + F={kp}"
        )
    if m % A6W4_M_ALIGN or h % A6W4_N_ALIGN or kp % A6W4_K_ALIGN:
        raise ValueError(
            f"A6W4 out-projection backward: M must be a multiple of {A6W4_M_ALIGN}, H of {A6W4_N_ALIGN} and Ko + F of "
            f"{A6W4_K_ALIGN}, got M={m} H={h} Ko + F={kp}"
        )
    for name, t, shape in (("cat_col", cat_col, (kp, m // 2)), ("cat_col_s", cat_col_s, (kp, m // 32))):
        if tuple(t.shape) != shape:
            raise ValueError(
                f"A6W4 out-projection backward: {name} must be {shape} for M={m} Ko + F={kp}, got {tuple(t.shape)}"
            )


def _mlp_proj_fp6_a6w4_act_bwd(
    grad_out: torch.Tensor, cat_col: torch.Tensor, cat_col_s: torch.Tensor, w_o: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Body of ``mlp_proj_fp6_a6w4_act_bwd_impl``; returns ``(grad_cat, grad_w_o)``."""
    _check_act_bwd(grad_out, cat_col, cat_col_s, w_o)
    return _act_bwd_on_saved_weight(grad_out, cat_col, cat_col_s, (w_o,), w_o.shape[1])


def _mlp_proj_fp6_a6w4_act_bwd_planes(
    grad_out: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w_o_col: torch.Tensor,
    w_o_col_s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Body of ``mlp_proj_fp6_a6w4_act_planes_bwd_impl``: ``_mlp_proj_fp6_a6w4_act_bwd`` with the weight's dgrad pack as it arrived (nothing
    packs the weight); returns ``(grad_cat, grad_w_o)``."""
    _check_act_bwd_planes(grad_out, cat_col, cat_col_s, w_o_col, w_o_col_s)
    return _act_bwd_on_saved_weight(grad_out, cat_col, cat_col_s, (w_o_col, w_o_col_s), w_o_col.shape[0])


def _act_bwd_on_saved_weight(grad_out, cat_col, cat_col_s, w_o_saved, kp: int):
    """The consumer's backward from what ``save_weight`` returns for ``w_o`` (the weight, or the two bytes tensors of a pre-quantized
    weight's dgrad pack); ``kp`` is ``Ko + F``."""
    ks = A6W4KernelSet()
    # one input gradient over the whole [Ko + F] width: the caller cuts the legs' views from it
    (grad_cat,), grad_w_o = consume_bwd(
        ks, grad_out, ConsumerSaved(ks.restore((cat_col, cat_col_s))), w_o_saved, widths=(kp,)
    )
    return grad_cat, grad_w_o


@torch.library.custom_op("primus_turbo::mlp_proj_fp6_a6w4_act_fwd_impl", mutates_args=(), device_types="cuda")
def mlp_proj_fp6_a6w4_act_fwd_impl(
    o: torch.Tensor, act: torch.Tensor, w_o: torch.Tensor, merged_act_pack: bool, want_grad: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``out [M, H] = cat([o, gelu_tanh(act)], 1) @ w_o.T`` with ``o [M, Ko]``, the pre-activation ``act [M, F]`` (bf16, bias
    included; a column block of a producer's output: any row stride) and ``w_o [H, Ko + F]`` in the A6W4 recipe: the projection is
    one GEMM, and neither the concatenation nor the activation is written to HBM. ``merged_act_pack`` packs ``[o | activation]``
    in one launch. ``act`` may be a ``PendingActivation`` (module docstring).

    Returns ``(out, cat_col, cat_col_s)``: the output, then the MXFP4 col pack, as bytes, of ``[o | activation]``
    (``[Ko + F, M/2]``, ``[Ko + F, M/32]``). With ``want_grad=False`` those two are empty."""
    return _mlp_proj_fp6_a6w4_act_fwd(o, act, w_o, merged_act_pack, want_grad)


@mlp_proj_fp6_a6w4_act_fwd_impl.register_fake
def _mlp_proj_fp6_a6w4_act_fwd_impl_fake(
    o: torch.Tensor, act: torch.Tensor, w_o: torch.Tensor, merged_act_pack: bool, want_grad: bool
):
    _check_act(o, act, w_o)
    m, h, kp = o.shape[0], w_o.shape[0], w_o.shape[1]
    out = o.new_empty((m, h))
    if not want_grad:
        return out, *_unsaved_act(o)
    return (
        out,
        o.new_empty((kp, m // 2), dtype=torch.uint8),
        o.new_empty((kp, m // 32), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::mlp_proj_fp6_a6w4_act_bwd_impl", mutates_args=(), device_types="cuda")
def mlp_proj_fp6_a6w4_act_bwd_impl(
    grad_out: torch.Tensor, cat_col: torch.Tensor, cat_col_s: torch.Tensor, w_o: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Backward of ``mlp_proj_fp6_a6w4_act_fwd_impl`` from ``grad_out [M, H]`` (bf16, contiguous), the saved column pack and
    ``w_o``. Returns ``(grad_cat [M, Ko + F], grad_w_o [H, Ko + F])`` in bf16: ``grad_cat``'s first Ko columns are ``o``'s gradient
    and its last F the activation's, which the caller cuts as column views (row stride Ko + F, unit column stride)."""
    return _mlp_proj_fp6_a6w4_act_bwd(grad_out, cat_col, cat_col_s, w_o)


@mlp_proj_fp6_a6w4_act_bwd_impl.register_fake
def _mlp_proj_fp6_a6w4_act_bwd_impl_fake(
    grad_out: torch.Tensor, cat_col: torch.Tensor, cat_col_s: torch.Tensor, w_o: torch.Tensor
):
    _check_act_bwd(grad_out, cat_col, cat_col_s, w_o)
    m, h, kp = grad_out.shape[0], w_o.shape[0], w_o.shape[1]
    return grad_out.new_empty((m, kp), dtype=torch.bfloat16), grad_out.new_empty(
        (h, kp), dtype=torch.bfloat16
    )


@torch.library.custom_op(
    "primus_turbo::mlp_proj_fp6_a6w4_act_planes_fwd_impl", mutates_args=(), device_types="cuda"
)
def mlp_proj_fp6_a6w4_act_planes_fwd_impl(
    o: torch.Tensor,
    act: torch.Tensor,
    w_oq: torch.Tensor,
    w_os: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``mlp_proj_fp6_a6w4_act_fwd_impl`` for a pre-quantized ``w_o``: ``w_oq`` (uint8 ``[H, (Ko + F)/2]``) and ``w_os`` (uint8
    ``[H*(Ko + F)/32]``) are the bytes of ``a6w4_quant.quant_w_a6w4(w_o)``, typically views of the gathered planes of a pre-quantized weight
    (``gemm_fp6_a6w4_prequant_impl``). ``act`` may be a ``PendingActivation``. Same outputs as the plain op."""
    return _mlp_proj_fp6_a6w4_act_fwd_planes(o, act, w_oq, w_os, merged_act_pack, want_grad)


@mlp_proj_fp6_a6w4_act_planes_fwd_impl.register_fake
def _mlp_proj_fp6_a6w4_act_planes_fwd_impl_fake(
    o: torch.Tensor,
    act: torch.Tensor,
    w_oq: torch.Tensor,
    w_os: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
):
    _check_act_planes(o, act, w_oq, w_os)
    m, h, kp = o.shape[0], w_oq.shape[0], w_oq.shape[1] * 2
    out = o.new_empty((m, h))
    if not want_grad:
        return out, *_unsaved_act(o)
    return (
        out,
        o.new_empty((kp, m // 2), dtype=torch.uint8),
        o.new_empty((kp, m // 32), dtype=torch.uint8),
    )


@torch.library.custom_op(
    "primus_turbo::mlp_proj_fp6_a6w4_act_planes_bwd_impl", mutates_args=(), device_types="cuda"
)
def mlp_proj_fp6_a6w4_act_planes_bwd_impl(
    grad_out: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w_o_col: torch.Tensor,
    w_o_col_s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``mlp_proj_fp6_a6w4_act_bwd_impl`` for a pre-quantized ``w_o``: ``w_o_col`` (uint8 ``[Ko + F, H/2]``) and ``w_o_col_s`` (``[Ko + F, H/32]``)
    are the bytes of ``flydsl_quant_mxfp4_h16_col(w_o)``. Returns ``(grad_cat [M, Ko + F], grad_w_o [H, Ko + F])`` as the plain op does."""
    return _mlp_proj_fp6_a6w4_act_bwd_planes(grad_out, cat_col, cat_col_s, w_o_col, w_o_col_s)


@mlp_proj_fp6_a6w4_act_planes_bwd_impl.register_fake
def _mlp_proj_fp6_a6w4_act_planes_bwd_impl_fake(
    grad_out: torch.Tensor,
    cat_col: torch.Tensor,
    cat_col_s: torch.Tensor,
    w_o_col: torch.Tensor,
    w_o_col_s: torch.Tensor,
):
    _check_act_bwd_planes(grad_out, cat_col, cat_col_s, w_o_col, w_o_col_s)
    m, kp, h = grad_out.shape[0], w_o_col.shape[0], w_o_col.shape[1] * 2
    return grad_out.new_empty((m, kp), dtype=torch.bfloat16), grad_out.new_empty(
        (h, kp), dtype=torch.bfloat16
    )


def _check_pending_act(act: PendingActivation) -> None:
    """What the consumer takes of a ``PendingActivation``: kind GELU_TANH, produced under this recipe, no bias."""
    if act.kind is not ActKind.GELU_TANH:
        raise ValueError(
            f"A6W4 out-projection: the pending activation's kind is {act.kind.name}, not GELU_TANH (a NONE one is the "
            "gradient carrier of a backward, not an activation to consume)"
        )
    if act.tag != A6W4KernelSet.name:
        raise ValueError(
            f"A6W4 out-projection: the PendingActivation was produced under recipe {act.tag!r}, this op runs "
            f"{A6W4KernelSet.name!r}"
        )
    if act.bias is not None:
        raise ValueError(
            "A6W4 out-projection: an A6W4 pending activation carries no bias (the producer's GEMM adds it in its epilogue)"
        )


def _pending_act_fwd(
    o: torch.Tensor, act: PendingActivation, w_o: torch.Tensor, merged_act_pack: bool, want_grad: bool
):
    """``mlp_proj_fp6_a6w4_act_fwd_impl`` called with a ``PendingActivation`` (``PendingActivation.__torch_dispatch__``): check
    it, then the op again with its pre-activation in the slot (a custom op, whatever traces it)."""
    _check_pending_act(act)
    return mlp_proj_fp6_a6w4_act_fwd_impl(o, act.pre_view(), w_o, merged_act_pack, want_grad)


def _pending_act_planes_fwd(
    o: torch.Tensor,
    act: PendingActivation,
    w_oq: torch.Tensor,
    w_os: torch.Tensor,
    merged_act_pack: bool,
    want_grad: bool,
):
    """``mlp_proj_fp6_a6w4_act_planes_fwd_impl`` called with a ``PendingActivation``: as ``_pending_act_fwd``, for a pre-quantized ``w_o``
    (the weight's dispatch reached the planes op before the activation's did)."""
    _check_pending_act(act)
    return mlp_proj_fp6_a6w4_act_planes_fwd_impl(o, act.pre_view(), w_oq, w_os, merged_act_pack, want_grad)


register_pending_consumer(torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl.default, _pending_act_fwd)
register_pending_consumer(
    torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_planes_fwd_impl.default, _pending_act_planes_fwd
)
