###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 branch of ``mlp_fp6``: ``fc2(gelu_tanh(fc1(x) + b1))`` on MXFP6 (E2M3) activations x MXFP4 (E2M1) weights,
MXFP4 backward.

``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)``
names the recipe and ``mlp_fp6`` runs it on the two custom ops below; nothing else calls them. Every operand is rotated
with the block-diagonal 16-point Hadamard along its contraction axis (as in ``gemm_fp6_a6w4_impl``, whose packers, GEMMs
and operand rules this module shares)::

    fwd  x   : aq, sa, x_col, x_col_s   = pack(x)                       the activation dual: row pack + wgrad col pack
         fc1 : preact, aq2, sa2, a_col, a_col_s                         one GEMM, GELU-dual epilogue (below)
               preact                   = bf16(bf16(x @ w1.T) + b1)     what the backward differentiates
               act                      = gelu_tanh(f32(bf16(x @ w1.T)) + b1)    packed in the epilogue, never written
         fc2 : out                      = gemm_a6w4(aq2, pack(w2))      contract F
    bwd  fc2 : g_row, g_col             = pack4(grad_out)               the dual pack: one read of grad_out
               grad_act                 = gemm_fp4(g_row, pack4(w2^T))  contract H
               grad_w2                  = gemm_fp4(g_col, a_col)        contract M
         act : r1, r1s, c1, c1s, grad_b1 = pack4(gelu_tanh'(preact) * grad_act), and its column sums   (dGELU pack)
         fc1 : grad_x                   = gemm_fp4(r1, pack4(w1^T))     contract F
               grad_w1                  = gemm_fp4(c1, x_col)           contract M

The op is the dense-MLP composition of ``fp6_halves`` (``compose_mlp_fwd`` / ``compose_mlp_bwd``: a producer, fc1 with its
activation pending, and a consumer, fc2 over that one leg) run on the A6W4 kernel set (``fp6_a6w4_kernel_set``), which holds
every kernel call: the forward GEMMs are ``gemm_a6w4_kernel_tuned.gemm_a6w4`` and the packers those of
``mxfp4_h16_quant_kernel`` and ``a6w4_quant``, called with every option an argument, so no environment variable selects a kernel
on this path; the backward GEMMs are the ones ``gemm_fp6`` runs under the same recipe (``gemm_fp6_a6w4_impl._mxfp4_gemm``). The
kernel modules are imported by name when an op first runs, so importing this module loads no FlyDSL kernel. This module keeps
what belongs to the op: the operand checks, the order the operands are packed in (both weights, then x), the two custom ops
with their fakes, and the flat tuple of tensors the forward returns for the backward.

fc1 runs the GELU-dual epilogue (``gemm_a6w4(..., gelu=True, keep_preact=True, act_rounded=False)``): the GEMM adds
``b1`` to its bf16 product, keeps that biased pre-activation as its output and, from the accumulators still in registers,
writes the packs of the activation (``aq2``, ``sa2`` for fc2 and ``a_col``, ``a_col_s`` for fc2's weight gradient), so the
activation never exists as a bf16 tensor. The epilogue is a hint the kernel may decline for a shape its tiles cannot host
(``gelu_dual_eligible``); the kernel set then never calls the epilogue GEMM (with no store the kernel does not keep the
pre-activation in C): it runs the plain GEMM, the saved pre-activation is ``y + b1``, and fc2's input pack builds the activation
from ``y`` (GELU and ``b1`` in the packer, one launch; ``fp6_a6w4_kernel_set`` has the details). The pre-activation is the same
bytes either way; the packs can differ in a few bytes (the epilogue's GELU and torch's differ by one bf16 place on a small,
input-dependent fraction of the f32 sums: near-tie values).

Numerics, where this op differs from ``gemm_fp6`` -> bias -> GELU -> ``gemm_fp6`` under the same recipe (``mlp_fp6``'s
A6W6 branch saves ``y1 = x @ w1.T`` without the bias; this branch does not):

* **The saved pre-activation is the biased one.** The dGELU pack takes no bias input, so the forward saves
  ``preact = bf16(bf16(x @ w1.T) + b1)``, the tensor the backward differentiates, not ``y1``.
* **One rounding differs from the unfused chain.** ``act_rounded=False``: the GELU starts from the f32 sum
  ``f32(bf16(x @ w1.T)) + b1`` and not from the bf16-rounded ``preact`` that an unfused ``bias -> GELU`` reads back, so
  the activation can differ from the unfused chain in the last bf16 place. Without ``b1`` the two chains agree.
* **A declined store can change a few bytes of the packs** (above): the pre-activation, and so every gradient but
  fc2's weight gradient, is the same; the activation's packs, and through them ``out`` and fc2's weight gradient, can
  differ in the places where the epilogue's GELU and torch's differ.
* **fc1's bias gradient is not run-to-run deterministic.** The dGELU pack accumulates the column sums with f32 atomics (four
  shards), so two calls on the same inputs can differ in the last bf16 place of a few elements; each is within the bf16
  rounding of the f32 column sum of the GELU backward. Every other output is deterministic.
* fc2's bias ``b2`` is added by the caller outside these ops, as for the A6W6 branch.

Operands: ``x [M, K]``, ``w1 [F, K]``, ``w2 [H, F]`` bf16 and contiguous, ``b1 [F]`` bf16 or ``None``, on one CUDA
device; M, F and H multiples of 256, K and F multiples of 1024 (each linear is a ``gemm_fp6`` A6W4 linear: N a multiple of 256, K of
1024; M is not padded: the epilogue's packs would cover the padding). The weights are packed inside the op on every call
and the backward packs their column direction again, as ``gemm_fp6`` does under this recipe; the backward saves
the weights themselves (the caller's tensors, no copy) and not their packs.

A pre-quantized weight (``gemm_fp6_a6w4_prequant_impl.MXFP6A6W4PrequantizedWeight``: the packs of an FSDP2 gather or of the planes
of a flat bucket, no bf16 copy) is served by two more ops, ``mlp_fp6_a6w4_planes_{fwd,bwd}_impl``: the weight's dispatch routes
``mlp_fp6_a6w4_{fwd,bwd}_impl`` to them with the weights' packs as plain uint8 tensors (``w1q [F, K/2]``, ``w1s [F*K/32]``, ``w2q
[H, F/2]``, ``w2s [H*F/32]`` for the forward; ``w1_col [K, F/2]``, ``w1_col_s [K, F/32]``, ``w2_col [F, H/2]``, ``w2_col_s [F, H/32]`` for
the backward), so a compiled graph holds ops that have fakes. Both bodies run the same composition as the plain ones, on the same kernel set, with the
weights' ``WeightOperand`` built from the bytes: no weight pack launches (the plain forward launches two, the plain backward two more), and the
result is the bytes of the plain op on the bf16 weight, since the packs are the same bytes. Both weights must be pre-quantized: a call that mixes
them with a bf16 weight is refused by the dispatch.

The bodies are plain functions (``_mlp_fp6_a6w4_fwd`` / ``_mlp_fp6_a6w4_bwd`` and the ``_planes`` ones) so that CPU tests can call them
with the packers and the GEMMs stubbed; the custom ops are thin wrappers with fakes.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
from primus_turbo.pytorch.kernels.gemm.fp6_halves import (
    ConsumerSaved,
    MlpSaved,
    ProducerSaved,
    compose_mlp_bwd,
    compose_mlp_fwd,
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
    "mlp_fp6_a6w4_bwd_impl",
    "mlp_fp6_a6w4_fwd_impl",
    "mlp_fp6_a6w4_planes_bwd_impl",
    "mlp_fp6_a6w4_planes_fwd_impl",
    "mlp_fp6_a6w4_planes_shape_error",
    "mlp_fp6_a6w4_shape_error",
]


def mlp_fp6_a6w4_shape_error(
    x: torch.Tensor, w1: torch.Tensor, b1: Optional[torch.Tensor], w2: torch.Tensor
) -> Optional[str]:
    """Why ``x [M, K]``, ``w1 [F, K]``, ``b1 [F]`` and ``w2 [H, F]`` do not fit the A6W4 MLP, or None."""
    if x.ndim != 2 or w1.ndim != 2 or w2.ndim != 2:
        return f"expected 2D x [M, K], w1 [F, K] and w2 [H, F], got {x.ndim}D, {w1.ndim}D and {w2.ndim}D"
    for name, t in (("x", x), ("w1", w1), ("w2", w2)):
        if t.dtype != torch.bfloat16:
            return f"operands must be bf16, got {name}={t.dtype}"
        if t.device != x.device:
            return f"operands must share one device, got x on {x.device} and {name} on {t.device}"
        if not t.is_contiguous():
            return f"x, w1 and w2 must be contiguous ({name} is not)"
    if w1.shape[1] != x.shape[1]:
        return f"K mismatch: x is {tuple(x.shape)} and w1 is {tuple(w1.shape)} (expected [F, K])"
    if w2.shape[1] != w1.shape[0]:
        return f"F mismatch: w1 is {tuple(w1.shape)} and w2 is {tuple(w2.shape)} (expected [H, F])"
    m, k = x.shape
    f, h = w1.shape[0], w2.shape[0]
    return _dims_error(m, k, f, h) or _bias_error(b1, f, x)


def _dims_error(m: int, k: int, f: int, h: int) -> Optional[str]:
    """Why ``M``, ``K``, ``F`` and ``H`` do not fit the A6W4 MLP's tiles, or None."""
    if m <= 0 or m % A6W4_M_ALIGN:
        return f"M must be a positive multiple of {A6W4_M_ALIGN} (the epilogue's packs cover whole tiles), got M={m}"
    if f <= 0 or h <= 0 or k <= 0:
        return (
            f"F and H must be positive multiples of {A6W4_N_ALIGN} and K and F positive multiples of {A6W4_K_ALIGN} "
            f"(each linear: N a multiple of {A6W4_N_ALIGN}, K of {A6W4_K_ALIGN}), got K={k} F={f} H={h}"
        )
    if f % A6W4_N_ALIGN or h % A6W4_N_ALIGN or k % A6W4_K_ALIGN or f % A6W4_K_ALIGN:
        return (
            f"F and H must be multiples of {A6W4_N_ALIGN} and K and F of {A6W4_K_ALIGN} (each linear: N a multiple of "
            f"{A6W4_N_ALIGN}, K of {A6W4_K_ALIGN}), got K={k} F={f} H={h}"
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


def mlp_fp6_a6w4_planes_shape_error(
    x: torch.Tensor,
    w1q: torch.Tensor,
    w1s: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2q: torch.Tensor,
    w2s: torch.Tensor,
) -> Optional[str]:
    """Why ``x [M, K]``, the forward packs of a pre-quantized ``w1 [F, K]`` (``w1q`` uint8 ``[F, K/2]``, ``w1s`` uint8
    ``[F*K/32]``: the two outputs of ``a6w4_quant.quant_w_a6w4``), ``b1 [F]`` and the packs of a pre-quantized ``w2 [H, F]``
    (``w2q`` ``[H, F/2]``, ``w2s`` ``[H*F/32]``) do not fit the A6W4 MLP, or None."""
    if x.ndim != 2 or w1q.ndim != 2 or w2q.ndim != 2:
        return (
            f"expected 2D x [M, K], w1q [F, K/2] and w2q [H, F/2], got {x.ndim}D, {w1q.ndim}D and {w2q.ndim}D"
        )
    if x.dtype != torch.bfloat16:
        return f"operands must be bf16, got x={x.dtype}"
    for name, t in (("w1q", w1q), ("w1s", w1s), ("w2q", w2q), ("w2s", w2s)):
        if t.dtype != torch.uint8:
            return f"the weights' packs must be uint8, got {name}={t.dtype}"
    for name, t in (("x", x), ("w1q", w1q), ("w1s", w1s), ("w2q", w2q), ("w2s", w2s)):
        if t.device != x.device:
            return f"operands must share one device, got x on {x.device} and {name} on {t.device}"
        if not t.is_contiguous():
            return f"x and the weights' packs must be contiguous ({name} is not)"
    m, k = x.shape
    f, h = w1q.shape[0], w2q.shape[0]
    if tuple(w1q.shape) != (f, k // 2) or k % 2 or w1s.numel() != f * k // 32:
        return (
            f"K mismatch: x is {tuple(x.shape)}, w1q is {tuple(w1q.shape)} (expected [F, K/2]) and w1s has {w1s.numel()} "
            f"elements (expected F*K/32 = {f * k // 32})"
        )
    if tuple(w2q.shape) != (h, f // 2) or f % 2 or w2s.numel() != h * f // 32:
        return (
            f"F mismatch: w1q is {tuple(w1q.shape)}, w2q is {tuple(w2q.shape)} (expected [H, F/2]) and w2s has "
            f"{w2s.numel()} elements (expected H*F/32 = {h * f // 32})"
        )
    return _dims_error(m, k, f, h) or _bias_error(b1, f, x)


def _check(x: torch.Tensor, w1: torch.Tensor, b1: Optional[torch.Tensor], w2: torch.Tensor) -> None:
    err = mlp_fp6_a6w4_shape_error(x, w1, b1, w2)
    if err is not None:
        raise ValueError(f"A6W4 MLP (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}")


def _check_planes(x, w1q, w1s, b1, w2q, w2s) -> None:
    err = mlp_fp6_a6w4_planes_shape_error(x, w1q, w1s, b1, w2q, w2s)
    if err is not None:
        raise ValueError(
            f"A6W4 MLP on pre-quantized weights (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}"
        )


def _unsaved(like: torch.Tensor):
    """What ``mlp_fp6_a6w4_fwd_impl`` returns after ``out`` when the backward is not wanted: five empty tensors (each its
    own: a custom op may not return one tensor twice)."""
    return (
        like.new_empty((0,), dtype=torch.bfloat16),
        *(like.new_empty((0,), dtype=torch.uint8) for _ in range(4)),
    )


def _mlp_fp6_a6w4_fwd(
    x: torch.Tensor, w1: torch.Tensor, b1: Optional[torch.Tensor], w2: torch.Tensor, want_grad: bool
):
    """Body of ``mlp_fp6_a6w4_fwd_impl``. ``want_grad=False`` skips x's column pack and returns empty tensors in place of
    the saved ones (the GELU-dual epilogue still writes the activation's column pack: it has no row-only mode that pays)."""
    _check(x, w1, b1, w2)
    ks = A6W4KernelSet()
    # This recipe's launch order: both weights, then x (the halves take packed operands and fix no order). The weights'
    # backward operands are packed in the backward, from the caller's own tensors (what this set's ``save_weight`` returns),
    # so the op returns nothing for them: the autograd function keeps its inputs.
    w1_op = ks.pack_weight(w1, want_bwd=False)
    w2_op = ks.pack_weight(w2, want_bwd=False)
    return _fwd_on_packed_weights(ks, x, w1_op, b1, w2_op, w1.shape[0], w2.shape[0], want_grad)


def _fwd_on_packed_weights(
    ks: A6W4KernelSet,
    x: torch.Tensor,
    w1_op: WeightOperand,
    b1: Optional[torch.Tensor],
    w2_op: WeightOperand,
    f: int,
    h: int,
    want_grad: bool,
):
    """The forward from the weights' forward operands: what the plain body does after it has packed the weights, and all a
    pre-quantized weight's body does."""
    (x_op,) = ks.pack_act((ActLeg(x, ActKind.NONE, None),), joined=False, want_col=want_grad)
    out, saved = compose_mlp_fwd(ks, x_op, w1_op, w2_op, b1, k=x.shape[1], f=f, h=h, want_grad=want_grad)
    if saved is None:
        return out, *_unsaved(x)
    return out, saved.producer.pre, *ks.saved(saved.producer.x_col), *ks.saved(saved.consumer.a_col)


def _mlp_fp6_a6w4_fwd_planes(
    x: torch.Tensor,
    w1q: torch.Tensor,
    w1s: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2q: torch.Tensor,
    w2s: torch.Tensor,
    want_grad: bool,
):
    """Body of ``mlp_fp6_a6w4_planes_fwd_impl``: ``_mlp_fp6_a6w4_fwd`` on the weights' forward packs (nothing packs a weight)."""
    _check_planes(x, w1q, w1s, b1, w2q, w2s)
    ks = A6W4KernelSet()
    return _fwd_on_packed_weights(
        ks,
        x,
        WeightOperand(Packed(w1q, w1s), None),
        b1,
        WeightOperand(Packed(w2q, w2s), None),
        w1q.shape[0],
        w2q.shape[0],
        want_grad,
    )


def _check_bwd(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> None:
    """Raise ``ValueError`` unless ``grad_out [M, H]``, the saved ``preact [M, F]`` and packs, and ``w1 [F, K]``,
    ``w2 [H, F]`` fit one forward."""
    if any(t.ndim != 2 for t in (grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1, w2)):
        raise ValueError("A6W4 MLP backward: every operand must be 2D")
    if grad_out.dtype != torch.bfloat16 or preact.dtype != torch.bfloat16:
        raise ValueError(
            f"A6W4 MLP backward: grad_out and preact must be bf16, got {grad_out.dtype} and {preact.dtype}"
        )
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError(f"A6W4 MLP backward: w1 and w2 must be bf16, got {w1.dtype} and {w2.dtype}")
    if any(t.dtype != torch.uint8 for t in (x_col, x_col_s, a_col, a_col_s)):
        raise ValueError("A6W4 MLP backward: the saved packs are the forward's uint8 bytes")
    if not all(t.is_contiguous() for t in (grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1, w2)):
        raise ValueError("A6W4 MLP backward: every operand must be contiguous")
    m, f = preact.shape
    h, k = w2.shape[0], w1.shape[1]
    if tuple(w1.shape) != (f, k) or tuple(w2.shape) != (h, f) or tuple(grad_out.shape) != (m, h):
        raise ValueError(
            f"A6W4 MLP backward: grad_out is {tuple(grad_out.shape)}, preact {tuple(preact.shape)}, w1 "
            f"{tuple(w1.shape)} and w2 {tuple(w2.shape)}, which are not one forward's shapes"
        )
    _check_bwd_alignment_and_packs(m, k, f, h, x_col, x_col_s, a_col, a_col_s)


def _check_bwd_alignment_and_packs(m: int, k: int, f: int, h: int, x_col, x_col_s, a_col, a_col_s) -> None:
    """The backward's tile rules and the saved packs' shapes for one forward's ``M, K, F, H``."""
    if m <= 0:
        raise ValueError(
            f"A6W4 MLP backward: M must be a positive multiple of {A6W4_M_ALIGN} (the epilogue's packs cover whole tiles), "
            f"got M={m}"
        )
    if f <= 0 or h <= 0 or k <= 0:
        raise ValueError(
            f"A6W4 MLP backward: F and H must be positive multiples of {A6W4_N_ALIGN} and K and F positive multiples of "
            f"{A6W4_K_ALIGN} (each linear: N a multiple of {A6W4_N_ALIGN}, K of {A6W4_K_ALIGN}), got K={k} F={f} H={h}"
        )
    if m % A6W4_M_ALIGN or f % A6W4_K_ALIGN or k % A6W4_K_ALIGN or h % A6W4_N_ALIGN:
        raise ValueError(
            f"A6W4 MLP backward: M must be a multiple of {A6W4_M_ALIGN}, K and F of {A6W4_K_ALIGN} and H of "
            f"{A6W4_N_ALIGN}, got M={m} K={k} F={f} H={h}"
        )
    want = {
        "x_col": (x_col, (k, m // 2)),
        "x_col_s": (x_col_s, (k, m // 32)),
        "a_col": (a_col, (f, m // 2)),
        "a_col_s": (a_col_s, (f, m // 32)),
    }
    for name, (t, shape) in want.items():
        if tuple(t.shape) != shape:
            raise ValueError(
                f"A6W4 MLP backward: {name} must be {shape} for M={m} K={k} F={f}, got {tuple(t.shape)}"
            )


def _check_bwd_planes(
    grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s
) -> None:
    """Raise ``ValueError`` unless ``grad_out [M, H]``, the saved ``preact [M, F]`` and packs, and the dgrad packs of a
    pre-quantized ``w1 [F, K]`` (``w1_col`` ``[K, F/2]``, ``w1_col_s`` ``[K, F/32]``) and ``w2 [H, F]`` (``w2_col`` ``[F, H/2]``,
    ``w2_col_s`` ``[F, H/32]``, all uint8) fit one forward."""
    packs = (x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s)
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
    k, h = w1_col.shape[0], w2_col.shape[1] * 2
    if (
        tuple(grad_out.shape) != (m, h)
        or tuple(w1_col.shape) != (k, f // 2)
        or tuple(w1_col_s.shape) != (k, f // 32)
        or tuple(w2_col.shape) != (f, h // 2)
        or tuple(w2_col_s.shape) != (f, h // 32)
    ):
        raise ValueError(
            f"A6W4 MLP backward: grad_out is {tuple(grad_out.shape)}, preact {tuple(preact.shape)}, w1's dgrad pack "
            f"{tuple(w1_col.shape)} and {tuple(w1_col_s.shape)} and w2's {tuple(w2_col.shape)} and "
            f"{tuple(w2_col_s.shape)}, which are not one forward's shapes"
        )
    _check_bwd_alignment_and_packs(m, k, f, h, x_col, x_col_s, a_col, a_col_s)


def _mlp_fp6_a6w4_bwd(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Body of ``mlp_fp6_a6w4_bwd_impl``; returns ``(grad_x, grad_w1, grad_b1, grad_w2)``."""
    _check_bwd(grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1, w2)
    return _bwd_on_saved_weights(grad_out, preact, x_col, x_col_s, a_col, a_col_s, (w1,), (w2,))


def _bwd_on_saved_weights(grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1_saved, w2_saved):
    """The backward from what ``save_weight`` returns for each weight (the weight itself, or the two bytes tensors of a
    pre-quantized weight's dgrad pack)."""
    ks = A6W4KernelSet()
    # the saved pre-activation includes b1 (no bias left for the dGELU pack to add)
    saved = MlpSaved(
        ProducerSaved(preact, None, ks.restore((x_col, x_col_s))), ConsumerSaved(ks.restore((a_col, a_col_s)))
    )
    return compose_mlp_bwd(ks, grad_out, saved, w1_saved, w2_saved)


def _mlp_fp6_a6w4_bwd_planes(
    grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s
):
    """Body of ``mlp_fp6_a6w4_planes_bwd_impl``: ``_mlp_fp6_a6w4_bwd`` with the weights' dgrad packs as they arrived (nothing
    packs a weight); returns ``(grad_x, grad_w1, grad_b1, grad_w2)``."""
    _check_bwd_planes(grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s)
    return _bwd_on_saved_weights(
        grad_out, preact, x_col, x_col_s, a_col, a_col_s, (w1_col, w1_col_s), (w2_col, w2_col_s)
    )


@torch.library.custom_op("primus_turbo::mlp_fp6_a6w4_fwd_impl", mutates_args=(), device_types="cuda")
def mlp_fp6_a6w4_fwd_impl(
    x: torch.Tensor, w1: torch.Tensor, b1: Optional[torch.Tensor], w2: torch.Tensor, want_grad: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``out [M, H] = gelu_tanh(x @ w1.T + b1) @ w2.T`` with ``x [M, K]`` and the weights in the A6W4 recipe (all bf16;
    module docstring), the activation never written to HBM.

    Returns ``(out, preact, x_col, x_col_s, a_col, a_col_s)``: the output, then what the backward reads: ``preact [M, F]``
    (fc1's output with ``b1`` added, bf16) and the MXFP4 col packs, as bytes, of x (``[K, M/2]``, ``[K, M/32]``) and of
    the activation (``[F, M/2]``, ``[F, M/32]``). With ``want_grad=False`` those five are empty."""
    return _mlp_fp6_a6w4_fwd(x, w1, b1, w2, want_grad)


@mlp_fp6_a6w4_fwd_impl.register_fake
def _mlp_fp6_a6w4_fwd_impl_fake(
    x: torch.Tensor, w1: torch.Tensor, b1: Optional[torch.Tensor], w2: torch.Tensor, want_grad: bool
):
    _check(x, w1, b1, w2)
    m, k = x.shape
    f, h = w1.shape[0], w2.shape[0]
    out = x.new_empty((m, h))
    if not want_grad:
        return out, *_unsaved(x)
    return (
        out,
        x.new_empty((m, f)),
        x.new_empty((k, m // 2), dtype=torch.uint8),
        x.new_empty((k, m // 32), dtype=torch.uint8),
        x.new_empty((f, m // 2), dtype=torch.uint8),
        x.new_empty((f, m // 32), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::mlp_fp6_a6w4_bwd_impl", mutates_args=(), device_types="cuda")
def mlp_fp6_a6w4_bwd_impl(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of ``mlp_fp6_a6w4_fwd_impl`` from ``grad_out [M, H]`` (bf16, contiguous), what the forward saved and the
    weights. Returns ``(grad_x [M, K], grad_w1 [F, K], grad_b1 [F], grad_w2 [H, F])`` in bf16; ``grad_b1`` is the column
    sum of fc1's output gradient, finished by the dGELU pack with f32 atomics (not deterministic run to run: module
    docstring). All four are computed whatever the caller needs, as for the A6W6 branch."""
    return _mlp_fp6_a6w4_bwd(grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1, w2)


@mlp_fp6_a6w4_bwd_impl.register_fake
def _mlp_fp6_a6w4_bwd_impl_fake(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
):
    _check_bwd(grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1, w2)
    m, f = preact.shape
    h, k = w2.shape[0], w1.shape[1]
    return (
        grad_out.new_empty((m, k), dtype=torch.bfloat16),
        grad_out.new_empty((f, k), dtype=torch.bfloat16),
        grad_out.new_empty((f,), dtype=torch.bfloat16),
        grad_out.new_empty((h, f), dtype=torch.bfloat16),
    )


@torch.library.custom_op("primus_turbo::mlp_fp6_a6w4_planes_fwd_impl", mutates_args=(), device_types="cuda")
def mlp_fp6_a6w4_planes_fwd_impl(
    x: torch.Tensor,
    w1q: torch.Tensor,
    w1s: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2q: torch.Tensor,
    w2s: torch.Tensor,
    want_grad: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``mlp_fp6_a6w4_fwd_impl`` for pre-quantized weights: ``w1q`` (uint8 ``[F, K/2]``) and ``w1s`` (uint8 ``[F*K/32]``) are the bytes
    of ``a6w4_quant.quant_w_a6w4(w1)``, ``w2q`` ``[H, F/2]`` and ``w2s`` ``[H*F/32]`` those of ``quant_w_a6w4(w2)``, typically views
    of the gathered planes of a pre-quantized weight (``gemm_fp6_a6w4_prequant_impl``). Same outputs as the plain op."""
    return _mlp_fp6_a6w4_fwd_planes(x, w1q, w1s, b1, w2q, w2s, want_grad)


@mlp_fp6_a6w4_planes_fwd_impl.register_fake
def _mlp_fp6_a6w4_planes_fwd_impl_fake(
    x: torch.Tensor,
    w1q: torch.Tensor,
    w1s: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2q: torch.Tensor,
    w2s: torch.Tensor,
    want_grad: bool,
):
    _check_planes(x, w1q, w1s, b1, w2q, w2s)
    m, k = x.shape
    f, h = w1q.shape[0], w2q.shape[0]
    out = x.new_empty((m, h))
    if not want_grad:
        return out, *_unsaved(x)
    return (
        out,
        x.new_empty((m, f)),
        x.new_empty((k, m // 2), dtype=torch.uint8),
        x.new_empty((k, m // 32), dtype=torch.uint8),
        x.new_empty((f, m // 2), dtype=torch.uint8),
        x.new_empty((f, m // 32), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::mlp_fp6_a6w4_planes_bwd_impl", mutates_args=(), device_types="cuda")
def mlp_fp6_a6w4_planes_bwd_impl(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w2_col: torch.Tensor,
    w2_col_s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``mlp_fp6_a6w4_bwd_impl`` for pre-quantized weights: ``w1_col`` (uint8 ``[K, F/2]``) and ``w1_col_s`` (``[K, F/32]``) are the
    bytes of ``flydsl_quant_mxfp4_h16_col(w1)``, ``w2_col`` ``[F, H/2]`` and ``w2_col_s`` ``[F, H/32]`` those of
    ``flydsl_quant_mxfp4_h16_col(w2)``. Returns ``(grad_x, grad_w1, grad_b1, grad_w2)`` as the plain op does."""
    return _mlp_fp6_a6w4_bwd_planes(
        grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s
    )


@mlp_fp6_a6w4_planes_bwd_impl.register_fake
def _mlp_fp6_a6w4_planes_bwd_impl_fake(
    grad_out: torch.Tensor,
    preact: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w2_col: torch.Tensor,
    w2_col_s: torch.Tensor,
):
    _check_bwd_planes(grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s)
    m, f = preact.shape
    k, h = w1_col.shape[0], w2_col.shape[1] * 2
    return (
        grad_out.new_empty((m, k), dtype=torch.bfloat16),
        grad_out.new_empty((f, k), dtype=torch.bfloat16),
        grad_out.new_empty((f,), dtype=torch.bfloat16),
        grad_out.new_empty((h, f), dtype=torch.bfloat16),
    )
