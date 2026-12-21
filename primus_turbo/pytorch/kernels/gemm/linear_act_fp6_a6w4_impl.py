###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 branch of ``linear_act_fp6``: one linear ``x @ w.T + bias`` whose last output columns are an activation the op does
not apply (a ``PendingActivation``), on MXFP6 (E2M3) activations x MXFP4 (E2M1) weights, MXFP4 backward.

``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)`` names the
recipe and ``linear_act_fp6`` runs it on the two custom ops below; nothing else calls them. ``w`` is the linear's ONE weight
``[N, K]`` (an attention block's QKV rows and an MLP's input rows, say, held as one parameter: a transformer single block's
``linear1``); the output ``[M, N]`` is the head ``[:, :N - F]`` and the pre-activation ``[:, N - F:]`` of the activation the
consumer packs. Every operand is rotated with the block-diagonal 16-point Hadamard along its contraction axis (as in
``gemm_fp6_a6w4_impl``, whose packers, GEMMs and operand rules this module shares)::

    fwd  w   : wq, sb                   = pack(w)                       the weight's pack (below)
         x   : aq, sa, x_col, x_col_s   = pack(x)                       the activation dual: row pack + wgrad col pack
         out : out [M, N]               = bf16(bf16(x @ w.T) + bias)    ONE GEMM over all N, the bias in its epilogue
    bwd  both sources, one pack:
               g_row, g_col, grad_b     = pack4([grad_head | gelu_tanh'(pre) * grad_act]) and its column sums
               grad_x                   = gemm_fp4(g_row, pack4(w^T))   ONE dgrad over all N (contract N)
               grad_w [N, K]            = gemm_fp4(g_col, x_col)        ONE wgrad, contract M

This is the kernel sequence of a transformer single block's fused first linear (one activation pack, one GEMM, then in the
backward the dGELU applied inside the two-source gradient pack, one dgrad over the whole width): ``fp6_halves`` on the A6W4
kernel set (``fp6_a6w4_kernel_set``, which holds every kernel call), the producer half with its activation pending and
``produce_bwd_two_source``. The activation itself is made by the consumer's pack (``mlp_proj_fp6_a6w4_act_fwd_impl``); here
only the pre-activation, the biased bf16 GEMM output, is written, and the dGELU pack differentiates it.

Operands: ``x [M, K]`` bf16 and contiguous, the weight ``[N, K]`` bf16 and contiguous, ``bias [N]`` bf16 or ``None``, on one CUDA
device; M a multiple of 256, N and F of 256, K of 1024. The weight is packed inside the op on every call and the backward packs
its column direction again, as ``gemm_fp6`` does under this recipe; the backward saves the weight itself (the caller's tensor, no
copy) and the output ``[M, N]``.

A pre-quantized weight (``gemm_fp6_a6w4_prequant_impl.MXFP6A6W4PrequantizedWeight``: the packs of an FSDP2 gather or of the planes of a
flat bucket, no bf16 copy) is served by two more ops, ``linear_act_fp6_a6w4_planes_{fwd,bwd}_impl``: the weight's dispatch routes
``linear_act_fp6_a6w4_{fwd,bwd}_impl`` to them with its packs as plain uint8 tensors (``wq [N, K/2]`` and ``sb [N*K/32]`` for the
forward, ``w_col [K, N/2]`` and ``w_col_s [K, N/32]`` for the backward), so a compiled graph holds ops that have fakes. Both bodies run the
same composition as the plain ones on the same kernel set with the weight's ``WeightOperand`` built from the bytes: no weight pack launches
(the plain forward launches one, the plain backward one more), and the result is the bytes of the plain op on the bf16 weight, since the packs
are the same bytes.

The bodies are plain functions (``_linear_act_fp6_a6w4_fwd`` / ``_linear_act_fp6_a6w4_bwd`` and the ``_planes`` ones) so that CPU tests can
call them with the packers and the GEMMs stubbed; the custom ops are thin wrappers with fakes.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.pending_activation import ActKind
from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
from primus_turbo.pytorch.kernels.gemm.fp6_halves import (
    ProducerSaved,
    produce_bwd_two_source,
    produce_fwd,
)
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import ActLeg, Packed, WeightOperand
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl import (
    A6W4_K_ALIGN,
    A6W4_M_ALIGN,
    A6W4_N_ALIGN,
    a6w4_planes_shape_error,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import _packer_operand

__all__ = [
    "linear_act_fp6_a6w4_bwd_impl",
    "linear_act_fp6_a6w4_fwd_impl",
    "linear_act_fp6_a6w4_planes_bwd_impl",
    "linear_act_fp6_a6w4_planes_fwd_impl",
    "linear_act_fp6_a6w4_planes_shape_error",
    "linear_act_fp6_a6w4_shape_error",
]


def linear_act_fp6_a6w4_shape_error(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor],
    act_features: Optional[int] = None,
) -> Optional[str]:
    """Why ``x [M, K]``, the weight ``[N, K]``, ``bias [N]`` and ``act_features`` (the width of the activation, the last
    ``act_features`` of ``N``) do not fit the A6W4 op, or None. ``act_features=None`` leaves it out."""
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
    if n <= 0 or n % A6W4_N_ALIGN:
        return f"the weight's N must be a positive multiple of {A6W4_N_ALIGN}, got weight {tuple(w.shape)}"
    if m <= 0 or m % A6W4_M_ALIGN:
        return f"M must be a positive multiple of {A6W4_M_ALIGN} (the packs cover whole tiles), got M={m}"
    if k <= 0:
        return f"K must be a positive multiple of {A6W4_K_ALIGN}, got K={k}"
    if k % A6W4_K_ALIGN:
        return f"K must be a multiple of {A6W4_K_ALIGN}, got K={k}"
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != n:
            return f"bias must be [N] = [{n}], got {tuple(bias.shape)}"
        if bias.dtype != torch.bfloat16 or bias.device != x.device or not bias.is_contiguous():
            return f"bias must be a contiguous bf16 tensor on the operands' device, got {bias.dtype} on {bias.device}"
    if act_features is not None:
        if act_features <= 0 or act_features >= n:
            return f"act_features must be in (0, N) with N={n}, got {act_features}"
        if act_features % A6W4_N_ALIGN:
            return f"act_features must be a multiple of {A6W4_N_ALIGN}, got {act_features}"
    return None


def linear_act_fp6_a6w4_planes_shape_error(
    x: torch.Tensor,
    wq: torch.Tensor,
    sb: torch.Tensor,
    bias: Optional[torch.Tensor],
    act_features: Optional[int] = None,
) -> Optional[str]:
    """Why ``x [M, K]``, the forward pack of a pre-quantized ``[N, K]`` weight (``wq`` uint8 ``[N, K/2]``, ``sb`` uint8 ``[N*K/32]``: the
    two outputs of ``a6w4_quant.quant_w_a6w4``), ``bias [N]`` and ``act_features`` do not fit the A6W4 op, or None."""
    err = a6w4_planes_shape_error(x, wq, sb, bias)
    if err is not None:
        return err
    m, n = x.shape[0], wq.shape[0]
    if m % A6W4_M_ALIGN:
        return f"M must be a positive multiple of {A6W4_M_ALIGN} (the packs cover whole tiles), got M={m}"
    if n <= 0:
        return f"the weight's N must be positive, got N={n}"
    if act_features is not None:
        if act_features <= 0 or act_features >= n:
            return f"act_features must be in (0, N) with N={n}, got {act_features}"
        if act_features % A6W4_N_ALIGN:
            return f"act_features must be a multiple of {A6W4_N_ALIGN}, got {act_features}"
    return None


def _check(x, w, bias, act_features=None) -> None:
    err = linear_act_fp6_a6w4_shape_error(x, w, bias, act_features)
    if err is not None:
        raise ValueError(
            f"A6W4 linear with a pending activation (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}"
        )


def _check_planes(x, wq, sb, bias) -> None:
    err = linear_act_fp6_a6w4_planes_shape_error(x, wq, sb, bias)
    if err is not None:
        raise ValueError(
            "A6W4 linear with a pending activation on a pre-quantized weight (Float6QuantConfig fprop_weight_format=E2M1_X2): "
            f"{err}"
        )


def _unsaved(like: torch.Tensor):
    """What ``linear_act_fp6_a6w4_fwd_impl`` returns after ``out`` when the backward is not wanted: two empty tensors (each its
    own: a custom op may not return one tensor twice)."""
    return tuple(like.new_empty((0,), dtype=torch.uint8) for _ in range(2))


def _linear_act_fp6_a6w4_fwd(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], want_grad: bool):
    """Body of ``linear_act_fp6_a6w4_fwd_impl``. ``want_grad=False`` skips x's column pack and returns empty tensors in its place."""
    _check(x, w, bias)
    ks = A6W4KernelSet()
    # this recipe's launch order: the weight, then x (the halves take packed operands and fix no order); the weight's
    # backward operand is packed in the backward, from the caller's own tensor, so the op returns nothing for it
    w_op = ks.pack_weight(w, want_bwd=False)
    return _fwd_on_packed_weight(ks, x, w_op, bias, w.shape[0], want_grad)


def _linear_act_fp6_a6w4_fwd_planes(
    x: torch.Tensor, wq: torch.Tensor, sb: torch.Tensor, bias: Optional[torch.Tensor], want_grad: bool
):
    """Body of ``linear_act_fp6_a6w4_planes_fwd_impl``: ``_linear_act_fp6_a6w4_fwd`` on the weight's forward pack (nothing packs the
    weight)."""
    _check_planes(x, wq, sb, bias)
    return _fwd_on_packed_weight(
        A6W4KernelSet(), x, WeightOperand(Packed(wq, sb), None), bias, wq.shape[0], want_grad
    )


def _fwd_on_packed_weight(
    ks: A6W4KernelSet,
    x: torch.Tensor,
    w_op: WeightOperand,
    bias: Optional[torch.Tensor],
    n: int,
    want_grad: bool,
):
    """The forward from the weight's forward operand: what the plain body does after it has packed the weight, and all a
    pre-quantized weight's body does."""
    (x_op,) = ks.pack_act((ActLeg(x, ActKind.NONE, None),), joined=False, want_col=want_grad)
    # no activation asked of the GEMM: its output is the head and the pre-activation, the bias in its epilogue
    leg, produced = produce_fwd(
        ks,
        x_op,
        w_op,
        bias,
        act=ActKind.NONE,
        alone=False,
        n=n,
        k=x.shape[1],
        want_grad=want_grad,
    )
    if produced is None:
        return leg.t, *_unsaved(x)
    return leg.t, *ks.saved(produced.x_col)


def _check_bwd(grad_head, grad_act, out, x_col, x_col_s, w, act_features: int) -> None:
    """Raise ``ValueError`` unless ``grad_head [M, N - F]``, ``grad_act [M, F]``, the saved ``out [M, N]`` and column pack of x,
    and the weight ``[N, K]`` fit one forward."""
    if any(t.ndim != 2 for t in (grad_head, grad_act, out, x_col, x_col_s, w)):
        raise ValueError("A6W4 linear backward: every operand must be 2D")
    if any(t.dtype != torch.bfloat16 for t in (grad_head, grad_act, out, w)):
        raise ValueError(
            "A6W4 linear backward: the gradients, the saved output and the weight must be bf16, got "
            f"{[t.dtype for t in (grad_head, grad_act, out, w)]}"
        )
    _check_bwd_packs_and_shapes(grad_head, grad_act, out, x_col, x_col_s, tuple(w.shape), act_features, (w,))


def _check_bwd_packs_and_shapes(
    grad_head, grad_act, out, x_col, x_col_s, w_shape, act_features: int, contiguous
) -> None:
    """The checks ``_check_bwd`` and the pre-quantized weight's ``_check_bwd_planes`` share: the saved bytes, the shapes of one
    forward and the tile rules, for a weight of ``w_shape`` ``[N, K]``; ``contiguous`` are the weight operands that must be
    contiguous. No gradient's strides are read here (see ``_linear_act_fp6_a6w4_bwd``)."""
    if any(t.dtype != torch.uint8 for t in (x_col, x_col_s)):
        raise ValueError("A6W4 linear backward: the saved pack is the forward's uint8 bytes")
    if any(t.dtype != torch.bfloat16 for t in (grad_head, grad_act, out)):
        raise ValueError(
            "A6W4 linear backward: the gradients and the saved output must be bf16, got "
            f"{[t.dtype for t in (grad_head, grad_act, out)]}"
        )
    if not all(t.is_contiguous() for t in (out, x_col, x_col_s, *contiguous)):
        raise ValueError(
            "A6W4 linear backward: the saved output, the saved pack and the weight must be contiguous"
        )
    m, n = out.shape
    k = w_shape[1]
    f = act_features
    if w_shape[0] != n:
        raise ValueError(
            f"A6W4 linear backward: the weight {tuple(w_shape)} is not the [N, K] of the saved output {tuple(out.shape)}"
        )
    if tuple(grad_head.shape) != (m, n - f) or tuple(grad_act.shape) != (m, f):
        raise ValueError(
            f"A6W4 linear backward: grad_head is {tuple(grad_head.shape)} and grad_act {tuple(grad_act.shape)}, which are not "
            f"the [M, N - F] and [M, F] of the saved output {tuple(out.shape)} with act_features={f}"
        )
    if m <= 0:
        raise ValueError(
            f"A6W4 linear backward: M must be a positive multiple of {A6W4_M_ALIGN} (the packs cover whole tiles), got M={m}"
        )
    if k <= 0:
        raise ValueError(f"A6W4 linear backward: K must be a positive multiple of {A6W4_K_ALIGN}, got K={k}")
    if m % A6W4_M_ALIGN or n % A6W4_N_ALIGN or f % A6W4_N_ALIGN or k % A6W4_K_ALIGN or f <= 0 or f >= n:
        raise ValueError(
            f"A6W4 linear backward: M must be a multiple of {A6W4_M_ALIGN}, N and F = act_features of {A6W4_N_ALIGN} and K of "
            f"{A6W4_K_ALIGN} (0 < F < N), got M={m} N={n} F={f} K={k}"
        )
    for name, t, shape in (("x_col", x_col, (k, m // 2)), ("x_col_s", x_col_s, (k, m // 32))):
        if tuple(t.shape) != shape:
            raise ValueError(
                f"A6W4 linear backward: {name} must be {shape} for M={m} K={k}, got {tuple(t.shape)}"
            )


def _check_bwd_planes(grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s, act_features: int) -> None:
    """Raise ``ValueError`` unless ``grad_head [M, N - F]``, ``grad_act [M, F]``, the saved ``out [M, N]`` and column pack of x, and the
    dgrad pack of a pre-quantized ``[N, K]`` weight (``w_col`` uint8 ``[K, N/2]``, ``w_col_s`` uint8 ``[K, N/32]``) fit one forward."""
    if any(t.ndim != 2 for t in (grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s)):
        raise ValueError("A6W4 linear backward: every operand must be 2D")
    if any(t.dtype != torch.uint8 for t in (w_col, w_col_s)):
        raise ValueError("A6W4 linear backward: the weight's dgrad pack is uint8 bytes")
    k, n = w_col.shape[0], w_col.shape[1] * 2
    if tuple(w_col_s.shape) != (k, n // 32):
        raise ValueError(
            f"A6W4 linear backward: the weight's dgrad pack must be w_col [K, N/2] and w_col_s [K, N/32], got {tuple(w_col.shape)} "
            f"and {tuple(w_col_s.shape)}"
        )
    _check_bwd_packs_and_shapes(
        grad_head, grad_act, out, x_col, x_col_s, (n, k), act_features, (w_col, w_col_s)
    )


def _linear_act_fp6_a6w4_bwd(
    grad_head: torch.Tensor,
    grad_act: torch.Tensor,
    out: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    w: torch.Tensor,
    act_features: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Body of ``linear_act_fp6_a6w4_bwd_impl``; returns ``(grad_x, grad_w, grad_bias)``. The pack reads each gradient in place at its
    row stride; one it cannot read so (a column stride other than 1, an odd row stride or base) is copied here, inside the op: the
    address is not readable on a traced tensor, and the caller (the autograd backward) must not look at a gradient's strides itself:
    torch.compile would then copy every gradient (``Function.backward``) and the op's own checks read none."""
    _check_bwd(grad_head, grad_act, out, x_col, x_col_s, w, act_features)
    grad_head, grad_act = _packer_operand(grad_head), _packer_operand(grad_act)
    return _bwd_on_saved_weight(grad_head, grad_act, out, x_col, x_col_s, (w,), act_features)


def _linear_act_fp6_a6w4_bwd_planes(
    grad_head: torch.Tensor,
    grad_act: torch.Tensor,
    out: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    act_features: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Body of ``linear_act_fp6_a6w4_planes_bwd_impl``: ``_linear_act_fp6_a6w4_bwd`` with the weight's dgrad pack as it arrived (nothing
    packs the weight); returns ``(grad_x, grad_w, grad_bias)``. Like the plain body it reads no gradient's strides (``_packer_operand``)."""
    _check_bwd_planes(grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s, act_features)
    grad_head, grad_act = _packer_operand(grad_head), _packer_operand(grad_act)
    return _bwd_on_saved_weight(grad_head, grad_act, out, x_col, x_col_s, (w_col, w_col_s), act_features)


def _bwd_on_saved_weight(grad_head, grad_act, out, x_col, x_col_s, w_saved, act_features: int):
    """The backward from what ``save_weight`` returns for the weight (the weight itself, or the two bytes tensors of a
    pre-quantized weight's dgrad pack)."""
    ks = A6W4KernelSet()
    saved = ProducerSaved(out, None, ks.restore((x_col, x_col_s)))
    # [grad_head | gelu_tanh'(pre) * grad_act] packed in one launch from the saved biased pre-activation (the last
    # act_features columns of out, read in place), then one dgrad over the weight's column pack and one wgrad
    return produce_bwd_two_source(
        ks,
        grad_head,
        grad_act,
        saved,
        w_saved,
        act=ActKind.GELU_TANH,
        act_features=act_features,
    )


@torch.library.custom_op("primus_turbo::linear_act_fp6_a6w4_fwd_impl", mutates_args=(), device_types="cuda")
def linear_act_fp6_a6w4_fwd_impl(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], want_grad: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``out [M, N] = x @ w.T + bias`` in the A6W4 recipe (all bf16; module docstring): one GEMM over the weight, the bias in
    its epilogue. ``w`` may be a pre-quantized weight (``MXFP6A6W4PrequantizedWeight``): its dispatch runs the same composition on
    its packs (``linear_act_fp6_a6w4_planes_fwd_impl``).

    Returns ``(out, x_col, x_col_s)``: the output, then what the backward reads of x, its MXFP4 col pack as bytes (``[K, M/2]``,
    ``[K, M/32]``). With ``want_grad=False`` those two are empty."""
    return _linear_act_fp6_a6w4_fwd(x, w, bias, want_grad)


@linear_act_fp6_a6w4_fwd_impl.register_fake
def _linear_act_fp6_a6w4_fwd_impl_fake(x, w, bias, want_grad):
    _check(x, w, bias)
    m, k = x.shape
    out = x.new_empty((m, w.shape[0]))
    if not want_grad:
        return out, *_unsaved(x)
    return (
        out,
        x.new_empty((k, m // 2), dtype=torch.uint8),
        x.new_empty((k, m // 32), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::linear_act_fp6_a6w4_bwd_impl", mutates_args=(), device_types="cuda")
def linear_act_fp6_a6w4_bwd_impl(
    grad_head: torch.Tensor,
    grad_act: torch.Tensor,
    out: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    w: torch.Tensor,
    act_features: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of ``linear_act_fp6_a6w4_fwd_impl`` from ``grad_head [M, N - F]`` and ``grad_act [M, F]`` (bf16, any strides: a
    gradient with unit column stride is read in place at its row stride, as the consumer's input gradient and an attention's q/k/v
    gradient are; any other is copied here), the saved ``out [M, N]``, the column pack of x and the
    weight. ``act_features`` is F, the width of the activation (the last F columns of ``out``). Returns ``(grad_x [M, K],
    grad_w [N, K], grad_bias [N])`` in bf16: ``grad_bias`` the column sum of ``[grad_head | gelu_tanh'(pre) * grad_act]``,
    finished by the pack with f32 atomics (not deterministic run to run: a few elements differ in the last bf16 place). All
    three are computed whatever the caller needs. ``w`` may be a pre-quantized weight (as for the forward)."""
    return _linear_act_fp6_a6w4_bwd(grad_head, grad_act, out, x_col, x_col_s, w, act_features)


@linear_act_fp6_a6w4_bwd_impl.register_fake
def _linear_act_fp6_a6w4_bwd_impl_fake(grad_head, grad_act, out, x_col, x_col_s, w, act_features):
    _check_bwd(grad_head, grad_act, out, x_col, x_col_s, w, act_features)
    m, n = out.shape
    k = w.shape[1]
    bf16 = torch.bfloat16
    return (
        out.new_empty((m, k), dtype=bf16),
        out.new_empty((n, k), dtype=bf16),
        out.new_empty((n,), dtype=bf16),
    )


@torch.library.custom_op(
    "primus_turbo::linear_act_fp6_a6w4_planes_fwd_impl", mutates_args=(), device_types="cuda"
)
def linear_act_fp6_a6w4_planes_fwd_impl(
    x: torch.Tensor, wq: torch.Tensor, sb: torch.Tensor, bias: Optional[torch.Tensor], want_grad: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``linear_act_fp6_a6w4_fwd_impl`` for a pre-quantized weight: ``wq`` (uint8 ``[N, K/2]``) and ``sb`` (uint8 ``[N*K/32]``) are the bytes of
    ``a6w4_quant.quant_w_a6w4(w)``, typically views of the gathered planes of a pre-quantized weight (``gemm_fp6_a6w4_prequant_impl``).
    Same outputs as the plain op."""
    return _linear_act_fp6_a6w4_fwd_planes(x, wq, sb, bias, want_grad)


@linear_act_fp6_a6w4_planes_fwd_impl.register_fake
def _linear_act_fp6_a6w4_planes_fwd_impl_fake(x, wq, sb, bias, want_grad):
    _check_planes(x, wq, sb, bias)
    m, k = x.shape
    out = x.new_empty((m, wq.shape[0]))
    if not want_grad:
        return out, *_unsaved(x)
    return (
        out,
        x.new_empty((k, m // 2), dtype=torch.uint8),
        x.new_empty((k, m // 32), dtype=torch.uint8),
    )


@torch.library.custom_op(
    "primus_turbo::linear_act_fp6_a6w4_planes_bwd_impl", mutates_args=(), device_types="cuda"
)
def linear_act_fp6_a6w4_planes_bwd_impl(
    grad_head: torch.Tensor,
    grad_act: torch.Tensor,
    out: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    w_col: torch.Tensor,
    w_col_s: torch.Tensor,
    act_features: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``linear_act_fp6_a6w4_bwd_impl`` for a pre-quantized weight: ``w_col`` (uint8 ``[K, N/2]``) and ``w_col_s`` (``[K, N/32]``) are the bytes
    of ``flydsl_quant_mxfp4_h16_col(w)``. Returns ``(grad_x, grad_w, grad_bias)`` as the plain op does."""
    return _linear_act_fp6_a6w4_bwd_planes(
        grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s, act_features
    )


@linear_act_fp6_a6w4_planes_bwd_impl.register_fake
def _linear_act_fp6_a6w4_planes_bwd_impl_fake(
    grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s, act_features
):
    _check_bwd_planes(grad_head, grad_act, out, x_col, x_col_s, w_col, w_col_s, act_features)
    m, n = out.shape
    k = w_col.shape[0]
    bf16 = torch.bfloat16
    return (
        out.new_empty((m, k), dtype=bf16),
        out.new_empty((n, k), dtype=bf16),
        out.new_empty((n,), dtype=bf16),
    )
