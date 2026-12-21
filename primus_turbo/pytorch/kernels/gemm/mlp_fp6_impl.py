###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 dense MLP, ``fc2(gelu_tanh(fc1(x) + b1))``: the custom ops behind ``mlp_fp6``.

The composition is built from the MXFP6 packers and the A6W6 GEMM entry that ``gemm_fp6`` runs, with the bias and the
tanh GELU of the activation folded into the packer that writes fc2's operand::

    fwd  fc1 :  y1                          = gemm(x_row, w1_row)            contract K   (no bias)
         act :  act_row, act_col            = pack(gelu_tanh(y1 + b1))       BIAS_GELU prologue
         fc2 :  out                         = gemm(act_row, w2_row)          contract F
    bwd  fc2 :  grad_act                    = gemm(g_row, w2_col)            contract H
                grad_w2                     = gemm(g_col, act_col)           contract M
         act :  g1_row, g1_col, b1_col_sum  = pack(gelu_tanh'(y1 + b1) * grad_act)   BIAS_GELU_BACKWARD prologue
         fc1 :  grad_x                      = gemm(g1_row, w1_col)           contract F
                grad_w1                     = gemm(g1_col, x_col)            contract M

The activation ``gelu_tanh(y1 + b1)`` and fc1's output gradient ``gelu_tanh'(y1 + b1) * grad_act`` are never written
to HBM: the fused packer (``quantize_mxfp6_fused_dual``) reads ``y1`` (and the gradient) and writes the packed
operands directly, and in the backward also fc1's bias gradient as column-sum partials. ``y1`` is the one bf16
tensor saved, as the unfused MLP saves it for the activation's backward.

Each GEMM runs in the layout its plan gives it (``mxfp6_linear_plan`` for fc1 and for fc2, made by the caller), so the
packers write every operand in the layout its GEMM reads. Because the plan is the caller's, any layout it names
(the tilescale one, or a forward in another format) reaches the packers and GEMMs through the layout strings alone.
The two ops take each linear's plan as one string, ``"fwd,dgrad,wgrad"``, because a custom op cannot take a list of
strings.

The weight gradients (fc1's and fc2's) and fc1's bias gradient can go into caller-owned buffers instead of being
returned: the gradient buffers a framework accumulates into, e.g. Megatron's ``main_grad``. The backward op
mutates nothing. For a weight whose gradient goes to a buffer (``w1_to_main_grad`` / ``w2_to_main_grad``) it skips the
wgrad GEMM and returns the packs that GEMM reads; ``mxfp6_wgrad_into_`` (a generic op: it takes
any weight's two packs; ``gemm_fp6``, ``mlp_fp6`` and ``mlp_proj_fp6`` call it) then runs it into the buffer, and
``mlp_fp6_bgrad_into_`` writes the bias gradient the backward op returns. Each buffer is stored with beta = 0
(``overwrite``, reported to ``core.grad_ownership``; the buffer's previous contents are replaced) or added into
(beta = 1, ``add_`` of the gradient, which the A6W6 GEMM has no epilogue for). ``overwrite=None`` lets the body
decide, at runtime, from the buffer (``can_store``). Each of those two ops mutates one buffer, and that is
deliberate: Megatron's ``main_grad``s are views of one gradient buffer, and ``torch.compile`` reinplaces only one
mutated argument per storage in an op, cloning the storage of the others up to the end of the view; with an op per
buffer nothing is cloned and the ownership record is at the buffer's own address. A fused first linear
(``linear_act_fp6``) writes ONE ``[N, K]`` gradient: its weight is one parameter, whose ``main_grad`` is that ``[N, K]`` view, so
the same one-buffer op serves it (an op that wrote several buffers while declaring only one mutated would leave a compiled
graph free to read the others stale).

The bodies are plain functions (``_mlp_fp6_fwd`` / ``_mlp_fp6_bwd``) so that they are testable off-GPU with the
packers and the GEMM stubbed; the custom ops are thin wrappers with fakes.

The bodies are the dense-MLP composition of ``fp6_halves`` (``compose_mlp_fwd`` / ``compose_mlp_bwd``: fc1 as the producer,
its GELU pending, and fc2 as the consumer) run on the A6W6 kernel set (``fp6_a6w6_kernel_set``, one set per linear, which
holds every packer and GEMM call). What stays here is what belongs to the op: the order the operands are packed in (x, then both
weights), the layout strings, the flat tuple of tensors the forward returns for the backward and the backward's hand-back
of the output-gradient packs for ``mxfp6_wgrad_into_``, the two custom ops with their fakes, and the ``main_grad`` writers.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import MXFP6_TILE_SIZE
from primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set import (
    A6W6KernelSet,
    _roles,
    can_store,
    record_overwrite,
)
from primus_turbo.pytorch.kernels.gemm.fp6_halves import (
    ConsumerSaved,
    MlpSaved,
    ProducerSaved,
    compose_mlp_bwd,
    compose_mlp_fwd,
)
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import ActKind, ActLeg, Packed
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import MXFP6_GEMM_LAYOUTS, Mxfp6Plan
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import mxfp6_pack_sizes

__all__ = [
    "join_mlp_fp6_layouts",
    "mlp_fp6_bgrad_into_",
    "mlp_fp6_bwd_impl",
    "mlp_fp6_fwd_impl",
    "mlp_fp6_shape_error",
    "mxfp6_wgrad_into_",
]

_SEP = ","


def join_mlp_fp6_layouts(plan: Mxfp6Plan) -> str:
    """One linear's plan as the string the ops take: ``"fwd,dgrad,wgrad"`` (its three GEMM layouts)."""
    return _SEP.join((plan.fwd, plan.dgrad, plan.wgrad))


def mlp_fp6_shape_error(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> Optional[str]:
    """Why ``x [M, K]``, ``w1 [F, K]`` and ``w2 [H, F]`` do not fit the op, or None: 2-D operands that chain, and
    M, K, F and H multiples of 256 (each is an output dimension of one of the six GEMMs)."""
    if x.ndim != 2 or w1.ndim != 2 or w2.ndim != 2:
        return f"expected 2D x [M, K], w1 [F, K] and w2 [H, F], got {x.ndim}D, {w1.ndim}D and {w2.ndim}D"
    if w1.shape[1] != x.shape[1]:
        return f"K mismatch: x is {tuple(x.shape)} and w1 is {tuple(w1.shape)} (expected [F, K])"
    if w2.shape[1] != w1.shape[0]:
        return f"F mismatch: w1 is {tuple(w1.shape)} and w2 is {tuple(w2.shape)} (expected [H, F])"
    dims = (("M", x.shape[0]), ("K", x.shape[1]), ("F", w1.shape[0]), ("H", w2.shape[0]))
    misaligned = {name: dim for name, dim in dims if dim % MXFP6_TILE_SIZE}
    if misaligned:
        return (
            f"M, K, F and H must be multiples of {MXFP6_TILE_SIZE} (each is an output dimension of one of the "
            f"fc1 / fc2 GEMMs), got " + ", ".join(f"{name}={dim}" for name, dim in misaligned.items())
        )
    return None


def _empty(like: torch.Tensor, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    return like.new_empty((0,), dtype=dtype)


def _unsaved(like: torch.Tensor):
    """What ``mlp_fp6_fwd_impl`` returns after ``out`` when the backward is not wanted: nine empty tensors (each its
    own: a custom op may not return one tensor twice)."""
    return (
        like.new_empty((0,), dtype=torch.bfloat16),
        *(like.new_empty((0,), dtype=torch.uint8) for _ in range(8)),
    )


def _mlp_fp6_fwd(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2: torch.Tensor,
    fc1_layouts: str,
    fc2_layouts: str,
    want_grad: bool,
    default_backend: Optional[int],
):
    """Body of ``mlp_fp6_fwd_impl``. ``want_grad=False`` skips the column packs of x and the weights (only the
    backward reads them) and returns empty tensors in place of the saved ones; the activation's fused packer has no
    row-only mode, so it still packs both directions."""
    m, k = x.shape
    f, h = w1.shape[0], w2.shape[0]
    ks1 = A6W6KernelSet(fc1_layouts, m=m, n=f, k=k, default_backend=default_backend)
    ks2 = A6W6KernelSet(fc2_layouts, m=m, n=h, k=f, default_backend=default_backend)
    # This recipe's launch order: x, then both weights (the halves take packed operands and fix no order). A weight's column
    # pack comes out of the same launch as its row pack and is what the backward is handed (``save_weight``).
    (x_op,) = ks1.pack_act((ActLeg(x, ActKind.NONE, None),), joined=False, want_col=want_grad)
    w1_op = ks1.pack_weight(w1, want_bwd=want_grad)
    w2_op = ks2.pack_weight(w2, want_bwd=want_grad)
    out, saved = compose_mlp_fwd(
        ks1, x_op, w1_op, w2_op, b1, k=k, f=f, h=h, want_grad=want_grad, consumer_ks=ks2
    )
    if saved is None:
        return out, *_unsaved(x)
    return (
        out,
        saved.producer.pre,
        *ks1.saved(saved.producer.x_col),
        *ks2.saved(saved.consumer.a_col),
        *ks1.save_weight(w1, w1_op),
        *ks2.save_weight(w2, w2_op),
    )


def _check_wgrad_into(
    a: torch.Tensor,
    b: torch.Tensor,
    main_grad: torch.Tensor,
    n: int,
    k: int,
    layout: str,
) -> None:
    """The checks of ``mxfp6_wgrad_into_`` that its fake makes as well (metadata only, no address: ``data_ptr()`` is
    not readable on a traced tensor): the layout is one the MXFP6 GEMMs know, ``main_grad`` is a floating-point
    ``[N, K]`` buffer on the operands' device. The blobs are checked by the GEMM."""
    if layout not in MXFP6_GEMM_LAYOUTS:
        raise ValueError(
            f"mxfp6_wgrad_into_: layout must be one of {sorted(MXFP6_GEMM_LAYOUTS)}, got {layout!r}."
        )
    if main_grad.ndim != 2 or tuple(main_grad.shape) != (n, k):
        raise ValueError(
            f"mxfp6_wgrad_into_: main_grad must be a [{n}, {k}] buffer, got {tuple(main_grad.shape)}."
        )
    if not main_grad.is_floating_point():
        raise TypeError(
            f"mxfp6_wgrad_into_: main_grad must be a floating-point buffer, got {main_grad.dtype}."
        )
    if a.device != b.device or main_grad.device != a.device:
        raise ValueError(
            f"mxfp6_wgrad_into_: the operands and main_grad must share one device, got {a.device}, {b.device} "
            f"and {main_grad.device}."
        )


def _wgrad_into(
    g_col: torch.Tensor,
    g_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    n: int,
    k: int,
    m: int,
    layout: str,
    default_backend: Optional[int],
    main_grad: torch.Tensor,
    overwrite: Optional[bool],
) -> None:
    """Body of ``mxfp6_wgrad_into_``: ``main_grad [N, K]`` from the two packs contracting M, stored with beta = 0
    (``overwrite``; ``None``: when ``can_store`` says it can) or added into it. The first pack is the GEMM's A (``N``
    rows), the second its B (``K`` rows): a weight gradient ``g^T @ a`` is (``g_col``, ``a_col``), and the gradient of
    a ``[K, N]``-stored weight ``a^T @ g`` the other way round with ``n`` and ``k`` swapped. The GEMM is the A6W6 kernel
    set's ``wgrad(into=)``; only the wgrad layout is read, so the set is made with it for all three."""
    _check_wgrad_into(g_col, a_col, main_grad, n, k, layout)
    ks = A6W6KernelSet(_SEP.join((layout,) * 3), m=m, n=n, k=k, default_backend=default_backend)
    ks.wgrad(Packed(g_col, g_col_s), Packed(a_col, a_col_s), into=main_grad, overwrite=overwrite)


def _bgrad_into(grad_b1: torch.Tensor, main_grad: torch.Tensor, overwrite: Optional[bool]) -> None:
    """Body of ``mlp_fp6_bgrad_into_``: fc1's bias gradient copied into ``main_grad`` (and reported as overwritten) or
    added into it. ``overwrite=None``: a store when ``can_store`` says the buffer allows it."""
    if overwrite is None:
        overwrite = can_store(main_grad, "aiter")
    if overwrite:
        main_grad.copy_(grad_b1.to(main_grad.dtype))
        record_overwrite(main_grad)
    else:
        main_grad.add_(grad_b1)


def _mlp_fp6_bwd(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w2_col: torch.Tensor,
    w2_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    fc2_layouts: str,
    k: int,
    want_b1_grad: bool,
    default_backend: Optional[int] = None,
    w1_to_main_grad: bool = False,
    w2_to_main_grad: bool = False,
    triton_colsum: bool = False,
):
    """Body of ``mlp_fp6_bwd_impl``; returns ``(grad_x, grad_w1, grad_b1, grad_w2, g1_col, g1_col_s, g2_col,
    g2_col_s)``: a weight gradient whose ``*_to_main_grad`` is set is empty and the packs its wgrad GEMM reads
    (``g1_*`` for w1, ``g2_*`` for w2) come back in its place; the packs of a weight that is not are empty."""
    m, f = y1.shape
    h = grad_out.shape[1]
    out_dtype = torch.bfloat16
    ks1 = A6W6KernelSet(
        fc1_layouts, m=m, n=f, k=k, default_backend=default_backend, triton_colsum=triton_colsum
    )
    ks2 = A6W6KernelSet(fc2_layouts, m=m, n=h, k=f, default_backend=default_backend)
    # y1 is bias-free: the pack of the GELU derivative adds b1 (the producer's ``pre_bias``) before differentiating
    saved = MlpSaved(
        ProducerSaved(y1, b1, ks1.restore((x_col, x_col_s))), ConsumerSaved(ks2.restore((a_col, a_col_s)))
    )
    grad_x, grad_w1, grad_b1, grad_w2 = compose_mlp_bwd(
        ks1,
        grad_out,
        saved,
        (w1_col, w1_col_s),
        (w2_col, w2_col_s),
        consumer_ks=ks2,
        want_bias_grad=want_b1_grad,
        defer_wgrad=(w1_to_main_grad, w2_to_main_grad),
    )

    def returned(grad, to_main_grad):
        """The weight gradient and no packs, or (to a buffer) no gradient and the packs."""
        if to_main_grad:
            return _empty(grad_out, out_dtype), grad.q, grad.s
        return grad, _empty(grad_out), _empty(grad_out)

    grad_w2, g2_col, g2_col_s = returned(grad_w2, w2_to_main_grad)
    grad_w1, g1_col, g1_col_s = returned(grad_w1, w1_to_main_grad)
    grad_b1 = grad_b1 if want_b1_grad else _empty(grad_out, out_dtype)
    return grad_x, grad_w1, grad_b1, grad_w2, g1_col, g1_col_s, g2_col, g2_col_s


@torch.library.custom_op("primus_turbo::mlp_fp6_fwd_impl", mutates_args=(), device_types="cuda")
def mlp_fp6_fwd_impl(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2: torch.Tensor,
    fc1_layouts: str,
    fc2_layouts: str,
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
    torch.Tensor,
    torch.Tensor,
]:
    """``out [M, H] = gelu_tanh(x @ w1.T + b1) @ w2.T`` on MXFP6 operands (``x [M, K]``, ``w1 [F, K]``,
    ``b1 [F]``, ``w2 [H, F]``, all bf16), with the activation never written to HBM.

    Returns ``(out, y1, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s)``: the output, then what
    the backward reads: ``y1 [M, F]`` (fc1's output without the bias) and the column packs of x, the activation and
    both weights. With ``want_grad=False`` those are empty. ``fc1_layouts`` / ``fc2_layouts``: each linear's
    ``"fwd,dgrad,wgrad"`` GEMM layouts (``join_mlp_fp6_layouts``); ``default_backend``: as for ``gemm_fp6_impl``."""
    return _mlp_fp6_fwd(x, w1, b1, w2, fc1_layouts, fc2_layouts, want_grad, default_backend)


@mlp_fp6_fwd_impl.register_fake
def _mlp_fp6_fwd_impl_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2: torch.Tensor,
    fc1_layouts: str,
    fc2_layouts: str,
    want_grad: bool,
    default_backend: Optional[int] = None,
):
    # Arithmetic only: sizes of the blobs, as the packers' fakes give them.
    m, k = x.shape
    f, h = w1.shape[0], w2.shape[0]
    r1, r2 = _roles(fc1_layouts), _roles(fc2_layouts)

    def blobs(rows: int, contraction: int, layout: str):
        packed, scale = mxfp6_pack_sizes(rows, contraction, layout)
        return x.new_empty((packed,), dtype=torch.uint8), x.new_empty((scale,), dtype=torch.uint8)

    out = x.new_empty((m, h))
    if not want_grad:
        return out, *_unsaved(x)
    return (
        out,
        x.new_empty((m, f)),
        *blobs(k, m, r1.a_m),  # x, contracting M
        *blobs(f, m, r2.a_m),  # the activation, contracting M
        *blobs(k, f, r1.b_n),  # w1 [F, K], contracting F
        *blobs(f, h, r2.b_n),  # w2 [H, F], contracting H
    )


@torch.library.custom_op("primus_turbo::mlp_fp6_bwd_impl", mutates_args=(), device_types="cuda")
def mlp_fp6_bwd_impl(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w2_col: torch.Tensor,
    w2_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    fc2_layouts: str,
    k: int,
    want_b1_grad: bool,
    default_backend: Optional[int] = None,
    w1_to_main_grad: bool = False,
    w2_to_main_grad: bool = False,
    triton_colsum: bool = False,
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
    """Backward of ``mlp_fp6_fwd_impl`` from ``grad_out [M, H]`` (bf16, contiguous) and what the forward saved.
    Returns ``(grad_x [M, K], grad_w1 [F, K], grad_b1 [F], grad_w2 [H, F], g1_col, g1_col_s, g2_col, g2_col_s)``;
    ``grad_b1`` is empty unless ``want_b1_grad``, in which case it is the column sum of fc1's output gradient, from
    the fused packer's fp32 partials (a different summation order than an eager reduction); ``triton_colsum``
    finishes them with one Triton column sum instead of two eager kernels. ``k`` is the input width (the blobs carry
    no shape).

    It mutates nothing. With ``w1_to_main_grad`` (``w2_to_main_grad``) the weight's gradient is not computed: its
    return value is empty, and the packs of the output gradient that the wgrad GEMM reads (``g1_col, g1_col_s`` for
    w1, ``g2_col, g2_col_s`` for w2; ``x_col`` / ``a_col`` and their scales are what the caller saved) are returned
    for ``mxfp6_wgrad_into_``, which runs that GEMM into the weight's ``main_grad``. The packs of a weight that is
    not sent there are empty."""
    return _mlp_fp6_bwd(
        grad_out,
        y1,
        x_col,
        x_col_s,
        a_col,
        a_col_s,
        w1_col,
        w1_col_s,
        w2_col,
        w2_col_s,
        b1,
        fc1_layouts,
        fc2_layouts,
        k,
        want_b1_grad,
        default_backend,
        w1_to_main_grad,
        w2_to_main_grad,
        triton_colsum,
    )


@mlp_fp6_bwd_impl.register_fake
def _mlp_fp6_bwd_impl_fake(
    grad_out: torch.Tensor,
    y1: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    a_col: torch.Tensor,
    a_col_s: torch.Tensor,
    w1_col: torch.Tensor,
    w1_col_s: torch.Tensor,
    w2_col: torch.Tensor,
    w2_col_s: torch.Tensor,
    b1: Optional[torch.Tensor],
    fc1_layouts: str,
    fc2_layouts: str,
    k: int,
    want_b1_grad: bool,
    default_backend: Optional[int] = None,
    w1_to_main_grad: bool = False,
    w2_to_main_grad: bool = False,
    triton_colsum: bool = False,
):
    m, f = y1.shape
    h = grad_out.shape[1]
    r1, r2 = _roles(fc1_layouts), _roles(fc2_layouts)

    def packs(on: bool, rows: int, layout: str):
        if not on:
            return grad_out.new_empty((0,), dtype=torch.uint8), grad_out.new_empty((0,), dtype=torch.uint8)
        packed, scale = mxfp6_pack_sizes(rows, m, layout)
        return grad_out.new_empty((packed,), dtype=torch.uint8), grad_out.new_empty(
            (scale,), dtype=torch.uint8
        )

    # A gradient sent to a buffer is empty and its packs are returned, as in the body.
    return (
        grad_out.new_empty((m, k)),
        grad_out.new_empty((0,) if w1_to_main_grad else (f, k)),
        grad_out.new_empty((f,) if want_b1_grad else (0,)),
        grad_out.new_empty((0,) if w2_to_main_grad else (h, f)),
        *packs(w1_to_main_grad, f, r1.g_m),
        *packs(w2_to_main_grad, h, r2.g_m),
    )


@torch.library.custom_op("primus_turbo::mxfp6_wgrad_into_", mutates_args=("main_grad",), device_types="cuda")
def mxfp6_wgrad_into_(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    main_grad: torch.Tensor,
    n: int,
    k: int,
    m: int,
    layout: str,
    default_backend: Optional[int] = None,
    overwrite: Optional[bool] = False,
) -> None:
    """``main_grad[N, K] = A[N, M] @ B[K, M].T`` from the two packs contracting M (A the first operand of the weight's
    wgrad GEMM, B the second: ``mlp_fp6_bwd_impl`` / ``mlp_proj_fp6_bwd_impl`` return the output-gradient packs and
    the forward saved the activation's), written into a caller-owned gradient buffer: with ``overwrite`` stored with
    beta = 0 and reported to ``core.grad_ownership`` at ``main_grad``'s own address (what the buffer held is replaced,
    so the caller sets it only for a bf16 buffer ``gemm_fp6_out_impl`` can write -- contiguous, 16-byte aligned off
    AITER's layout -- that has no other contribution this step), otherwise added into it (``add_`` of the bf16
    gradient). ``overwrite=None`` stores when the buffer allows it (``can_store``, asked here at runtime) and adds
    otherwise. ``layout``: the wgrad GEMM's, as for ``gemm_fp6_impl``; ``default_backend``: likewise.

    It mutates this one buffer and nothing else (module docstring): a framework whose ``main_grad``s are views of one
    flat buffer calls it once per weight, so a compiler reinplaces each call without cloning the storage. The weight gradient of a
    fused first linear (``linear_act_fp6``) is ONE ``[N, K]`` buffer, the weight's ``main_grad``: it is
    written by one call, as one declared buffer, and a graph that reads a row range of it before or after the call sees what
    eager does (a buffer written by the body but not declared mutated is not ordered against such reads)."""
    _wgrad_into(a, a_scale, b, b_scale, n, k, m, layout, default_backend, main_grad, overwrite)


@mxfp6_wgrad_into_.register_fake
def _mxfp6_wgrad_into_fake(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    main_grad: torch.Tensor,
    n: int,
    k: int,
    m: int,
    layout: str,
    default_backend: Optional[int] = None,
    overwrite: Optional[bool] = False,
) -> None:
    _check_wgrad_into(a, b, main_grad, n, k, layout)
    return None


@torch.library.custom_op(
    "primus_turbo::mlp_fp6_bgrad_into_", mutates_args=("main_grad",), device_types="cuda"
)
def mlp_fp6_bgrad_into_(
    grad_b1: torch.Tensor,
    main_grad: torch.Tensor,
    overwrite: Optional[bool] = False,
) -> None:
    """fc1's bias gradient ``grad_b1 [F]`` (``mlp_fp6_bwd_impl``'s third result) written into ``main_grad [F]``: with
    ``overwrite`` copied in and reported to ``core.grad_ownership``, otherwise added into it. ``overwrite=None`` stores
    when the buffer allows it (``can_store``, asked here at runtime) and adds otherwise. It mutates this one buffer
    and nothing else (module docstring)."""
    _bgrad_into(grad_b1, main_grad, overwrite)


@mlp_fp6_bgrad_into_.register_fake
def _mlp_fp6_bgrad_into_fake(
    grad_b1: torch.Tensor,
    main_grad: torch.Tensor,
    overwrite: Optional[bool] = False,
) -> None:
    return None
