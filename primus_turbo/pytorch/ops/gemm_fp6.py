###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 (E2M3) GEMM with autograd.

Forward, dgrad and wgrad all run the A6W6 GEMM ``gemm_fp6_impl``, on the backend the MXFP6 dispatcher picks
(the native FLYDSL GEMM by default; FLYDSL_HYBRID, whose hot loop is a generated asm block, and AITER's ``gemm_a6w6`` as
the others; ``set_gemm_backend``, ``PRIMUS_TURBO_GEMM_BACKEND=fp6:...`` or ``Float6QuantConfig.default_backend`` choose,
and the hybrid joins an autotune only where one of those names it, or ``fp6:autotune`` asks for it). Each operand is
packed once per pass by the dual packer, which returns it packed along both of its axes; any operand layout is then a
matter of which of the two packs each GEMM reads:

    a: [M, K] (trans_a=False) or [K, M] (trans_a=True)
    b: [K, N] (trans_b=False) or [N, K] (trans_b=True)

    forward  out[M, N] = A @ B        contracts K
    dgrad    grad_A    = grad_out @ B.T   contracts N
    wgrad    grad_B    = A.T @ grad_out   contracts M

Forward saves only the packs backward reads (the operands contracted along M and N).

Each GEMM's operand layout is planned in forward for all three GEMMs (``mxfp6_linear_plan``, from
``Float6QuantConfig.operand_layout``), so the packers write every pack in the layout its GEMM reads and backward reads
packs already in the right layout. The plan resolves the dispatcher's backend for each GEMM first
(``GEMMFP6KernelDispatcher.resolve``: a pinned backend, autotune, ``Float6QuantConfig.default_backend``, the built-in
default FLYDSL, the warned fallback) and picks the layout from it. By default that is AITER's layout, which the native
FLYDSL and the AITER backends read. The tilescale layout, which only FLYDSL_HYBRID reads, is planned only where that
backend is the resolved one and takes the GEMM (the tilescale kernels where their table serves the shape, the A6W6
GEMM's ``kblk`` entry elsewhere): when it is selected by ``set_gemm_backend(BackendType.FLYDSL_HYBRID,
PrecisionType.FP6)`` / ``PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid`` (a pin), by
``Float6QuantConfig(default_backend=BackendType.FLYDSL_HYBRID)`` (a default that falls back through the dispatcher), or
by an MXFP6 autotune request (``fp6:autotune``); ``PRIMUS_TURBO_AUTO_TUNE=1`` alone does not opt in, and a GEMM with no
opt-in is planned in AITER's layout without resolving anything. Same codes and scales either way, and every kernel
computes the same fp32 sums, so the results do not depend on the choice. The packers tag each blob with its layout,
which every backend checks in ``can_handle``.

``Float6QuantConfig(dgrad_format=Format.E2M1_X2)`` / ``wgrad_format`` run that backward GEMM in MXFP4 (A4W4)
instead: the dual packers write its operands' directions as MXFP4 (``"fp4_a"`` / ``"fp4_b"``) next to the MXFP6
forward ones, and it runs on ``gemm_fp6_impl(layout="fp4")``. The forward is MXFP6 either way. Where the FlyDSL
MXFP4 GEMM (the reader of those directions) would tile the backward GEMM narrower than 256 x 256, the plan runs that
GEMM in MXFP6 instead, with a one-time warning (``gemm_fp6_impl._backward_precision``). An MXFP4 GEMM backend set
explicitly to anything but FLYDSL (e.g. ``fp4:hipblaslt``) cannot read those directions: ``E2M1_X2`` then raises.

``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)`` is the
A6W4 recipe instead: an MXFP6 activation by an MXFP4 weight, both on the 16-point Hadamard along K, and an MXFP4 backward.
``gemm_fp6`` runs it on its own two custom ops (``primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl``; the FlyDSL kernels
load when the first call runs, importing this module loads none of them), not on ``gemm_fp6_impl``: it takes ``a`` ``[M, K]``
and a ``[N, K]`` weight (``trans_a=False``, ``trans_b=True``) in bf16, N a multiple of 256 and K of 1024, and any M (padded to
256 inside). ``fuse_bgrad_accum_pattern`` and ``wgrad_overwrite`` are refused whether or not a weight gradient is
computed (the weight gradient is returned), and so is every other config the recipe does not support
(``mxfp6_fprop_is_a6w4``): each refusal names the argument or the config field and comes before
anything is packed. It adds an ``A6W4`` row to ``dispatch_report()`` (``MXFP6PlanReport``) and has no layout plan:
``mxfp6_linear_plan`` and the fused MLP ops refuse the recipe. The default (``fprop_weight_format=E2M3``) changes nothing.

With ``fuse_bgrad_accum_pattern="megatron"`` the weight gradient goes to ``b.main_grad``
instead of being returned. The A6W6 GEMM has no accumulate (beta=1) epilogue, so by default
wgrad is computed and then added into ``main_grad``. With
``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT=1`` -- the switch the grouped MXFP4 wgrad uses for the
same contract -- and a bf16 ``main_grad``, wgrad is instead stored straight into ``main_grad``
(beta=0, no separate add) and the slice is reported to ``core.grad_ownership`` as overwritten.
That replaces whatever ``main_grad`` held, so enable it only when every optimizer step makes a
single contribution to each weight's ``main_grad``.

A framework that compiles the call, or that knows per weight whether a step makes one contribution, passes
``wgrad_overwrite=True`` (store) or ``False`` (add) instead: the caller decides, nothing reads the switch or the buffer's
address, and the gradient goes through ``mxfp6_wgrad_into_`` -- one op on this one buffer, so the weights' ``main_grad``s
may be views of one flat gradient buffer under ``torch.compile`` without a clone of it. ``wgrad_overwrite=None`` (the
default) is the behaviour described above, unchanged.
"""

from typing import Optional

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_TILE_SIZE,
    Float6QuantConfig,
    ScalingGranularity,
    mxfp6_fprop_is_a6w4,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl import (
    a6w4_shape_error,
    gemm_fp6_a6w4_bwd_impl,
    gemm_fp6_a6w4_fwd_impl,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    gemm_fp6_impl,
    gemm_fp6_out_impl,
    mxfp6_a6w4_plan,
    mxfp6_linear_plan,
)
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import mxfp6_wgrad_into_
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
    quantize_mxfp6_dual,
)
from primus_turbo.pytorch.ops.utils import (
    _get_dummy_wgrad,
    _main_grad_placeholder,
    _release_main_grad_claims,
    _setup_fused_grad_accum,
)

__all__ = ["gemm_fp6"]


def _default_backend(config: Float6QuantConfig) -> Optional[int]:
    """``config.default_backend`` as the ``BackendType`` value the GEMM ops take (``None``: FLYDSL)."""
    return None if config.default_backend is None else config.default_backend.value


def _wgrad_overwrite_enabled(main_grad: torch.Tensor, layout: str = "aiter") -> bool:
    """Whether wgrad may be stored straight into ``main_grad`` (beta=0) rather than added.

    Needs the opt-in, a buffer the bf16-only GEMM can write, and no CUDA graph capture (the
    ownership record is a Python side effect a replay would not repeat). Off AITER's layout the only readers store
    with 16-byte accesses: a ``main_grad`` view at an unaligned address (a bf16 buffer without the distributed
    optimizer's 64-element padding) takes the add path instead of raising.
    """
    return (
        envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT
        and main_grad.dtype == torch.bfloat16
        and main_grad.is_contiguous()
        and (layout == "aiter" or main_grad.data_ptr() % 16 == 0)
        and not torch.cuda.is_current_stream_capturing()
    )


def _claim_main_grad(b: torch.Tensor, wgrad_overwrite: bool) -> list:
    """For ``fuse_bgrad_accum_pattern="megatron"`` with an explicit ``wgrad_overwrite``: check that ``b`` carries a
    ``main_grad`` of its own shape on its own device (``_setup_fused_grad_accum``'s checks, plus a bf16 contiguous
    buffer for a store: ``gemm_fp6_out_impl`` writes bf16 only) and mark it ``grad_added_to_main_grad``, so the
    framework's hook does not add the placeholder. A parameter the caller has already marked is checked the same way and
    not written again, so a caller that compiles the call can mark it before it; one that fails a check is left
    unmarked. Shapes, dtypes and strides only: the buffer's address is not read here (the op body checks the
    alignment a store needs). Returns ``[b]`` if this call marked it and ``[]`` if the caller had, for the call to
    release (``_release_main_grad_claims``) if a later check or the forward raises."""
    marked = getattr(b, "grad_added_to_main_grad", None)
    assert marked is not None, "b.grad_added_to_main_grad must be set up before the call."
    assert hasattr(b, "main_grad"), "b.main_grad must be set up before the call."
    main_grad = b.main_grad
    assert isinstance(main_grad, torch.Tensor) and main_grad.shape == b.shape, (
        "b.main_grad must be a tensor with the same shape as b"
    )
    if main_grad.device != b.device:
        raise ValueError(f"gemm_fp6: b.main_grad must be on b's device {b.device}, got {main_grad.device}.")
    if wgrad_overwrite and (main_grad.dtype != torch.bfloat16 or not main_grad.is_contiguous()):
        raise ValueError(
            f"gemm_fp6: wgrad_overwrite=True but b.main_grad is a {main_grad.dtype} "
            f"{'contiguous' if main_grad.is_contiguous() else 'non-contiguous'} buffer: a store needs a bf16 "
            "contiguous one (accumulate into any other with wgrad_overwrite=False)."
        )
    if marked:
        return []
    b.grad_added_to_main_grad = True
    return [b]


class FP6GemmMXFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float6QuantConfig,
        fuse_bgrad_accum_pattern: Optional[str],
        wgrad_overwrite: Optional[bool] = None,
    ):
        supported, reason = check_mxfp6_support(a.device)
        if not supported:
            raise RuntimeError(reason)
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
        n = b.shape[0] if trans_b else b.shape[1]
        granularity = config.granularity.value

        fwd, dgrad, wgrad, packs = mxfp6_linear_plan(
            m, n, k, trans_a=trans_a, trans_b=trans_b, config=config, device=a.device
        )
        # A row pack contracts the tensor's last axis, a column pack its first.
        a_row_layout, a_col_layout = (packs["a_m"], packs["a_k"]) if trans_a else (packs["a_k"], packs["a_m"])
        b_row_layout, b_col_layout = (packs["b_k"], packs["b_n"]) if trans_b else (packs["b_n"], packs["b_k"])
        a_row, a_row_s, a_col, a_col_s = quantize_mxfp6_dual(a, a_row_layout, a_col_layout)
        b_row, b_row_s, b_col, b_col_s = quantize_mxfp6_dual(b, b_row_layout, b_col_layout)
        # Packs of A and B contracting K (forward), and contracting M / N (backward).
        a_k, a_m = ((a_col, a_col_s), (a_row, a_row_s)) if trans_a else ((a_row, a_row_s), (a_col, a_col_s))
        b_k, b_n = ((b_row, b_row_s), (b_col, b_col_s)) if trans_b else ((b_col, b_col_s), (b_row, b_row_s))

        default_backend = _default_backend(config)
        out = gemm_fp6_impl(
            *a_k, *b_k, m, n, k, out_dtype, granularity, layout=fwd, default_backend=default_backend
        )

        # The caller's choice per parameter (``wgrad_overwrite``): claimed by ``gemm_fp6``, which hands this function no pattern
        # for it, so nothing is written to the weight here (a compiler can trace this) and backward reads the buffer off the
        # saved parameter.
        to_main_grad = wgrad_overwrite is not None

        if to_main_grad and not torch.compiler.is_compiling() and wgrad_overwrite and wgrad != "aiter":
            if b.main_grad.data_ptr() % 16:
                raise ValueError(
                    f"gemm_fp6: wgrad_overwrite=True but b.main_grad is not 16-byte aligned, which the {wgrad!r} "
                    "wgrad layout needs for a store (accumulate into it with wgrad_overwrite=False)."
                )
        # The weight itself is saved, not its main_grad: that is a view of a shared gradient buffer, and saving the view
        # would trip the version check when another view accumulates.
        ctx.save_for_backward(*a_m, *b_n, b if to_main_grad else None)
        ctx.to_main_grad, ctx.wgrad_overwrite = to_main_grad, wgrad_overwrite
        ctx.layouts = (dgrad, wgrad, packs["g_n"], packs["g_m"])
        ctx.mnk = (m, n, k)  # the blobs carry no shape
        ctx.trans_a = trans_a
        ctx.trans_b = trans_b
        ctx.out_dtype = out_dtype
        ctx.granularity = granularity
        ctx.default_backend = default_backend
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        ctx.b_shape, ctx.b_dtype = b.shape, b.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_m, a_m_s, b_n, b_n_s, b_param = ctx.saved_tensors
        m, n, k = ctx.mnk
        out_dtype, granularity, default_backend = ctx.out_dtype, ctx.granularity, ctx.default_backend
        dgrad, wgrad, g_n_layout, g_m_layout = ctx.layouts

        if grad_out.dtype not in (torch.bfloat16, torch.float16):
            grad_out = grad_out.to(out_dtype)
        grad_out = grad_out.contiguous()
        # contract N, contract M
        g_n, g_n_s, g_m, g_m_s = quantize_mxfp6_dual(grad_out, g_n_layout, g_m_layout)

        # dgrad contracts N: [M, K] = g @ B^T, or its transpose [K, M] by swapping operands.
        if ctx.trans_a:
            grad_a = gemm_fp6_impl(
                b_n,
                b_n_s,
                g_n,
                g_n_s,
                k,
                m,
                n,
                out_dtype,
                granularity,
                layout=dgrad,
                default_backend=default_backend,
            )
        else:
            grad_a = gemm_fp6_impl(
                g_n,
                g_n_s,
                b_n,
                b_n_s,
                m,
                k,
                n,
                out_dtype,
                granularity,
                layout=dgrad,
                default_backend=default_backend,
            )

        # wgrad contracts M: [N, K] = g^T @ A, or [K, N] by swapping operands. Either way the
        # result has b's own shape.
        wgrad_operands = (g_m, g_m_s, a_m, a_m_s, n, k) if ctx.trans_b else (a_m, a_m_s, g_m, g_m_s, k, n)
        if ctx.to_main_grad:
            # One op on this one buffer (a view of the framework's flat gradient buffer): stored with beta = 0 or
            # added, as the caller chose. Autograd gets the cached dummy, which the framework's hook drops unread.
            mxfp6_wgrad_into_(
                *wgrad_operands[:4],
                b_param.main_grad,
                *wgrad_operands[4:],
                m,
                wgrad,
                default_backend,
                ctx.wgrad_overwrite,
            )
            grad_b = _main_grad_placeholder(b_param)
        elif not ctx.fuse_bgrad_accum:
            grad_b = gemm_fp6_impl(
                *wgrad_operands, m, out_dtype, granularity, layout=wgrad, default_backend=default_backend
            )
        else:
            main_grad = ctx.main_grad
            if _wgrad_overwrite_enabled(main_grad, wgrad):
                gemm_fp6_out_impl(
                    *wgrad_operands[:4],
                    main_grad,
                    *wgrad_operands[4:],
                    m,
                    granularity,
                    record_ownership=True,
                    layout=wgrad,
                    default_backend=default_backend,
                )
            else:
                main_grad.add_(
                    gemm_fp6_impl(
                        *wgrad_operands,
                        m,
                        out_dtype,
                        granularity,
                        layout=wgrad,
                        default_backend=default_backend,
                    )
                )
            # Megatron still expects a tensor here (its hooks stay on the main thread); the
            # contents are never read.
            grad_b = _get_dummy_wgrad(ctx.b_shape, ctx.b_dtype)

        return grad_a, grad_b, None, None, None, None, None, None


class A6W4GemmFunction(torch.autograd.Function):
    """``out = x @ w.T (+ bias)``, A6W4 forward and MXFP4 backward, on ``gemm_fp6_a6w4_{fwd,bwd}_impl``. Each gradient is
    computed only for an input that needs one (``ctx.needs_input_grad``): a frozen weight skips the wgrad GEMM and the
    activation's column pack, an input that needs no gradient skips the dgrad GEMM and the weight's column pack.

    Saved for the backward: the activation's column pack and the bf16 weight ``w`` (the A6W6 function saves its FP4 dgrad
    pack of the weight instead). ``w`` is the caller's tensor, so it costs no memory when that is a live parameter or the
    gathered bf16 weight; a caller that converts a float32 master to bf16 for this call keeps that copy until the backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], want_grad: bool):
        # ``want_grad``: grad mode is on and an operand requires a gradient (``ctx.needs_input_grad`` ignores grad mode)
        out, x_col, x_col_s = gemm_fp6_a6w4_fwd_impl(x, w, bias, want_grad and ctx.needs_input_grad[1])
        if want_grad:
            ctx.save_for_backward(x_col, x_col_s, w)
            ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_col, x_col_s, w = ctx.saved_tensors
        want_dgrad, want_wgrad = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        want_bias_grad = ctx.has_bias and ctx.needs_input_grad[2]
        # the one conversion, here where its cost is visible: the incoming gradient may be an expanded or non-bf16 view
        grad_out = grad_out.to(torch.bfloat16).contiguous()
        grad_x, grad_w, grad_bias = gemm_fp6_a6w4_bwd_impl(
            grad_out, w, x_col, x_col_s, want_bias_grad, want_dgrad, want_wgrad
        )
        return (
            grad_x if want_dgrad else None,
            grad_w if want_wgrad else None,
            grad_bias if want_bias_grad else None,
            None,
        )


def _refuse_a6w4_main_grad(fuse_bgrad_accum_pattern: Optional[str], wgrad_overwrite=None) -> None:
    """The A6W4 forward returns its weight gradient; it has no main_grad accumulation. ``fuse_bgrad_accum_pattern`` and
    ``wgrad_overwrite`` both send the weight gradient to ``main_grad``, so a caller that passes either gets an error naming
    it, whether or not a gradient is computed, before anything is claimed (the fused MLP ops refuse the same way)."""
    if fuse_bgrad_accum_pattern is not None:
        raise ValueError(
            f"fuse_bgrad_accum_pattern={fuse_bgrad_accum_pattern!r} is not supported by the A6W4 forward "
            "(Float6QuantConfig fprop_weight_format=E2M1_X2): its weight gradient is returned, not accumulated into main_grad."
        )
    if wgrad_overwrite is not None:
        raise ValueError(
            "wgrad_overwrite is not supported by the A6W4 forward (Float6QuantConfig fprop_weight_format=E2M1_X2): "
            "it chooses how the weight gradient goes to main_grad, and the A6W4 forward returns its weight gradient."
        )


def _gemm_fp6_a6w4(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    config: Float6QuantConfig,
    fuse_bgrad_accum_pattern: Optional[str],
) -> torch.Tensor:
    """``gemm_fp6`` for ``fprop_weight_format=E2M1_X2``: ``a [M, K] @ b [N, K].T`` on the A6W4 ops. Every refusal names the
    argument or the config field (``ValueError`` / ``TypeError`` / ``RuntimeError``), before anything is packed."""
    if a.dtype != torch.bfloat16:
        raise TypeError(
            f"the A6W4 forward (Float6QuantConfig fprop_weight_format=E2M1_X2) takes bf16 operands, got {a.dtype}."
        )
    if trans_a or not trans_b:
        raise ValueError(
            "the A6W4 forward (Float6QuantConfig fprop_weight_format=E2M1_X2) takes a [M, K] by a [N, K] weight: "
            f"needs trans_a=False and trans_b=True, got trans_a={trans_a}, trans_b={trans_b}."
        )
    if fuse_bgrad_accum_pattern is not None:
        raise ValueError(
            f"fuse_bgrad_accum_pattern={fuse_bgrad_accum_pattern!r} is not supported by the A6W4 forward "
            "(Float6QuantConfig fprop_weight_format=E2M1_X2): its weight gradient is returned, not accumulated into main_grad."
        )
    # gfx950 only (the FlyDSL A6W4 GEMM and packers); the A6W6 packer and aiter's a6w6 are not needed.
    if not is_gfx950_device(a.device):
        raise RuntimeError(
            f"the A6W4 forward requires a gfx950 device (the FlyDSL A6W4 kernels), got {a.device}."
        )
    err = a6w4_shape_error(a, b)
    if err is not None:
        raise ValueError(f"A6W4 forward (Float6QuantConfig fprop_weight_format=E2M1_X2): {err}")
    mxfp6_a6w4_plan(a.shape[0], b.shape[0], a.shape[1], config=config)
    want_grad = torch.is_grad_enabled() and (a.requires_grad or b.requires_grad)
    return A6W4GemmFunction.apply(a, b, None, want_grad)


def gemm_fp6(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    config: Optional[Float6QuantConfig] = None,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[bool] = None,
) -> torch.Tensor:
    """GEMM with MXFP6 (E2M3) quantization of both operands, supporting autograd.

    Computes ``op(a) @ op(b)`` with ``op(x) = x.T`` when the matching ``trans_*`` is set.
    Both operands, and ``grad_out`` in backward, are quantized to MXFP6 with per-1x32 E8M0
    scales and a 32-point Hadamard rotation along each GEMM's contraction axis; forward,
    dgrad and wgrad each pack the operand layout the plan gives them (``config.operand_layout``) and run on
    the configured MXFP6 backend (FLYDSL by default; module docstring). gfx950 only.

    Args:
        a: Activation, 2D, ``[M, K]`` (or ``[K, M]`` with ``trans_a``). bf16 or fp16.
        b: Weight, 2D, ``[K, N]`` (or ``[N, K]`` with ``trans_b``). Same dtype and device as ``a``.
        trans_a: Whether ``a`` is stored transposed.
        trans_b: Whether ``b`` is stored transposed (``True`` for a ``torch.nn.Linear`` weight).
        out_dtype: Output dtype; bf16 only (the A6W6 GEMM writes bf16). ``None`` means bf16.
        config: :class:`Float6QuantConfig`; ``None`` means the default. Its ``dgrad_format`` / ``wgrad_format``
            pick MXFP6 or MXFP4 per backward GEMM, its ``operand_layout`` the packs' layout, its
            ``fprop_weight_format`` the A6W4 forward (module docstring).
        fuse_bgrad_accum_pattern: ``"megatron"`` sends the weight gradient to ``b.main_grad``
            (``b`` must carry ``main_grad`` and ``grad_added_to_main_grad``) and returns a dummy
            gradient for ``b``; see the module docstring for the overwrite mode. ``None`` (the
            default) returns the weight gradient normally.
        wgrad_overwrite: only with ``fuse_bgrad_accum_pattern="megatron"``. ``None`` (the default): the switch
            ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`` and the buffer decide, as described above. ``True`` stores the
            gradient into ``b.main_grad`` with beta = 0 (a bf16 contiguous buffer, replaced; reported to
            ``core.grad_ownership``), ``False`` adds it, whatever the switch says; neither reads the environment or a
            buffer address while compiling. The caller makes the choice per weight, detects a weight used twice in a
            step (a store would erase the first use's gradient) and may set ``b.grad_added_to_main_grad`` before the call
            (the call then only checks it, as a compiled caller must); each distinct value compiles once under
            ``torch.compile``. The weight gradient is written by ``mxfp6_wgrad_into_``, one op on this one buffer.

    M, N and K must each be a multiple of 256: each of them is an output dimension of one of
    the three GEMMs (dgrad writes ``[M, K]``, wgrad ``[N, K]``). The A6W4 recipe needs N a multiple of 256 and K of
    1024 instead, and takes any M.

    Returns:
        ``[M, N]`` tensor in bf16.

    Example::

        >>> a = torch.randn(4096, 3072, device="cuda", dtype=torch.bfloat16)
        >>> w = torch.randn(1024, 3072, device="cuda", dtype=torch.bfloat16)
        >>> out = gemm_fp6(a, w, trans_b=True)  # [4096, 1024]
    """
    if config is None:
        config = Float6QuantConfig()
    if not isinstance(config, Float6QuantConfig):
        raise TypeError(f"config must be a Float6QuantConfig, got {type(config).__name__}")
    if config.granularity != ScalingGranularity.MX_BLOCKWISE:
        raise ValueError(f"Unsupported MXFP6 ScalingGranularity: {config.granularity}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Only 2D tensors are supported, got a={a.ndim}D and b={b.ndim}D")
    if a.device != b.device:
        raise ValueError(
            f"MXFP6 GEMM operands must share one device, got a on {a.device} and b on {b.device}."
        )
    if a.dtype != b.dtype or a.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            f"MXFP6 GEMM operands must both be bf16 or both fp16, got a={a.dtype} and b={b.dtype}."
        )

    m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    k_b, n = (b.shape[1], b.shape[0]) if trans_b else (b.shape[0], b.shape[1])
    if k != k_b:
        raise ValueError(
            f"K mismatch: a is {tuple(a.shape)} (trans_a={trans_a}) and b is {tuple(b.shape)} (trans_b={trans_b})."
        )
    # The config is re-checked here (a field set after its construction is refused where it is used). The A6W4 forward has
    # its own alignment rules (M is padded inside), checked with its shapes in ``_gemm_fp6_a6w4``.
    a6w4 = mxfp6_fprop_is_a6w4(config)
    misaligned = {
        name: dim for name, dim in (("M", m), ("N", n), ("K", k)) if dim % MXFP6_TILE_SIZE and not a6w4
    }
    if misaligned:
        raise ValueError(
            f"MXFP6 GEMM with autograd needs M, N and K to be multiples of {MXFP6_TILE_SIZE}, got "
            f"{', '.join(f'{name}={dim}' for name, dim in misaligned.items())}. K is included "
            "because dgrad and wgrad write it as an output dimension."
        )
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError(
            f"fuse_bgrad_accum_pattern must be None or 'megatron', got {fuse_bgrad_accum_pattern!r}."
        )
    if out_dtype is None:
        out_dtype = torch.bfloat16
    if out_dtype != torch.bfloat16:
        raise ValueError(f"MXFP6 GEMM only supports a bf16 output, got {out_dtype}.")
    if a6w4:  # before main_grad is claimed: the refusal names the A6W4 forward, not a main_grad error
        _refuse_a6w4_main_grad(fuse_bgrad_accum_pattern, wgrad_overwrite)
    claimed = []
    if wgrad_overwrite is not None:
        if not isinstance(wgrad_overwrite, bool):
            raise ValueError(f"gemm_fp6: wgrad_overwrite must be None or a bool, got {wgrad_overwrite!r}.")
        if fuse_bgrad_accum_pattern is None:
            raise ValueError(
                "gemm_fp6: wgrad_overwrite chooses how the weight gradient goes to main_grad: it needs "
                "fuse_bgrad_accum_pattern='megatron'."
            )
        if torch.is_grad_enabled() and b.requires_grad:
            # the last check: the mark it makes is released if the forward refuses the call
            claimed = _claim_main_grad(b, wgrad_overwrite)
        else:  # no gradient of b will be computed: nothing goes to main_grad, and b needs none
            fuse_bgrad_accum_pattern, wgrad_overwrite = None, None

    try:
        if a6w4:
            return _gemm_fp6_a6w4(a, b, trans_a, trans_b, config, fuse_bgrad_accum_pattern)
        return FP6GemmMXFunction.apply(
            a,
            b,
            trans_a,
            trans_b,
            out_dtype,
            config,
            fuse_bgrad_accum_pattern if wgrad_overwrite is None else None,
            wgrad_overwrite,
        )
    except Exception:
        # a refused call leaves ``b`` unmarked: the caller may fall back to another path with this parameter
        _release_main_grad_claims(claimed)
        raise
