###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from functools import partial
from typing import Optional, Sequence, Union

import torch

from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.gemm.gemm_impl import gemm_accum_impl, gemm_impl
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
    grouped_gemm_eager,
    grouped_gemm_impl,
    grouped_gemm_segments_impl,
    grouped_gemm_variable_k_accum_impl,
    grouped_gemm_variable_k_impl,
    grouped_gemm_variable_k_segments_accum_impl,
)
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
    group_offs_from_lens,
    shared_group_offs,
)
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum
from primus_turbo.pytorch.ops.wgrad_merge import merge_group, merge_grouped_rows

__all__ = ["grouped_gemm", "shared_group_offs", "grouped_gemm_variable_k"]


def _merged_bgrad(main_grad: torch.Tensor, held: list, wgrad: dict) -> None:
    """The wgrad of the held micro-batches ``(a, grad_out, group_lens, group_offs)`` as one GEMM over all their
    rows, added into ``main_grad`` (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``)."""
    operands = held[0] if len(held) == 1 else merge_grouped_rows([h[:3] for h in held])
    grouped_gemm_variable_k_accum_impl(*operands, out=main_grad, allow_overwrite=True, **wgrad)


def _bgrad_grouped_gemm_impl_wrapper(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    num_cu: int | None,
    default_backend: int,
    schedule: str = "static",
    inplace_add_to_out: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the variable-K wgrad GEMM, accumulating into ``out`` when asked to.

    Returns the weight gradient for autograd, or a dummy buffer when the wgrad went
    straight into ``out``: forward already flagged the weight, so the training
    framework's own accumulation step stands down. Megatron still expects a tensor
    rather than None there, so its backward hooks stay on the main thread; the
    contents are never read. It is handed back in the weight's own dtype, since a
    mismatch would make autograd allocate and cast a full-size copy.
    """
    inputs = (a, b, group_lens, group_offs)
    options = dict(
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        num_cu=num_cu,
        schedule=schedule,
    )

    if not inplace_add_to_out:
        return grouped_gemm_variable_k_impl(*inputs, default_backend=default_backend, **options)

    assert out is not None, "out should not be None when inplace_add_to_out is True"
    # The wgrad keeps the caller's default backend: hipBLASLt and Triton both carry the
    # beta=1 epilogue. Backends without it report `inplace_add_to_out` as unsupported,
    # which keeps an explicitly pinned backend or auto-tune from silently landing
    # somewhere that ignores `out`.
    # allow_overwrite: a fused weight's main_grad has this wgrad as its only writer, so the
    # first one of a step may replace it (PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT).
    grouped_gemm_variable_k_accum_impl(
        *inputs, default_backend=default_backend, out=out, allow_overwrite=True, **options
    )

    return _get_dummy_wgrad(out.shape, b.dtype)


def _grouped_gemm():
    """The grouped GEMM to call inside the autograd functions: its custom op under torch.compile, else the
    implementation directly (the op's dispatch costs host time on every call and adds nothing in eager)."""
    return grouped_gemm_impl if torch.compiler.is_compiling() else grouped_gemm_eager


class GroupedGemmFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,  # [B,] int64
        group_offs: torch.Tensor,  # [B + 1,] int64
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        fuse_bgrad_accum_pattern: Union[None, str] = None,
        tight_offs: bool = False,  # group_offs is the prefix sum of group_lens (grouped_gemm made it)
    ):
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        if len(group_lens) == 1:
            assert b.size(0) == 1, f"Expected first dimension to be 1, got {b.size(0)}"
            b_2d = b.squeeze(0)
            if a.size(0) == 0:
                # No token routed to the expert: hipBLASLt finds no algorithm for an M=0 GEMM.
                out = a.new_zeros(0, b_2d.size(0) if trans_b else b_2d.size(1))
            else:
                out = gemm_impl(
                    a, False, b_2d, trans_b, a.dtype, False, default_backend=BackendType.HIPBLASLT.value
                )
        else:
            out = _grouped_gemm()(
                a,
                b,
                group_lens,
                group_offs,
                trans_a=False,
                trans_b=trans_b,
                num_cu=num_cu,
                default_backend=BackendType.TRITON.value,
                maybe_pre_sync=True,
                schedule=schedule,
            )
        ctx.save_for_backward(a, b, group_lens, group_offs)
        ctx.trans_a = False
        ctx.trans_b = trans_b
        ctx.num_cu = num_cu
        ctx.schedule = schedule
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        ctx.tight_offs = tight_offs
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()

        a, b, group_lens, group_offs = ctx.saved_tensors
        if len(group_lens) == 1 and a.size(0) == 0:
            # No token routed to the expert: no input gradient, and a zero weight gradient.
            grad_a = torch.zeros_like(a)
            if ctx.fuse_bgrad_accum:
                grad_b = _get_dummy_wgrad(b.shape, b.dtype)
            else:
                grad_b = torch.zeros_like(b)
        elif len(group_lens) == 1:
            assert b.size(0) == 1, f"Expected first dimension to be 1, got {b.size(0)}"
            b_2d = b.squeeze(0)
            grad_a = gemm_impl(
                grad_out,
                False,
                b_2d,
                not ctx.trans_b,
                a.dtype,
                ctx.trans_a,
                default_backend=BackendType.HIPBLASLT.value,
            )
            if ctx.fuse_bgrad_accum:
                # main_grad matches b's [1, ...] shape; the dense GEMM writes 2D, and
                # squeeze(0) is a view so the accumulation lands in the real buffer.
                gemm_accum_impl(
                    a,
                    True,
                    grad_out,
                    False,
                    b.dtype,
                    ctx.trans_b,
                    out=ctx.main_grad.squeeze(0),
                    default_backend=BackendType.HIPBLASLT.value,
                )
                grad_b = _get_dummy_wgrad(b.shape, b.dtype)
            else:
                grad_b = gemm_impl(
                    a,
                    True,
                    grad_out,
                    False,
                    b.dtype,
                    ctx.trans_b,
                    default_backend=BackendType.HIPBLASLT.value,
                ).view(b.size())
        else:
            grad_a = _grouped_gemm()(
                grad_out,
                b,
                group_lens,
                group_offs,
                trans_a=False,
                trans_b=not ctx.trans_b,
                num_cu=ctx.num_cu,
                default_backend=BackendType.TRITON.value,
                schedule=ctx.schedule,
            )
            wgrad = dict(
                trans_a=not ctx.trans_a,
                trans_b=False,
                trans_c=ctx.trans_b,
                num_cu=ctx.num_cu,
                default_backend=BackendType.TRITON.value,
                schedule=ctx.schedule,
            )
            merge = merge_group() if ctx.fuse_bgrad_accum and ctx.tight_offs and is_gfx1250() else 1
            if merge > 1:
                # Held (detached: no graph kept) until the step's last micro-batch or ``merge`` of them, then
                # one GEMM over all their rows reads and writes main_grad once.
                held = grad_ownership.merge_writes(
                    ctx.main_grad,
                    (a.detach(), grad_out.detach(), group_lens, group_offs),
                    partial(_merged_bgrad, wgrad=wgrad),
                    merge,
                )
                if held is not None:
                    _merged_bgrad(ctx.main_grad, held, wgrad)
                grad_b = _get_dummy_wgrad(ctx.main_grad.shape, b.dtype)
            else:
                grad_b = _bgrad_grouped_gemm_impl_wrapper(
                    a,
                    grad_out,
                    group_lens,
                    group_offs,
                    **wgrad,
                    inplace_add_to_out=ctx.fuse_bgrad_accum,
                    out=ctx.main_grad,
                )
        return grad_a, grad_b, None, None, None, None, None, None, None


class GroupedGemmSegmentsFunc(torch.autograd.Function):
    """``GroupedGemmFunc`` with the weights split into segments ``b[s]`` of shape [G_s, ...]: group g of
    segment s is ``b[s][g - sum(G_0..G_{s-1})]``. Every pass is a single launch over all segments, and the
    fused wgrad accumulates into each segment's own ``main_grad``."""

    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_b: bool,
        num_cu: int | None,
        schedule: str,
        fuse_bgrad_accum_pattern: Union[None, str],
        *b: torch.Tensor,
    ):
        main_grads = [_setup_fused_grad_accum(s, fuse_bgrad_accum_pattern)[1] for s in b]
        fuse_bgrad_accum = fuse_bgrad_accum_pattern is not None
        if fuse_bgrad_accum:
            assert len({g.dtype for g in main_grads}) == 1, (
                f"all segments' main_grad must share one dtype, got {[g.dtype for g in main_grads]}"
            )
        out = grouped_gemm_segments_impl(
            a,
            list(b),
            group_lens,
            group_offs,
            trans_a=False,
            trans_b=trans_b,
            num_cu=num_cu,
            default_backend=BackendType.TRITON.value,
            maybe_pre_sync=True,
            schedule=schedule,
        )
        ctx.save_for_backward(a, group_lens, group_offs, *b)
        ctx.trans_b = trans_b
        ctx.num_cu = num_cu
        ctx.schedule = schedule
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grads = main_grads
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()

        a, group_lens, group_offs, *b = ctx.saved_tensors
        grad_a = grouped_gemm_segments_impl(
            grad_out,
            b,
            group_lens,
            group_offs,
            trans_a=False,
            trans_b=not ctx.trans_b,
            num_cu=ctx.num_cu,
            default_backend=BackendType.TRITON.value,
            schedule=ctx.schedule,
        )
        wgrad_options = dict(
            trans_a=True,
            trans_b=False,
            trans_c=ctx.trans_b,
            num_cu=ctx.num_cu,
            default_backend=BackendType.TRITON.value,
            schedule=ctx.schedule,
        )
        if ctx.fuse_bgrad_accum:
            grouped_gemm_variable_k_segments_accum_impl(
                a, grad_out, group_lens, group_offs, out=ctx.main_grads, **wgrad_options
            )
            # See _bgrad_grouped_gemm_impl_wrapper for why a dummy rather than None.
            grad_b = [_get_dummy_wgrad(s.shape, s.dtype) for s in b]
        else:
            grad_b = grouped_gemm_variable_k_impl(a, grad_out, group_lens, group_offs, **wgrad_options).split(
                [s.shape[0] for s in b]
            )
        return grad_a, None, None, None, None, None, None, *grad_b


def grouped_gemm(
    a: torch.Tensor,
    b: Union[torch.Tensor, Sequence[torch.Tensor]],
    group_lens: torch.Tensor,
    group_offs: torch.Tensor | None = None,
    trans_b: bool = False,
    num_cu: int | None = None,
    schedule: str = "static",
    fuse_bgrad_accum_pattern: Union[None, str] = None,
) -> torch.Tensor:
    """
    Grouped GEMM.

    Args:
        a (torch.Tensor): Shape [sum(group_lens), K], DType float16/bfloat16.
        b (torch.Tensor | Sequence[torch.Tensor]): Shape [G, K, N] (or [G, N, K] if trans_b=True), DType
            float16/bfloat16. May also be a list of up to 4 segments of shape [G_s, K, N] (or [G_s, N, K]) with
            sum(G_s) == G, all in one dtype: group g of segment s uses ``b[s][g - sum(G_0..G_{s-1})]``, so
            weights held in separate tensors (e.g. an MoE layer's experts and its replicas of other experts)
            run in a single launch per pass without being copied together. Segments are supported by the
            Triton backend only.
        group_lens (torch.Tensor): Rows per expert of shape [G], int64. sum(group_lens) == a.size(0).
        group_offs (torch.Tensor | None): Exclusive prefix-sum of group_lens, shape [G+1].
                                          If None, it will be computed internally.
        trans_b (bool): If True, treat each b[g] as transposed.
        num_cu (int | None): Limit the number of CUs to use. None = default.
            Must be None when ``schedule="work_steal"`` -- the work-stealing
            kernel was designed and tested for full-device launches, and the
            heuristic / per-XCD slot layout assume the persistent grid spans
            every XCD. Mixing the two raises ``ValueError``.
        schedule (str): Persistent-loop scheduling. One of:
            * ``"static"`` (default): static-stride persistent kernel.
            * ``"work_steal"``: work-stealing persistent kernel with a kernel-
              aware heuristic that picks per-XCD / global / hierarchical tile
              claims based on tensor metadata. Supported on the Triton and CK
              backends; HIPBLASLT advertises only ``"static"``. Internal WS
              sub-modes are not exposed at this layer; tune via the kernel-
              level entry points when needed. Requires ``num_cu=None`` (see
              ``num_cu`` above).
        fuse_bgrad_accum_pattern (str | None): Enables fusing the weight-gradient
            accumulation into the wgrad GEMM epilogue, so backward writes
            ``b.main_grad`` directly instead of returning a gradient the framework
            then adds. ``"megatron"`` is the only supported pattern; ``b`` must
            carry ``main_grad`` / ``grad_added_to_main_grad``. Defaults to None
            (no fusion). With segments, every segment must carry its own
            ``main_grad``, and all of them must share one dtype.

    Returns:
        torch.Tensor: Output of shape [sum(group_lens), N], same dtype/device as `a`.

    Example:
        >>> G, K, N = 3, 128, 64
        >>> group_lens = torch.tensor([32, 16, 48], dtype=torch.long, device="cuda")
        >>> a = torch.randn(group_lens.sum().item(), K, device="cuda", dtype=torch.bfloat16)
        >>> b = torch.randn(G, K, N, device="cuda", dtype=torch.bfloat16)  # or [G, N, K] with trans_b=True
        >>> out = grouped_gemm(a, b, group_lens)  # [96, 64]
        >>> out.shape
        torch.Size([96, 64])
    """
    if schedule == "work_steal" and num_cu is not None:
        raise ValueError(
            f'schedule="work_steal" requires num_cu=None, got num_cu={num_cu}. '
            "Work-stealing is designed and tested for full-device launches; the "
            "heuristic and per-XCD slot layout assume the persistent grid spans "
            'every XCD. Pass num_cu=None, or use schedule="static".'
        )

    tight_offs = group_offs is None
    if tight_offs:
        group_offs = group_offs_from_lens(group_lens)

    if not isinstance(b, torch.Tensor):
        b = list(b)
        if len(b) == 1:
            b = b[0]
        else:
            num_groups = sum(s.shape[0] for s in b)
            assert group_lens.numel() == num_groups, (
                f"group_lens has {group_lens.numel()} groups, the weight segments {num_groups}"
            )
            return GroupedGemmSegmentsFunc.apply(
                a,
                group_lens,
                group_offs,
                trans_b,
                num_cu,
                schedule,
                fuse_bgrad_accum_pattern,
                *b,
            )

    return GroupedGemmFunc.apply(
        a,
        b,
        group_lens,
        group_offs,
        trans_b,
        num_cu,
        schedule,
        fuse_bgrad_accum_pattern,
        tight_offs,
    )


def grouped_gemm_variable_k(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor | None = None,
    trans_c: bool = False,
    num_cu: int | None = None,
    schedule: str = "static",
) -> torch.Tensor:
    """
    Variable-K grouped GEMM: ``out[g] = a[rows of g].T @ b[rows of g]``, the rows of group g being
    ``group_offs[g]:group_offs[g + 1]``. It is the weight-gradient GEMM of ``grouped_gemm``'s backward for more
    than one group (a single group's backward is a dense GEMM), for callers that compute an MoE backward
    outside autograd (a closed-form backward, or one on operands they dequantized themselves). The backend is
    chosen as in that backward: Triton, unless one is set (``GlobalBackendManager.set_grouped_gemm_backend``,
    ``PRIMUS_TURBO_GROUPED_GEMM_BACKEND``) or auto-tune is on. Not differentiable.

    Args:
        a (torch.Tensor): Shape [sum(group_lens), M], DType float16/bfloat16, contiguous.
        b (torch.Tensor): Shape [sum(group_lens), N], the DType of ``a``, contiguous.
        group_lens (torch.Tensor): Rows per group of shape [G], int64.
        group_offs (torch.Tensor | None): Exclusive prefix-sum of group_lens, shape [G+1], int64.
                                          If None, it will be computed internally.
        trans_c (bool): If True, each ``out[g]`` is transposed: [N, M] instead of [M, N].
        num_cu (int | None): Limit the number of CUs to use. None = default. Must be None when
            ``schedule="work_steal"``, as for ``grouped_gemm``.
        schedule (str): ``"static"`` (default) or ``"work_steal"``, as for ``grouped_gemm``.

    Returns:
        torch.Tensor: Shape [G, M, N] ([G, N, M] if trans_c), same dtype/device as `a`; zero for a group
        without rows.

    Example:
        >>> out = grouped_gemm(a, b, group_lens, trans_b=True)  # b: [G, N, K]
        >>> # with more than one group, the gradient that out.backward(grad_out) leaves in b.grad:
        >>> grad_b = grouped_gemm_variable_k(a, grad_out, group_lens, trans_c=True)  # [G, N, K]
    """
    if schedule == "work_steal" and num_cu is not None:
        raise ValueError(
            f'grouped_gemm_variable_k: schedule="work_steal" requires num_cu=None, got num_cu={num_cu}'
        )
    if a.dim() != 2 or b.dim() != 2 or a.size(0) != b.size(0):
        raise ValueError(
            f"grouped_gemm_variable_k: a and b must be 2-D with the same rows, got {tuple(a.shape)} and "
            f"{tuple(b.shape)}"
        )
    if a.dtype not in (torch.float16, torch.bfloat16) or b.dtype != a.dtype:
        raise ValueError(
            f"grouped_gemm_variable_k: a and b must be both float16 or both bfloat16, got {a.dtype} and {b.dtype}"
        )
    num_groups = group_lens.numel()
    if group_lens.dim() != 1 or group_lens.dtype != torch.int64:
        raise ValueError(
            f"grouped_gemm_variable_k: group_lens must be 1-D int64, got {group_lens.dtype} "
            f"{tuple(group_lens.shape)}"
        )
    if group_offs is not None and (group_offs.shape != (num_groups + 1,) or group_offs.dtype != torch.int64):
        raise ValueError(
            f"grouped_gemm_variable_k: group_offs must be 1-D int64 with {num_groups + 1} entries, got "
            f"{group_offs.dtype} {tuple(group_offs.shape)}"
        )
    others = [b, group_lens] if group_offs is None else [b, group_lens, group_offs]
    if not a.is_cuda or any(t.device != a.device for t in others):
        raise ValueError(
            "grouped_gemm_variable_k: a, b, group_lens and group_offs must be CUDA tensors on one device, got "
            f"{[str(t.device) for t in (a, *others)]}"
        )

    if group_offs is None:
        group_offs = group_offs_from_lens(group_lens)

    return grouped_gemm_variable_k_impl(
        a,
        b,
        group_lens,
        group_offs,
        trans_a=True,
        trans_b=False,
        trans_c=trans_c,
        num_cu=num_cu,
        default_backend=BackendType.TRITON.value,
        schedule=schedule,
    )
