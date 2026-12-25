###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The grouped GEMM for bf16 and fp16 with autograd: one GEMM per expert of a mixture of experts.

This file says what a training step computes: which products, what is saved for the backward, whether the weight
gradient is returned or written into ``main_grad``, whether it may replace what ``main_grad`` holds, and whether the
gradients of several micro-batches are made as one. Which kernel computes a product, and whether it stored or added,
is ``primus_turbo/kernels/grouped_gemm/dispatch.py``'s. One expert is a dense GEMM: it goes to that operator
(``ops/gemm/dispatch.py``), with its settings, and never to the grouped kernels.
"""

from functools import partial
from typing import Union

import torch

from primus_turbo.kernels.grouped_gemm import dispatch
from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.ops.gemm import dispatch as dense
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum
from primus_turbo.pytorch.ops.wgrad_merge import merge_group, merge_grouped_rows

__all__ = ["grouped_gemm"]

_torch_custom_op_wrapper = torch.library.custom_op
_DTYPES = (torch.float16, torch.bfloat16)


def _only(per_expert: torch.Tensor) -> torch.Tensor:
    """The one expert's ``[..., ...]`` of a ``[1, ..., ...]``, a view."""
    assert per_expert.size(0) == 1, f"Expected first dimension to be 1, got {per_expert.size(0)}"
    return per_expert.squeeze(0)


# The products as operators of the "primus_turbo" library: torch.compile traces a call as one node, by the
# shape its fake function returns, and the choice of a kernel is made when the node runs.


@_torch_custom_op_wrapper("primus_turbo::grouped_gemm_impl", mutates_args=(), device_types="cuda")
def grouped_gemm_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_b: bool,
    num_cu: int | None,
    schedule: str = "static",
) -> torch.Tensor:
    """``out[rows of g] = a[rows of g] @ op(b[g])``: the forward, and the gradient of ``a``."""
    if group_lens.numel() == 1:
        w = _only(b)
        if a.size(0) == 0:  # no row routed to the expert: hipBLASLt finds no algorithm for an M=0 GEMM
            return a.new_zeros(0, w.size(0) if trans_b else w.size(1))
        return dense.gemm(a, False, w, trans_b, a.dtype)
    return dispatch.grouped_gemm(a, b, group_lens, group_offs, trans_b, num_cu, schedule)


@grouped_gemm_impl.register_fake
def grouped_gemm_impl_meta(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_b: bool,
    num_cu: int | None,
    schedule: str = "static",
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 3, f"b must be 3D, got {b.shape}"
    assert a.dtype in _DTYPES, f"a must be float16 or bfloat16, got {a.dtype}"
    assert b.dtype in _DTYPES, f"b must be float16 or bfloat16, got {b.dtype}"
    return torch.empty((a.shape[0], b.shape[-2] if trans_b else b.shape[-1]), device=a.device, dtype=a.dtype)


@_torch_custom_op_wrapper("primus_turbo::grouped_gemm_variable_k_impl", mutates_args=(), device_types="cuda")
def grouped_gemm_variable_k_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_c: bool,
    num_cu: int | None,
    schedule: str = "static",
) -> torch.Tensor:
    """``out[g] = a[rows of g].T @ b[rows of g]``, transposed when ``trans_c``: the gradient of the weights."""
    if group_lens.numel() == 1:
        if a.size(0) == 0:
            m, n = (b.size(1), a.size(1)) if trans_c else (a.size(1), b.size(1))
            return a.new_zeros(1, m, n)
        return dense.gemm(a, True, b, False, a.dtype, trans_c).unsqueeze(0)
    return dispatch.grouped_gemm_variable_k(a, b, group_lens, group_offs, trans_c, num_cu, schedule)


@grouped_gemm_variable_k_impl.register_fake
def grouped_gemm_variable_k_impl_meta(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_c: bool,
    num_cu: int | None,
    schedule: str = "static",
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert a.dtype in _DTYPES, f"a must be float16 or bfloat16, got {a.dtype}"
    assert b.dtype in _DTYPES, f"b must be float16 or bfloat16, got {b.dtype}"
    m, n = (b.shape[1], a.shape[1]) if trans_c else (a.shape[1], b.shape[1])
    return torch.empty((group_lens.shape[0], m, n), device=a.device, dtype=a.dtype)


@_torch_custom_op_wrapper(
    "primus_turbo::grouped_gemm_variable_k_accum_impl", mutates_args={"out"}, device_types="cuda"
)
def grouped_gemm_variable_k_accum_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_c: bool,
    out: torch.Tensor,
    num_cu: int | None,
    schedule: str = "static",
    allow_overwrite: bool = False,
) -> None:
    """``out[g] += a[rows of g].T @ b[rows of g]``, transposed when ``trans_c``.

    ``allow_overwrite``: the caller is the only writer of ``out`` in a step, so the step's first write may replace
    what ``out`` holds instead of adding to it (``core.grad_ownership`` knows which write is the first and whether
    ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`` asks for it). A write that did is recorded, for the consumer that
    clears the gradient buffers and can leave this one out. This happens here and not in the backward, because a
    compiled graph runs this function and not the backward's Python."""
    if group_lens.numel() == 1:
        if a.size(0):
            dense.gemm_add(a, True, b, False, a.dtype, trans_c, _only(out))
        return
    may_store = grad_ownership.first_write_stores(out, allow_overwrite)
    stored = dispatch.grouped_gemm_variable_k_into(
        a, b, group_lens, group_offs, trans_c, out, num_cu, schedule, may_store=may_store
    )
    if stored:
        grad_ownership.record_overwrite(out, first_write=True)


@grouped_gemm_variable_k_accum_impl.register_fake
def grouped_gemm_variable_k_accum_impl_meta(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_c: bool,
    out: torch.Tensor,
    num_cu: int | None,
    schedule: str = "static",
    allow_overwrite: bool = False,
) -> None:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert out.dim() == 3, f"out must be 3D, got {out.shape}"


def _add_wgrad(main_grad: torch.Tensor, held: list, trans_b: bool, options: dict) -> None:
    """The weight gradient of the micro-batches ``held`` (each ``(a, grad_out, group_lens, group_offs)``) into
    ``main_grad``: of one, or of several as one product over all their rows (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``).

    A fused weight's ``main_grad`` has these gradients as its only writer, hence ``allow_overwrite``."""
    a, grad_out, group_lens, group_offs = (
        held[0] if len(held) == 1 else merge_grouped_rows([h[:3] for h in held])
    )
    grouped_gemm_variable_k_accum_impl(
        a, grad_out, group_lens, group_offs, trans_c=trans_b, out=main_grad, allow_overwrite=True, **options
    )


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
        _, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        ctx.options = dict(num_cu=num_cu, schedule=schedule)
        out = grouped_gemm_impl(a, b, group_lens, group_offs, trans_b=trans_b, **ctx.options)
        ctx.save_for_backward(a, b, group_lens, group_offs)
        ctx.trans_b = trans_b
        ctx.main_grad = main_grad  # None: the weight gradient is returned
        ctx.tight_offs = tight_offs
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        a, b, group_lens, group_offs = ctx.saved_tensors

        # grad_a[rows of g] = grad_out[rows of g] @ op(b[g])^T
        grad_a = grouped_gemm_impl(
            grad_out, b, group_lens, group_offs, trans_b=not ctx.trans_b, **ctx.options
        )

        # grad_b[g] = a[rows of g]^T @ grad_out[rows of g], in the layout of b
        if ctx.main_grad is None:
            grad_b = grouped_gemm_variable_k_impl(
                a, grad_out, group_lens, group_offs, trans_c=ctx.trans_b, **ctx.options
            )
        else:
            # Into main_grad: forward flagged the weight, so the framework's own accumulation stands down. Several
            # micro-batches may be held (detached: no graph kept) until the step's last one, or merge_group() of
            # them, and then read and write main_grad once.
            held = [(a, grad_out, group_lens, group_offs)]
            add = partial(_add_wgrad, trans_b=ctx.trans_b, options=ctx.options)
            if ctx.tight_offs and merge_group() > 1 and dispatch.prefers_merged_writes(group_lens):
                operands = (a.detach(), grad_out.detach(), group_lens, group_offs)
                held = grad_ownership.merge_writes(ctx.main_grad, operands, add, merge_group())
            if held is not None:
                add(ctx.main_grad, held)
            # Megatron expects a tensor rather than None, so that its backward hooks stay on the main thread. It is
            # never read, and has the weight's dtype, or autograd would allocate and cast a full-size copy.
            grad_b = _get_dummy_wgrad(b.shape, b.dtype)
        return grad_a, grad_b, None, None, None, None, None, None, None


def grouped_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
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
        b (torch.Tensor): Shape [G, K, N] (or [G, N, K] if trans_b=True), DType float16/bfloat16.
        group_lens (torch.Tensor): Rows per expert of shape [G], int64. sum(group_lens) == a.size(0).
        group_offs (torch.Tensor | None): Exclusive prefix-sum of group_lens, shape [G+1].
                                          If None, it will be computed internally.
        trans_b (bool): If True, treat each b[g] as transposed.
        num_cu (int | None): A hint to the kernel to use at most this many CUs; one without such a limit
            ignores it. None = default.
            Must be None when ``schedule="work_steal"`` -- the work-stealing
            kernel was designed and tested for full-device launches, and the
            heuristic / per-XCD slot layout assume the persistent grid spans
            every XCD. Mixing the two raises ``ValueError``.
        schedule (str): Persistent-loop scheduling. One of:
            * ``"static"`` (default): static-stride persistent kernel.
            * ``"work_steal"``: work-stealing persistent kernel with a kernel-
              aware heuristic that picks per-XCD / global / hierarchical tile
              claims based on tensor metadata. Supported by the CK backend on
              gfx950 only. Internal WS
              sub-modes are not exposed at this layer; tune via the kernel-
              level entry points when needed. Requires ``num_cu=None`` (see
              ``num_cu`` above).
        fuse_bgrad_accum_pattern (str | None): Enables fusing the weight-gradient
            accumulation into the wgrad GEMM epilogue, so backward writes
            ``b.main_grad`` directly instead of returning a gradient the framework
            then adds. ``"megatron"`` is the only supported pattern; ``b`` must
            carry ``main_grad`` / ``grad_added_to_main_grad``. Defaults to None
            (no fusion).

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
        group_offs = dispatch.group_offs_from_lens(group_lens)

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
