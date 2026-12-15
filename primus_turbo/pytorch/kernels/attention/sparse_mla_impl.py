###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Multi-backend selection for sparse-MLA attention: the DeepSeek-V4 single-latent form, and with
``has_rope`` the DeepSeek-V3.2 / GLM-5.3 form whose rope columns take part in the score.

Mirrors the GEMM convention (``kernels/gemm/gemm_impl.py``): ``KernelBackend`` subclasses
registered in an ``AutoKernelDispatcher``, wrapped in a custom op that the autograd
Function calls once per pass.

Forward and backward dispatch independently, which is only sound because both backends
save and consume the same ``o`` / ``lse``: either backward is correct on either forward's
output. Pin a backend if one implementation is wanted for both passes.

FLYDSL is the fast path (gfx950, and gfx1250 through its own wave32 kernels), TRITON the
reference oracle and fallback; the caller passes which to prefer as ``default_backend``.

``has_rope`` has fewer backends: FLYDSL on gfx950 with 64 heads for both passes, TRITON for the
forward only. The rope branches of the Triton backward ask for more shared memory than gfx950
has (172032 bytes against 163840), and were not validated elsewhere.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.flydsl.attention.gfx1250_sparse_mla.bwd_kernel import (
    sparse_mla_bwd_gfx1250,
)
from primus_turbo.flydsl.attention.gfx1250_sparse_mla.fwd_kernel import (
    sparse_mla_fwd_gfx1250,
)
from primus_turbo.flydsl.attention.sparse_mla_bwd import sparse_mla_bwd_flydsl
from primus_turbo.flydsl.attention.sparse_mla_fwd import sparse_mla_fwd_flydsl
from primus_turbo.flydsl.attention.sparse_mla_rope_bwd import (
    is_rope_bwd_supported,
    sparse_mla_rope_bwd_flydsl,
)
from primus_turbo.flydsl.attention.sparse_mla_rope_fwd import (
    is_rope_fwd_supported,
    sparse_mla_rope_fwd_flydsl,
)
from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    BackendChoice,
    BackendEntry,
    BackendType,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
    TuneCache,
)
from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.triton.attention.sparse_mla import (
    sparse_mla_bwd_triton,
    sparse_mla_fwd_triton,
)

_DSV4_QK_DIM = 576  # kv_lora_rank(512) + rope(64)


def _gfx950_kv_fits(kv: torch.Tensor) -> bool:
    """The gfx950 flydsl kernels gather kv rows, and store dkv, through one buffer resource over
    the tensor. Its size is 32-bit, so a kv of 4 GiB or more is outside them."""
    return kv.numel() * kv.element_size() < 1 << 32


def _rope_flydsl_shapes(q, kv, topk_indices, kv_lora_rank) -> bool:
    """What the gfx950 flydsl kernels of the has_rope form were written and validated for.
    Their kv byte offsets are 32-bit signed: a kv of 2 GiB or more is outside them."""
    _, num_heads, d_qk = q.shape
    return (
        is_gfx950()
        and kv.numel() * kv.element_size() < 1 << 31
        and q.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and d_qk == _DSV4_QK_DIM
        and kv_lora_rank == 512
        and num_heads == 64
        and topk_indices.shape[1] % 64 == 0
    )


# =============================================================================
# Forward backends
# =============================================================================


class SparseMlaFwdFlydslBackend(KernelBackend):
    @staticmethod
    def can_handle(q, kv, topk_indices, kv_lora_rank=512, has_rope=False, **kwargs) -> bool:
        _, num_heads, d_qk = q.shape
        if has_rope:
            return is_rope_fwd_supported() and _rope_flydsl_shapes(q, kv, topk_indices, kv_lora_rank)
        return (
            ((is_gfx950() and _gfx950_kv_fits(kv)) or is_gfx1250())
            and q.dtype == torch.bfloat16
            and d_qk == _DSV4_QK_DIM
            and num_heads % 32 == 0
            and topk_indices.shape[1] % 32 == 0
        )

    @staticmethod
    def execute(q, kv, topk_indices, attn_sink, kv_lora_rank, scale, has_rope=False, **kwargs):
        if has_rope:
            return sparse_mla_rope_fwd_flydsl(
                q, kv, topk_indices, attn_sink=attn_sink, kv_lora_rank=kv_lora_rank, scale=scale
            )
        if is_gfx1250():
            return sparse_mla_fwd_gfx1250(
                q, kv, topk_indices, attn_sink=attn_sink, kv_lora_rank=kv_lora_rank, scale=scale
            )
        return sparse_mla_fwd_flydsl(
            q, kv, topk_indices, attn_sink=attn_sink, kv_lora_rank=kv_lora_rank, scale=scale
        )


class SparseMlaFwdTritonBackend(KernelBackend):
    @staticmethod
    def can_handle(q, topk_indices, **kwargs) -> bool:
        _, num_heads, d_qk = q.shape
        return (
            q.dtype == torch.bfloat16
            and d_qk == _DSV4_QK_DIM
            and num_heads % 32 == 0
            and topk_indices.shape[1] % 32 == 0
        )

    @staticmethod
    def execute(q, kv, topk_indices, attn_sink, kv_lora_rank, scale, has_rope=False, **kwargs):
        return sparse_mla_fwd_triton(
            q,
            kv,
            topk_indices,
            attn_sink=attn_sink,
            kv_lora_rank=kv_lora_rank,
            scale=scale,
            has_rope=has_rope,
        )


# =============================================================================
# Backward backends
# =============================================================================


class SparseMlaBwdFlydslBackend(KernelBackend):
    @staticmethod
    def can_handle(q, kv, topk_indices, kv_lora_rank=512, has_rope=False, **kwargs) -> bool:
        _, num_heads, d_qk = q.shape
        if has_rope:
            return is_rope_bwd_supported() and _rope_flydsl_shapes(q, kv, topk_indices, kv_lora_rank)
        return (
            ((is_gfx950() and _gfx950_kv_fits(kv)) or (is_gfx1250() and 128 % num_heads == 0))
            and q.dtype == torch.bfloat16
            and d_qk == _DSV4_QK_DIM
            and num_heads % 32 == 0
            and topk_indices.shape[1] % 32 == 0
        )

    @staticmethod
    def execute(q, kv, o, do, topk_indices, lse, attn_sink, kv_lora_rank, scale, has_rope=False, **kwargs):
        if has_rope:
            return sparse_mla_rope_bwd_flydsl(
                q, kv, o, do, topk_indices, lse, attn_sink=attn_sink, kv_lora_rank=kv_lora_rank, scale=scale
            )
        if is_gfx1250():
            return sparse_mla_bwd_gfx1250(
                q, kv, o, do, topk_indices, lse, attn_sink=attn_sink, kv_lora_rank=kv_lora_rank, scale=scale
            )
        return sparse_mla_bwd_flydsl(
            q, kv, o, do, topk_indices, lse, attn_sink=attn_sink, kv_lora_rank=kv_lora_rank, scale=scale
        )


class SparseMlaBwdTritonBackend(KernelBackend):
    @staticmethod
    def can_handle(q, topk_indices, has_rope=False, **kwargs) -> bool:
        _, num_heads, d_qk = q.shape
        return (
            not has_rope
            and q.dtype == torch.bfloat16
            and d_qk == _DSV4_QK_DIM
            and num_heads % 32 == 0
            and topk_indices.shape[1] % 32 == 0
        )

    @staticmethod
    def execute(q, kv, o, do, topk_indices, lse, attn_sink, kv_lora_rank, scale, **kwargs):
        return sparse_mla_bwd_triton(
            q, kv, o, do, topk_indices, lse, attn_sink=attn_sink, kv_lora_rank=kv_lora_rank, scale=scale
        )


# =============================================================================
# Dispatchers
# =============================================================================


class SparseMlaFwdDispatcher(AutoKernelDispatcher):
    _backends = {
        BackendType.FLYDSL: BackendEntry(SparseMlaFwdFlydslBackend),
        BackendType.TRITON: BackendEntry(SparseMlaFwdTritonBackend),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, q, kv, topk_indices, attn_sink=None, has_rope=False, **kwargs):
        # A sink, and a scored rope tail, change which kernel each backend builds: both belong in the key.
        return (*q.shape, kv.shape[0], topk_indices.shape[1], q.dtype, attn_sink is not None, has_rope)


class SparseMlaBwdDispatcher(AutoKernelDispatcher):
    _backends = {
        BackendType.FLYDSL: BackendEntry(SparseMlaBwdFlydslBackend),
        BackendType.TRITON: BackendEntry(SparseMlaBwdTritonBackend),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, q, kv, topk_indices, attn_sink=None, has_rope=False, **kwargs):
        return (*q.shape, kv.shape[0], topk_indices.shape[1], q.dtype, attn_sink is not None, has_rope)


def sparse_mla_require_bwd_backend(q, kv, topk_indices, kv_lora_rank: int, has_rope: bool) -> None:
    """Raise at the forward when no backend can run the backward of this call. The has_rope form
    has a forward on more backends than a backward, so the error would otherwise come from autograd."""
    pinned = GlobalBackendManager.get_sparse_attn_backend(PrecisionType.BF16_FP16_FP32)
    backends = SparseMlaBwdDispatcher._backends
    if pinned is not None and pinned.backend is not None:
        names = [pinned.backend] if pinned.backend in backends else []
    else:
        names = list(backends)
    if not any(
        backends[name].impl.can_handle(
            q=q, kv=kv, topk_indices=topk_indices, kv_lora_rank=kv_lora_rank, has_rope=has_rope
        )
        for name in names
    ):
        raise ValueError(
            f"sparse_mla_func(has_rope={has_rope}): no backend can handle the given inputs in the backward "
            f"(q {tuple(q.shape)} {q.dtype}, kv {tuple(kv.shape)}, topk {topk_indices.shape[1]}, "
            f"backends tried: {[b.name for b in names]}). Call it without gradients, or choose another backend."
        )


# =============================================================================
# Custom ops
# =============================================================================


@torch.library.custom_op("primus_turbo::sparse_mla_fwd_impl", mutates_args=(), device_types="cuda")
def sparse_mla_fwd_impl(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_indices: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    kv_lora_rank: int,
    scale: Optional[float],
    has_rope: bool,
    default_backend: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sparse-MLA forward: o [T, H, kv_lora_rank] and a sink-inclusive lse [T, H] fp32."""
    return SparseMlaFwdDispatcher.dispatch(
        BackendChoice(BackendType(default_backend)),
        GlobalBackendManager.get_sparse_attn_backend(PrecisionType.BF16_FP16_FP32),
        q=q,
        kv=kv,
        topk_indices=topk_indices,
        attn_sink=attn_sink,
        kv_lora_rank=kv_lora_rank,
        scale=scale,
        has_rope=has_rope,
    )


@sparse_mla_fwd_impl.register_fake
def sparse_mla_fwd_impl_meta(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_indices: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    kv_lora_rank: int,
    scale: Optional[float],
    has_rope: bool,
    default_backend: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    total_tokens, num_heads, _ = q.shape
    return (
        q.new_empty((total_tokens, num_heads, kv_lora_rank)),
        q.new_empty((total_tokens, num_heads), dtype=torch.float32),
    )


@torch.library.custom_op("primus_turbo::sparse_mla_bwd_impl", mutates_args=(), device_types="cuda")
def sparse_mla_bwd_impl(
    q: torch.Tensor,
    kv: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    topk_indices: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    kv_lora_rank: int,
    scale: Optional[float],
    has_rope: bool,
    default_backend: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse-MLA backward: dq, dkv, and dsink [H] fp32, empty without a sink since the op
    schema returns a fixed number of tensors. dkv is viewed back to the caller's rank --
    both kernels shape it after unsqueezing a 2-D kv, and autograd rejects a grad that is
    not the shape of its input."""
    dq, dkv, dsink = SparseMlaBwdDispatcher.dispatch(
        BackendChoice(BackendType(default_backend)),
        GlobalBackendManager.get_sparse_attn_backend(PrecisionType.BF16_FP16_FP32),
        q=q,
        kv=kv,
        o=o,
        do=do,
        topk_indices=topk_indices,
        lse=lse,
        attn_sink=attn_sink,
        kv_lora_rank=kv_lora_rank,
        scale=scale,
        has_rope=has_rope,
    )
    dsink = dsink if dsink is not None else q.new_empty((0,), dtype=torch.float32)
    return dq, dkv.view_as(kv), dsink


@sparse_mla_bwd_impl.register_fake
def sparse_mla_bwd_impl_meta(
    q: torch.Tensor,
    kv: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    topk_indices: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    kv_lora_rank: int,
    scale: Optional[float],
    has_rope: bool,
    default_backend: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dsink_shape = (q.shape[1],) if attn_sink is not None else (0,)
    return (
        torch.empty_like(q),
        torch.empty_like(kv),
        q.new_empty(dsink_shape, dtype=torch.float32),
    )
