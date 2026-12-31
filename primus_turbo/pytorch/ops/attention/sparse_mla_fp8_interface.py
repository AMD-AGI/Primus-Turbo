###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Native CDNA4 (gfx950) FP8 sparse-MLA forward attention interface."""

from typing import Optional, Tuple, Union

import torch

from primus_turbo.flydsl.attention.sparse_mla_fp8_fwd import sparse_mla_fp8_fwd_flydsl
from primus_turbo.pytorch.core.utils import is_gfx950

__all__ = ["quantize_sparse_mla_fp8", "sparse_mla_fp8_fwd_func"]

_FP8_E4M3_MAX = 448.0


def quantize_sparse_mla_fp8(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_scale_mode: str = "tensor",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Union[float, torch.Tensor]]:
    """Quantize BF16/FP16/FP32 ``q`` and ``kv`` to ``float8_e4m3fn`` for ``sparse_mla_fp8_fwd_func``.

    Args:
        q: ``[T, H, D]`` query tensor (``D`` is 512 or 576).
        kv: ``[num_kv, D]`` or ``[num_kv, 1, D]`` single-latent KV tensor.
        kv_scale_mode: ``"tensor"`` (scalar scale, optimal for RMSNorm'd MLA latents) or
            ``"token"`` (per-KV-token ``[num_kv]`` float32 scale).

    Returns:
        ``(q_fp8, kv_fp8, q_scale, kv_scale)``.
    """
    q_f = q.float()
    q_scale = q_f.abs().amax(dim=-1).clamp(min=1e-12) / _FP8_E4M3_MAX
    q_fp8 = (q_f / q_scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)

    kv_2d = kv.squeeze(1) if (kv.ndim == 3 and kv.shape[1] == 1) else kv
    kv_f = kv_2d.float()
    if kv_scale_mode == "tensor":
        kv_scale_val = max(float(kv_f.abs().amax().item()), 1e-12) / _FP8_E4M3_MAX
        kv_fp8 = (kv_f / kv_scale_val).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        kv_scale: Union[float, torch.Tensor] = kv_scale_val
    elif kv_scale_mode == "token":
        kv_scale_t = kv_f.abs().amax(dim=-1).clamp(min=1e-12) / _FP8_E4M3_MAX
        kv_fp8 = (
            (kv_f / kv_scale_t.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        )
        kv_scale = kv_scale_t
    else:
        raise ValueError(f"kv_scale_mode must be 'tensor' or 'token', got {kv_scale_mode!r}")

    if kv.ndim == 3:
        kv_fp8 = kv_fp8.unsqueeze(1)
    return q_fp8.contiguous(), kv_fp8.contiguous(), q_scale.contiguous(), kv_scale


def sparse_mla_fp8_fwd_func(
    q_fp8: torch.Tensor,
    kv_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: Union[float, torch.Tensor],
    topk_indices: torch.Tensor,
    attn_sink: Optional[torch.Tensor] = None,
    q_pe_fp8: Optional[torch.Tensor] = None,
    kv_pe_fp8: Optional[torch.Tensor] = None,
    kv_lora_rank: int = 512,
    scale: Optional[float] = None,
    has_rope: bool = False,
    return_lse: bool = False,
    fast_path: bool = False,
    kv_scale_max: Optional[float] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """CDNA4 (gfx950) native FP8 sparse-MLA forward attention.

    Supports both DSV4 single-latent (512-col) and DeepSeek-V3.2 / GLM-5.3 RoPE-tail
    (512 + 64 col) forms for 64 and 128 query heads, optional attention sinks, ``-1``-padded
    ``topk_indices``, and tensorwise or per-KV-token ``kv_scale``.
    """
    if not is_gfx950():
        raise NotImplementedError("sparse_mla_fp8_fwd_func is currently implemented for gfx950 only.")
    o, lse = sparse_mla_fp8_fwd_flydsl(
        q_fp8,
        kv_fp8,
        q_scale,
        kv_scale,
        topk_indices,
        attn_sink=attn_sink,
        q_pe_fp8=q_pe_fp8,
        kv_pe_fp8=kv_pe_fp8,
        kv_lora_rank=kv_lora_rank,
        scale=scale,
        has_rope=has_rope,
        fast_path=fast_path,
        kv_scale_max=kv_scale_max,
    )
    return (o, lse) if return_lse else o
