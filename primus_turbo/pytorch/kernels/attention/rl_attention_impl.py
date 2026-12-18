###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Backend selection for RL attention.

RL needs the rollout forward and the training forward to produce the same bits, so both must run
the same backend with the same reduction order. That rules out what other ops do here: no
per-shape auto-tuning across backends and no silent fallback. The backend is the ``BACKEND``
kernel option (TRITON by default, or FLYDSL on gfx950), and a backend that cannot take a call
raises. The two backends give different bits, so rollout and training must use the same one.

Each backend provides ``can_handle(**kwargs)``, ``fwd(**kwargs)`` and ``bwd(**kwargs)``; a new one
is an entry of ``_BACKENDS``. The forward receives the resolved kernel options as
keyword arguments (``tile_size``, ``segment_size``, ``block_m``, ``num_warps``, ``num_stages``,
``waves_per_eu``, ``mode``; 0 / "auto" = backend default).
"""

from typing import Optional, Tuple

import torch
import triton

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.attention.rl_attention_triton_impl import (
    SUPPORTED_DTYPES,
    rl_attention_bwd_triton,
    rl_attention_fwd_triton,
)
from primus_turbo.triton.attention.rl_attention_vis import rl_block_mask_kernel


def _rl_attention_bwd(dsink_mode: str = "fast", **kwargs):
    """The backward does not have to match any other call's bits, only be deterministic, so both
    backends take the fastest deterministic one that handles the call: Turbo's FlyDSL varlen
    backward on gfx950 (causal / windowed; dsink per ``dsink_mode``), else the Triton RL backward
    (dsink always recomputed in fp32)."""
    if is_gfx950():
        try:
            from primus_turbo.pytorch.kernels.attention import rl_attention_flydsl_impl as flydsl
        except ImportError:
            flydsl = None
        if flydsl is not None and flydsl.can_handle_bwd(**kwargs):
            return flydsl.rl_attention_bwd_flydsl(dsink_mode=dsink_mode, **kwargs)
    return rl_attention_bwd_triton(**kwargs)


class RLAttentionTritonBackend:
    @staticmethod
    def can_handle(q, k, **kwargs) -> bool:
        return q.dtype in SUPPORTED_DTYPES and k.dtype == q.dtype and q.shape[-1] <= 256

    fwd = staticmethod(rl_attention_fwd_triton)
    bwd = staticmethod(_rl_attention_bwd)


class RLAttentionFlydslBackend:
    """gfx950 FlyDSL forward (bf16, D 64 / 128). Imported on first use, so the Triton backend works
    without FlyDSL installed."""

    @staticmethod
    def can_handle(**kwargs) -> bool:
        from primus_turbo.pytorch.kernels.attention import rl_attention_flydsl_impl

        return rl_attention_flydsl_impl.can_handle(**kwargs)

    @staticmethod
    def fwd(**kwargs):
        from primus_turbo.pytorch.kernels.attention import rl_attention_flydsl_impl

        return rl_attention_flydsl_impl.rl_attention_fwd_flydsl(**kwargs)

    bwd = staticmethod(_rl_attention_bwd)


_BACKENDS = {BackendType.TRITON: RLAttentionTritonBackend, BackendType.FLYDSL: RLAttentionFlydslBackend}
BACKEND_NAMES = tuple(b.name for b in _BACKENDS)


def _select(backend: str, **kwargs):
    if backend not in BACKEND_NAMES:
        raise ValueError(f"RL attention BACKEND must be one of {BACKEND_NAMES}, got {backend!r}")
    impl = _BACKENDS[BackendType[backend]]
    if not impl.can_handle(**kwargs):
        raise ValueError(f"RL attention backend {backend} cannot handle these inputs")
    return impl


@torch.library.custom_op("primus_turbo::rl_attention_fwd_impl", mutates_args=(), device_types="cuda")
def rl_attention_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor],
    seq_lens: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    window_left: int,
    vis_lo: Optional[torch.Tensor],
    vis_hi: Optional[torch.Tensor],
    sinks: Optional[torch.Tensor],
    return_lse: bool,
    split_mode: str,
    tile_size: int,
    segment_size: int,
    block_m: int,
    num_warps: int,
    num_stages: int,
    waves_per_eu: int,
    split_programs: int,
    pack: str,
    wave_rows: int,
    backend: str,
    score_scale: str = "fp32",
    lse: str = "fast",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """out [num_tokens, Hq, Dv] and the natural-log LSE [num_tokens, Hq] fp32 (shape [0] unless
    ``return_lse``)."""
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seq_lens=seq_lens,
        block_table=block_table,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        window_left=window_left,
        vis_lo=vis_lo,
        vis_hi=vis_hi,
        sinks=sinks,
        return_lse=return_lse,
        mode=split_mode,
        tile_size=tile_size,
        segment_size=segment_size,
        block_m=block_m,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
        split_programs=split_programs,
        pack=pack,
        wave_rows=wave_rows,
        score_scale=score_scale,
        lse=lse,
    )
    return _select(backend, **kwargs).fwd(**kwargs)


@rl_attention_fwd_impl.register_fake
def _rl_attention_fwd_impl_meta(
    q, k, v, cu_seqlens_q, cu_seqlens_k, seq_lens, block_table, max_seqlen_q, max_seqlen_k,
    softmax_scale, window_left, vis_lo, vis_hi, sinks, return_lse, split_mode, tile_size, segment_size,
    block_m, num_warps, num_stages, waves_per_eu, split_programs, pack, wave_rows, backend, score_scale="fp32", lse="fast",
):  # fmt: skip
    num_tokens, num_q_heads, _ = q.shape
    lse_shape = (num_tokens, num_q_heads) if return_lse else (0,)
    return q.new_empty((num_tokens, num_q_heads, v.shape[-1])), q.new_empty(lse_shape, dtype=torch.float32)


@torch.library.custom_op(
    "primus_turbo::rl_attention_fwd_out_impl", mutates_args=("out",), device_types="cuda"
)
def rl_attention_fwd_out_impl(
    out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor],
    seq_lens: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    window_left: int,
    vis_lo: Optional[torch.Tensor],
    vis_hi: Optional[torch.Tensor],
    sinks: Optional[torch.Tensor],
    split_mode: str,
    tile_size: int,
    segment_size: int,
    block_m: int,
    num_warps: int,
    num_stages: int,
    waves_per_eu: int,
    split_programs: int,
    pack: str,
    wave_rows: int,
    backend: str,
    score_scale: str = "fp32",
    lse: str = "fast",
) -> None:
    """The forward written into ``out`` [num_tokens, Hq, Dv], a caller's buffer (no LSE)."""
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seq_lens=seq_lens,
        block_table=block_table,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        window_left=window_left,
        vis_lo=vis_lo,
        vis_hi=vis_hi,
        sinks=sinks,
        return_lse=False,
        mode=split_mode,
        tile_size=tile_size,
        segment_size=segment_size,
        block_m=block_m,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
        split_programs=split_programs,
        pack=pack,
        wave_rows=wave_rows,
        score_scale=score_scale,
        lse=lse,
    )
    _select(backend, **kwargs).fwd(out=out, **kwargs)


@rl_attention_fwd_out_impl.register_fake
def _rl_attention_fwd_out_impl_meta(
    out, q, k, v, cu_seqlens_q, cu_seqlens_k, seq_lens, block_table, max_seqlen_q, max_seqlen_k,
    softmax_scale, window_left, vis_lo, vis_hi, sinks, split_mode, tile_size, segment_size,
    block_m, num_warps, num_stages, waves_per_eu, split_programs, pack, wave_rows, backend, score_scale="fp32", lse="fast",
):  # fmt: skip
    return None


@torch.library.custom_op("primus_turbo::rl_attention_bwd_impl", mutates_args=(), device_types="cuda")
def rl_attention_bwd_impl(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    window_left: int,
    vis_lo: Optional[torch.Tensor],
    vis_hi: Optional[torch.Tensor],
    sinks: Optional[torch.Tensor],
    backend: str,
    dsink_mode: str = "fast",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """dq, dk, dv, and dsink [Hq] fp32 (shape [0] without sinks, since the schema returns a fixed
    number of tensors)."""
    kwargs = dict(
        dout=dout,
        q=q,
        k=k,
        v=v,
        out=out,
        lse=lse,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        window_left=window_left,
        vis_lo=vis_lo,
        vis_hi=vis_hi,
        sinks=sinks,
    )
    dq, dk, dv, dsink = _select(backend, **kwargs).bwd(dsink_mode=dsink_mode, **kwargs)
    if dsink is None:
        dsink = q.new_empty((0,), dtype=torch.float32)
    return dq, dk, dv, dsink


@rl_attention_bwd_impl.register_fake
def _rl_attention_bwd_impl_meta(
    dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    softmax_scale, window_left, vis_lo, vis_hi, sinks, backend, dsink_mode="fast",
):  # fmt: skip
    dsink_shape = (q.shape[1],) if sinks is not None else (0,)
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        q.new_empty(dsink_shape, dtype=torch.float32),
    )


@torch.library.custom_op("primus_turbo::rl_block_mask_impl", mutates_args=(), device_types="cuda")
def rl_block_mask_impl(
    lo: torch.Tensor,
    hi: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    keys: torch.Tensor,
    keys_are_lens: bool,
    window_left: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sequence positions lo / hi [num_tokens] -> global key indices (int32), with the key starts
    from cu_seqlens_k, or from the per-sequence key counts with ``keys_are_lens``, and a left
    window when ``window_left`` >= 0 (see ``rl_block_mask_kernel``)."""
    num_tokens = lo.numel()
    num_seqs = cu_seqlens_q.numel() - 1
    out_lo = torch.empty(num_tokens, dtype=torch.int32, device=lo.device)
    out_hi = torch.empty_like(out_lo)
    if num_tokens:
        block = 32
        rl_block_mask_kernel[(triton.cdiv(num_tokens, block),)](
            lo, hi, cu_seqlens_q, keys, out_lo, out_hi, num_seqs, num_tokens, window_left,
            KEYS_ARE_LENS=keys_are_lens, SEQ_BLOCK=triton.next_power_of_2(max(num_seqs, 1)), BLOCK=block,
        )  # fmt: skip
    return out_lo, out_hi


@rl_block_mask_impl.register_fake
def _rl_block_mask_impl_meta(lo, hi, cu_seqlens_q, keys, keys_are_lens, window_left):
    return lo.new_empty(lo.shape, dtype=torch.int32), lo.new_empty(lo.shape, dtype=torch.int32)
