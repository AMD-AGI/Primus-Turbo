###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton launchers for RL attention (primus_turbo/triton/attention/rl_attention_{fwd,bwd}.py).

Two kinds of kernel options, kept apart on purpose:

* ``tile_size`` (KV tile) and ``segment_size`` (KV segment length) set the order of every
  floating-point reduction a row performs. They must be the same for rollout and training of one
  model, and are never derived from the batch. 0 picks the default: tile 64 (32 for head size >
  128), segment 1024.
* ``block_m``, ``num_warps``, ``num_stages``, ``waves_per_eu`` and ``mode`` only schedule work. 0 (or
  "auto") follows the shape; every choice gives the same bits. The one measured constraint is that
  warps tile only the rows of the score tile, so ``num_warps`` is clamped to BLOCK_M / 16 when
  BLOCK_M > 16: warps that also split the columns change the bits.
"""

import functools
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton

from primus_turbo.triton.attention import rl_attention_bwd, rl_attention_fwd

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def reduce_order(head_size: int, tile_size: int = 0, segment_size: int = 0) -> Tuple[int, int]:
    tile = tile_size or (32 if head_size > 128 else 64)
    segment = segment_size or 1024
    if tile < 16 or tile & (tile - 1) or segment % tile:
        raise ValueError(f"TILE_SIZE ({tile}) must be a power of 2 >= 16 dividing SEGMENT_SIZE ({segment})")
    return tile, segment


@dataclass(frozen=True)
class _Launch:
    block_m: int
    num_warps: int
    num_stages: int
    waves_per_eu: int


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _block_m(queries_per_kv: int, mode: str, max_seqlen_q: int, forced: int = 0, head_size: int = 128) -> int:
    """Rows per program, a multiple of the GQA group so a block never splits a token."""
    group = triton.next_power_of_2(queries_per_kv)
    if forced:
        if forced & (forced - 1) or forced < 16:
            raise ValueError(f"BLOCK_M must be a power of 2 >= 16, got {forced}")
        return max(forced, group)
    if max_seqlen_q <= 16:
        return max(16, group)
    if mode == "split":
        return max(64, group)
    if max_seqlen_q < 1024 or head_size >= 128:
        return max(128, group)
    return max(256, group)


def _launch(
    queries_per_kv: int,
    mode: str,
    max_seqlen_q: int,
    split_programs: int = 0,
    block_m: int = 0,
    num_warps: int = 0,
    num_stages: int = 0,
    waves_per_eu: int = 0,
    head_size: int = 128,
) -> _Launch:
    """Defaults tuned on MI355X (D=128, GQA 4, bf16), decode first; nonzero arguments override."""
    block_m = _block_m(queries_per_kv, mode, max_seqlen_q, block_m, head_size)
    # Split decode, MI355X cold caches: with few programs a program's walk over its segment's
    # dependent page loads sets the time, and deeper pipelining halves it at head size 128
    # (B <= 16 at 4k keys 50 -> 25 us); with many programs head size 64 still gains (3-12%).
    if block_m <= 16 and mode == "split" and split_programs > 512 and head_size > 64:
        launch = _Launch(block_m, num_warps=2, num_stages=1, waves_per_eu=2)
    elif block_m <= 16 and mode == "split" and split_programs > 512:
        launch = _Launch(block_m, num_warps=4, num_stages=3, waves_per_eu=4)
    elif block_m <= 16 and mode == "split":
        launch = _Launch(block_m, num_warps=4, num_stages=3, waves_per_eu=2)
    elif block_m <= 16:
        launch = _Launch(block_m, num_warps=2, num_stages=3, waves_per_eu=1)
    else:
        launch = _Launch(block_m, num_warps=8, num_stages=2, waves_per_eu=2 if block_m <= 128 else 1)
    warps = num_warps or launch.num_warps
    if block_m > 16:
        warps = min(warps, block_m // 16)
    return _Launch(block_m, warps, num_stages or launch.num_stages, waves_per_eu or launch.waves_per_eu)


def _max_offset(t: torch.Tensor) -> int:
    """The largest element offset a view reaches from its first element. Views into a larger buffer
    (K and V pages interleaved in one cache) reach past their own element count."""
    return sum((n - 1) * st for n, st in zip(t.shape, t.stride()) if n > 0)


def _choose_mode(
    mode: str,
    num_q_blocks: int,
    num_kv_heads: int,
    num_segments: int,
    max_seqlen_q: int,
    device,
    queries_per_kv: int = 1,
    head_size: int = 128,
    windowed: bool = False,
) -> str:
    """Keys over several segments are split across programs when the fused grid is too small for the
    GPU (fewer than 2 programs per CU). Decode (at most 16 query tokens per sequence) also splits
    when a KV head serves 8 or more query heads or the head size is 64 or less: there one fused
    program per (sequence, KV head) walking the whole context was 1.1-1.7x slower than split at
    batch 64-256 and context 4k-32k (MI355X; e.g. gpt-oss-120b full attention, Qwen3-32B), while
    Llama-3 8B (4 query heads per KV head, D 128) stays fused.

    Prefill splits only below one fused program per CU, without a window and with at most 8 query
    heads: the split's fp32 partials (query heads x segments x head size per token) and its smaller
    query blocks cost more than the parallelism gains otherwise. MI355X, cold caches: Llama-3 8B
    TP4 chunk 2048 at 32768 keys 815 -> 529 us, gpt-oss-120b TP8 full attention chunk 2048 at 32768
    1.0 -> 0.36 of fused; split was slower with 16 query heads (Llama-3 8B TP2, Qwen3-32B TP4,
    1.1-1.3x), with a 128-key window (gpt-oss-120b, 1.4-3x) and at one program per CU (gpt-oss TP8
    chunk 8192 at 32768, 1.28x)."""
    if mode != "auto":
        return mode
    if num_segments <= 1:
        return "fused"
    programs, cus = num_q_blocks * num_kv_heads, _num_cus(device.index or 0)
    if max_seqlen_q > 16:
        few_heads = num_kv_heads * queries_per_kv <= 8
        return "split" if programs < cus and not windowed and few_heads else "fused"
    if programs < 2 * cus:
        return "split"
    return "split" if queries_per_kv >= 8 or head_size <= 64 else "fused"


def _sliding_window(window_left: int) -> int:
    """Kernel constexpr: a row at position p sees keys (p - SLIDING_WINDOW, p]; 0 means no window."""
    return window_left + 1 if window_left is not None and window_left >= 0 else 0


def rl_attention_fwd_triton(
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
    mode: str = "auto",
    tile_size: int = 0,
    segment_size: int = 0,
    block_m: int = 0,
    num_warps: int = 0,
    num_stages: int = 0,
    waves_per_eu: int = 0,
    split_programs: int = 0,
    pack: str = "auto",
    wave_rows: int = 0,
    out: Optional[torch.Tensor] = None,
    score_scale: str = "fp32",
    lse: str = "fast",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward over a paged cache (``block_table`` and ``seq_lens``) or contiguous K/V
    (``cu_seqlens_k``). With visibility, ``cu_seqlens_k`` gives each sequence's first global key
    index in both layouts. Returns out (``out`` if given, [num_tokens, Hq, Dv] with a unit last
    stride) and the natural-log LSE (empty unless ``return_lse``). Kernel options are described
    in the module docstring."""
    paged = block_table is not None
    if paged:
        assert seq_lens is not None and k.ndim == 4
        _, block_size, num_kv_heads, head_size = k.shape
    else:
        assert cu_seqlens_k is not None and k.ndim == 3
        _, num_kv_heads, head_size = k.shape
        block_size = 1
    has_vis = vis_lo is not None
    if has_vis and paged and cu_seqlens_k is None:
        # Global key indices of a paged cache start at the exclusive cumulative sum of seq_lens.
        cu_seqlens_k = torch.nn.functional.pad(torch.cumsum(seq_lens, 0, dtype=torch.int32), (1, 0))
    assert not has_vis or cu_seqlens_k is not None, "visibility needs cu_seqlens_k (key starts)"
    num_tokens, num_q_heads, q_head_size = q.shape
    assert q_head_size == head_size and num_q_heads % num_kv_heads == 0
    assert q.dtype in SUPPORTED_DTYPES and k.dtype == q.dtype and v.dtype == q.dtype
    v_head_size = v.shape[-1]
    queries_per_kv = num_q_heads // num_kv_heads
    num_seqs = cu_seqlens_q.numel() - 1

    tile_size, segment_size = reduce_order(head_size, tile_size, segment_size)
    if mode not in ("auto", "fused", "split"):
        raise ValueError(f"MODE must be auto, fused or split, got {mode!r}")
    if score_scale != "fp32":
        raise ValueError(
            f"the TRITON RL backend scales scores in fp32 only (SCORE_SCALE=fp32), got {score_scale!r}"
        )
    num_segments = triton.cdiv(max(int(max_seqlen_k), 1), segment_size)
    if mode == "auto" and 0 <= window_left and window_left + int(max_seqlen_q) <= segment_size:
        mode = "fused"  # the window reads at most two segments; split programs would find no keys
    probe = _launch(queries_per_kv, "fused", int(max_seqlen_q), block_m=block_m, head_size=head_size)
    probe_blocks = num_tokens // (probe.block_m // queries_per_kv) + num_seqs
    mode = _choose_mode(
        mode,
        probe_blocks,
        num_kv_heads,
        num_segments,
        int(max_seqlen_q),
        q.device,
        queries_per_kv,
        head_size,
        windowed=window_left is not None and window_left >= 0,
    )
    launch = _launch(
        queries_per_kv,
        mode,
        int(max_seqlen_q),
        split_programs=probe_blocks * num_kv_heads * num_segments,
        block_m=block_m,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
        head_size=head_size,
    )
    block_q = launch.block_m // queries_per_kv
    num_q_blocks = num_tokens // block_q + num_seqs

    if out is None:
        out = torch.empty((num_tokens, num_q_heads, v_head_size), dtype=q.dtype, device=q.device)
    lse_shape = (num_tokens, num_q_heads) if return_lse else (0,)
    lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    if num_tokens == 0:
        return out, lse

    dummy = cu_seqlens_q
    bt = block_table if paged else dummy
    common = dict(
        q_ptr=q,
        k_ptr=k,
        v_ptr=v,
        block_tables_ptr=bt,
        seq_lens_ptr=seq_lens if paged else dummy,
        cu_k_ptr=cu_seqlens_k if cu_seqlens_k is not None else dummy,
        cu_q_ptr=cu_seqlens_q,
        vis_lo_ptr=vis_lo if has_vis else dummy,
        vis_hi_ptr=vis_hi if has_vis else dummy,
        sink_ptr=sinks if sinks is not None else dummy,
        scale=float(softmax_scale),
        num_seqs=num_seqs,
        block_table_stride=bt.stride(0) if paged else 0,
        stride_q0=q.stride(0),
        stride_q1=q.stride(1),
        stride_k0=k.stride(0),
        stride_k1=k.stride(1) if paged else 0,
        stride_k2=k.stride(-2),
        stride_k3=k.stride(-1),
        stride_v0=v.stride(0),
        stride_v1=v.stride(1) if paged else 0,
        stride_v2=v.stride(-2),
        stride_v3=v.stride(-1),
        NUM_Q_HEADS=num_q_heads,
        QUERIES_PER_KV=queries_per_kv,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
        V_HEAD_SIZE=v_head_size,
        V_HEAD_SIZE_PADDED=triton.next_power_of_2(v_head_size),
        PAGED=paged,
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size,
        TILES_PER_SEGMENT=segment_size // tile_size,
        SLIDING_WINDOW=_sliding_window(window_left),
        BLOCK_M=launch.block_m,
        BLOCK_Q=block_q,
        OFFSETS_64=max(_max_offset(k), _max_offset(v)) >= 2**31,
        KV_CACHE_MODIFIER=".cg" if int(max_seqlen_q) <= 1 else "",
        HAS_VIS=has_vis,
        # Long walks only (no window, prefill / training blocks): with a window or in decode a block
        # walks a few tiles and the extra loops cost more than the masks they skip.
        OPEN_TILES=_sliding_window(window_left) == 0 and launch.block_m > 16,
    )
    opts = dict(
        num_warps=launch.num_warps,
        num_stages=launch.num_stages,
        waves_per_eu=launch.waves_per_eu,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=False,
    )
    lse_arg = lse if return_lse else out

    if mode == "fused":
        rl_attention_fwd.attention_fwd_fused_kernel[(num_kv_heads, num_q_blocks)](
            out_ptr=out,
            lse_ptr=lse_arg,
            stride_o0=out.stride(0),
            stride_o1=out.stride(1),
            STORE_LSE=return_lse,
            HAS_SINK=sinks is not None,
            **common,
            **opts,
        )
    elif mode == "split":
        vd_pad = triton.next_power_of_2(v_head_size)
        segm_m = torch.empty((num_tokens, num_q_heads, num_segments), dtype=torch.float32, device=q.device)
        segm_l = torch.empty_like(segm_m)
        segm_acc = torch.empty(
            (num_tokens, num_q_heads, num_segments, vd_pad), dtype=torch.float32, device=q.device
        )
        rl_attention_fwd.attention_fwd_split_kernel[(num_q_blocks, num_kv_heads, num_segments)](
            segm_m_ptr=segm_m,
            segm_l_ptr=segm_l,
            segm_acc_ptr=segm_acc,
            num_segments=num_segments,
            **common,
            **opts,
        )
        rl_attention_fwd.attention_fwd_reduce_kernel[(num_tokens, num_kv_heads)](
            out_ptr=out,
            lse_ptr=lse_arg,
            segm_m_ptr=segm_m,
            segm_l_ptr=segm_l,
            segm_acc_ptr=segm_acc,
            seq_lens_ptr=common["seq_lens_ptr"],
            cu_k_ptr=common["cu_k_ptr"],
            cu_q_ptr=cu_seqlens_q,
            vis_lo_ptr=common["vis_lo_ptr"],
            vis_hi_ptr=common["vis_hi_ptr"],
            sink_ptr=common["sink_ptr"],
            num_seqs=num_seqs,
            stride_o0=out.stride(0),
            stride_o1=out.stride(1),
            num_segments=num_segments,
            NUM_Q_HEADS=num_q_heads,
            QUERIES_PER_KV=queries_per_kv,
            GROUP_PADDED=triton.next_power_of_2(queries_per_kv),
            V_HEAD_SIZE=v_head_size,
            V_HEAD_SIZE_PADDED=vd_pad,
            PAGED=paged,
            SEGMENT_SIZE=segment_size,
            SLIDING_WINDOW=_sliding_window(window_left),
            STORE_LSE=return_lse,
            HAS_VIS=has_vis,
            HAS_SINK=sinks is not None,
            num_warps=1,
            enable_fp_fusion=False,
        )
    else:
        raise ValueError(f"unknown RL attention mode {mode!r}")
    return out, lse


def rl_attention_bwd_triton(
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Varlen backward: dq, dk, dv, and dsink ([num_q_heads] fp32, or None without sinks).
    Deterministic: no atomics, and dsink is a fixed-shape torch reduction."""
    dout = dout.contiguous()
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dsink = torch.empty(sinks.shape, dtype=torch.float32, device=q.device) if sinks is not None else None
    rl_attention_bwd.flash_attn_onekernel_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        dq,
        dk,
        dv,
        None,
        softmax_scale,
        None,
        True,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        0.0,
        sink=sinks,
        dsink=dsink,
        sliding_window=window_left if window_left is not None and window_left >= 0 else 0,
        visibility=(vis_lo, vis_hi) if vis_lo is not None else None,
    )
    return dq, dk, dv, dsink
