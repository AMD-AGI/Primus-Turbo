###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL launchers for RL attention on gfx950 (primus_turbo/flydsl/attention/rl_attention_fwd.py).

The forward runs one of four builds of the same kernel, chosen by the call, all giving the same bits
for a token (verified bitwise on MI355X):

* plain causal self-attention (no mask, no window, contiguous, cu_seqlens_q is cu_seqlens_k): the
  built-in bottom-right causal path;
* everything else (masks, windows, paged caches, chunked prefill, decode): visibility intervals,
  with causal / window attention converted to intervals first;
* with at most PACK_MAX_Q query tokens per sequence, the rows of a workgroup are (token, head)
  pairs of one query group, so a K/V tile is read once per KV head;
* when a sequence has more keys than SEGMENT_SIZE, the keys are reduced in fixed segments merged
  in order (single-segment rows give the same bits as without), and packed decode, or a prefill
  chunk, with too few workgroups for the GPU splits the segments across programs and merges them
  in a second launch (prefill: one query head per workgroup).

The backward recomputes from the forward's output and LSE. Causal or windowed self-attention runs
Turbo's deterministic FlyDSL varlen backward (``rl_attention_bwd_flydsl``, for either RL backend),
with dsink from a separate pass (DSINK option); calls with visibility intervals run the Triton RL
backward.

Limits: bf16, head size 64 or 128, softmax_scale 1/sqrt(D), 64-key tiles (TILE_SIZE 0 or 64), pages
and SEGMENT_SIZE that are multiples of 64.

Compared with Turbo's stock FlyDSL forward, scores are scaled in fp32 after the QK MFMA instead of
pre-scaling Q in bf16, which keeps large logits accurate (max error vs fp32 0.015 instead of up to
1.2 on logits in the hundreds) at +8% (D=128) / +21% (D=64) causal forward time. SCORE_SCALE=bf16
builds the stock scoring instead (a bit-changing option: rollout and training must agree).
"""

import functools
from typing import Optional, Tuple

import torch
import triton

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.triton.attention.rl_attention_vis import rl_metadata_kernel

TILE = 64
PACK_MAX_Q = 16
DEFAULT_WAVE_ROWS = 16
DEFAULT_SEGMENT = 1024


def can_handle(q, k, block_table=None, softmax_scale=None, tile_size=0, segment_size=0, **kwargs) -> bool:
    head_size = q.shape[-1]
    return (
        is_gfx950()
        and q.dtype == torch.bfloat16
        and k.dtype == q.dtype
        and head_size in (64, 128)
        and (softmax_scale is None or abs(softmax_scale - head_size**-0.5) < 1e-6)
        and tile_size in (0, TILE)
        and segment_size % TILE == 0
        and (block_table is None or k.shape[1] % TILE == 0)
    )


@functools.lru_cache(maxsize=1)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def num_split_programs(base_programs: int, num_segments: int, device, forced: int = 0) -> int:
    """Split programs per (sequence, query block, KV head): about 8 programs per CU from the batch
    alone, and at least num_segments / 8 so a sequence of max_seqlen_k keys walks runs of at most
    8 segments. max_seqlen_k only bounds the count: a shorter sequence's runs shrink on the device
    and its spare programs exit at once, so a HIP graph captured at a graph-safe max_seqlen_k
    splits a short context as finely as one captured at its length."""
    if forced:
        return max(1, min(forced, num_segments))
    by_batch = -(-8 * _num_cus(device.index or 0) // max(base_programs, 1))
    return max(1, min(num_segments, max(by_batch, -(-num_segments // 8))))


@functools.lru_cache(maxsize=64)
def _module(
    num_q_heads, num_kv_heads, head_size, cross, vis, page_size, pack, sink, emit_lse, block_m, waves_per_eu,
    segment_tiles, split_mode, wave_rows=32, seq_major=False, kv_cache_aux=0, gqa_merge=None,
    q_prescale=False, lse_exact=False, implicit_vis=False,
):  # fmt: skip
    from primus_turbo.flydsl.attention.rl_attention_fwd import build_rl_flash_attn_module

    return build_rl_flash_attn_module(
        num_heads=num_q_heads,
        head_dim=head_size,
        causal=True,
        dtype_str="bf16",
        num_kv_heads=num_kv_heads,
        varlen=True,
        cross_seqlen=cross,
        emit_lse=emit_lse,
        window_left=-1,
        waves_per_eu=waves_per_eu,
        dualwave_swp_enable_stagger=False,
        block_m=block_m,
        has_vis=vis,
        page_size=page_size,
        gqa_pack=pack,
        has_sink=sink,
        segment_tiles=segment_tiles,
        split_mode=split_mode,
        rows_per_wave=wave_rows,
        seq_major=seq_major,
        kv_cache_aux=kv_cache_aux,
        gqa_merge=gqa_merge,
        q_prescale=q_prescale,
        lse_exact=lse_exact,
        implicit_vis=implicit_vis,
    )


# Packed decode builds: launch sequence-major, and load K / V with the non-temporal cache bits
# (gfx950 sc0 | nt): decode streams each key once, and default-cached loads were ~15% slower.
SEQ_MAJOR = True
KV_CACHE_AUX = 3


def _metadata(
    cu_seqlens_q, cu_seqlens_k, seq_lens, num_tokens, vis_lo, vis_hi, window_left, tokens_per_group
):
    """Key starts, intervals and group bounds in one launch: (cu_seqlens_k, lo, hi, group)."""
    device = cu_seqlens_q.device
    num_seqs = cu_seqlens_q.numel() - 1
    keys_are_lens = cu_seqlens_k is None
    starts = torch.empty(num_seqs + 1, dtype=torch.int32, device=device) if keys_are_lens else cu_seqlens_k
    has_mask = vis_lo is not None
    if not has_mask:
        vis_lo = torch.empty(num_tokens, dtype=torch.int32, device=device)
        vis_hi = torch.empty_like(vis_lo)
    group = torch.empty((num_tokens, 4), dtype=torch.int32, device=device)
    grid = max(num_tokens, num_seqs + 1 if keys_are_lens else 0)
    rl_metadata_kernel[(grid,)](
        cu_seqlens_q,
        seq_lens if keys_are_lens else cu_seqlens_k,
        vis_lo,
        vis_hi,
        starts,
        vis_lo,
        vis_hi,
        group,
        num_seqs,
        num_tokens,
        KEYS_ARE_LENS=keys_are_lens,
        HAS_MASK=has_mask,
        WINDOW_LEFT=window_left,
        TOKENS=tokens_per_group,
        SEQ_BLOCK=triton.next_power_of_2(num_seqs + 1),
    )
    return starts, vis_lo, vis_hi, group


def _row_stride(t: torch.Tensor, head_size: int) -> Optional[int]:
    """The token stride the kernel can take for ``t`` [..., tokens, heads, D]: heads packed in a
    row (head stride D, unit last stride), rows 16-byte aligned. None if a copy is needed."""
    if t.stride(-1) != 1 or (t.shape[-2] > 1 and t.stride(-2) != head_size) or t.data_ptr() % 16:
        return None
    row = t.stride(-3)
    if row % 8 or row < t.shape[-2] * head_size:
        return None
    return row


def _page_stride(t: torch.Tensor, row: int) -> Optional[int]:
    """Elements between consecutive pages of a paged cache ``t`` [pages, page, heads, D] with token
    stride ``row``: at least a page of rows (pages may be further apart, e.g. K and V pages
    alternating in one buffer), 16-byte aligned. None if a copy is needed."""
    page = t.stride(0) if t.shape[0] > 1 else t.shape[1] * row
    if page % 8 or page < t.shape[1] * row:
        return None
    return page


def _kv_with_stride(k: torch.Tensor, v: torch.Tensor, head_size: int):
    """K, V, their shared token stride and (paged caches) page stride. Strided views are read in
    place: K / V slices of a fused QKV projection, and caches whose K and V pages alternate in one
    buffer ([pages, 2, page, Hkv, D]). K and V share one token stride and one page stride in the
    kernel, so a layout it cannot address is copied to contiguous."""
    sk, sv = _row_stride(k, head_size), _row_stride(v, head_size)
    if sk is not None and sk == sv:
        if k.ndim == 3:
            return k, v, sk, None
        pk, pv = _page_stride(k, sk), _page_stride(v, sv)
        if pk is not None and pk == pv:
            return k, v, sk, pk
    k, v = k.contiguous(), v.contiguous()
    row = k.shape[-2] * head_size
    return k, v, row, (k.shape[1] * row if k.ndim == 4 else None)


def rl_attention_fwd_flydsl(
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
    """Same contract as rl_attention_fwd_triton. Schedule options (none changes the bits):
    ``block_m`` (64 / 128), ``waves_per_eu`` (1 / 2), ``mode`` ("fused" never splits the keys across
    programs, "split" splits packed decode whenever there are several segments), ``split_programs``
    (split programs per (sequence, query block, KV head); 0 = ``num_split_programs``) and ``pack``
    ("on" / "off" forces (token, head) rows); 0 / "auto"
    keeps the measured defaults. ``num_warps`` and ``num_stages`` belong to the Triton kernel."""
    lse_mode = lse  # the name lse is the LSE output below
    paged = block_table is not None
    num_tokens, num_q_heads, head_size = q.shape
    num_kv_heads = k.shape[-2]
    assert v.shape[-1] == head_size, "the FlyDSL RL forward needs equal q / v head sizes"
    k, v, stride_kv, stride_kv_page = _kv_with_stride(k, v, head_size)
    stride_q = _row_stride(q, head_size)
    if stride_q is None:
        q = q.contiguous()
        stride_q = num_q_heads * head_size
    if out is None:
        out = torch.empty((num_tokens, num_q_heads, head_size), dtype=q.dtype, device=q.device)
    elif _row_stride(out, head_size) is None:
        raise ValueError(
            "the FlyDSL RL forward writes out rows of [Hq, D] with unit last stride, 16-byte aligned"
        )
    stride_o = _row_stride(out, head_size)
    lse = torch.empty((num_tokens, num_q_heads) if return_lse else (0,), dtype=torch.float32, device=q.device)
    if num_tokens == 0:
        return out, lse
    num_seqs = cu_seqlens_q.numel() - 1
    group = num_q_heads // num_kv_heads
    rows = wave_rows or DEFAULT_WAVE_ROWS
    if rows not in (16, 32):
        raise ValueError(f"WAVE_ROWS must be 16 or 32, got {wave_rows}")
    if pack == "on" and rows % group:
        raise ValueError(f"PACK=on needs a GQA group size dividing {rows}, got {group}")
    builtin = (
        vis_lo is None and window_left < 0 and not paged and cu_seqlens_q is cu_seqlens_k and pack != "on"
    )
    if pack == "auto":
        pack = not builtin and int(max_seqlen_q) <= PACK_MAX_Q and rows % group == 0
    else:
        pack = pack == "on"
    if block_m not in (0, 64, 128) and not (rows == 16 and block_m == 32):
        raise ValueError(
            f"the FlyDSL RL forward supports BLOCK_M 64 or 128 (and 32 with WAVE_ROWS=16), got {block_m}"
        )
    segment = segment_size or DEFAULT_SEGMENT
    segment_tiles = segment // TILE if int(max_seqlen_k) > segment else 0
    if rows == 16:
        # Two waves of 16 rows for packed decode; otherwise as many waves as 64 rows give.
        packed_rows = int(max_seqlen_q) * group
        block_m = block_m or (32 if pack and packed_rows <= 32 else 64)
        wpe = waves_per_eu or 2
    elif segment_tiles and head_size == 128:
        # The outer segment state is register heavy at D=128: one wave per SIMD and 64-row blocks
        # are the fastest measured configuration, for packed decode as for prefill / training.
        block_m, wpe = block_m or 64, waves_per_eu or 1
    else:
        block_m, wpe = block_m or (128 if head_size == 128 else 64), waves_per_eu or 2
    num_q_blocks = (int(max_seqlen_q) * (group if pack else 1) + block_m - 1) // block_m
    window_fits = 0 <= window_left and window_left + int(max_seqlen_q) <= segment
    # The exact LSE sum is built into launches that emit an LSE (training), never split.
    lse_exact = lse_mode == "exact" and bool(return_lse)
    if lse_exact and rows != 16:
        raise ValueError("LSE=exact needs WAVE_ROWS=16 on the FlyDSL RL forward")
    if mode == "fused" or builtin or not segment_tiles or lse_exact or (mode == "auto" and window_fits):
        split = False
    elif mode == "split":
        split = True
    elif not pack:
        # Prefill splits below one fused workgroup per CU (the fused build puts two query heads of
        # an even group in one workgroup), without a window and with at most 8 query heads; split
        # was slower otherwise. MI355X, cold caches: Llama-3 8B TP4 chunk 2048 at 32768 keys
        # 968 -> 691 us, gpt-oss-120b TP8 full attention 0.48-0.59x; 16 query heads 1.4-2x, 128-key
        # windows 4-35x, 5000-token chunks (316 workgroups) 1.1-1.7x slower.
        heads_per_wg = 2 if group % 2 == 0 and 2 * (block_m // rows) <= 8 else 1
        workgroups = num_seqs * num_q_blocks * num_q_heads // heads_per_wg
        split = window_left < 0 and num_q_heads <= 8 and workgroups < _num_cus(q.device.index or 0)
    else:
        split = num_seqs * num_kv_heads * num_q_blocks < 2 * _num_cus(q.device.index or 0)
    # SPLIT programs run over KV heads (packed rows) or query heads (unpacked, one per workgroup).
    split_heads = num_kv_heads if pack else num_q_heads

    def build(split_mode):
        return _module(
            num_q_heads, num_kv_heads, head_size, not builtin, not builtin, k.shape[1] if paged else 0, pack,
            sinks is not None, bool(return_lse), block_m, wpe, segment_tiles, split_mode, rows,
            SEQ_MAJOR and pack and split_mode != 2, KV_CACHE_AUX if pack else 0,
            gqa_merge=False if split_mode and not pack else None, q_prescale=score_scale == "bf16",
            lse_exact=lse_exact and split_mode == 0, implicit_vis=implicit_vis,
        )  # fmt: skip

    # Unmasked causal paged calls (decode, chunked prefill) compute their intervals in the kernel
    # from the key counts: no metadata launch.
    implicit_vis = paged and vis_lo is None and window_left < 0
    kw = {}
    if implicit_vis:
        cu_seqlens_k = seq_lens
        kw.update(vis_lo=seq_lens, vis_hi=seq_lens, vis_group=seq_lens)
    elif not builtin:
        tokens_per_group = rows // group if pack else rows
        cu_seqlens_k, vis_lo, vis_hi, vis_group = _metadata(
            cu_seqlens_q, cu_seqlens_k, seq_lens if paged else None, num_tokens, vis_lo, vis_hi, window_left,
            tokens_per_group,
        )  # fmt: skip
        kw.update(vis_lo=vis_lo, vis_hi=vis_hi, vis_group=vis_group)
    if paged:
        kw.update(block_table=block_table, block_table_stride=block_table.stride(0))
    if return_lse:
        kw["debug_counts"] = lse
    kw.update(
        stride_kv_n=stride_kv,
        stride_kv_page=stride_kv_page,
        stride_q_n=stride_q,
        stride_o_n=stride_o,
        seq_len_kv=int(max_seqlen_k),
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_k,
        sink=sinks,
        score_bound=None,
        stream=torch.cuda.current_stream(),
    )
    if split:
        num_segments = (int(max_seqlen_k) + segment - 1) // segment
        programs = num_split_programs(
            num_seqs * split_heads * num_q_blocks, num_segments, q.device, split_programs
        )
        slots = num_segments + 1  # + the trash slot for stores outside a program's run
        per_thread = 2 + head_size * rows // 64
        threads = 64 * block_m // rows
        # One row per program; 2D so no dimension passes the launcher's int32.
        workspace = torch.empty(
            (slots * num_seqs * num_q_blocks * split_heads, threads * per_thread),
            dtype=torch.float32,
            device=q.device,
        )
        build(1)(q, k, v, out, num_seqs, int(max_seqlen_q), partial=workspace, split_programs=programs, **kw)
        build(2)(q, k, v, out, num_seqs, int(max_seqlen_q), partial=workspace, **kw)
    else:
        build(0)(q, k, v, out, num_seqs, int(max_seqlen_q), **kw)
    return out, lse


def can_handle_bwd(
    q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale=None, window_left=-1, vis_lo=None, **kwargs
) -> bool:
    """Turbo's deterministic FlyDSL varlen backward takes causal (optionally windowed)
    self-attention, with the shape limits Turbo's own dispatcher applies to it (power-of-two GQA
    group, Hq * D a multiple of 128, windows of at least 64 keys, scale 1/sqrt(D)); it has no
    visibility intervals."""
    from primus_turbo.pytorch.kernels.attention.attention_impl import (
        _MIN_FLYDSL_WINDOW,
        _gqa_group_ok,
        _scale_ok,
    )

    head_size = q.shape[-1]
    return (
        is_gfx950()
        and q.dtype == torch.bfloat16
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and head_size in (64, 128)
        and v.shape[-1] == head_size
        and vis_lo is None
        and _gqa_group_ok(q.shape[1], k.shape[1], head_size)
        and _scale_ok(softmax_scale, head_size)
        and (window_left is None or window_left < 0 or window_left >= _MIN_FLYDSL_WINDOW)
        and (cu_seqlens_q is cu_seqlens_k or torch.equal(cu_seqlens_q, cu_seqlens_k))
    )


def _sink_grad(
    dout, q, k, v, out, lse, cu_seqlens, max_seqlen, softmax_scale, window_left, sinks, dsink_mode
):
    """dsink [Hq] fp32: per-row terms (rl_attention_sink_grad.py) summed over tokens in fixed order."""
    from primus_turbo.triton.attention import rl_attention_sink_grad

    num_tokens, num_heads, head_size = q.shape
    part = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=q.device)
    if num_tokens == 0:
        return part.sum(0)
    if dsink_mode == "exact":
        block_m = 64
        grid = (cu_seqlens.numel() - 1, triton.cdiv(int(max_seqlen), block_m), num_heads)
        rl_attention_sink_grad.sink_grad_rows_exact_kernel[grid](
            part, q, k, v, dout, lse, sinks, cu_seqlens, float(softmax_scale),
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            dout.stride(0), dout.stride(1), lse.stride(0),
            NUM_HEADS=num_heads, QUERIES_PER_KV=num_heads // k.shape[1], HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            WINDOW=window_left + 1 if window_left is not None and window_left >= 0 else 0,
            BLOCK_M=block_m, BLOCK_N=64, num_warps=4,
        )  # fmt: skip
    else:
        block_t = 64
        rl_attention_sink_grad.sink_grad_rows_fast_kernel[(triton.cdiv(num_tokens, block_t), num_heads)](
            part, dout, out, lse, sinks, num_tokens,
            dout.stride(0), dout.stride(1), out.stride(0), out.stride(1), lse.stride(0),
            NUM_HEADS=num_heads, HEAD_SIZE=head_size, HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            BLOCK_T=block_t, num_warps=4,
        )  # fmt: skip
    return part.sum(0)


def rl_attention_bwd_flydsl(
    dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, window_left,
    vis_lo=None, vis_hi=None, sinks=None, dsink_mode="fast",
):  # fmt: skip
    """dq, dk, dv and dsink (None without sinks) from Turbo's FlyDSL varlen backward, recomputing
    from this forward's output and natural-log LSE; dq / dk / dv do not depend on the sink (the LSE
    includes it). dsink: "fast" from the bf16 output (~1e-3 relative error), "exact" recomputed in
    fp32 (about one more forward). Deterministic (fixed reduction order, no atomics)."""
    from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (
        flash_attn_varlen_flydsl_backward_impl,
    )

    dout, q, k, v, out, lse = (t.contiguous() for t in (dout, q, k, v, out, lse))
    dq, dk, dv = flash_attn_varlen_flydsl_backward_impl(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=(window_left if window_left is not None and window_left >= 0 else -1, 0),
        deterministic=True,
    )
    dsink = None
    if sinks is not None:
        dsink = _sink_grad(
            dout, q, k, v, out, lse, cu_seqlens_q, max_seqlen_q, softmax_scale, window_left, sinks, dsink_mode
        )
    return dq, dk, dv, dsink
