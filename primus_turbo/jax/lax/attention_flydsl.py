###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""JAX packed (THD, varlen) causal flash attention on the Primus-Turbo FlyDSL kernels (gfx950), jit/shard_map safe.

  flash_attn_varlen_flydsl(q[T,Hq,D], k[T,Hkv,D], v[T,Hkv,D], cu_seqlens[N+1] int32, max_seqlen, softmax_scale)
      -> out[T,Hq,D]
with a custom VJP. Every segment [cu[i], cu[i+1]) is an independent bottom-right causal document; zero-length
segments (fixed slot counts, as a static-shape caller passes them) are allowed. cu_seqlens stays on the device.

The kernels are the ones the PyTorch varlen path runs (flash_attn_fwd: dual-wave forward; flash_attn_bwd: odo ->
fused dK/dV body with dQ split-K partials -> dQ reduce), compiled at trace time with torch stand-ins and launched
from XLA through the generic FlyDSL trampoline (flydsl_launch.cc, see grouped_gemm_flydsl.py). The host-side
orchestration of the PyTorch backward is reproduced here with static shapes: the dQ partial workspace, the band
groups it is walked in when it outgrows its budget, and the dK/dV slot sums.

  segment_ids_to_cu_seqlens(segment_ids[B,S], num_segments) -> cu_seqlens[num_segments+1]
turns MaxText-style segment ids (runs of equal ids per row; any id, including 0 = padding, starts a new segment
at a change and at every row start) into packed cu_seqlens with a static segment count.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from primus_turbo.jax.lax.grouped_gemm_flydsl import _Kernel, flydsl_compile_only_supported

_LOG2E = math.log2(math.e)


# --------------------------------------------------------------------------------------------------------------
# Eligibility
# --------------------------------------------------------------------------------------------------------------
def unsupported_reason(q_shape, k_shape, dtype):
    """Why the FlyDSL varlen kernels cannot take these [T, H, D] shapes (None = supported)."""
    if dtype != jnp.bfloat16:
        return f"bf16 only, got {dtype}"
    _, hq, d = q_shape
    hkv = k_shape[1]
    if d not in (64, 128) or k_shape[2] != d:
        return f"head dim must be 64 or 128, got q {d} / k {k_shape[2]}"
    if hkv <= 0 or hq % hkv:
        return f"query heads {hq} must be a multiple of kv heads {hkv}"
    g = hq // hkv
    if g & (g - 1) or g > 256:
        return f"GQA group {g} must be a power of two <= 256"
    if (hq * d) % 128:
        return f"Hq*D={hq * d} must be a multiple of 128"
    try:
        compile_only = flydsl_compile_only_supported()
    except ImportError as e:
        return f"flydsl not importable ({e})"
    if not compile_only:
        # the kernels are compiled against stand-in tensors, which an older flyc.compile would also launch on
        return "needs flydsl >= 0.5.1 (flyc.compile(..., compile_only=True))"
    return None


# --------------------------------------------------------------------------------------------------------------
# Trace-time compile helpers (torch + flydsl are only needed here)
# --------------------------------------------------------------------------------------------------------------
def _torch():
    import torch

    return torch


_SCRATCH = {}


def _stand_in(torch, shape, dtype, dev):
    """A contiguous tensor of the real shape for the compile-time launch template (which records its pointer and
    layout; nothing runs at compile time). All stand-ins of a device are views of one shared scratch buffer, sized
    by the largest of them, so a compile costs one tensor's memory rather than the sum."""
    numel = 1
    for n in shape:
        numel *= n
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    buf = _SCRATCH.get(dev)
    if buf is None or buf.numel() < nbytes:
        buf = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{dev}")
        _SCRATCH[dev] = buf
    return buf[:nbytes].view(dtype).view(tuple(shape))


def _kernel(make_launch, make_args, buf_arg_idx, compile_fn):
    """_Kernel (compile on device 0, one engine per device, ABI template), then free the stand-in scratch."""
    try:
        return _Kernel(make_launch, make_args, buf_arg_idx=buf_arg_idx, compile_fn=compile_fn)
    finally:
        _SCRATCH.clear()
        _torch().cuda.empty_cache()


def _stream(torch):
    return torch.cuda.current_stream()


# Head dims up to this read a key-side bound on the scores (the forward's online-softmax reference, see
# flash_attn_fwd / triton score_bound.k_sq_norm_max): max_j ||k_j||^2 per (kv head, row chunk).
_SCORE_BOUND_HEAD_DIM_MAX = 64
_SCORE_BOUND_CHUNKS = 8


def _score_bound(D):
    return D <= _SCORE_BOUND_HEAD_DIM_MAX


def _k_sq_norm_max(k, n_chunks=_SCORE_BOUND_CHUNKS):
    """[T, G, D] -> fp32 [G * n_chunks]: max over each chunk of ceil(T / n_chunks) rows of ||k[row, g]||^2."""
    T, G, _ = k.shape
    sq = jnp.sum(jnp.square(k.astype(jnp.float32)), axis=-1)
    rows = -(-T // n_chunks)
    sq = jnp.pad(sq, ((0, rows * n_chunks - T), (0, 0)))
    return jnp.max(sq.reshape(n_chunks, rows, G), axis=1).T.reshape(-1)


def _fwd_block_m(D):
    return 64 if D == 64 else 128


@functools.lru_cache(maxsize=None)
def _fwd_kernel(T, N, max_seqlen, Hq, Hkv, D, scale, items=False):
    """Varlen forward: XLA buffers q, k, v, cu_q, cu_kv[, score_bound][, jobs] | out, lse. ``items``: one CTA per
    entry of a work list of live (head group, q block, segment) jobs (see _fwd_jobs) instead of the dense
    (head group, ceil(max_seqlen / BLOCK_M), slot) grid."""
    torch = _torch()
    import flydsl.compiler as flyc
    from flydsl.compiler.kernel_function import CompilationContext

    from primus_turbo.flydsl.attention import flash_attn_fwd as F

    # The PyTorch varlen forward's build (attention_flydsl_impl._fwd_module), with the softmax scale baked in.
    launcher = F.build_flash_attn_dualwave_swp_module(
        num_heads=Hq,
        head_dim=D,
        causal=True,
        dtype_str="bf16",
        num_kv_heads=Hkv,
        varlen=True,
        emit_lse=True,
        sm_scale=scale,
        waves_per_eu=2,
        dualwave_swp_enable_stagger=False,
        block_m=_fwd_block_m(D),
        items=items,
    )
    n_jobs = _fwd_n_jobs(launcher.traits, T, N) if items else 0

    def make_args(dev):
        bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32
        q = _stand_in(torch, (T, Hq, D), bf, dev)
        k = _stand_in(torch, (T, Hkv, D), bf, dev)
        v = _stand_in(torch, (T, Hkv, D), bf, dev)
        o = _stand_in(torch, (T, Hq, D), bf, dev)
        lse = _stand_in(torch, (T, Hq), f32, dev)
        cu_q = torch.zeros(N + 1, dtype=i32, device=f"cuda:{dev}")
        cu_k = torch.zeros(N + 1, dtype=i32, device=f"cuda:{dev}")
        sb = (
            torch.zeros(Hkv * _SCORE_BOUND_CHUNKS, dtype=f32, device=f"cuda:{dev}")
            if _score_bound(D)
            else None
        )
        sched = (torch.full((n_jobs,), -1, dtype=i32, device=f"cuda:{dev}"), n_jobs, 0) if items else None
        return launcher.positional(
            q,
            k,
            v,
            o,
            N,
            max_seqlen,
            debug_counts=lse,
            seq_len_kv=max_seqlen,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            score_bound=sb,
            sched=sched,
            stream=_stream(torch),
        )

    def compile_fn(launch, args):
        with CompilationContext.compile_hints(launch.hints):
            return flyc.compile(launch.jit_fn, *args, compile_only=True)

    # positional order (Q, K, V, O, DebugCounts, CuSeqQ, CuSeqKv, BlockTable, SINK, ScoreBound, Sched, ...scalars, stream)
    # XLA buffers: q, k, v, cu_q, cu_kv[, score_bound] | out, lse
    bufs = [0, 1, 2, 5, 6] + ([9] if _score_bound(D) else []) + ([10] if items else []) + [3, 4]
    kern = _kernel(lambda: launcher, make_args, bufs, compile_fn)
    kern.traits, kern.n_jobs = launcher.traits, n_jobs
    return kern


def _fwd_items_fit(N, max_seqlen, Hq, D):
    """Whether every forward job fits the work list's int32 encoding (flash_attn_fwd ITEM_*): head groups (at most
    Hq), q blocks of the longest segment (max_seqlen bounds it) and segment slots; otherwise the dense grid."""
    from primus_turbo.flydsl.attention import flash_attn_fwd as F

    return (
        Hq <= F.ITEM_HEAD_LIMIT
        and -(-max_seqlen // _fwd_block_m(D)) <= F.ITEM_QBLOCK_LIMIT
        and N <= F.ITEM_SEG_LIMIT
    )


def _fwd_n_jobs(traits, T, N):
    """Static bound on live forward jobs: head groups x (every q block of a packed axis + one partial per segment)."""
    groups = traits.NUM_HEADS_Q // traits.Q_HEADS_PER_WG
    return groups * (-(-T // traits.BLOCK_M) + N)


def _fwd_jobs(cu, kern):
    """Live (head group, q block, segment) jobs, longest kv walk (highest q block) first, -1 padded: int32."""
    from primus_turbo.flydsl.attention import flash_attn_fwd as F

    traits = kern.traits
    bm, groups = traits.BLOCK_M, traits.NUM_HEADS_Q // traits.Q_HEADS_PER_WG
    n_blocks = kern.n_jobs // groups
    lens = (cu[1:] - cu[:-1]).astype(jnp.int32)
    nqb = (lens + bm - 1) // bm
    ends = jnp.cumsum(nqb)
    idx = jnp.arange(n_blocks, dtype=jnp.int32)
    seg = jnp.clip(jnp.searchsorted(ends, idx, side="right"), 0, lens.shape[0] - 1).astype(jnp.int32)
    qb = idx - (ends[seg] - nqb[seg])
    live = idx < ends[-1]
    order = jnp.argsort(-jnp.where(live, qb, -1), stable=True)
    seg, qb, live = seg[order], qb[order], live[order]
    head = jnp.arange(groups, dtype=jnp.int32)
    job = head[None, :] | (qb[:, None] << F.ITEM_QBLOCK_SHIFT) | (seg[:, None] << F.ITEM_SEG_SHIFT)
    return jnp.where(live[:, None], job, -1).reshape(-1)


def _band_span(n_bands, band_bytes, num_xcd):
    """Bands per band-group pass (0 = one pass): flash_attn_bwd._band_span_for(..., whole=False) with the budget
    taken from PRIMUS_FLYDSL_ATTN_WSQ_BUDGET_GB (a ragged launch's last group may be partial)."""
    import primus_turbo.common.envs as envs

    budget = int(envs.PRIMUS_FLYDSL_ATTN_WSQ_BUDGET_GB * (1 << 30))
    if n_bands * band_bytes <= budget:
        return 0
    span = max(1, budget // band_bytes)
    return span - span % num_xcd if span >= num_xcd else span


@functools.lru_cache(maxsize=None)
def _bwd_plan(T, N, max_seqlen, Hq, Hkv, D, scale):
    """Static plan of the ragged backward (mirrors flydsl_varlen_backward's varlen branch)."""
    import primus_turbo.common.envs as envs
    from primus_turbo.flydsl.attention import flash_attn_bwd as B

    B._assert_fusable(Hq, D)
    f32 = envs.PRIMUS_FLYDSL_ATTN_DQ_F32  # fp32 dQ partials (see _get_bwd(wsq_f32=...))
    dkv_f32 = envs.PRIMUS_FLYDSL_ATTN_DKV_F32  # fp32 dK/dV q-split slots
    elem = 4 if f32 else 2
    block_kv = B._fuse_blockkv_for(max_seqlen, D, -1)
    q_split = B._fuse_qsplit_for(max_seqlen, T, Hkv, block_kv, -1)
    n_bands = (max_seqlen + block_kv - 1) // block_kv
    band_bytes = T * Hq * D * elem
    band_span = _band_span(n_bands, band_bytes, B._NUM_XCD)
    dkdv_l, odo_l = B._get_bwd(
        Hq,
        Hkv,
        D,
        scale,
        -1,
        q_split,
        block_kv,
        batch_size=N,
        sbhd=False,
        varlen=True,
        square=False,
        wsq_ring=0,
        band_span=band_span,
        wsq_f32=f32,
        dkv_f32=dkv_f32,
        g3k_raw=True,  # dQ's GEMM against raw K, sm applied in the fp32 reduce: no second rounding of K
    )
    pad = (B._WSQ_BAND_PAD if D == 128 else 0) // elem  # workspace elements
    n_slots = band_span or n_bands
    slab = T * Hq * D
    ws_elems = n_slots * (slab + pad)
    carry_elems = (T * Hq * D * 4 // elem) if band_span else 0  # fp32 carry, in workspace elements
    # static bound on live kv tiles (of one band group): every segment adds at most one partial tile
    n_tiles = -(-T // block_kv) + N
    return dict(
        n_tiles=n_tiles,
        n_items=n_tiles * q_split,
        B=B,
        dkdv_l=dkdv_l,
        odo_l=odo_l,
        block_kv=block_kv,
        q_split=q_split,
        n_bands=n_bands,
        band_span=band_span,
        n_groups=(-(-n_bands // band_span) if band_span else 1),
        slab=slab,
        pad=pad,
        ws_elems=ws_elems,
        carry_elems=carry_elems,
        dq_scale=dkdv_l.dq_scale,
        wsq_f32=f32,
        dkv_dtype=jnp.float32 if dkv_f32 else jnp.bfloat16,
        wsq_dtype=jnp.float32 if f32 else jnp.bfloat16,
        wsq_elem=elem,
    )


@functools.lru_cache(maxsize=None)
def _odo_kernel(T, N, max_seqlen, Hq, Hkv, D, scale):
    """delta = -rowsum(O * dO): XLA buffers out, do | delta[T, Hq] f32."""
    torch = _torch()
    plan = _bwd_plan(T, N, max_seqlen, Hq, Hkv, D, scale)
    odo_l = plan["odo_l"]

    def make_args(dev):
        o = _stand_in(torch, (T * Hq * D,), torch.bfloat16, dev)
        do = _stand_in(torch, (T * Hq * D,), torch.bfloat16, dev)
        delta = _stand_in(torch, (T * Hq,), torch.float32, dev)
        return (o, do, delta, delta, 1, T, _stream(torch))

    return _kernel(lambda: odo_l, make_args, [0, 1, 2], lambda l, a: l.compile(*a, compile_only=True))


@functools.lru_cache(maxsize=None)
def _dkdv_kernel(T, N, max_seqlen, Hq, Hkv, D, scale):
    """Fused dK/dV body (+ dQ partials). XLA buffers qf, k, v, do, lsef, delta, cu_q, cu_kv_or_band_row
    | ws_dk, ws_dv, ws_dq (first band group) or the same three as aliased inputs (later groups)."""
    torch = _torch()
    plan = _bwd_plan(T, N, max_seqlen, Hq, Hkv, D, scale)
    dkdv_l, qs, span = plan["dkdv_l"], plan["q_split"], plan["band_span"]
    seq_k = span * plan["block_kv"] if span else max_seqlen

    def make_args(dev):
        bf = torch.bfloat16
        qf = _stand_in(torch, (T * Hq * D,), bf, dev)
        k = _stand_in(torch, (T * Hkv * D,), bf, dev)
        v = _stand_in(torch, (T * Hkv * D,), bf, dev)
        do = _stand_in(torch, (T * Hq * D,), bf, dev)
        lsef = _stand_in(torch, (T * Hq,), torch.float32, dev)
        delta = _stand_in(torch, (T * Hq,), torch.float32, dev)
        dkv = torch.float32 if plan["dkv_dtype"] == jnp.float32 else bf
        wk = _stand_in(torch, (qs * T * Hkv * D,), dkv, dev)
        wv = _stand_in(torch, (qs * T * Hkv * D,), dkv, dev)
        cu_q = torch.zeros(N + 1, dtype=torch.int32, device=f"cuda:{dev}")
        cu_k = torch.zeros(N + 2 if span else N + 1, dtype=torch.int32, device=f"cuda:{dev}")
        wsq = _stand_in(
            torch, (Hq * D,), torch.float32 if plan["wsq_f32"] else bf, dev
        )  # ws_dq[0, 0]: rebased per band
        return (qf, k, v, do, lsef, delta, wk, wv, cu_q, cu_k, wsq, N, max_seqlen, seq_k, T, _stream(torch))

    # args: (Q, K, V, DO, LSE, DELTA, DK, DV, CuSeqQ, CuSeqKv, WSQ, batch_size, seq_len_q, seq_len_k, total_kv, stream)
    return _kernel(
        lambda: dkdv_l,
        make_args,
        [0, 1, 2, 3, 4, 5, 8, 9, 6, 7, 10],
        lambda l, a: l.compile(*a, compile_only=True),
    )


@functools.lru_cache(maxsize=None)
def _dkdv_items_kernel(T, N, max_seqlen, Hq, Hkv, D, scale):
    """The same fused body over a work list (flash_attn_bwd.build_flash_attn_bwd_dkdv_items_module). XLA buffers
    qf, k, v, do, lsef, delta, cu_q, cu_kv_or_band_row, items | ws_dk, ws_dv, ws_dq (or those three aliased)."""
    torch = _torch()
    plan = _bwd_plan(T, N, max_seqlen, Hq, Hkv, D, scale)
    B, span = plan["B"], plan["band_span"]
    launcher = B.build_flash_attn_bwd_dkdv_items_module(plan["dkdv_l"], Hkv)
    qs, n_items = plan["q_split"], plan["n_items"]
    seq_k = span * plan["block_kv"] if span else max_seqlen

    def make_args(dev):
        bf = torch.bfloat16
        qf = _stand_in(torch, (T * Hq * D,), bf, dev)
        k = _stand_in(torch, (T * Hkv * D,), bf, dev)
        v = _stand_in(torch, (T * Hkv * D,), bf, dev)
        do = _stand_in(torch, (T * Hq * D,), bf, dev)
        lsef = _stand_in(torch, (T * Hq,), torch.float32, dev)
        delta = _stand_in(torch, (T * Hq,), torch.float32, dev)
        dkv = torch.float32 if plan["dkv_dtype"] == jnp.float32 else bf
        wk = _stand_in(torch, (qs * T * Hkv * D,), dkv, dev)
        wv = _stand_in(torch, (qs * T * Hkv * D,), dkv, dev)
        cu_q = torch.zeros(N + 1, dtype=torch.int32, device=f"cuda:{dev}")
        cu_k = torch.zeros(N + 2 if span else N + 1, dtype=torch.int32, device=f"cuda:{dev}")
        wsq = _stand_in(torch, (Hq * D,), torch.float32 if plan["wsq_f32"] else bf, dev)
        items = torch.full((n_items,), -1, dtype=torch.int32, device=f"cuda:{dev}")
        return (
            qf,
            k,
            v,
            do,
            lsef,
            delta,
            wk,
            wv,
            cu_q,
            cu_k,
            wsq,
            items,
            n_items,
            max_seqlen,
            seq_k,
            T,
            _stream(torch),
        )

    # args: (Q, K, V, DO, LSE, DELTA, DK, DV, CuSeqQ, CuSeqKv, WSQ, ITEMS, n_items, seq_len_q, seq_len_k, total_kv, stream)
    return _kernel(
        lambda: launcher,
        make_args,
        [0, 1, 2, 3, 4, 5, 8, 9, 11, 6, 7, 10],
        lambda l, a: l.compile(*a, compile_only=True),
    )


def _bwd_items_fit(plan, N):
    """Whether every backward item fits the work list's int32 encoding (flash_attn_bwd _ITEM_*): segment slots, kv
    tiles of the longest segment within one band group, q splits; otherwise the dense grid."""
    B = plan["B"]
    return (
        N <= B._ITEM_SEG_LIMIT
        and (plan["band_span"] or plan["n_bands"]) <= 1 << B._ITEM_TILE_BITS
        and plan["q_split"] <= 1 << B._ITEM_SPLIT_BITS
    )


def _work_items(cu, plan, band_lo):
    """Live (segment, local kv tile, q split) items of one band group (band_lo: its first band; span 0 = all),
    longest causal walk first, padded with -1 to the static plan["n_items"]: int32 [n_items]."""
    from primus_turbo.flydsl.attention import flash_attn_bwd as B

    bkv, qs, span = plan["block_kv"], plan["q_split"], plan["band_span"]
    n_tiles = plan["n_tiles"]
    lens = (cu[1:] - cu[:-1]).astype(jnp.int32)
    tiles = (lens + bkv - 1) // bkv
    if span:
        tiles = jnp.clip(tiles - band_lo, 0, span)
    ends = jnp.cumsum(tiles)
    idx = jnp.arange(n_tiles, dtype=jnp.int32)
    seg = jnp.clip(jnp.searchsorted(ends, idx, side="right"), 0, lens.shape[0] - 1).astype(jnp.int32)
    local = idx - (ends[seg] - tiles[seg])
    live = idx < ends[-1]
    # causal walk of the tile: the q rows from the tile's first kv row to the segment's end
    work = jnp.where(live, lens[seg] - (local + band_lo) * bkv, -1)
    order = jnp.argsort(-work, stable=True)
    seg, local, live = seg[order], local[order], live[order]
    split = jnp.arange(qs, dtype=jnp.int32)
    item = (seg[:, None] << B._ITEM_SEG_SHIFT) | (local[:, None] << B._ITEM_TILE_SHIFT) | split[None, :]
    return jnp.where(live[:, None], item, -1).reshape(-1)


@functools.lru_cache(maxsize=None)
def _dqred_kernel(T, N, max_seqlen, Hq, Hkv, D, scale):
    """dQ reduce. XLA buffers ws_dq, cu_q, cu_kv_or_band_row | dq (+ carry when band groups run)."""
    torch = _torch()
    plan = _bwd_plan(T, N, max_seqlen, Hq, Hkv, D, scale)
    B, span = plan["B"], plan["band_span"]
    # Build the reduce exactly as _reduce_dq_partials does (it keys and builds on the same values).
    num_seg = N
    rpw_hd = Hq * D  # ragged: one row per work-group
    block, uc = (256, 1) if rpw_hd % 2048 == 0 else (None, None)
    launcher = B.build_flash_attn_bwd_dqred_module(
        num_heads=Hq,
        head_dim=D,
        batch_size=1,
        seq_len_q=T,
        block_kv=plan["block_kv"],
        sm_scale=plan["dq_scale"],
        block=block,
        rows_per_wg=1,
        uc=uc,
        bat_lo=0,
        n_bat=None,
        q_split=1,
        qsp_lo=0,
        n_qsp=None,
        causal_offset=0,
        window_left=-1,
        sbhd=False,
        band_pad=(B._WSQ_BAND_PAD if D == 128 else 0),
        band_ilv=1,
        band_ring=0,
        band_pair=0,
        varlen=True,
        num_seg=num_seg,
        band_span=span,
        wsq_f32=plan["wsq_f32"],
    )

    def make_args(dev):
        bf = torch.bfloat16
        ws0 = _stand_in(torch, (T * Hq * D,), torch.float32 if plan["wsq_f32"] else bf, dev)  # one band slab
        dq = _stand_in(torch, (T * Hq * D,), bf, dev)
        carry = _stand_in(torch, (T * Hq * D,), torch.float32, dev) if span else dq
        cu_q = torch.zeros(N + 1, dtype=torch.int32, device=f"cuda:{dev}")
        cu_k = torch.zeros(N + 2 if span else N + 1, dtype=torch.int32, device=f"cuda:{dev}")
        return (ws0, dq, carry, cu_q, cu_k, _stream(torch))

    # args: (WSQ, DQ, CARRY, CuSeqQ, CuSeqKv, stream)
    return _kernel(
        lambda: launcher, make_args, [0, 3, 4, 1, 2], lambda l, a: l.compile(*a, compile_only=True)
    )


# --------------------------------------------------------------------------------------------------------------
# Forward / backward
# --------------------------------------------------------------------------------------------------------------
def _static(q, k, cu_seqlens, max_seqlen, scale):
    T, Hq, D = q.shape
    return (T, cu_seqlens.shape[0] - 1, int(max_seqlen), Hq, k.shape[1], D, float(scale))


def _forward(q, k, v, cu, max_seqlen, scale):
    import primus_turbo.common.envs as envs

    key = _static(q, k, cu, max_seqlen, scale)
    T, N, _, Hq, _, D, _ = key
    items = envs.PRIMUS_FLYDSL_ATTN_FWD_ITEMS and _fwd_items_fit(N, int(max_seqlen), Hq, D)
    kern = _fwd_kernel(*key, items=items)
    extra = (_k_sq_norm_max(k),) if _score_bound(q.shape[-1]) else ()
    if items:
        extra += (_fwd_jobs(cu, kern),)
    out, lse = kern.call(
        (q, k, v, cu, cu) + extra,
        [jax.ShapeDtypeStruct(q.shape, q.dtype), jax.ShapeDtypeStruct((T, Hq), jnp.float32)],
        zero_ret=0b10,
    )
    return out, lse


def _band_rows(cu, n_bands, span):
    """cu_seqlens with each band group's first band appended (see flash_attn_bwd._cu_band_rows): [groups, N+2]."""
    lo = jnp.arange(0, n_bands, span, dtype=jnp.int32)
    rows = jnp.broadcast_to(cu.astype(jnp.int32)[None, :], (lo.shape[0], cu.shape[0]))
    return jnp.concatenate([rows, lo[:, None]], axis=1)


def _backward(q, k, v, out, lse, do, cu, max_seqlen, scale):
    import primus_turbo.common.envs as envs

    key = _static(q, k, cu, max_seqlen, scale)
    T, N, _, Hq, Hkv, D, _ = key
    plan = _bwd_plan(*key)
    qs, span = plan["q_split"], plan["band_span"]

    qf = (q.astype(jnp.float32) * (scale * _LOG2E)).astype(q.dtype)
    (delta,) = _odo_kernel(*key).call((out, do), [jax.ShapeDtypeStruct((T, Hq), jnp.float32)])
    lsef = lse * (-_LOG2E)

    use_items = envs.PRIMUS_FLYDSL_ATTN_ITEMS and _bwd_items_fit(plan, N)
    dkdv = _dkdv_items_kernel(*key) if use_items else _dkdv_kernel(*key)
    dqred = _dqred_kernel(*key)
    ws_shapes = [
        jax.ShapeDtypeStruct((qs, T, Hkv, D), plan["dkv_dtype"]),
        jax.ShapeDtypeStruct((qs, T, Hkv, D), plan["dkv_dtype"]),
        jax.ShapeDtypeStruct((plan["ws_elems"] + plan["carry_elems"],), plan["wsq_dtype"]),
    ]
    dq_shape = jax.ShapeDtypeStruct(q.shape, q.dtype)
    carry_off = plan["ws_elems"] * plan["wsq_elem"]  # bytes into the workspace allocation
    # The kv-side table: cu_seqlens itself, or (band groups) one row per group with its first band appended.
    rows = _band_rows(cu, plan["n_bands"], span) if span else cu
    row_bytes = (N + 2) * 4 if span else 0
    n_in = 9 if use_items else 8  # kernel inputs: qf, k, v, do, lsef, delta, cu_q, kv table[, items]
    s_wsq, s_cuq, s_cuk, s_dq, s_carry = dqred.buf_slot
    wk = wv = wsq = dq = None
    for g in range(plan["n_groups"]):
        ins = (qf, k, v, do, lsef, delta, cu, rows)
        if use_items:
            ins += (_work_items(cu, plan, g * span if span else 0),)
        off = [0] * 7 + [g * row_bytes] + [0] * (n_in - 8)
        if g == 0:
            # zero-filled dK/dV slots: a split with no q rows writes nothing (items) or zeros (dense grid)
            wk, wv, wsq = dkdv.call(ins, ws_shapes, zero_ret=0b011, ptr_off=off + [0, 0, 0])
        else:
            # the workspaces come back in (aliased to the outputs, not patched themselves)
            wk, wv, wsq = dkdv.call(
                ins + (wk, wv, wsq),
                ws_shapes,
                zero_ret=0,
                ptr_off=off + [0] * 6,
                buf_slot=list(dkdv.buf_slot[:n_in]) + [-1, -1, -1] + list(dkdv.buf_slot[n_in:]),
                aliases={n_in: 0, n_in + 1: 1, n_in + 2: 2},
            )
        if not span:
            (dq,) = dqred.call((wsq, cu, cu), [dq_shape])
        elif g == 0:
            # The workspace is both the partials (WSQ, its base) and the fp32 carry (CARRY, at carry_off), handed on
            # (aliased) to the next group; dq accumulates rows group by group.
            dq, wsq = dqred.call(
                (wsq, cu, rows),
                [dq_shape, ws_shapes[2]],
                ptr_off=[0, 0, g * row_bytes, 0, carry_off],
                buf_slot=[s_wsq, s_cuq, s_cuk, s_dq, s_carry],
                aliases={0: 1},
            )
        else:
            dq, wsq = dqred.call(
                (wsq, cu, rows, dq),
                [dq_shape, ws_shapes[2]],
                ptr_off=[0, 0, g * row_bytes, 0, 0, carry_off],
                buf_slot=[s_wsq, s_cuq, s_cuk, -1, s_dq, s_carry],
                aliases={0: 1, 3: 0},
            )
    dk = jnp.sum(wk.astype(jnp.float32), axis=0).astype(k.dtype)
    dv = jnp.sum(wv.astype(jnp.float32), axis=0).astype(v.dtype)
    return dq, dk, dv


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5))
def _attn(q, k, v, cu, max_seqlen, scale):
    return _forward(q, k, v, cu, max_seqlen, scale)[0]


def _attn_fwd(q, k, v, cu, max_seqlen, scale):
    out, lse = _forward(q, k, v, cu, max_seqlen, scale)
    return out, (q, k, v, cu, out, lse)


def _attn_bwd(max_seqlen, scale, res, do):
    q, k, v, cu, out, lse = res
    dq, dk, dv = _backward(q, k, v, out, lse, do.astype(q.dtype), cu, max_seqlen, scale)
    return dq, dk, dv, np.zeros(cu.shape, jax.dtypes.float0)


_attn.defvjp(_attn_fwd, _attn_bwd)


def flash_attn_varlen_flydsl(q, k, v, cu_seqlens, max_seqlen, softmax_scale=None):
    """Packed causal attention: q[T,Hq,D], k/v[T,Hkv,D] bf16; cu_seqlens[N+1] int32 on the device (non-decreasing,
    cu[0]=0, cu[N]=T); max_seqlen: static bound on every segment's length (the row length for packed rows).
    softmax_scale defaults to 1/sqrt(D). Differentiable in q, k, v."""
    reason = unsupported_reason(q.shape, k.shape, q.dtype)
    if reason is not None:
        raise ValueError(f"flash_attn_varlen_flydsl: {reason}")
    scale = 1.0 / math.sqrt(q.shape[-1]) if softmax_scale is None else float(softmax_scale)
    return _attn(q, k, v, cu_seqlens.astype(jnp.int32), int(max_seqlen), scale)


def segment_ids_to_cu_seqlens(segment_ids, num_segments):
    """[B, S] segment ids -> cu_seqlens[num_segments + 1] over the flattened B*S tokens.

    A segment starts at every row start and wherever the id changes; padding (any id, typically 0) is a segment of
    its own, so its tokens only see each other. Unused slots are zero-length segments at the end. If the batch holds
    more segments than num_segments, the last slot absorbs the rest (they then attend across their boundaries), so
    size num_segments for the worst case (rows x (max_segments_per_seq + 1))."""
    B, S = segment_ids.shape
    T = B * S
    seg = segment_ids.astype(jnp.int32)
    prev = jnp.concatenate([jnp.full((B, 1), -1, jnp.int32), seg[:, :-1]], axis=1)
    pos = jnp.arange(S, dtype=jnp.int32)[None, :]
    starts = jnp.cumsum(((seg != prev) | (pos == 0)).reshape(-1).astype(jnp.int32))
    # Segment i starts at the first token whose running start count reaches i + 1 (T for unused slots): one
    # compare-and-count over the tokens per slot, where jnp.nonzero lowers to a scatter several times slower.
    first = jnp.searchsorted(starts, jnp.arange(1, num_segments + 1, dtype=jnp.int32), method="compare_all")
    return jnp.concatenate([first.astype(jnp.int32), jnp.full((1,), T, jnp.int32)])
