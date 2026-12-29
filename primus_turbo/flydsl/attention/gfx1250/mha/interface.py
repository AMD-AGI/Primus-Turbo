###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Host entry points of the gfx1250 flash-attention forward and backward.

Both take BSHD tensors on one device: q/o/do [B, Sq, Hq, D], k/v [B, Skv, Hkv, D], bf16 and
contiguous, with Hq a multiple of Hkv (GQA). The forward returns lse as [B, Hq, Sq] fp32 in
natural log, which is exactly what the backward consumes. causal is bottom-right: query i
attends keys j <= i + (Skv - Sq). ``window_left >= 0`` (causal only) adds a sliding window:
query i attends keys [i + (Skv - Sq) - window_left, i + (Skv - Sq)], flash-attn's
``window_size=(window_left, 0)``.

The supported range is ``unsupported_reason``'s: head_dim in ``HEAD_DIMS``, Hq / Hkv in
``GQA_RATIOS``, no empty dimension, q and k each at most 1 GiB (``MAX_TENSOR_BYTES``) and
within the launch grid (``MAX_GRID_YZ``), and a window only with causal; causal also needs
Sq <= Skv, Sq a multiple of 64 and Skv of 32, while full attention takes any lengths (its
backward runs on them zero-padded to those multiples). Both entry points raise ValueError
outside it.

Importing this module raises ImportError unless flydsl satisfies
``flydsl_version.FLYDSL_REQUIREMENT`` (``>=0.3.4.1,!=0.4.*,<0.6``).
"""

import math
from typing import Optional

import torch

from .flydsl_version import require_flydsl

require_flydsl()

from . import flash_attn_bwd_fused_kernel as _fused
from . import flash_attn_bwd_kernel as _bwd
from . import flash_attn_fwd_kernel as _fwd
from .flash_attn_utils import _run_compiled

HEAD_DIMS = _bwd.HEAD_DIMS
if _fwd.HEAD_DIMS != HEAD_DIMS:
    raise ImportError(f"forward head_dims {_fwd.HEAD_DIMS} != backward head_dims {HEAD_DIMS}")
# The dQ kernels consume query tiles of BLOCK_Q (k_dq_sp) / DQ_BQW (k_dqg) and launch
# sq // tile of them, so a remainder would leave a tile uncomputed and write past the end;
# k_dkdv streams query pairs of 32 rows. k_dkdv owns kv tiles of BLOCK_KV and the dQ
# kernels step over kv in blocks of KV_STEP.
SEQLEN_Q_MULTIPLE = max(_bwd.BLOCK_Q, _bwd.DQ_BQW)
SEQLEN_KV_MULTIPLE = max(_bwd.BLOCK_KV, _bwd.KV_STEP)
# The forward packs the G = Hq / Hkv query heads of a kv head into the rows of one tile, so
# a wave's 32 rows must hold whole head groups (G | 32) and the 16-row output tile at least
# one sequence position (G <= 16).
GQA_RATIOS = (1, 2, 4, 8, 16)
# k_dqg and k_dq_sp take no batch count, so their q/k/v/do buffer descriptors (and k_dqg's dq)
# carry a flat 1 GiB extent: past it, loads would read zeros and stores would be dropped.
# k_dq_sp's fp32 dq workspace has its true extent.
MAX_TENSOR_BYTES = 1 << 30
# The launches put B, Hkv, Sq / SEQLEN_Q_MULTIPLE and Skv / SEQLEN_KV_MULTIPLE on grid.y or grid.z,
# which are 16-bit on gfx1250: 65536 of either launches no workgroup, silently.
MAX_GRID_YZ = (1 << 16) - 1


def _round_up(x, m):
    return -(-x // m) * m


def unsupported_reason(q_shape, k_shape, v_shape, dtype, causal, window_left=-1) -> Optional[str]:
    """Why the gfx1250 kernels cannot run a BSHD problem, or None when they can.

    Covers forward AND backward: the autograd path always needs both. ``window_left >= 0`` is
    a sliding window (flash-attn ``window_size=(window_left, 0)``), which needs ``causal``.
    """
    if dtype != torch.bfloat16:
        return f"dtype must be bfloat16, got {dtype}"
    if len(q_shape) != 4 or len(k_shape) != 4:
        return f"q and k must be 4-D [B, S, H, D], got q {tuple(q_shape)} / k {tuple(k_shape)}"
    if 0 in (*q_shape, *k_shape):
        # An empty problem would launch zero-size grids.
        return f"q {tuple(q_shape)} and k {tuple(k_shape)} must have no empty dimension"
    b, sq, hq, d = q_shape
    bk, skv, hkv, dk = k_shape
    if tuple(v_shape) != tuple(k_shape) or bk != b:
        return f"k {tuple(k_shape)} and v {tuple(v_shape)} must match, with q's batch {b}"
    if d not in HEAD_DIMS or dk != d:
        return f"head_dim must be one of {HEAD_DIMS} (q and k alike), got q {d} / k {dk}"
    if hq % hkv or hq // hkv not in GQA_RATIOS:
        return f"heads_q / heads_kv must be one of {GQA_RATIOS}, got {hq} / {hkv}"
    if causal and sq % SEQLEN_Q_MULTIPLE:
        return f"causal needs seqlen_q a multiple of {SEQLEN_Q_MULTIPLE}, got {sq}"
    if causal and skv % SEQLEN_KV_MULTIPLE:
        return f"causal needs seqlen_kv a multiple of {SEQLEN_KV_MULTIPLE}, got {skv}"
    # Full attention takes any lengths: the backward kernels take the tails (TAIL).
    sq, skv = _round_up(sq, SEQLEN_Q_MULTIPLE), _round_up(skv, SEQLEN_KV_MULTIPLE)
    nbytes = 2 * d * max(b * sq * hq, b * skv * hkv)
    if nbytes > MAX_TENSOR_BYTES:
        return f"q and k must each fit in {MAX_TENSOR_BYTES} bytes, got {nbytes}"
    if causal and sq > skv:
        # Bottom-right causal leaves the first sq - skv queries with no key at all.
        return f"causal needs seqlen_q <= seqlen_kv, got {sq} > {skv}"
    if max(b, hkv, sq // SEQLEN_Q_MULTIPLE, skv // SEQLEN_KV_MULTIPLE) > MAX_GRID_YZ:
        return (
            f"batch, heads_kv, seqlen_q / {SEQLEN_Q_MULTIPLE} and seqlen_kv / {SEQLEN_KV_MULTIPLE} must each "
            f"be under 65536 (16-bit launch grid), got {b}, {hkv}, {sq} and {skv}"
        )
    if int(window_left) >= 0 and not causal:
        return f"a sliding window (window_left {int(window_left)}) needs causal"
    return None


def _window(window_left, skv):
    """The effective left window: -1 (none) for a negative one or one that covers every key.

    Under bottom-right causal query i sees keys [i + Skv - Sq - wl, i + Skv - Sq]; the last
    query's band starts at Skv - 1 - wl, so wl >= Skv - 1 cuts nothing for any query and the
    unwindowed kernels compute exactly the same thing.
    """
    wl = int(window_left)
    return -1 if wl < 0 or wl >= skv - 1 else wl


def _check(q, k, v, causal, do=None, o=None, lse=None, window_left=-1):
    """Raise ValueError unless the kernels can take these tensors.

    The backward passes do, o and lse too. The kernels address every tensor from its base
    pointer with the shapes taken from q and k (the dQ kernels through flat 1 GiB buffer
    descriptors), so a smaller do / o / lse would be read past its end instead of failing.
    """
    bf16 = {"q": q, "k": k, "v": v} if do is None else {"do": do, "q": q, "k": k, "v": v, "o": o}
    named = bf16 if lse is None else {**bf16, "lse": lse}
    for name, t in named.items():
        if t.device != q.device:
            raise ValueError(
                f"all tensors must be on one device, got q on {q.device} and {name} on {t.device}"
            )
    for name, t in bf16.items():
        if t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous bfloat16 tensor")
    reason = unsupported_reason(q.shape, k.shape, v.shape, q.dtype, causal, window_left)
    if reason is not None:
        raise ValueError(reason)
    for name, t in (("do", do), ("o", o)):
        if t is not None and t.shape != q.shape:
            raise ValueError(f"{name} must have q's shape {tuple(q.shape)}, got {tuple(t.shape)}")
    if lse is not None:
        b, sq, hq, _ = q.shape
        if lse.dtype != torch.float32 or tuple(lse.shape) != (b, hq, sq):
            raise ValueError(
                f"lse must be float32 of shape {(b, hq, sq)}, got {lse.dtype} {tuple(lse.shape)}"
            )


_NUM_CU = {}


def _num_cu(device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_CU:
        _NUM_CU[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_CU[idx]


def flash_attn_fwd(q, k, v, softmax_scale=None, causal=True, window_left=-1):
    """Returns (o [B, Sq, Hq, D] bf16, lse [B, Hq, Sq] fp32 natural log)."""
    _check(q, k, v, causal, window_left=window_left)
    b, sq, hq, d = q.shape
    hkv = k.shape[2]
    wl = _window(window_left, k.shape[1])
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d)
    # An under-filled grid is bound by its heaviest workgroup's latency; the small-grid
    # tiling uses 64-row workgroups (BLOCK_M 64 instead of 256) to spread the work.
    grid = -(-sq * (hq // hkv) // _fwd.DEFAULT.block_m) * hkv * b
    if grid < _num_cu(q.device):
        tiling = _fwd.SMALL_GRID
    else:
        tiling = _fwd.HD64 if d == 64 else _fwd.DEFAULT
    return _fwd.flash_attn_fwd(
        q, k, v, tiling, softmax_scale=float(softmax_scale), causal=bool(causal), window_left=wl
    )


def _launch(name, launcher, args):
    """One backward launch, through the package's compiled-function cache (_run_compiled).

    ``name`` labels the launch for the tests that replace this function to record the
    backward's launch plan.
    """
    _run_compiled(launcher, *args)


# Split-K over k_dq_sp's kv loop is capped at 8: at 16 the per-split loop is about one
# trip, so the prologue and the fp32 partial store stop being amortised (measured 4/8/16 on
# gfx1250; 8 is the interior optimum). k_dkdv_sp's q loop is longer and splits up to 16 ways.
_NSP_Q_CAP = 8
_NSP_KV_CAP = 16
# Enough workgroups for two dispatch waves: one wave ends when its longest (most causal
# work) workgroup ends; two let the dispatcher balance the causal skew. (Two waves at head dim
# 128; at head dim 64 a CU holds 8 of these workgroups and this is one wave: higher targets
# measured 2-10% slower there.)
_TARGET_WGS = 2048
# Head dim 96 (vision towers: full attention over windows and frames of a few thousand tokens,
# so small grids): a quarter of that. Fewer partials and lighter k_redsp / k_redsp_q folds
# outweigh the fuller dispatch there (measured 256 .. 4096; 512 the optimum).
_TARGET_WGS_HD96 = 512


def _split(wgs, cap, d, tail_part_bytes=0):
    """The split-K count. ``tail_part_bytes``: the fp32 partial of one split under TAIL, whose
    dropped stores need every buffer under 2 GiB (flash_attn_bwd_kernel.DROP_BYTE)."""
    target = _TARGET_WGS_HD96 if d == 96 else _TARGET_WGS
    nsp = 1
    while wgs * nsp < target and nsp < cap and 2 * nsp * tail_part_bytes < _bwd.DROP_BYTE:
        nsp *= 2
    return nsp


# The dQ chain (k_dqg, or k_dq_sp + k_redsp_q) runs on a side stream, concurrently with the
# dK/dV chain (k_dkdv, or k_dkdv_sp + k_redsp) on the caller's stream, so the dQ workgroups
# can fill the dispatch slots the causal tail of k_dkdv leaves idle. Issuing the dQ chain
# after the dK/dV chain on one stream measured about 0.9% slower on MI455X (gfx1250) at
# b4 s8192 hq32 hkv8 causal. Both chains only read q/k/v/do/lse/delta and write disjoint
# outputs, so the results are bitwise the same either way.
_SIDE_STREAMS = {}


def _side_stream(device):
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = _SIDE_STREAMS[device] = torch.cuda.Stream(device=device)
    return stream


# The fused backward (flash_attn_bwd_fused_kernel: dQ inside the dK/dV kernel, 5 GEMMs per unit
# instead of 7) covers causal problems of head dim 128 with Sq a multiple of 64 and Skv of 128,
# without a sliding window. It adds dQ with fp32 atomics, so dQ is not bitwise reproducible;
# deterministic=True keeps the two-kernel path. Head dim 64 takes the two-kernel path as well:
# its single-wave kernels run two waves per SIMD there (flash_attn_bwd_kernel._at), which the
# fused kernel's 4-wave workgroups (one K/V image of 128 kv rows in LDS each) do not reach, and
# that outweighs the two GEMMs saved (MI455X, b1 s4096 hq128 hkv16 full causal: 0.58 ms against
# 1.05 for a fused kernel built for head dim 64, which is why there is none).
# Its split-K over the q loop aims at two dispatch waves of the 4-wave workgroups (one per CU).
_FUSED_TARGET_WGS = 512
_FUSED_NSP_CAP = 16


def _fused_ok(sq, skv, d, causal, wl):
    return (
        bool(causal)
        and wl < 0
        and d == _fused.HEAD_DIM
        and sq % _fused.SEQLEN_Q_MULTIPLE == 0
        and skv % _fused.SEQLEN_KV_MULTIPLE == 0
    )


def _flash_attn_bwd_fused(do, q, k, v, o, lse, scale, stream):
    b, sq, hq, d = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    g = hq // hkv
    n_rows = b * sq * hq
    delta = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
    _launch(
        "delta", _bwd.launch_delta, (do, o, delta, sq, hq, n_rows, -(-n_rows // _bwd.ROWS_DELTA), d, stream)
    )
    # fp32 dQ accumulator in the kernel's WMMA C-fragment order (k_dq_cvt de-swizzles it)
    dqa = torch.zeros((b, hq, sq, d), device=q.device, dtype=torch.float32)
    nblk = skv // _fused.W4_BKV
    nsp = 1
    while nblk * hkv * b * nsp < _FUSED_TARGET_WGS and nsp < _FUSED_NSP_CAP:
        nsp *= 2
    dk = torch.empty((b, skv, hkv, d), device=k.device, dtype=k.dtype)
    dv = torch.empty_like(dk)
    if nsp == 1:
        _launch(
            "dkdv_fused",
            _fused.launch_dkdv_fused,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dv,
                dk,
                dqa,
                scale,
                sq,
                skv,
                hq,
                hkv,
                sq // 16,
                skv - sq,
                1,
                nblk,
                hkv,
                b,
                g,
                stream,
            ),
        )
    else:
        dkp = torch.empty((nsp, b, skv, hkv, d), device=k.device, dtype=torch.float32)
        dvp = torch.empty_like(dkp)
        _launch(
            "dkdv_fused_sp",
            _fused.launch_dkdv_fused_sp,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dvp,
                dkp,
                dqa,
                scale,
                sq,
                skv,
                hq,
                hkv,
                sq // 16,
                skv - sq,
                1,
                nblk,
                hkv,
                b,
                nsp,
                hkv * nsp,
                g,
                stream,
            ),
        )
        n_vec = dk.numel() // _bwd.RED_VEC
        _launch(
            "redsp", _bwd.launch_redsp, (dkp, dvp, dk, dv, n_vec, nsp, -(-n_vec // _bwd.RED_THREADS), stream)
        )
    dq = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
    _launch("dq_cvt", _fused.launch_dq_cvt, (dqa, dq, sq, hq, b * hq * (sq // 32), scale, stream))
    return dq, dk, dv


_TILE_TABLES = {}


def _tiles(segments, rows, device, group=1):
    """The tile table of ``segments`` (a list of ints, the packed sequence's boundaries from 0
    to T): int32 [n, 3], one row (segment start, segment length, tile) per ``rows``-row tile of
    every non-empty segment, the segment's ``length * group`` packed rows split into tiles.
    Cached per (segments, rows, group, device): every layer of one segmentation shares it."""
    key = (tuple(segments), rows, group, device)
    table = _TILE_TABLES.get(key)
    if table is None:
        entries = [
            (a, e - a, t)
            for a, e in zip(segments[:-1], segments[1:])
            if e > a
            for t in range(-(-(e - a) * group // rows))
        ]
        table = torch.tensor(entries, dtype=torch.int32).reshape(-1, 3).to(device)
        if len(_TILE_TABLES) >= 64:
            _TILE_TABLES.clear()
        _TILE_TABLES[key] = table
    return table


def varlen_unsupported_reason(q_shape, k_shape, v_shape, dtype, segments) -> Optional[str]:
    """Why the varlen kernels cannot run full attention within ``segments`` of a packed
    q [T, Hq, D] / k, v [T, Hkv, D], or None. ``segments``: the boundaries, ints from 0 to T,
    non-decreasing."""
    if len(q_shape) != 3 or len(k_shape) != 3:
        return f"varlen q and k must be 3-D [T, H, D], got q {tuple(q_shape)} / k {tuple(k_shape)}"
    total = q_shape[0]
    if tuple(k_shape[:1]) != (total,):
        return f"varlen q and k must have one length T, got {q_shape[0]} / {k_shape[0]}"
    segments = list(segments)
    if (
        not segments
        or segments[0] != 0
        or segments[-1] != total
        or any(e < a for a, e in zip(segments, segments[1:]))
    ):
        return f"segments must run from 0 to T = {total}, non-decreasing"
    if len(segments) < 2 or total == 0:
        return "varlen needs at least one token"
    shape = lambda t: (1, t[0], t[1], t[2])  # noqa: E731
    reason = unsupported_reason(shape(q_shape), shape(k_shape), shape(v_shape), dtype, False)
    if reason is not None:
        return reason
    if -(-total // _bwd.BLOCK_KV) + len(segments) > MAX_GRID_YZ:
        return f"varlen tiles must be under 65536 (16-bit launch grid), got T {total}"
    return None


def flash_attn_varlen_fwd(q, k, v, segments, softmax_scale=None):
    """Full attention within each segment of a packed sequence: q [T, Hq, D], k / v [T, Hkv, D]
    bf16 contiguous, ``segments`` the boundaries (ints, 0 .. T). Returns (o [T, Hq, D],
    lse [Hq, T] fp32 natural log): one launch for every segment."""
    reason = varlen_unsupported_reason(q.shape, k.shape, v.shape, q.dtype, segments)
    if reason is not None:
        raise ValueError(reason)
    _check(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), False)
    total, hq, d = q.shape
    hkv = k.shape[1]
    g = hq // hkv
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d)
    tiling = _fwd.HD64 if d == 64 else _fwd.DEFAULT
    if _tiles(segments, tiling.block_m, q.device, g).shape[0] * hkv < _num_cu(q.device):
        tiling = _fwd.SMALL_GRID
    table = _tiles(segments, tiling.block_m, q.device, g)
    return _fwd.flash_attn_varlen_fwd(q, k, v, table, tiling, softmax_scale=float(softmax_scale))


def flash_attn_varlen_bwd(do, q, k, v, o, lse, segments, softmax_scale=None):
    """The backward of flash_attn_varlen_fwd: (dq, dk, dv) as q / k / v. Deterministic."""
    reason = varlen_unsupported_reason(q.shape, k.shape, v.shape, q.dtype, segments)
    if reason is not None:
        raise ValueError(reason)
    dq, dk, dv = flash_attn_bwd(
        do.contiguous().unsqueeze(0),
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        o.unsqueeze(0),
        lse.unsqueeze(0),
        softmax_scale,
        causal=False,
        deterministic=True,
        segments=list(segments),
    )
    return dq[0], dk[0], dv[0]


def flash_attn_bwd(
    do,
    q,
    k,
    v,
    o,
    lse,
    softmax_scale=None,
    causal=True,
    deterministic=False,
    window_left=-1,
    *,
    segments=None,
):
    """Returns (dq, dk, dv) in q/k/v's dtype and layout; dk/dv have Hkv heads.

    Unless ``deterministic``, a causal call of head dim 128 without a window, with Sq a
    multiple of 64 and Skv of 128, takes the fused backward (_flash_attn_bwd_fused), whose dQ
    is summed with fp32 atomics: dK/dV are bitwise reproducible, dQ only to rounding.
    Otherwise, and for every other call (head dim 64 and the sliding window among them): the
    GQA reduction happens inside k_dkdv (one workgroup streams every q head of its kv head),
    so every output element is written exactly once: deterministic, no atomics.

    Streams: the dQ chain runs on a side stream (see _SIDE_STREAMS) that first waits for the
    caller's current stream, and the current stream waits for the side stream before this
    returns, so the call is ordered like single-stream work on the caller's current stream.
    Tensor.record_stream is not needed: everything the side stream touches is an input or
    was allocated here on the current stream before the fork, and stays referenced until
    the join is enqueued, so a freed block can only be reused by work ordered after the
    join -- for an input from another stream, through the ordering the caller already needs
    to use it on its current stream. record_stream would only hold those blocks (about
    1.1 GiB per call at b4 s8192 hq32) until the side stream's work is seen complete, which
    raises peak memory while the host runs ahead.
    """
    _check(q, k, v, causal, do=do, o=o, lse=lse, window_left=window_left)
    b, sq, hq, d = q.shape
    skv, hkv = k.shape[1], k.shape[2]
    # full attention off the multiples (unsupported_reason leaves them to non-causal calls): the
    # kernels run the last q / kv tiles past the sequence and drop what lands outside it
    tail = int(bool(sq % SEQLEN_Q_MULTIPLE or skv % SEQLEN_KV_MULTIPLE))
    # segments (flash_attn_varlen_bwd): full attention within segments of one packed sequence;
    # each workgroup reads its segment and tile from a tile table (grid.y walks it)
    varlen = int(segments is not None)
    if varlen:
        tab_kv = _tiles(segments, _bwd.BLOCK_KV, q.device)
        tab_q = _tiles(segments, _bwd.BLOCK_Q, q.device)  # == DQ_BQW: k_dq_sp and k_dqg alike
        tail = 1
    else:
        tab_kv = tab_q = lse  # not read (varlen 0)
    wl = _window(window_left, skv)
    win = int(wl >= 0)
    lse = lse.contiguous()
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d)
    scale = float(softmax_scale)
    g = hq // hkv
    cz = int(bool(causal))
    stream = torch.cuda.current_stream()
    if not deterministic and _fused_ok(sq, skv, d, causal, wl):
        return _flash_attn_bwd_fused(do, q, k, v, o, lse, scale, stream)
    wl = max(wl, 0)  # read by the kernels only when win
    n_rows = b * sq * hq

    delta = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)
    _launch(
        "delta", _bwd.launch_delta, (do, o, delta, sq, hq, n_rows, -(-n_rows // _bwd.ROWS_DELTA), d, stream)
    )

    # Split-K over the dQ kv loop when the dQ grid ((Sq/BLOCK_Q)*Hq*B workgroups, one wave32
    # each) is too small to fill the machine twice; k_redsp_q folds the partials in a fixed
    # order. The unsplit case takes k_dqg. The dQ chain's buffers are allocated before the
    # fork, on the caller's stream.
    nq_blk, nq_grp = -(-sq // _bwd.BLOCK_Q), -(-sq // _bwd.DQ_BQW)
    nkv_blk, nkv_step = -(-skv // _bwd.BLOCK_KV), -(-skv // _bwd.KV_STEP)
    if varlen:
        nq_blk = nq_grp = tab_q.shape[0]
        nkv_blk = tab_kv.shape[0]
    nqt = -(-sq // 32) * 2  # 16-row query tiles, in the pairs k_dkdv streams
    nsp_q = _split(nq_blk * hq * b, _NSP_Q_CAP, d, b * sq * hq * d * 4 if tail else 0)
    dq = torch.empty((b, sq, hq, d), device=q.device, dtype=q.dtype)
    dqp = torch.empty((nsp_q, b, sq, hq, d), device=q.device, dtype=torch.float32) if nsp_q > 1 else None

    # Fork: the side stream waits for everything already issued on the caller's stream (the
    # inputs, k_delta_bshd) but not for the dK/dV chain issued next.
    side = _side_stream(q.device)
    side.wait_stream(stream)

    # dK/dV chain, on the caller's stream. Split-K over k_dkdv's q loop when its grid
    # ((Skv/BLOCK_KV)*Hkv*B workgroups) is too small to fill the machine twice; k_redsp
    # folds the partials in a fixed order, so the result stays deterministic.
    nsp = _split(nkv_blk * hkv * b, _NSP_KV_CAP, d, b * skv * hkv * d * 4 if tail else 0)
    dk = torch.empty((b, skv, hkv, d), device=k.device, dtype=k.dtype)
    dv = torch.empty_like(dk)
    if nsp == 1:
        _launch(
            "dkdv",
            _bwd.launch_dkdv,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dv,
                dk,
                scale,
                sq,
                skv,
                hq,
                hkv,
                g,
                nqt,
                skv - sq,
                cz,
                nkv_blk,
                hkv,
                b,
                wl,
                tab_kv,
                d,
                win,
                tail,
                varlen,
                stream,
            ),
        )
    else:
        dkp = torch.empty((nsp, b, skv, hkv, d), device=k.device, dtype=torch.float32)
        dvp = torch.empty_like(dkp)
        _launch(
            "dkdv_sp",
            _bwd.launch_dkdv_sp,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dvp,
                dkp,
                scale,
                sq,
                skv,
                hq,
                hkv,
                g,
                nqt,
                skv - sq,
                cz,
                nkv_blk,
                hkv,
                b,
                nsp,
                hkv * nsp,
                wl,
                tab_kv,
                d,
                win,
                tail,
                varlen,
                stream,
            ),
        )
        n_vec = dk.numel() // _bwd.RED_VEC
        _launch(
            "redsp",
            _bwd.launch_redsp,
            (dkp, dvp, dk, dv, n_vec, nsp, -(-n_vec // _bwd.RED_THREADS), stream),
        )

    # dQ chain, on the side stream.
    if nsp_q == 1:
        _launch(
            "dqg",
            _bwd.launch_dqg,
            (
                q,
                k,
                v,
                do,
                o,
                lse,
                delta,
                dq,
                scale,
                sq,
                skv,
                hq,
                hkv,
                g,
                nkv_step,
                skv - sq,
                cz,
                nq_grp,
                hq,
                b,
                wl,
                tab_q,
                d,
                win,
                tail,
                varlen,
                side,
            ),
        )
    else:
        _launch(
            "dq_sp",
            _bwd.launch_dq_sp,
            (
                q,
                k,
                v,
                do,
                lse,
                delta,
                dqp,
                scale,
                sq,
                skv,
                hq,
                hkv,
                g,
                nkv_step,
                skv - sq,
                cz,
                nq_blk,
                hq,
                b,
                nsp_q,
                hq * nsp_q,
                wl,
                tab_q,
                d,
                win,
                tail,
                varlen,
                side,
            ),
        )
        n_vec = dq.numel() // _bwd.RED_VEC
        _launch(
            "redsp_q",
            _bwd.launch_redsp_q,
            (dqp, dq, n_vec, nsp_q, -(-n_vec // _bwd.RED_THREADS), side),
        )

    # Join: whatever the caller issues next on its stream is ordered after the dQ chain.
    stream.wait_stream(side)
    return dq, dk, dv
