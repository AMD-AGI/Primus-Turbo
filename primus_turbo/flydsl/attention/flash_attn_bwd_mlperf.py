###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""flash_attn backward kernel builders for FlyDSL (gfx950 / MI355X): odo, dkdv, dq.

Bitwise deterministic except the a16 dQ path (see _dq_a16_for), which accumulates dQ atomically.
"""

# The tuned dK/dV body defines closures inside unrolled range_constexpr
# loops; it is validated as written, so B023 is waived for this file rather than rebinding them.
# ruff: noqa: B023

import math as host_math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

from primus_turbo.flydsl.utils import buffer_ops
from primus_turbo.flydsl.utils.gemm_helper import xcd_remap_pid
from primus_turbo.flydsl.utils.smem_allocator import SmemAllocator, SmemPtr

_LOG2E = host_math.log2(host_math.e)
# q rows one dkdv work-group folds per q-loop step. A wider tile, and warp specialisation,
# are both register-walled: neither leaves room to co-reside two waves per SIMD.
_BWD_BLOCK_Q = 64

_MFMA_TIE_CONS = ("=a,v,v,0", "=a,a,v,0")

# sched_barrier mask that lets MFMA -- and only MFMA -- be scheduled across the barrier.
_SB_MFMA_ONLY = 0x8

# dkdv MFMA-accumulator AGPR forcing (amdgpu-agpr-alloc): only pays off once the body
# is VGPR-lean, so it is disabled here. On the four-wave fused body it is not even a
# knob -- the compiler's own split is already byte-identical across the range tried.
_DKDV_AGPR = 0
_G3D_FULL_BAND = 8

# Pads dQ split-K band groups off a power-of-two stride so QDESC's same-row groups do not co-alias. D128 only.
_WSQ_BAND_PAD = 1 << 20
# Bands per interleaved dQ partial row: adjacent bands share a row so their same-row groups fill
# whole DRAM pages, bounded by what keeps a group slice inside a 32-bit num_records (see _wsq_ilv).
_WSQ_BAND_ILV = 8
# DPP quad_perm:[1,0,3,2], swaps a value between the two halves of every lane pair.
_QUAD_SWAP = 0xB1
# gfx950: 8 XCDs each with a private L2 slice, picked by block_id % _NUM_XCD.
_NUM_XCD = 8
# gfx950 compute units. Only used to ask whether a dispatch is narrower than the machine.
_NUM_CU = 256


def _wsq_ilv(nb, B, Sq, hd, elem_bytes=2):
    """Bands per interleaved dQ partial row: a power of two dividing nb (see _WSQ_BAND_ILV)."""
    ilv = 1
    while ilv * 2 <= _WSQ_BAND_ILV and nb % (ilv * 2) == 0 and B * Sq * hd * elem_bytes * ilv * 2 < (1 << 32):
        ilv *= 2
    return ilv


# Cap on the dQ split-K partial workspace. Its natural size is bands*|dQ|, which follows the
# SQUARE of the context length, so a long context asks for hundreds of GB where the split pair
# asks for none -- capacity, not speed, is what still needs the Q-outer dq kernel there. Past
# the cap the band axis is walked in groups (see _band_span_for) and the reduce carries the
# running fp32 sum from group to group, so the footprint follows the cap instead of the context.
_WSQ_BUDGET_BYTES = 16 << 30


def _band_span_for(n_bands, band_bytes, ilv, whole=True, axis_bytes=None):
    """Bands one dkdv pass owns; 0 when the whole band axis fits the workspace budget.

    A power-of-two multiple of the band interleave, so a pass boundary is also a band-group
    boundary and every pass sees the same slot layout the single-pass workspace has. As large
    as the cap allows: the carry the groups hand each other is re-read once per group, so the
    whole cost of walking the axis in groups falls as the group grows.

    ``whole`` also asks the span to TILE the band axis, which a dense pass needs because its
    launch addresses kv by the group's own extent -- a partial last group would reach past
    the axis and write dK/dV into the next slot. A ragged launch takes its kv extent from
    cu_seqlens instead, so a partial last group's tiles sit above every segment's kv length
    and retire without touching memory, so there the span is free of the band axis and only
    has to fit the cap -- but NOT free of the dispatch: the kv tile axis sits above the XCD
    term in the dkdv decode, so the grid is walked in runs of _NUM_XCD tiles and a span that
    is not a whole number of them puts the tail of one segment and the head of the next in
    the same run, whose makespan is the longest walk in it. Rounding the span down to a run
    beats every span between two runs by more than the extra pass it costs.
    """
    if (n_bands * band_bytes if axis_bytes is None else axis_bytes) <= _WSQ_BUDGET_BYTES:
        return 0
    if not whole:
        span = max(1, _WSQ_BUDGET_BYTES // band_bytes)
        return span - span % _NUM_XCD if span >= _NUM_XCD else span
    span = ilv
    while span * 2 < n_bands and n_bands % (span * 2) == 0 and span * 2 * band_bytes <= _WSQ_BUDGET_BYTES:
        span *= 2
    return span if span < n_bands else 0


def _wsq_ring_for(n_bands, block_kv, window_left, ilv, block_q=_BWD_BLOCK_Q):
    """Band groups the dQ partial workspace keeps live; 0 = one group per band.
    A finite window bounds how far a q block's dQ slot travels, so bands further apart write
    DISJOINT rows and may share a slot -- one writer per slot, which the fixed-order reduce needs.

    The bound is the band distance at which the q BLOCK ranges stop touching: a band takes the
    whole block_q run its kv rows plus the window reach into, so bands up to ``dmax`` apart can
    share a block and everything past that is slack the workspace pays for in whole dQ images.
    """
    if window_left < 0:
        return 0
    dmax = (block_kv + window_left + block_q - 2) // block_kv
    grp = (dmax + ilv - 1) // ilv + 1
    return 0 if grp * ilv >= n_bands else grp


def _wsq_pair_ok(n_bands, ilv, block_kv, Sq, Skv, window_left, sbhd, band_span, ring):
    """Band groups, when group g and group ng-g can share one slab; 0 = each keeps its own.
    Under full causal the slab prefix group g never writes is EXACTLY the rows group ng-g needs, so
    the two fold into one slab; a window, a ragged launch or a band-group pass has no such diagonal."""
    if not sbhd or window_left >= 0 or band_span or ring or Sq != Skv:
        return 0
    ng = n_bands // ilv
    return ng if ng % 2 == 0 and ng * ilv * block_kv == Skv else 0


# NOTE: nothing here keeps a device tensor across calls. Under torch.compile's cudagraph
# trees the allocator is pointed at the graph pool for the whole tree, so a tensor cached by
# a kernel launched in that window stays resident in the pool while being no output of any
# graph -- which is exactly what "live storage data ptrs are in the cudagraph pool but not
# accounted for" reports. Re-allocating instead costs nothing measurable (the caching
# allocator hands back the same block): the deployment table moves 874.05 -> 872.37 backward
# TFLOPS and the varlen table is flat, both inside this node's noise.


def _band_lo_table(n_bands, span, device):
    """First band of each pass, as a device scalar the kernels read.

    A pass base cannot ride a scalar argument: the launch cache keys on the scalar signature,
    so a per-pass value would recompile both kernels once per pass. A one-element SLICE of this
    table is a tensor argument instead, which that cache ignores.
    """
    return torch.arange(0, n_bands, span, device=device, dtype=torch.int32)


def _cu_band_rows(cu_kv, n_bands, span):
    """cu_seqlens_kv with each pass's first band appended, one row per pass.

    A ragged launch needs the real segment table in the argument slot a dense band group
    hands its first band in, so the band rides one entry PAST the table. Built per call
    because the table is the caller's, and read as a row rather than a scalar argument for
    the same reason the dense table is (see _band_lo_table).
    """
    lo = _band_lo_table(n_bands, span, cu_kv.device)
    return torch.cat(
        (cu_kv.to(torch.int32).unsqueeze(0).expand(lo.numel(), cu_kv.numel()), lo.unsqueeze(1)),
        dim=1,
    )


def _qsp_absolute(head_dim, block_kv, q_split, block_q=_BWD_BLOCK_Q):
    """Whether the dkdv body must key its q_split subsets on the ABSOLUTE q block index.
    The band-relative walk and the reduce's ``(q/BLOCK_Q) % q_split`` map coincide only when a
    band is a whole number of split strides; re-phasing restores it when they do not."""
    return head_dim == 128 and q_split > 1 and (block_kv // block_q) % q_split != 0


def _qsp_cuttable(Sq, q_split, block_q=_BWD_BLOCK_Q):
    """Whether a pipeline chunk may own a q_split SUBSET of the q blocks.

    Both the body and the reduce address a subset as the q blocks with ``(q/BLOCK_Q) %
    q_split == split``, which only partitions the rows when the splits tile the q blocks
    -- Sq=16384 over q_split=3 leaves a remainder block whose rows no chunk would reduce.
    """
    return Sq % (block_q * q_split) == 0


def _llvm_value(value):
    if hasattr(value, "ir_value") and not isinstance(value, ir.Value):
        return value.ir_value()
    return value


def _extract_aligned_pointer(tensor, address_space=None) -> ir.Value:
    from flydsl._mlir.dialects import fly as _fly

    ptr_type = ir.Type.parse("!llvm.ptr" if address_space is None else f"!llvm.ptr<{address_space}>")
    return _fly.extract_aligned_pointer_as_index(ptr_type, _llvm_value(tensor))


def _pointer_load(result_type: ir.Type, ptr: ir.Value) -> ir.Value:
    return llvm.LoadOp(result_type, _llvm_value(ptr)).result


def _cached_launch(cache, jit_fn, hints, args, kwargs):
    """Reuse the compiled artifact across calls that share a scalar signature."""
    if kwargs:
        if hints is None:
            return jit_fn(*args, **kwargs)
        with CompilationContext.compile_hints(hints):
            return jit_fn(*args, **kwargs)
    key = tuple(type(a) for a in args[:-1] if not isinstance(a, torch.Tensor))
    fn = cache.get(key)
    if fn is None:
        if len(cache) >= 64:
            cache.clear()
        if hints is None:
            fn = flyc.compile(jit_fn, *args)
        else:
            with CompilationContext.compile_hints(hints):
                fn = flyc.compile(jit_fn, *args)
        cache[key] = fn
    return fn(*args)


def _if_wave(cond, vals, then_fn, else_fn):
    """scf.if threading ``vals`` through both arms, for a wave-uniform ``cond``.
    Built directly rather than traced: the tracer only carries plain named variables across a
    dynamic branch, and these are lists."""
    from flydsl._mlir.dialects import scf

    _v = [_raw(v) for v in vals]
    op = scf.IfOp(_raw(cond), [x.type for x in _v], has_else=True)
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        scf.YieldOp([_raw(x) for x in then_fn()])
    if not op.regions[1].blocks:
        op.regions[1].blocks.append()
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        else_fn()
        scf.YieldOp(_v)
    return list(op.results)


def _mc_clear(mt, nt):
    """Mask class of a 16-tile on a wave whose kv rows all sit below the causal edge."""
    return 0


def _mc_diag(mt, nt):
    """Mask classes of the DIAGONAL wave: its kv 16-tile nt starts on q 16-tile mt = nt, so
    only the nt == mt tile of a row needs the compare/select set -- above it every element is
    past the causal edge, below it none is, whatever the causal offset (see MASK_ALIGN)."""
    _d = nt - mt
    return 0 if _d < 0 else (1 if _d == 0 else 2)


def dtype_to_elem_type(dtype_str):
    if dtype_str == "bf16":
        return fx.BFloat16
    if dtype_str == "f16":
        return fx.Float16
    raise ValueError(f"unsupported dtype: {dtype_str!r} (expected 'bf16' or 'f16')")


def build_flash_attn_bwd_odo_module(
    num_heads,
    head_dim,
    dtype_str="bf16",
    waves_per_eu=4,
    block=256,
    sbhd=False,  # SBHD [S,B,H,D] native O/dO layout (seq-step = B*H*D)
    token_major=False,  # True: DELTA is packed [S,Hq] (the ragged layout, see below)
    spw=8,  # q rows per work-group tile (the rest of the tile is q-heads)
    q_split=1,
    qsp_lo=0,
    n_qsp=None,  # None: every q block (no q-split sub-range)
    fill_img=False,
    bat_lo=0,
    bat_all=None,
    # lse_fold: also write LSEO[b,hq,s] = -log2e * LSEI[b,s,hq] (the _prescale_lse transpose)
    # from the lane that stores DELTA[b,hq,s] -- same address, same fp32 multiply as the
    # standalone lset pass, one launch and one dispatch tail fewer. SBHD, B-major LSE only.
    lse_fold=False,
    # q_fold: also write QO = bf16(QI * sm*log2e) (the _prescale_q pass) -- Q has O/dO's
    # layout, so it is the same 16 B slice at the same offset. q_fold carries sm*log2e.
    q_fold=None,
    # qs_split: (uc, q_ld_cm, q_st_cm) -- move the q_fold prescale (and the image zero fill) out
    # of the odo lanes into their own work-groups, which take the FIRST grid ids of the same
    # launch; the odo work-groups behind them become a pure O/dO read stream.
    qs_split=None,
    ld_cm=2,  # cache policy of the O/dO loads
    # ld_alloc (qs_split only): the first ld_alloc/32 of the odo work-groups load O/dO with the
    # default (MALL-allocating) policy instead of ld_cm -- see _ODO_FOLD_CFG.
    ld_alloc=0,
    # lse_wg (qs_split + lse_fold builds): the lse transpose-prescale in its own leading work-groups
    # rather than in the odo lanes (see _lse_part).
    lse_wg=False,
):
    """Identity-delta ("odo") kernel: DELTA[b,hq,s] = -sum_d O[b,s,hq,d]*dO[b,s,hq,d].

    LPR lanes cooperate on one (b,s,hq) row -- one 16 B chunk of O and of dO each -- and
    fold their partials with an xor butterfly over the low lane bits (ds_bpermute is the
    LDS crossbar only: no allocation, no barrier), then one lane stores the negated scalar
    (the dkdv/dq fold convention) to the transposed [B,Hq,S] delta -- or, under
    ``token_major``, to the packed [S,Hq] one the ragged backward reads.

    A row is D*2 = 128 B, so one lane per row makes every load instruction touch 64
    separate lines and read 1.95x the bytes it needs (measured L1->L2 0.788 GB against
    0.405 GB of O/dO); with LPR lanes per row a load instruction covers 64/LPR whole rows
    instead, which took the kernel from 108 to 72 us (3.8 -> 5.7 TB/s) at B=3 S=8192 Hq64
    D64. The reduction is a tree rather than a linear chain, so DELTA is not bit-identical
    to the one-lane-per-row form (still fully deterministic). block=512 measured 78 us;
    waves_per_eu no longer matters (two loads per thread).

    Which (b, hq, s) a lane owns comes from an SPW x HPW tile of (q, q-head) rather than
    from a flat row index -- see SPW below -- which took it to 65 us / 6.26 TB/s and also
    removes the per-thread dynamic division by seq_len that the flat form needed.
    """
    assert dtype_str == "bf16", "odo kernel targets bf16"
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "odo kernel targets gfx950"
    elem_dtype = dtype_to_elem_type(dtype_str)
    HEAD_DIM = head_dim
    NUM_HEADS_Q = num_heads
    VEC = 8
    assert HEAD_DIM % VEC == 0
    NVEC = HEAD_DIM // VEC
    BLOCK = block
    LPR = NVEC  # lanes per row: the whole row in one 16 B load each
    ROWS_PER_WG = BLOCK // LPR
    assert BLOCK % LPR == 0 and LPR in (2, 4, 8, 16, 32, 64), f"bad lanes/row {LPR}"
    # A work-group owns SPW consecutive q of HPW consecutive q-heads. DELTA is transposed
    # [B,Hq,S], so the natural flat-row tiling (one q, ROWS_PER_WG heads) writes scalars a
    # full S floats apart -- one cache line touched per 4 B. Trading heads for q instead
    # makes each work-group write SPW*4 contiguous DELTA bytes per head while the O/dO
    # side keeps SPW runs of HPW*D*2 contiguous bytes; past SPW=8 the shrinking O/dO run
    # costs more than the extra DELTA coalescing pays for.
    HPW = ROWS_PER_WG // min(spw, ROWS_PER_WG)
    while HPW > 1 and NUM_HEADS_Q % HPW:
        HPW //= 2
    SPW = ROWS_PER_WG // HPW
    N_QSP = q_split if n_qsp is None else n_qsp
    assert 1 <= N_QSP <= q_split and 0 <= qsp_lo <= q_split - N_QSP
    assert N_QSP == q_split or (sbhd and _BWD_BLOCK_Q % SPW == 0)
    WG_PER_STILE = NUM_HEADS_Q // HPW
    STPB = _BWD_BLOCK_Q // SPW  # s-tiles per q block
    FILL_IMG = bool(fill_img)
    LSE_FOLD = bool(lse_fold)
    Q_FOLD = q_fold is not None
    assert not Q_FOLD or sbhd, "q_fold is SBHD-only"
    assert not LSE_FOLD or (sbhd and not token_major), "lse_fold is SBHD-only"
    BAT_LO = int(bat_lo)
    assert bat_all is None or (sbhd and not token_major), "odo batch sub-range is SBHD-only"
    QS = qs_split is not None
    if QS:
        assert Q_FOLD and N_QSP == q_split and bat_all is None and not BAT_LO
        QS_UC, QS_LD_CM, QS_ST_CM = qs_split
        QS_TILE = BLOCK * QS_UC * VEC
    QS_FILL = FILL_IMG and QS
    LD_ALLOC = int(ld_alloc)
    assert 0 <= LD_ALLOC < 32 and (QS or not LD_ALLOC)
    # Each lse work-group lane owns a 4 q-row x 4 q-head block: BLOCK lanes cover LSE_SB rows x Hq.
    LSE_WG = bool(lse_wg) and QS and LSE_FOLD and NUM_HEADS_Q % 4 == 0 and BLOCK % (NUM_HEADS_Q // 4) == 0
    LSE_SB = BLOCK // (NUM_HEADS_Q // 4) * 4 if LSE_WG else 0
    ODO_FILL = FILL_IMG and not QS
    ODO_QFOLD = Q_FOLD and not QS

    def _n_qwg(batch_size, seq_len):
        n = fx.Index(batch_size) * fx.Index(seq_len) * fx.Index(NUM_HEADS_Q * HEAD_DIM)
        return (n + fx.Index(QS_TILE - 1)) // fx.Index(QS_TILE)

    def _n_lwg(batch_size, seq_len):
        n = fx.Index(batch_size) * fx.Index(seq_len)
        return (n + fx.Index(LSE_SB - 1)) // fx.Index(LSE_SB)

    def _lse_part(LSEI, LSEO, batch_size, seq_len, lwg):
        # LSEO[b,hq,s] = -log2e * LSEI[b*S+s, hq] (one fp32 multiply, the lset pass's) for LSE_SB rows
        # r = b*S+s. Lane = (head quad, 4-row group), group fastest: four 16 B loads give a 4 row x
        # 4 head block in registers, stored as four 16 B runs (4 rows of one head), so a store
        # instruction writes 4 heads x 256 B contiguous. In the odo lanes instead, every one of the
        # 32768 odo work-groups paid a scattered 4 B load whose lines each of the 8 XCDs fetched.
        # S % 4 == 0 (asserted at launch) keeps a row group inside one batch and 16 B aligned.
        tid = fx.Index(gpu.thread_idx.x)
        sl = fx.Index(seq_len)
        nrow = fx.Index(batch_size) * sl
        nb4 = _raw(nrow * fx.Index(NUM_HEADS_Q * 4))
        lsei_rsrc = buffer_ops.create_buffer_resource(LSEI, max_size=False, num_records_bytes=nb4)
        lseo_rsrc = buffer_ops.create_buffer_resource(LSEO, max_size=False, num_records_bytes=nb4)
        NG4 = LSE_SB // 4
        g = tid % fx.Index(NG4)
        h4 = tid // fx.Index(NG4)
        r = lwg * fx.Index(LSE_SB) + g * fx.Index(4)
        rows = [
            Vec(
                buffer_ops.buffer_load(
                    lsei_rsrc,
                    (r + fx.Index(k)) * fx.Index(NUM_HEADS_Q) + h4 * fx.Index(4),
                    vec_width=4,
                    dtype=fx.Float32,
                )
            )
            for k in range_constexpr(4)
        ]
        b = r // sl
        in_range = ArithValue(r < nrow)
        for j in range_constexpr(4):
            _o = [
                fx.Float32(arith.mulf(_raw(fx.Float32(rows[k][j])), _raw(fx.Float32(-_LOG2E))))
                for k in range_constexpr(4)
            ]
            buffer_ops.buffer_store(
                Vec.from_elements(_o, fx.Float32).ir_value(),
                lseo_rsrc,
                ((b * fx.Index(NUM_HEADS_Q) + h4 * fx.Index(4) + fx.Index(j)) * sl + (r - b * sl))
                * fx.Index(4),
                mask=in_range,
                offset_is_bytes=True,
            )

    def _qs_part(IMG, QI, QO, batch_size, seq_len, bid):
        # QO = bf16(QI * sm*log2e) (bitwise torch.mul) and IMG = 0 over QS_UC 16 B chunks per lane;
        # bounded descriptors drop the tail work-group's out-of-range lanes.
        tid = fx.Index(gpu.thread_idx.x)
        nb = fx.Index(batch_size) * fx.Index(seq_len) * fx.Index(NUM_HEADS_Q * HEAD_DIM * 2)
        base = bid * fx.Index(QS_TILE) + tid * fx.Index(VEC)
        qi_rsrc = buffer_ops.create_buffer_resource(QI, max_size=False, num_records_bytes=_raw(nb))
        qo_rsrc = buffer_ops.create_buffer_resource(QO, max_size=False, num_records_bytes=_raw(nb))
        parts = [
            buffer_ops.buffer_load(
                qi_rsrc,
                base + fx.Index(c * BLOCK * VEC),
                vec_width=VEC,
                dtype=elem_dtype,
                cache_modifier=QS_LD_CM,
            )
            for c in range_constexpr(QS_UC)
        ]
        sv = Vec.filled(VEC, float(q_fold), fx.Float32)
        for c in range_constexpr(QS_UC):
            buffer_ops.buffer_store(
                (Vec(parts[c]).to(fx.Float32) * sv).to(elem_dtype).ir_value(),
                qo_rsrc,
                (base + fx.Index(c * BLOCK * VEC)) * fx.Index(2),
                cache_modifier=QS_ST_CM,
                offset_is_bytes=True,
            )
        if const_expr(QS_FILL):
            img_rsrc = buffer_ops.create_buffer_resource(IMG, max_size=False, num_records_bytes=_raw(nb))
            _z = Vec.filled(VEC, 0.0, fx.Float32).to(elem_dtype).ir_value()
            for c in range_constexpr(QS_UC):
                buffer_ops.buffer_store(
                    _z, img_rsrc, (base + fx.Index(c * BLOCK * VEC)) * fx.Index(2), offset_is_bytes=True
                )

    @flyc.kernel(name="flash_attn_bwd_odo_kernel", known_block_size=[BLOCK, 1, 1])
    def flash_attn_bwd_odo_kernel(
        O: fx.Tensor,
        DO: fx.Tensor,
        DELTA: fx.Tensor,
        IMG: fx.Tensor,
        LSEI: fx.Tensor,
        LSEO: fx.Tensor,
        QI: fx.Tensor,
        QO: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
    ):
        bid0 = fx.Index(gpu.block_idx.x)
        if const_expr(LSE_WG):
            # [lse WGs][QS WGs][odo WGs]
            nl = _n_lwg(batch_size, seq_len)
            if bid0 < nl:
                _lse_part(LSEI, LSEO, batch_size, seq_len, bid0)
            else:
                b_l = bid0 - nl
                nq = _n_qwg(batch_size, seq_len)
                if b_l < nq:
                    _qs_part(IMG, QI, QO, batch_size, seq_len, b_l)
                else:
                    if const_expr(LD_ALLOC):
                        n_odo = (
                            fx.Index(batch_size)
                            * fx.Index(WG_PER_STILE)
                            * ((fx.Index(seq_len) + fx.Index(SPW - 1)) // fx.Index(SPW))
                        )

                        def _alloc_arm():
                            # An op only this arm has: the two arms otherwise differ only in the load's
                            # cache-policy immediate, and MLIR's identical-block merge would turn that
                            # immediate into a block argument, which the LLVM export rejects.
                            rocdl.s_setprio(0)
                            _odo_part(
                                O, DO, DELTA, IMG, LSEI, LSEO, QI, QO, batch_size, seq_len, b_l - nq, ldcm=0
                            )
                            return []

                        def _stream_arm():
                            _odo_part(O, DO, DELTA, IMG, LSEI, LSEO, QI, QO, batch_size, seq_len, b_l - nq)

                        _if_wave(
                            ArithValue(b_l - nq < n_odo * fx.Index(LD_ALLOC) // fx.Index(32)),
                            [],
                            _alloc_arm,
                            _stream_arm,
                        )
                    else:
                        _odo_part(O, DO, DELTA, IMG, LSEI, LSEO, QI, QO, batch_size, seq_len, b_l - nq)
        elif const_expr(QS):
            nq = _n_qwg(batch_size, seq_len)
            if bid0 < nq:
                _qs_part(IMG, QI, QO, batch_size, seq_len, bid0)
            else:
                if const_expr(LD_ALLOC):
                    n_odo = (
                        fx.Index(batch_size)
                        * fx.Index(WG_PER_STILE)
                        * ((fx.Index(seq_len) + fx.Index(SPW - 1)) // fx.Index(SPW))
                    )

                    def _alloc_arm():
                        # An op only this arm has: the two arms otherwise differ only in the load's
                        # cache-policy immediate, and MLIR's identical-block merge would turn that
                        # immediate into a block argument, which the LLVM export rejects.
                        rocdl.s_setprio(0)
                        _odo_part(
                            O, DO, DELTA, IMG, LSEI, LSEO, QI, QO, batch_size, seq_len, bid0 - nq, ldcm=0
                        )
                        return []

                    def _stream_arm():
                        _odo_part(O, DO, DELTA, IMG, LSEI, LSEO, QI, QO, batch_size, seq_len, bid0 - nq)

                    _if_wave(
                        ArithValue(bid0 - nq < n_odo * fx.Index(LD_ALLOC) // fx.Index(32)),
                        [],
                        _alloc_arm,
                        _stream_arm,
                    )
                else:
                    _odo_part(O, DO, DELTA, IMG, LSEI, LSEO, QI, QO, batch_size, seq_len, bid0 - nq)
        else:
            _odo_part(O, DO, DELTA, IMG, LSEI, LSEO, QI, QO, batch_size, seq_len, bid0)

    def _odo_part(O, DO, DELTA, IMG, LSEI, LSEO, QI, QO, batch_size, seq_len, bid, ldcm=None):
        _ld_cm = ld_cm if ldcm is None else ldcm
        elem_dtype_l = elem_dtype
        fm = fx.arith.FastMathFlags.fast

        def _fadd(a, b):
            return arith.addf(_raw(a), _raw(b), fastmath=fm)

        def _fmul(a, b):
            return arith.mulf(_raw(a), _raw(b), fastmath=fm)

        c_zero_f = fx.Float32(0.0)

        tid = fx.Index(gpu.thread_idx.x)
        chunk = tid % fx.Index(LPR)
        sl = fx.Index(seq_len)
        ball = fx.Index(batch_size) if bat_all is None else fx.Index(bat_all)
        total = ball * sl * fx.Index(NUM_HEADS_Q)
        # (b, h-tile, s-tile) from the work-group id; only the s extent is dynamic, so
        # only that one division is a real (work-group uniform, hence SALU) divide.
        # The head tile is the fastest-varying axis so that NUM_HEADS_Q/HPW consecutive
        # work-groups sweep one contiguous SPW*Hq*D run of O/dO; making the s tile fastest
        # instead spreads the read stream over SPW*Hq*D-strided addresses (80 vs 68 us).
        if const_expr(N_QSP < q_split):
            _wg_qb = fx.Index(STPB * WG_PER_STILE) * fx.Index(batch_size)
            _qb, _in = bid // _wg_qb, bid % _wg_qb
            bid = ((_qb // fx.Index(N_QSP)) * fx.Index(q_split) + fx.Index(qsp_lo)) * _wg_qb + _in
            bid = bid + (_qb % fx.Index(N_QSP)) * _wg_qb
        ht = bid % fx.Index(WG_PER_STILE)
        _r = bid // fx.Index(WG_PER_STILE)
        if const_expr(sbhd):
            b = _r % fx.Index(batch_size)
            st = _r // fx.Index(batch_size)
            if const_expr(BAT_LO):
                b = b + fx.Index(BAT_LO)
        else:
            n_stile = (sl + fx.Index(SPW - 1)) // fx.Index(SPW)
            st = _r % n_stile
            b = _r // n_stile
        row_local = tid // fx.Index(LPR)
        hq = ht * fx.Index(HPW) + row_local % fx.Index(HPW)
        s = st * fx.Index(SPW) + row_local // fx.Index(HPW)
        in_range = ArithValue(s < sl)
        # O/dO ride an unbounded (max_size) descriptor, so a tail work-group's OOB rows are
        # clamped to q row 0 here rather than relying on num_records; their store is masked.
        s = fx.Index(in_range.select(s, fx.Index(0)))

        o_rsrc = buffer_ops.create_buffer_resource(O, max_size=True)
        do_rsrc = buffer_ops.create_buffer_resource(DO, max_size=True)
        # DELTA must carry its real bound: a masked-off buffer_store is lowered to an
        # offset of 0x7fffffff and dropped by num_records, so an unbounded descriptor
        # would let the LPR-1 non-storing lanes of every row write 2 GB past the tensor.
        delta_rsrc = buffer_ops.create_buffer_resource(
            DELTA, max_size=False, num_records_bytes=_raw(total * fx.Index(4))
        )

        # THD packs O/dO as [B,S,Hq,D] but SBHD is [S,B,Hq,D], so the seq step is B*Hq*D
        # there. DELTA stays batch-major [B,Hq,S] in both cases.
        if const_expr(sbhd):
            base = ((s * ball + b) * fx.Index(NUM_HEADS_Q) + hq) * fx.Index(HEAD_DIM)
        else:
            base = ((b * sl + s) * fx.Index(NUM_HEADS_Q) + hq) * fx.Index(HEAD_DIM)
        # This lane's 16 B slice of the row; both loads are in flight before either is used.
        # Both streams non-temporal: O/dO is touched once and the set outruns LLC (same for dQ reduce).
        off = base + chunk * fx.Index(VEC)
        ov = buffer_ops.buffer_load(o_rsrc, off, vec_width=VEC, dtype=elem_dtype_l, cache_modifier=_ld_cm)
        dv = buffer_ops.buffer_load(do_rsrc, off, vec_width=VEC, dtype=elem_dtype_l, cache_modifier=_ld_cm)
        if const_expr(ODO_QFOLD):
            qi_rsrc = buffer_ops.create_buffer_resource(QI, max_size=True)
            qv = buffer_ops.buffer_load(qi_rsrc, off, vec_width=VEC, dtype=elem_dtype_l, cache_modifier=2)
        if const_expr(LSE_FOLD and not LSE_WG):
            # Issued with O/dO so its latency hides under theirs. Every lane of the row loads the
            # same scalar (one line), so no lane-predicate sits in front of the load.
            lsei_rsrc = buffer_ops.create_buffer_resource(
                LSEI, max_size=False, num_records_bytes=_raw(total * fx.Index(4))
            )
            # The forward's [B*S, Hq] storage the [B,Hq,S] view rides on.
            _li = fx.Float32(
                buffer_ops.buffer_load(
                    lsei_rsrc, (b * sl + s) * fx.Index(NUM_HEADS_Q) + hq, vec_width=1, dtype=fx.Float32
                )
            )
        if const_expr(ODO_FILL):
            img_rsrc = buffer_ops.create_buffer_resource(
                IMG, max_size=False, num_records_bytes=_raw(total * fx.Index(HEAD_DIM * 2))
            )
            img_off, img_mask = off, in_range
            buffer_ops.buffer_store(
                Vec.filled(VEC, 0.0, fx.Float32).to(elem_dtype_l).ir_value(),
                img_rsrc,
                img_off * fx.Index(2),
                mask=img_mask,
                offset_is_bytes=True,
            )
        if const_expr(ODO_QFOLD):
            # torch.mul(q, c) for bf16 q: fp32 multiply, round-to-nearest bf16 -- the same bits.
            qo_rsrc = buffer_ops.create_buffer_resource(
                QO, max_size=False, num_records_bytes=_raw(total * fx.Index(HEAD_DIM * 2))
            )
            buffer_ops.buffer_store(
                (Vec(qv).to(fx.Float32) * Vec.filled(VEC, float(q_fold), fx.Float32))
                .to(elem_dtype_l)
                .ir_value(),
                qo_rsrc,
                off * fx.Index(2),
                mask=in_range,
                offset_is_bytes=True,
            )
        prod = Vec(ov).to(fx.Float32) * Vec(dv).to(fx.Float32)
        acc = fx.Float32(0.0)
        for i in range_constexpr(VEC):
            acc = fx.Float32(_fadd(acc, Vec(prod)[i]))

        # Fold the LPR lanes of a row: they differ only in the low log2(LPR) lane bits.
        lane_i32 = fx.Int32(tid % fx.Index(64))
        for m in [1 << i for i in range_constexpr(LPR.bit_length() - 1)]:
            idx = _raw((lane_i32 ^ fx.Int32(m)) * fx.Int32(4))
            part = _raw(Vec.from_elements([acc], fx.Float32).bitcast(fx.Int32)[0])
            peer = rocdl.ds_bpermute(fx.Int32.ir_type, idx, part)
            peer_f = fx.Float32(_raw(Vec.from_elements([fx.Int32(peer)], fx.Int32).bitcast(fx.Float32)[0]))
            acc = fx.Float32(_fadd(acc, peer_f))

        # DELTA is transposed [B,Hq,S]: delta[b,hq,s] at (b*Hq + hq)*S + s. The ragged
        # backward instead keeps DELTA packed by token, the layout its LSE already has and
        # the fused body's per-segment gather reads (called with batch_size=1, s = token).
        if const_expr(token_major):
            delta_off = s * fx.Index(NUM_HEADS_Q) + hq
        else:
            delta_off = (b * fx.Index(NUM_HEADS_Q) + hq) * sl + s
        neg_acc = arith.subf(_raw(c_zero_f), _raw(acc), fastmath=fm)
        buffer_ops.buffer_store(
            fx.Float32(neg_acc),
            delta_rsrc,
            delta_off * fx.Index(4),
            mask=in_range & ArithValue(chunk == fx.Index(0)),
            offset_is_bytes=True,
        )
        if const_expr(LSE_FOLD and not LSE_WG):
            lseo_rsrc = buffer_ops.create_buffer_resource(
                LSEO, max_size=False, num_records_bytes=_raw(total * fx.Index(4))
            )
            buffer_ops.buffer_store(
                fx.Float32(arith.mulf(_raw(_li), _raw(fx.Float32(-_LOG2E)))),
                lseo_rsrc,
                delta_off * fx.Index(4),
                mask=in_range & ArithValue(chunk == fx.Index(0)),
                offset_is_bytes=True,
            )

    @flyc.jit
    def launch_flash_attn_bwd_odo(
        O: fx.Tensor,
        DO: fx.Tensor,
        DELTA: fx.Tensor,
        IMG: fx.Tensor,
        LSEI: fx.Tensor,
        LSEO: fx.Tensor,
        QI: fx.Tensor,
        QO: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        stream: fx.Stream,
    ):
        n_stile = (fx.Index(seq_len) + fx.Index(SPW - 1)) // fx.Index(SPW)
        if const_expr(N_QSP < q_split):
            n_stile = n_stile // fx.Index(q_split) * fx.Index(N_QSP)
        grid_x = fx.Index(batch_size) * fx.Index(WG_PER_STILE) * n_stile
        if const_expr(QS):
            grid_x = grid_x + _n_qwg(batch_size, seq_len)
        if const_expr(LSE_WG):
            grid_x = grid_x + _n_lwg(batch_size, seq_len)
        flash_attn_bwd_odo_kernel(
            O,
            DO,
            DELTA,
            IMG,
            LSEI,
            LSEO,
            QI,
            QO,
            batch_size,
            seq_len,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": f"{int(BLOCK)},{int(BLOCK)}",
            },
        ).launch(grid=(grid_x, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    _compiled: dict = {}

    def _launch(O, DO, DELTA, batch_size, seq_len, stream, img=None, lse=None, qio=None):
        assert img is not None or not FILL_IMG, "fill_img build needs an img argument"
        assert lse is not None or not LSE_FOLD, "lse_fold build needs (lse_in, lse_out)"
        assert qio is not None or not Q_FOLD, "q_fold build needs (q_in, q_out)"
        assert not LSE_WG or int(seq_len) % 4 == 0, "lse work-groups need S % 4 == 0"
        _lsi, _lso = (DELTA, DELTA) if lse is None else lse
        _qi, _qo = (O, O) if qio is None else qio
        args = (
            O,
            DO,
            DELTA,
            DELTA if img is None else img,
            _lsi,
            _lso,
            _qi,
            _qo,
            batch_size,
            seq_len,
            stream,
        )
        return _cached_launch(_compiled, launch_flash_attn_bwd_odo, None, args, {})

    def _compile(*args):
        return flyc.compile(launch_flash_attn_bwd_odo, *args)

    _launch.compile = _compile
    return _launch


def build_flash_attn_bwd_lset_module(B, Sq, Hq, scale, block=256):
    """OUT[b,h,s] = scale * IN[b,s,h], fp32 (the lse transpose-prescale).

    A work-group moves a TS x TH tile through LDS so both the load (TH consecutive heads of
    one q) and the store (TS consecutive q of one head) are 128 B contiguous. Row stride is
    padded by 4 floats so the strided LDS read hits four different banks.
    """
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "lse transpose kernel targets gfx950"
    TS = TH = _LSET_TILE
    VEC = 4
    BLOCK = block
    ROW = TH + VEC  # LDS row stride in floats
    TPR = TH // VEC  # threads covering one tile row on the load side
    assert TS * TH == BLOCK * VEC and Sq % TS == 0 and Hq % TH == 0
    NST, NHT = Sq // TS, Hq // TH
    allocator = SmemAllocator(None, arch=gpu_arch, global_sym_name="flash_attn_bwd_lset_smem")
    lds_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = lds_off + TS * ROW * 4

    @flyc.kernel(name="flash_attn_bwd_lset_kernel", known_block_size=[BLOCK, 1, 1])
    def flash_attn_bwd_lset_kernel(LSE: fx.Tensor, OUT: fx.Tensor):
        lds = SmemPtr(allocator.get_base(), lds_off, fx.Float32.ir_type, shape=(TS * ROW,)).get()
        bid = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        ht = bid % fx.Index(NHT)
        _r = bid // fx.Index(NHT)
        st = _r % fx.Index(NST)
        b = _r // fx.Index(NST)
        in_rsrc = buffer_ops.create_buffer_resource(LSE, max_size=True)
        out_rsrc = buffer_ops.create_buffer_resource(OUT, max_size=True)
        s0 = st * fx.Index(TS)
        h0 = ht * fx.Index(TH)

        # load: VEC consecutive heads of one q
        _s = tid // fx.Index(TPR)
        _h = (tid % fx.Index(TPR)) * fx.Index(VEC)
        Vec(
            buffer_ops.buffer_load(
                in_rsrc,
                ((b * fx.Index(Sq) + s0 + _s) * fx.Index(Hq)) + h0 + _h,
                vec_width=VEC,
                dtype=fx.Float32,
            )
        ).store(lds, [_s * fx.Index(ROW) + _h])
        gpu.barrier()

        # store: VEC consecutive q of one head
        _h = tid // fx.Index(TPR)
        _s = (tid % fx.Index(TPR)) * fx.Index(VEC)
        _sv = Vec.make_type(1, fx.Float32)
        _out = Vec.from_elements(
            [
                fx.Float32(Vec.load(_sv, lds, [(_s + fx.Index(j)) * fx.Index(ROW) + _h])[0])
                for j in range_constexpr(VEC)
            ],
            fx.Float32,
        ) * Vec.filled(VEC, scale, fx.Float32)
        buffer_ops.buffer_store(
            _out.ir_value(),
            out_rsrc,
            (((b * fx.Index(Hq) + h0 + _h) * fx.Index(Sq)) + s0 + _s) * fx.Index(4),
            offset_is_bytes=True,
        )

    @flyc.jit
    def launch_flash_attn_bwd_lset(LSE: fx.Tensor, OUT: fx.Tensor, stream: fx.Stream):
        allocator.finalized = False
        with ir.InsertionPoint(CompilationContext.get_current().gpu_module_body):
            allocator.finalize()
        flash_attn_bwd_lset_kernel(
            LSE,
            OUT,
            value_attrs={"rocdl.flat_work_group_size": f"{int(BLOCK)},{int(BLOCK)}"},
        ).launch(grid=(fx.Index(B * NST * NHT), 1, 1), block=(BLOCK, 1, 1), stream=stream)

    _compiled: dict = {}

    def _launch(*args, **kwargs):
        return _cached_launch(_compiled, launch_flash_attn_bwd_lset, None, args, kwargs)

    def _compile(*args):
        return flyc.compile(launch_flash_attn_bwd_lset, *args)

    _launch.compile = _compile
    return _launch


def build_flash_attn_bwd_dqred_module(
    num_heads,
    head_dim,
    batch_size,
    seq_len_q,
    block_kv,
    sm_scale,
    dtype_str="bf16",
    block=None,  # None: widest work-group that still tiles rows_per_wg*Hq*D (see below)
    rows_per_wg=2,
    uc=None,  # vector chunks per thread (None: one work-group per q group, see below)
    vec=8,  # elements per load: 8 = buffer_load_dwordx4 (also what the paired store needs)
    lpt=True,
    bat_lo=0,
    n_bat=None,  # None: the whole batch; else this launch owns batches [bat_lo, bat_lo+n_bat)
    # q_split/qsp_lo/n_qsp/block_q mirror the fused kernel's q-loop split: split s owns the
    # q blocks with (q/block_q) % q_split == s in every band, so once the dkdv launch for
    # splits [qsp_lo, qsp_lo+n_qsp) retires, exactly those q blocks are complete and can be
    # reduced while the rest of the band still runs. Same rows, same ascending band order,
    # so dQ is bitwise identical however the q blocks are partitioned across launches.
    q_split=1,
    qsp_lo=0,
    n_qsp=None,  # None: every q block (no q-split sub-range)
    block_q=_BWD_BLOCK_Q,
    causal_offset=0,  # Skv-Sq for a bottom-right-causal rectangular shape; 0 for square.
    window_left=-1,  # >=0: SWA -- also clamp the band loop's LOW edge (see g_lo). <0: full.
    sbhd=False,  # True: DQ is native SBHD [Sq,B,Hq,D]; remap the final store's row (see below).
    band_pad=0,  # padding bytes between band groups (see _WSQ_BAND_PAD); 0 = dense
    band_ilv=1,  # adjacent bands sharing one partial row (see _WSQ_BAND_ILV)
    band_ring=0,  # >0: band groups reuse this many workspace slots (see _wsq_ring_for)
    band_pair=0,  # >0: total band groups, folded in pairs g / ng-g (see _wsq_pair_ok)
    varlen=False,  # True: rows are packed q tokens of ``num_seg`` segments (see below)
    num_seg=1,
    # band_span: >0 = the workspace holds ONE GROUP of that many bands and this launch folds
    # the group, resuming the row's running fp32 sum from CARRY and leaving it there again
    # unless the group holds the row's top band (see _band_span_for). The group's first band
    # arrives as a device scalar in the CuSeqKv slot.
    band_span=0,
):
    """Fold the fused kernel's dQ split-K partials: DQ[b,q] = sm * Sum_b' WSQ[b',b,q].

    Only the bands a q row causally sees (b' <= q/BLOCK_KV) are read, in ascending
    order and with an fp32 accumulator, so the result is bitwise reproducible without
    atomics. One pass replaces torch's sum -> mul_ -> cast chain, which materialises an
    fp32 [B, BLOCK_KV*Hq*D] temporary per q group and touches it three more times.

    Under ``varlen`` the partials are packed by q TOKEN ([bands, total_q, Hq*D], built with
    batch_size=1 and seq_len_q=total_q so the band stride follows the workspace), and which
    bands a row sees comes from its OWN segment: the band window is derived per row from
    cu_seqlens rather than from one compile-time Sq and causal offset. A work-group then
    owns a SINGLE row, since a segment's token base carries no alignment and two
    consecutive packed rows can straddle a segment boundary without sharing a band window.
    That costs nothing: the work-group count is rows*Hq*D/chunk however the rows are split.

    A work-group owns ``rows_per_wg`` q rows (one q group, hence one band count -- which
    holds for a pair only when Sq and causal_offset are even; _reduce_dq_partials folds one
    row per work-group otherwise) and
    every thread carries ``uc`` independent 16 B chunks, so that many loads per band are
    in flight -- the band loop is dynamic and cannot be unrolled. ``lpt`` matters for the
    work-group width; every (block, uc, lpt) combination returns bit-identical dQ, so
    these are pure rate knobs: pick one by what it costs the co-resident body below, not by
    its own rate.

    ITS OWN RATE IS NOT WHAT TO TUNE FOR, THOUGH: this kernel runs CO-RESIDENT with the
    fused body (see _fused_pipelined), so what it really costs is the registers it takes
    out of the shared 512-dword pool. ``uc`` is that price -- a thread holds uc fp32
    accumulators of VEC plus uc loads in flight, so uc directly sets the per-wave
    allocation. Whether a smaller uc is worth its slower per-call rate depends entirely
    on whether the dwords it frees let a SECOND reduce wave co-reside per SIMD, which is
    a hard threshold effect (one more wave fitting is a step function, not a smooth
    trade), so the reduce's own latency barely matters: it runs mostly hidden inside the
    much longer fused kernel regardless of shape.

    The deciding equation is ceil8(alloc_body) + n*alloc_reduce <= 512, where alloc_body
    is whatever the fused kernel (see build_flash_attn_bwd_fused / g3_kreg / g1_ks_outer)
    currently allocates. Every uc/vec choice here must be re-verified against that
    equation whenever the fused body's own allocation changes, since a verdict taken at
    one alloc_body does not transfer to another -- crossing the 512 boundary evicts a
    wave outright rather than degrading gradually. The currently deployed uc favors
    fitting one FAST co-resident wave over one SLOW one, which measured strictly better
    than either the extra-wave attempt or the pre-donation baseline; re-run the sweep
    (interleaved against a baseline, not a lone number) before trusting a change here.

    Adding a THIRD wave is a measured LOSS, from both sides of the equation. The body
    sits at 455 dwords, so ceil8 456 + 2*24 leaves 56 -- two waves with 8 to spare, and a
    third needs 24 more. Donating them from the body costs more than the wave returns
    (k_reg=0 -> 434 dwords and -0.49%, g3_kreg=0 -> 428 and -2.0%, both on 32-sample
    same-process A/B), and shrinking the wave instead costs the same (rows_per_wg=1
    -0.14%, and uc=2 on the g3_kreg body -7.6%). Run alone this kernel already streams at
    the machine roofline, so extra waves cannot shorten it; they only take DRAM and issue
    from the body beside them. Treat two waves as the operating point and spend any future
    donation on the band width instead (see _fuse_blockkv_for).

    Only the LAST pipeline chunk's reduce runs with nothing beside it, so that one may
    legally take a different (wider, faster-standalone) shape -- a chunk owns a disjoint
    element slice, and uc/block partition elements rather than reordering a slot's band
    sum, so mixing shapes across launches is still bitwise identical. Measured: not a
    gain, because the tail dispatch is a small fraction of the whole call regardless of
    per-thread load count, so its co-resident slowdown (which does not apply to it in
    the first place, since nothing else runs beside it) was never the real cost.

    The dQ STORE is non-temporal: dQ is not read again in the backward, so keeping it in
    L2/MALL only evicts the dO the fused kernel re-reads once per band. It is not a general
    lever: on the fused kernel's own partial store the whole CPol space measured worse than
    the default cached policy, so a stream that something downstream re-reads keeps it.

    The partial READ keeps it too, and that was re-checked rather than assumed: this kernel
    runs CO-RESIDENT with the producer that wrote those partials, so dropping nt to let the
    just-written lines stay resident looks free, but it measured D128 797.8 THD / 757.1 SBHD
    against 810.6 / 774.4 with nt (D64 arm flat) -- the partial stream is far larger than
    any cache level, so retaining it only displaces the Q/dO the producer is re-reading.
    """
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "dq reduce kernel targets gfx950"
    elem_dtype = dtype_to_elem_type(dtype_str)
    HD = num_heads * head_dim
    SQ = seq_len_q
    VEC = vec
    RPW = rows_per_wg
    if block is None:
        # 16 is a last resort: it only serves one row of a narrow head (Hq*D = 128 mod 256,
        # e.g. Hq=5 at D=128), which an odd Sq or causal offset folds alone (_reduce_dq_partials).
        cands = [b for b in (512, 256, 128, 64, 32, 16) if (RPW * HD) % (b * VEC) == 0]
        assert cands, f"cannot tile {RPW}*{HD} elements into {VEC}-element lanes"
        block = cands[0]
    BLOCK = block
    LPT = lpt
    # ``uc`` splits a q group's RPW*Hq*D elements over N_CHUNK work-groups instead of
    # giving all of them to one, which is what prices this kernel's REGISTER footprint:
    # a thread carries UC fp32 accumulators of VEC plus UC loads in flight, so UC is the
    # per-wave allocation and the allocation is what decides how much of the 512-register
    # pool the fused kernel may keep for itself while a reduce work-group co-resides
    # beside it (see _dq_partial_ws / _fused_pipelined).
    UC = RPW * HD // (BLOCK * VEC) if uc is None else uc
    CHUNK_ELEMS = BLOCK * VEC * UC
    assert (RPW * HD) % CHUNK_ELEMS == 0, "rows_per_wg*Hq*D must tile the work-group"
    N_CHUNK = RPW * HD // CHUNK_ELEMS
    # ``batch_size`` is the workspace's band stride and stays whole-batch even when this
    # launch owns a batch slice, so a slice addresses exactly the rows the whole-batch
    # launch would have handed it and dQ comes out bitwise identical.
    NB = batch_size if n_bat is None else n_bat
    assert block_kv % RPW == 0 and (NB * SQ) % RPW == 0 and 0 <= bat_lo <= batch_size - NB
    # A row pair takes its band range from its first row, which is the pair's own only when the
    # pair sits in one batch (Sq even) and both rows see the same top band (offset even).
    assert RPW == 1 or (SQ % RPW == 0 and causal_offset % RPW == 0), "row pairs need even Sq and offset"
    ILV = band_ilv
    RING = int(band_ring)
    BAND_BYTES = batch_size * SQ * HD * 2 * ILV
    BAND_STRIDE = BAND_BYTES + band_pad
    PAIR = int(band_pair)
    PAIR_ROW_BYTES = ILV * block_kv * HD * 2 * ILV
    assert BAND_BYTES < (1 << 32), "band group must fit a 32-bit num_records"
    ROW0 = bat_lo * SQ
    NSEG = num_seg
    SPAN = int(band_span)
    assert not PAIR or (not RING and window_left < 0 and PAIR % 2 == 0 and not SPAN)
    DQ_BYTES = batch_size * SQ * HD * 2
    CARRY_BYTES = batch_size * SQ * HD * 4
    # Both are addressed by one descriptor whose num_records also does the row's "is this my
    # group" gating, so they have to fit a 32-bit byte count. The carry moves in 16 B pieces
    # (fp32 has no 32 B store), which is what pairs a VEC of 8 into two of them.
    assert not SPAN or (CARRY_BYTES < (1 << 32) and SPAN % ILV == 0 and VEC == 8)
    # A packed row's band window is per-segment, so nothing here may assume a single Sq:
    # the whole token axis is one "batch" and one row is one work-group (see above).
    assert not varlen or (NB == 1 and RPW == 1 and not sbhd and causal_offset == 0 and NSEG >= 1)

    QSP = q_split
    NQ = QSP if n_qsp is None else n_qsp
    BQ = block_q
    QSP_SUB = NQ < QSP  # this launch owns a strided subset of the q blocks
    assert 1 <= NQ <= QSP and 0 <= qsp_lo <= QSP - NQ
    if QSP_SUB:
        assert SQ % (BQ * QSP) == 0 and BQ % RPW == 0
    WG_PER_BLK = BQ // RPW  # work-groups per q block
    BLK_SEL = SQ // BQ // QSP * NQ  # q blocks this launch owns, per batch

    NGRP = NB * BLK_SEL * WG_PER_BLK if QSP_SUB else NB * SQ // RPW
    NWG = NGRP * N_CHUNK
    # A windowed row reads a fixed handful of bands, so consecutive work-groups re-read the same
    # K/V: hand each XCD a contiguous run of them and those re-reads stay in one L2 slice. Only
    # worth it when the chunks divide evenly across the XCDs, and only on a rectangle (a square's
    # causal_offset is 0, where the runs a row shares are already neighbours).
    XCD_CUT = (
        window_left >= 0
        and QSP == 1
        and NB == batch_size
        and causal_offset > 0
        and (N_CHUNK % _NUM_XCD == 0 or _NUM_XCD % N_CHUNK == 0)
    )

    @flyc.kernel(name="flash_attn_bwd_dqred_kernel", known_block_size=[BLOCK, 1, 1])
    def flash_attn_bwd_dqred_kernel(
        WSQ: fx.Tensor, DQ: fx.Tensor, CARRY: fx.Tensor, CuSeqQ: fx.Tensor, CuSeqKv: fx.Tensor
    ):
        bid = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        chunk = fx.Index(0)
        if const_expr(XCD_CUT):
            bid = fx.Index(xcd_remap_pid(bid, fx.Index(gpu.grid_dim.x), _NUM_XCD))
        if const_expr(LPT):
            # Longest-processing-time-first: work per work-group ramps along the grid
            # (band count = q/BLOCK_KV), so walking the grid backwards front-loads the
            # heaviest rows instead of leaving them to drain alone at the tail, with the
            # DRAM stream still sequential and the output bit-identical.
            bid = fx.Index(NWG - 1) - bid
        if const_expr(N_CHUNK > 1):
            # Chunk is the fastest grid axis, so neighbouring work-groups still read
            # neighbouring addresses (forwards or, under lpt, backwards).
            chunk = bid % fx.Index(N_CHUNK)
            bid = bid // fx.Index(N_CHUNK)
        if const_expr(QSP_SUB):
            # Grid is dense over the owned q blocks; spread it back onto the strided ones.
            _blk = bid // fx.Index(WG_PER_BLK)
            _qb = _blk % fx.Index(BLK_SEL)
            _qb = (_qb // fx.Index(NQ)) * fx.Index(QSP) + fx.Index(qsp_lo) + _qb % fx.Index(NQ)
            row0 = (
                fx.Index(ROW0)
                + (_blk // fx.Index(BLK_SEL)) * fx.Index(SQ)
                + _qb * fx.Index(BQ)
                + (bid % fx.Index(WG_PER_BLK)) * fx.Index(RPW)
            )
        else:
            row0 = fx.Index(ROW0) + bid * fx.Index(RPW)  # b*SQ + q of this group's first row
        # Topmost band this q group sees: with bottom-right causal masking a q row sees
        # keys kv <= q + causal_offset, so on a rectangular shape (Skv>Sq) it reaches
        # causal_offset//block_kv bands higher than its own. causal_offset==0 for square.
        # SWA also bounds the LOW band: the fused body's windowed q-loop only wrote this q's
        # dQ slot in bands whose kv range overlaps [q+off-W, q+off], so a band below
        # g_lo = floor(max(0, q_blk+off-W) / block_kv) never wrote it -- summing it would read
        # a stale slot. The fused body writes at q-BLOCK granularity (a band takes/leaves a
        # whole BLOCK_Q run of q together), so the low edge must be computed from the block's
        # first row q_blk, not the work-group's row0: when W is not a block_kv multiple (e.g.
        # W=2047), a per-row floor would vary inside one block and skip a band that did write.
        # (g needs no such alignment: the rows of a work-group share it, since rows are paired
        # only when Sq and the offset are even -- see _reduce_dq_partials.) Full-causal (window_left<0)
        # keeps g_lo=0, so range(0, g+1) is unchanged and the ISA stays byte-identical.
        if const_expr(varlen):
            # Ragged: this row's segment owns both edges. The segment is the largest s with
            # CuSeqQ[s] <= row0, found by a branchless binary search over the compile-time
            # segment count (every value here is work-group uniform, hence scalar).
            _cuq_rsrc = buffer_ops.create_buffer_resource(CuSeqQ, max_size=True)
            _cukv_rsrc = buffer_ops.create_buffer_resource(CuSeqKv, max_size=True)

            def _cu_at(rsrc, idx):
                return fx.Index(fx.Int32(buffer_ops.buffer_load(rsrc, idx, vec_width=1, dtype=fx.Int32)))

            _seg = fx.Index(0)
            _nstep = max(1, (NSEG - 1).bit_length())
            for _si in range_constexpr(_nstep):
                _cand = _seg + fx.Index(1 << (_nstep - 1 - _si))
                _fits = ArithValue(_cand < fx.Index(NSEG))
                _probe = fx.Index(_fits.select(_cand, fx.Index(NSEG - 1)))
                _take = _fits & ArithValue(_cu_at(_cuq_rsrc, _probe) <= row0)
                _seg = fx.Index(_take.select(_cand, _seg))
            _qbeg = _cu_at(_cuq_rsrc, _seg)
            _qlen = _cu_at(_cuq_rsrc, _seg + fx.Index(1)) - _qbeg
            _kvlen = _cu_at(_cukv_rsrc, _seg + fx.Index(1)) - _cu_at(_cukv_rsrc, _seg)
            _qloc = row0 - _qbeg
            # Segment-local causal edge q + (Skv_seg - Sq_seg), kept non-negative by
            # comparing before subtracting (a segment may have fewer keys than queries, and
            # a row below its first key attends nothing at all -> empty band range).
            _top = _qloc + _kvlen
            _att = ArithValue(_top >= _qlen)
            g = fx.Index(_att.select(_top - _qlen, fx.Index(0))) // fx.Index(block_kv)
            if const_expr(window_left >= 0):
                _lonum = _qloc - (_qloc % fx.Index(BQ)) + _kvlen
                _losub = _qlen + fx.Index(window_left)
                g_lo = fx.Index(
                    ArithValue(_lonum > _losub).select((_lonum - _losub) // fx.Index(block_kv), fx.Index(0))
                )
            else:
                g_lo = fx.Index(0)
            g_hi = fx.Index(_att.select(g + fx.Index(1), g_lo))
        else:
            _qloc = row0 % fx.Index(SQ)
            g = (_qloc + fx.Index(causal_offset)) // fx.Index(block_kv)
            if const_expr(window_left >= 0):
                _dlt = causal_offset - window_left  # constexpr int, may be negative
                _qblk = _qloc - (_qloc % fx.Index(BQ))
                if const_expr(_dlt >= 0):
                    _lonum = _qblk + fx.Index(_dlt)
                else:
                    _dsub = fx.Index(-_dlt)
                    _lonum = fx.Index(ArithValue(_qblk > _dsub).select(_qblk - _dsub, fx.Index(0)))
                g_lo = _lonum // fx.Index(block_kv)
            else:
                g_lo = fx.Index(0)
            g_hi = g + fx.Index(1)
        if const_expr(SPAN):
            # This launch owns bands [blo, blo+SPAN) and the workspace holds exactly those,
            # so the row's band range is clipped into the group and re-based onto it. A row
            # whose top band is below the group was finished by an earlier launch; a row
            # above it leaves its running sum in CARRY. Both are expressed by CLAMPING the
            # range to empty and by zeroing a descriptor's num_records rather than by
            # branching, so a work-group with nothing to do issues no memory at all.
            # The pass's first band: its own device scalar where the cu_seqlens slot is free,
            # one entry past the segment table on a ragged launch (see _cu_band_rows).
            if const_expr(varlen):
                _lo_rsrc, _lo_idx = _cukv_rsrc, fx.Index(NSEG + 1)
            else:
                _lo_rsrc = buffer_ops.create_buffer_resource(CuSeqKv, max_size=True)
                _lo_idx = fx.Index(0)
            _blo = fx.Index(fx.Int32(buffer_ops.buffer_load(_lo_rsrc, _lo_idx, vec_width=1, dtype=fx.Int32)))
            _bhi = _blo + fx.Index(SPAN)
            _abs_lo, _abs_hi = g_lo, g_hi
            _top = fx.Index(ArithValue(_abs_hi < _bhi).select(_abs_hi, _bhi))
            g_lo = fx.Index(ArithValue(g_lo > _blo).select(g_lo - _blo, fx.Index(0)))
            g_hi = fx.Index(ArithValue(_top > _blo).select(_top - _blo, fx.Index(0)))
            _live = ArithValue(g_hi > g_lo)
            _final = _live & ArithValue(_abs_hi <= _bhi)
            if const_expr(varlen):
                # A ragged row can see no key at all (its segment has fewer keys than
                # queries), which makes it live in NO group -- so the first group also owns
                # the zero store such a row gets for free when one pass folds every band.
                _final = _final | (ArithValue(_abs_hi <= _abs_lo) & ArithValue(_blo == fx.Index(0)))
            _carry_on = _live & ArithValue(_abs_hi > _bhi)
        base = row0 * fx.Index(HD) + chunk * fx.Index(CHUNK_ELEMS) + tid * fx.Index(VEC)
        offs = [base + fx.Index(c * BLOCK * VEC) for c in range_constexpr(UC)]
        if const_expr(ILV > 1):
            iloffs = [
                (o // fx.Index(head_dim)) * fx.Index(ILV * head_dim) + o % fx.Index(head_dim) for o in offs
            ]
        else:
            iloffs = offs
        c_zero_vec = Vec.filled(VEC, 0.0, fx.Float32).ir_value()

        if const_expr(SPAN):
            # Resume where the previous group left off. The first group has nothing to
            # resume: its descriptor is empty, the loads return zeros, and 0 + first band is
            # bitwise what the single-group kernel accumulates -- so however the band axis is
            # cut, dQ is the same left-to-right fp32 sum over the same ascending bands.
            _carry_rd = buffer_ops.create_buffer_resource(
                CARRY,
                max_size=False,
                num_records_bytes=_raw(
                    fx.Index(
                        (_live & ArithValue(_blo > fx.Index(0))).select(fx.Index(CARRY_BYTES), fx.Index(0))
                    )
                ),
            )
            acc = [
                Vec(buffer_ops.buffer_load(_carry_rd, o, vec_width=4, dtype=fx.Float32))
                .shuffle(
                    Vec(buffer_ops.buffer_load(_carry_rd, o + fx.Index(4), vec_width=4, dtype=fx.Float32)),
                    list(range(VEC)),
                )
                .ir_value()
                for o in offs
            ]
        else:
            acc = [c_zero_vec for _ in range_constexpr(UC)]
        for band, inner in range(g_lo, g_hi, fx.Index(1), init=acc):
            _grp = band // fx.Index(ILV) if const_expr(ILV > 1) else band
            if const_expr(RING):
                _grp = _grp % fx.Index(RING)
            if const_expr(PAIR):
                # Mirrors the writer's fold term for term (see _wsq_pair_ok); order must match.
                _hi = ArithValue(_grp * fx.Index(2) > fx.Index(PAIR))
                _shift = fx.Index(_hi.select(_grp * fx.Index(PAIR_ROW_BYTES), fx.Index(0)))
                _grp = fx.Index(_hi.select(fx.Index(PAIR) - _grp, _grp))
                _band_base = _grp * fx.Index(BAND_STRIDE) - _shift
            else:
                _band_base = _grp * fx.Index(BAND_STRIDE)
            band_rsrc = buffer_ops.create_buffer_resource(
                WSQ,
                max_size=False,
                num_records_bytes=_raw(fx.Index(BAND_BYTES)),
                base_byte_offset=_raw(_band_base),
            )
            _lane = (band % fx.Index(ILV)) * fx.Index(head_dim) if const_expr(ILV > 1) else None
            parts = [
                buffer_ops.buffer_load(
                    band_rsrc,
                    o if _lane is None else o + _lane,
                    vec_width=VEC,
                    dtype=elem_dtype,
                    cache_modifier=2,
                )
                for o in iloffs
            ]
            acc = yield [
                (Vec(inner[c]) + Vec(parts[c]).to(fx.Float32)).ir_value() for c in range_constexpr(UC)
            ]
        if const_expr(UC == 1):
            acc = [acc]  # a lone iter_arg comes back bare rather than as a 1-element list

        if const_expr(SPAN):
            # A row whose top band is above this group hands the fp32 sum on instead of
            # storing dQ, and the two descriptors make that choice by num_records.
            _carry_wr = buffer_ops.create_buffer_resource(
                CARRY,
                max_size=False,
                num_records_bytes=_raw(fx.Index(_carry_on.select(fx.Index(CARRY_BYTES), fx.Index(0)))),
            )
            for c in range_constexpr(UC):
                for s in range_constexpr(VEC // 4):
                    _cv = Vec(acc[c])
                    buffer_ops.buffer_store(
                        _cv.shuffle(_cv, [4 * s + i for i in range_constexpr(4)]).ir_value(),
                        _carry_wr,
                        (offs[c] + fx.Index(4 * s)) * fx.Index(4),
                        cache_modifier=2,
                        offset_is_bytes=True,
                    )
            dq_rsrc = buffer_ops.create_buffer_resource(
                DQ,
                max_size=False,
                num_records_bytes=_raw(fx.Index(_final.select(fx.Index(DQ_BYTES), fx.Index(0)))),
            )
        else:
            dq_rsrc = buffer_ops.create_buffer_resource(DQ, max_size=True)
        sm_vec = Vec.filled(VEC, sm_scale, fx.Float32)
        # PAIR_ST: pair quad neighbours for a full-width store -- wins for a window, not full-causal.
        PAIR_ST = window_left >= 0
        if const_expr(PAIR_ST):
            _pair_lo = ArithValue((tid & fx.Index(1)) == fx.Index(0))
        for c in range_constexpr(UC):
            _v = (Vec(acc[c]) * sm_vec).to(elem_dtype)
            if const_expr(PAIR_ST):
                _dw = _v.bitcast(fx.Int32)
                _sw = [
                    rocdl.update_dpp(
                        fx.Int32.ir_type, _raw(_dw[i]), _raw(_dw[i]), _QUAD_SWAP, 0xF, 0xF, False
                    )
                    for i in range_constexpr(4)
                ]
                _pick = [_pair_lo.select(_dw[i], _sw[i + 2]) for i in range_constexpr(2)]
                _pick += [_pair_lo.select(_sw[i], _dw[i + 2]) for i in range_constexpr(2)]
                _o = offs[c]
                _outs = [
                    (
                        Vec.from_elements([fx.Int32(p) for p in _pick], fx.Int32).bitcast(elem_dtype),
                        (_o - (_o & fx.Index(31)))
                        + ((_o & fx.Index(8)) << fx.Index(1))
                        + ((_o & fx.Index(16)) >> fx.Index(1)),
                    )
                ]
            else:
                # The workspace's D axis is permuted so the fused kernel can write a q row's
                # partial 64 B at a time (see the store in `_gemm3_tiles`): bit 4 of the real
                # D index sits at bit 2 of the permuted one, so a chunk's VEC elements are read
                # contiguously here and written back as VEC/4 runs of 4 at their un-permuted
                # address -- cheap on this read-bandwidth-bound kernel, and it halves the
                # partial store's request count on the fused kernel's critical path instead.
                _outs = []
                for s in range_constexpr(VEC // 4):
                    _o = offs[c] + fx.Index(4 * s)
                    _outs.append(
                        (
                            _v.shuffle(_v, [4 * s, 4 * s + 1, 4 * s + 2, 4 * s + 3]),
                            (_o - (_o & fx.Index(31)))
                            + ((_o & fx.Index(24)) >> fx.Index(1))
                            + (((_o >> fx.Index(2)) & fx.Index(1)) << fx.Index(4)),
                        )
                    )
            for _val, _dq_off in _outs:
                if const_expr(sbhd):
                    _row = _dq_off // fx.Index(HD)
                    _d = _dq_off - _row * fx.Index(HD)
                    _bb = _row // fx.Index(SQ)
                    _qq = _row - _bb * fx.Index(SQ)
                    _st_off = (_qq * fx.Index(batch_size) + _bb) * fx.Index(HD) + _d
                else:
                    _st_off = _dq_off
                buffer_ops.buffer_store(
                    _val.ir_value(),
                    dq_rsrc,
                    _st_off * fx.Index(2),
                    cache_modifier=2,
                    offset_is_bytes=True,
                )

    @flyc.jit
    def launch_flash_attn_bwd_dqred(
        WSQ: fx.Tensor,
        DQ: fx.Tensor,
        CARRY: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        stream: fx.Stream,
    ):
        flash_attn_bwd_dqred_kernel(
            WSQ,
            DQ,
            CARRY,
            CuSeqQ,
            CuSeqKv,
            value_attrs={"rocdl.flat_work_group_size": f"{int(BLOCK)},{int(BLOCK)}"},
        ).launch(grid=(fx.Index(NWG), 1, 1), block=(BLOCK, 1, 1), stream=stream)

    _compiled: dict = {}

    def _launch(*args, **kwargs):
        return _cached_launch(_compiled, launch_flash_attn_bwd_dqred, None, args, kwargs)

    def _compile(*args):
        return flyc.compile(launch_flash_attn_bwd_dqred, *args)

    _launch.compile = _compile
    return _launch


def build_flash_attn_bwd_slotred_module(
    n_slots,
    n_groups,
    n_elems,
    dtype_str="bf16",
    block=256,
    uc=2,
    vec=8,
    sub=None,
):
    """Fold two split-K workspaces in one pass: OUT[g,i] = Sum_{s<NS} WS[g,s,i] -- the dK/dV
    q_split reduction. Ascending slot order into an fp32 accumulator keeps it bitwise
    reproducible; ``block``/``uc``/``vec`` size the grid and the registers (_slotred_cfg)."""
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "slot reduce kernel targets gfx950"
    elem_dtype = dtype_to_elem_type(dtype_str)
    VEC = vec
    BLOCK = block
    UC = uc
    TILE = BLOCK * UC * VEC  # elements one work-group folds, per tensor
    # sub = (rows, rstride, base, span): fold only a strided sub-range of the element axis
    # -- ``rows`` runs of ``span`` contiguous elements, run r based at r*rstride + base.
    # The whole-tensor form is the same walk with one run per group (see _slot_sub_plan).
    ROWS, RSTRIDE, BASE, SPAN = sub if sub is not None else (n_groups, n_elems, 0, n_elems)
    W_RSTRIDE = RSTRIDE if sub is not None else n_slots * n_elems
    assert SPAN % TILE == 0, "the folded run must tile the work-group"
    WPG = SPAN // TILE
    NS = n_slots

    @flyc.kernel(name="flash_attn_bwd_slotred_kernel", known_block_size=[BLOCK, 1, 1])
    def flash_attn_bwd_slotred_kernel(WSK: fx.Tensor, DK: fx.Tensor, WSV: fx.Tensor, DV: fx.Tensor):
        bid = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        row = bid // fx.Index(WPG)
        tile = bid % fx.Index(WPG)
        _off = fx.Index(BASE) + tile * fx.Index(TILE) + tid * fx.Index(VEC)
        o_base = row * fx.Index(RSTRIDE) + _off
        w_base = row * fx.Index(W_RSTRIDE) + _off
        # Both tensors are read exactly once and their outputs are not read again in the
        # backward, so nothing here belongs in L2 -- the same non-temporal pair the dQ
        # reduce uses.
        for _ws, _out in ((WSK, DK), (WSV, DV)):
            ws_rsrc = buffer_ops.create_buffer_resource(_ws, max_size=True)
            out_rsrc = buffer_ops.create_buffer_resource(_out, max_size=True)
            parts = [
                [
                    buffer_ops.buffer_load(
                        ws_rsrc,
                        w_base + fx.Index(s * n_elems + c * BLOCK * VEC),
                        vec_width=VEC,
                        dtype=elem_dtype,
                        cache_modifier=2,
                    )
                    for s in range_constexpr(NS)
                ]
                for c in range_constexpr(UC)
            ]
            for c in range_constexpr(UC):
                acc = Vec(parts[c][0]).to(fx.Float32)
                for s in range_constexpr(1, NS):
                    acc = acc + Vec(parts[c][s]).to(fx.Float32)
                buffer_ops.buffer_store(
                    acc.to(elem_dtype).ir_value(),
                    out_rsrc,
                    (o_base + fx.Index(c * BLOCK * VEC)) * fx.Index(2),
                    cache_modifier=2,
                    offset_is_bytes=True,
                )

    @flyc.jit
    def launch_flash_attn_bwd_slotred(
        WSK: fx.Tensor, DK: fx.Tensor, WSV: fx.Tensor, DV: fx.Tensor, stream: fx.Stream
    ):
        flash_attn_bwd_slotred_kernel(
            WSK,
            DK,
            WSV,
            DV,
            value_attrs={"rocdl.flat_work_group_size": f"{int(BLOCK)},{int(BLOCK)}"},
        ).launch(grid=(fx.Index(ROWS * WPG), 1, 1), block=(BLOCK, 1, 1), stream=stream)

    _compiled: dict = {}

    def _launch(*args, **kwargs):
        return _cached_launch(_compiled, launch_flash_attn_bwd_slotred, None, args, kwargs)

    def _compile(*args):
        return flyc.compile(launch_flash_attn_bwd_slotred, *args)

    _launch.compile = _compile
    return _launch


_A16_BLOCK = 256
_DQA16_CACHE: dict = {}


def build_flash_attn_bwd_dqa16_module(B, Sq, Hq, D, sm_scale):
    """Un-permute the a16 dQ image (see ``_g3_a16``) into dQ, scaled: a pure bit permutation of the
    flat index, no LDS and no cross-lane step. The lane map looks scrambled on the READ side on
    purpose -- it is picked so a lane's dwords are consecutive and each store fills a write granule."""
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "a16 un-permute kernel targets gfx950"
    elem_dtype = dtype_to_elem_type("bf16")
    NPAIR = D // 32
    assert D % 32 == 0 and Sq % 16 == 0
    WPG = _A16_BLOCK // 64
    NWAVE = B * (Sq // 16) * Hq
    assert NWAVE % WPG == 0, "the wave count must tile the work-group"
    NTILE = Sq // 16
    IMG_B = Sq * Hq * D  # elements one batch owns

    @flyc.kernel(name="flash_attn_bwd_dqa16_kernel", known_block_size=[_A16_BLOCK, 1, 1])
    def flash_attn_bwd_dqa16_kernel(IMG: fx.Tensor, DQ: fx.Tensor):
        tid = fx.Index(gpu.thread_idx.x)
        wid = fx.Index(gpu.block_idx.x) * fx.Index(WPG) + tid // fx.Index(64)
        lane = tid % fx.Index(64)
        lane16 = lane & fx.Index(15)
        w1 = (lane >> fx.Index(5)) & fx.Index(1)
        kgh = (lane >> fx.Index(4)) & fx.Index(1)
        _u = wid
        qh = _u % fx.Index(Hq)
        _r = _u // fx.Index(Hq)
        qt = _r % fx.Index(NTILE)
        bb = _r // fx.Index(NTILE)

        img_rsrc = buffer_ops.create_buffer_resource(IMG, max_size=True)
        dq_rsrc = buffer_ops.create_buffer_resource(DQ, max_size=True)
        ibase = (
            bb * fx.Index(IMG_B)
            + (qt * fx.Index(Hq) + qh) * fx.Index(NPAIR * 512)
            + w1 * fx.Index(256)
            + kgh * fx.Index(64)
            + lane16 * fx.Index(2)
        )
        parts = [
            [
                buffer_ops.buffer_load(
                    img_rsrc,
                    ibase + fx.Index(p * 512 + w0 * 128 + kgl * 32),
                    vec_width=2,
                    dtype=elem_dtype,
                )
                for kgl in range_constexpr(2)
                for w0 in range_constexpr(2)
            ]
            for p in range_constexpr(NPAIR)
        ]
        q = (
            (qt >> fx.Index(1)) * fx.Index(32)
            + ((lane16 >> fx.Index(2)) & fx.Index(1)) * fx.Index(16)
            + (qt & fx.Index(1)) * fx.Index(8)
            + (lane16 >> fx.Index(3)) * fx.Index(4)
            + (lane16 & fx.Index(3))
        )
        _row = q * fx.Index(B) + bb
        obase = (_row * fx.Index(Hq) + qh) * fx.Index(D) + w1 * fx.Index(16) + kgh * fx.Index(8)
        sm_vec = Vec.filled(8, sm_scale, fx.Float32)
        for j in range_constexpr(NPAIR):
            _lo = Vec(parts[j][0]).shuffle(Vec(parts[j][1]), [0, 1, 2, 3])
            _hi = Vec(parts[j][2]).shuffle(Vec(parts[j][3]), [0, 1, 2, 3])
            _v = _lo.shuffle(_hi, [0, 1, 2, 3, 4, 5, 6, 7])
            buffer_ops.buffer_store(
                (_v.to(fx.Float32) * sm_vec).to(elem_dtype).ir_value(),
                dq_rsrc,
                (obase + fx.Index((j % NPAIR) * 32)) * fx.Index(2),
                offset_is_bytes=True,
            )

    @flyc.jit
    def launch_flash_attn_bwd_dqa16(IMG: fx.Tensor, DQ: fx.Tensor, stream: fx.Stream):
        flash_attn_bwd_dqa16_kernel(
            IMG,
            DQ,
            value_attrs={"rocdl.flat_work_group_size": f"{_A16_BLOCK},{_A16_BLOCK}"},
        ).launch(grid=(fx.Index(NWAVE // WPG), 1, 1), block=(_A16_BLOCK, 1, 1), stream=stream)

    _compiled: dict = {}

    def _launch(*args, **kwargs):
        return _cached_launch(_compiled, launch_flash_attn_bwd_dqa16, None, args, kwargs)

    def _compile(*args):
        return flyc.compile(launch_flash_attn_bwd_dqa16, *args)

    _launch.compile = _compile
    return _launch


def build_flash_attn_bwd_post_module(
    B, Sq, Hq, D, sm_scale, n_slots, n_elems, slot_cfg=(256, 2, 8), descend=True, fold_cm=(2, 2), dq_cm=0
):
    """The two passes that follow the a16 body, as ONE launch: the dQ un-permute (exactly
    build_flash_attn_bwd_dqa16_module's arithmetic; its lane map, or at D128 the transposed
    row-major one of _dqa16_rows, bitwise the same dQ) and the whole-tensor dK/dV slot
    fold (exactly build_flash_attn_bwd_slotred_module's ascending-slot fp32 sum, so dK/dV stay
    bitwise). They read disjoint buffers, but as two launches they serialize -- a HIP graph runs
    even a forked branch in queue order -- and each pays its own ramp and tail. The grid
    interleaves the two kinds of work-group (RA un-permute WGs, then one fold WG, repeating), so
    the fold's streams run under the un-permute's image reads and the stores of both."""
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "post-body kernel targets gfx950"
    elem_dtype = dtype_to_elem_type("bf16")
    BLOCK = _A16_BLOCK
    NPAIR = D // 32
    assert D % 32 == 0 and Sq % 16 == 0
    WPG = BLOCK // 64
    NWAVE = B * (Sq // 16) * Hq
    assert NWAVE % WPG == 0
    NA = NWAVE // WPG  # un-permute work-groups
    NTILE = Sq // 16
    IMG_B = Sq * Hq * D
    SB, UC, VEC = slot_cfg
    assert SB == BLOCK, "both halves share one work-group size"
    TILE = BLOCK * UC * VEC
    assert n_elems % TILE == 0
    NSW = n_elems // TILE  # fold work-groups
    assert NA % NSW == 0, "the un-permute grid must be a whole multiple of the fold grid"
    RA = NA // NSW
    PER = RA + 1
    NS = n_slots
    LD_CM, ST_CM = fold_cm
    # D == 128: the row-major un-permute (_dqa16_rows); dq_cm is its dQ store policy.
    ROWS = NPAIR == 4

    def _dqa16_rows(IMG, DQ, awg, tid):
        # _dqa16's tile and arithmetic with the lane map transposed. The image keeps 4 q rows x
        # 2 d in each 16 B chunk, so a lane owning image bits (p, w1, kgh, l3, l2) loads the 4
        # chunks (kgl, w0) and regroups them in registers into 4 q rows x 8 contiguous d: 4 x 16 B
        # loads instead of 16 x 4 B, and every dQ store instruction writes 4 whole 256 B rows
        # instead of 16 half lines. Same bits as _dqa16.
        wid = awg * fx.Index(WPG) + tid // fx.Index(64)
        lane = tid % fx.Index(64)
        l2 = lane & fx.Index(1)
        l3 = (lane >> fx.Index(1)) & fx.Index(1)
        kgh = (lane >> fx.Index(2)) & fx.Index(1)
        w1 = (lane >> fx.Index(3)) & fx.Index(1)
        pp = lane >> fx.Index(4)
        qh = wid % fx.Index(Hq)
        _r = wid // fx.Index(Hq)
        qt = _r % fx.Index(NTILE)
        bb = _r // fx.Index(NTILE)
        img_rsrc = buffer_ops.create_buffer_resource(IMG, max_size=True)
        dq_rsrc = buffer_ops.create_buffer_resource(DQ, max_size=True)
        ibase = (
            bb * fx.Index(IMG_B)
            + (qt * fx.Index(Hq) + qh) * fx.Index(NPAIR * 512)
            + pp * fx.Index(512)
            + w1 * fx.Index(256)
            + kgh * fx.Index(64)
            + l3 * fx.Index(16)
            + l2 * fx.Index(8)
        )
        ch = [
            Vec(
                buffer_ops.buffer_load(
                    img_rsrc, ibase + fx.Index(w0 * 128 + kgl * 32), vec_width=8, dtype=elem_dtype
                )
            )
            for kgl in range_constexpr(2)
            for w0 in range_constexpr(2)
        ]
        q0 = (
            (qt >> fx.Index(1)) * fx.Index(32)
            + l2 * fx.Index(16)
            + (qt & fx.Index(1)) * fx.Index(8)
            + l3 * fx.Index(4)
        )
        dcol = pp * fx.Index(32) + w1 * fx.Index(16) + kgh * fx.Index(8)
        sm_vec = Vec.filled(8, sm_scale, fx.Float32)
        for r in range_constexpr(4):
            # q row l1 l0 = r of every chunk, in output d order (kgl, w0, e).
            _lo = ch[0].shuffle(ch[1], [2 * r, 2 * r + 1, 8 + 2 * r, 9 + 2 * r])
            _hi = ch[2].shuffle(ch[3], [2 * r, 2 * r + 1, 8 + 2 * r, 9 + 2 * r])
            _v = _lo.shuffle(_hi, [0, 1, 2, 3, 4, 5, 6, 7])
            _row = (q0 + fx.Index(r)) * fx.Index(B) + bb
            buffer_ops.buffer_store(
                (_v.to(fx.Float32) * sm_vec).to(elem_dtype).ir_value(),
                dq_rsrc,
                ((_row * fx.Index(Hq) + qh) * fx.Index(D) + dcol) * fx.Index(2),
                cache_modifier=dq_cm,
                offset_is_bytes=True,
            )

    def _dqa16(IMG, DQ, awg, tid):
        if const_expr(ROWS):
            _dqa16_rows(IMG, DQ, awg, tid)
            return
        wid = awg * fx.Index(WPG) + tid // fx.Index(64)
        lane = tid % fx.Index(64)
        lane16 = lane & fx.Index(15)
        w1 = (lane >> fx.Index(5)) & fx.Index(1)
        kgh = (lane >> fx.Index(4)) & fx.Index(1)
        _u = wid
        qh = _u % fx.Index(Hq)
        _r = _u // fx.Index(Hq)
        qt = _r % fx.Index(NTILE)
        bb = _r // fx.Index(NTILE)
        img_rsrc = buffer_ops.create_buffer_resource(IMG, max_size=True)
        dq_rsrc = buffer_ops.create_buffer_resource(DQ, max_size=True)
        ibase = (
            bb * fx.Index(IMG_B)
            + (qt * fx.Index(Hq) + qh) * fx.Index(NPAIR * 512)
            + w1 * fx.Index(256)
            + kgh * fx.Index(64)
            + lane16 * fx.Index(2)
        )
        parts = [
            [
                buffer_ops.buffer_load(
                    img_rsrc,
                    ibase + fx.Index(p * 512 + w0 * 128 + kgl * 32),
                    vec_width=2,
                    dtype=elem_dtype,
                )
                for kgl in range_constexpr(2)
                for w0 in range_constexpr(2)
            ]
            for p in range_constexpr(NPAIR)
        ]
        q = (
            (qt >> fx.Index(1)) * fx.Index(32)
            + ((lane16 >> fx.Index(2)) & fx.Index(1)) * fx.Index(16)
            + (qt & fx.Index(1)) * fx.Index(8)
            + (lane16 >> fx.Index(3)) * fx.Index(4)
            + (lane16 & fx.Index(3))
        )
        _row = q * fx.Index(B) + bb
        obase = (_row * fx.Index(Hq) + qh) * fx.Index(D) + w1 * fx.Index(16) + kgh * fx.Index(8)
        sm_vec = Vec.filled(8, sm_scale, fx.Float32)
        for j in range_constexpr(NPAIR):
            _lo = Vec(parts[j][0]).shuffle(Vec(parts[j][1]), [0, 1, 2, 3])
            _hi = Vec(parts[j][2]).shuffle(Vec(parts[j][3]), [0, 1, 2, 3])
            _v = _lo.shuffle(_hi, [0, 1, 2, 3, 4, 5, 6, 7])
            buffer_ops.buffer_store(
                (_v.to(fx.Float32) * sm_vec).to(elem_dtype).ir_value(),
                dq_rsrc,
                (obase + fx.Index(j * 32)) * fx.Index(2),
                offset_is_bytes=True,
            )

    def _slot(WSK, DK, WSV, DV, swg, tid):
        _off = swg * fx.Index(TILE) + tid * fx.Index(VEC)
        _loaded = []
        for _ws, _out in ((WSK, DK), (WSV, DV)):
            ws_rsrc = buffer_ops.create_buffer_resource(_ws, max_size=True)
            out_rsrc = buffer_ops.create_buffer_resource(_out, max_size=True)
            parts = [
                [
                    buffer_ops.buffer_load(
                        ws_rsrc,
                        _off + fx.Index(s * n_elems + c * BLOCK * VEC),
                        vec_width=VEC,
                        dtype=elem_dtype,
                        cache_modifier=LD_CM,
                    )
                    for s in range_constexpr(NS)
                ]
                for c in range_constexpr(UC)
            ]
            _loaded.append((parts, out_rsrc))
        for parts, out_rsrc in _loaded:
            for c in range_constexpr(UC):
                acc = Vec(parts[c][0]).to(fx.Float32)
                for s in range_constexpr(1, NS):
                    acc = acc + Vec(parts[c][s]).to(fx.Float32)
                buffer_ops.buffer_store(
                    acc.to(elem_dtype).ir_value(),
                    out_rsrc,
                    (_off + fx.Index(c * BLOCK * VEC)) * fx.Index(2),
                    cache_modifier=ST_CM,
                    offset_is_bytes=True,
                )

    @flyc.kernel(name="flash_attn_bwd_post_kernel", known_block_size=[BLOCK, 1, 1])
    def flash_attn_bwd_post_kernel(
        IMG: fx.Tensor, DQ: fx.Tensor, WSK: fx.Tensor, DK: fx.Tensor, WSV: fx.Tensor, DV: fx.Tensor
    ):
        bid = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        grp = bid // fx.Index(PER)
        sub = bid % fx.Index(PER)
        _is_a = ArithValue(sub < fx.Index(RA))

        def _arm_a():
            _dqa16(IMG, DQ, grp * fx.Index(RA) + sub, tid)
            return []

        def _arm_s():
            # The fold walks its tiles opposite to the un-permute: two streams sweeping in lock step
            # can keep their HBM channels aliased for the whole pass.
            _slot(WSK, DK, WSV, DV, (fx.Index(NSW - 1) - grp) if descend else grp, tid)

        _if_wave(_is_a, [], _arm_a, _arm_s)

    @flyc.jit
    def launch_flash_attn_bwd_post(
        IMG: fx.Tensor,
        DQ: fx.Tensor,
        WSK: fx.Tensor,
        DK: fx.Tensor,
        WSV: fx.Tensor,
        DV: fx.Tensor,
        stream: fx.Stream,
    ):
        flash_attn_bwd_post_kernel(
            IMG,
            DQ,
            WSK,
            DK,
            WSV,
            DV,
            value_attrs={"rocdl.flat_work_group_size": f"{BLOCK},{BLOCK}"},
        ).launch(grid=(fx.Index(NA + NSW), 1, 1), block=(BLOCK, 1, 1), stream=stream)

    _compiled: dict = {}

    def _launch(*args, **kwargs):
        return _cached_launch(_compiled, launch_flash_attn_bwd_post, None, args, kwargs)

    def _compile(*args):
        return flyc.compile(launch_flash_attn_bwd_post, *args)

    _launch.compile = _compile
    return _launch


_POST_CACHE: dict = {}
# Fused post-body launch (_post_body_a16): fold (block, uc, vec), fold tiles descending, fold (load,
# store) cache policies, and the row-major un-permute's dQ store policy. Chosen at B1 S8192 Hq64/Hkv8
# D128 (q_split 2) against the separate dQ un-permute + slot-reduce pair. The dQ store is non-temporal
# (3) and the slot loads allocate (0), so the 256 MB MALL keeps the dQ image, the dK/dV slots and the
# first 1/8 of O/dO (_ODO_FOLD_CFG ld_alloc) from one call to the next.
_A16_POST_CFG = ((256, 1, 8), True, (0, 2), 3)


def _post_body_a16(img, dq, ws_dk, ws_dv, n_slots, B, Sq, Hq, D, scale, stream):
    """dQ un-permute + whole-tensor dK/dV slot fold in one launch (build_flash_attn_bwd_post_module).
    Returns (dk, dv) flat, or None when the shapes do not tile it (the caller then runs the two
    separate passes)."""
    n_elems = ws_dk.numel() // n_slots
    cfg, descend, fold_cm, dq_cm = _A16_POST_CFG
    tile = cfg[0] * cfg[1] * cfg[2]
    na = B * (Sq // 16) * Hq // (_A16_BLOCK // 64)
    if (
        n_slots < 2
        or cfg[0] != _A16_BLOCK
        or ws_dv.numel() != ws_dk.numel()
        or D % 32
        or Sq % 16
        or (B * (Sq // 16) * Hq) % (_A16_BLOCK // 64)
        or n_elems < tile
        or n_elems % tile
        or na % (n_elems // tile)
    ):
        return None
    key = (B, Sq, Hq, D, scale, n_slots, n_elems, cfg, descend, fold_cm, dq_cm)
    launch = _POST_CACHE.get(key)
    if launch is None:
        if len(_POST_CACHE) >= 16:
            _POST_CACHE.clear()
        launch = build_flash_attn_bwd_post_module(
            B, Sq, Hq, D, scale, n_slots, n_elems, cfg, descend, fold_cm, dq_cm
        )
        _POST_CACHE[key] = launch
    dk = torch.empty(n_elems, device=ws_dk.device, dtype=ws_dk.dtype)
    dv = torch.empty(n_elems, device=ws_dv.device, dtype=ws_dv.dtype)
    launch(img, dq.reshape(-1), ws_dk.reshape(-1), dk, ws_dv.reshape(-1), dv, stream)
    return dk, dv


def build_flash_attn_bwd_dkdv_module(
    num_heads,
    head_dim,
    causal=True,
    dtype_str="bf16",
    sm_scale=None,
    waves_per_eu=2,
    block_kv=128,
    # block_q: q rows staged per q-loop trip (None = _BWD_BLOCK_Q). Under a left window a
    # band's q extent is exactly BLOCK_KV + W rows, so a block_q that divides it walks the
    # SAME (kv,q) area in fewer staging trips -- 96 covers 64+128 in two instead of three.
    block_q=None,
    num_kv_heads=None,
    q_split=2,
    window_left=-1,
    batch_size=None,  # compile-time B; required for SBHD seq-step stride bake
    sbhd=False,  # SBHD [S,B,H,D] native layout (seq-step = B*H*D)
    agpr=_DKDV_AGPR,  # force N MFMA accumulators into AGPRs (0 disables); layout-agnostic
    # g2d: GEMM2 transpose-read prefetch depth (ring across dt). Depth-1 wins even once
    # deeper rings are register-free, because the read-ahead burst displaces MFMA issue
    # more than it saves in fences -- cutting fences is not this body's currency,
    # MFMA-run density is.
    g2d=1,
    mfma_tie=0,
    mfma_tie_cons=0,  # index into _MFMA_TIE_CONS
    dv_pin=None,
    # dma_grp: how many GQA heads stage their Q/dO tiles in one shot, see _q_body.
    dma_grp=1,
    # pf_ring: double the Q/dO slot ring (2*dma_grp deep) and stage one head-group ahead,
    # so the whole rendezvous collapses to ONE barrier parked inside a GEMM2 run instead
    # of a barrier pair at the head boundary. See _head_step_lds/_q_body.
    pf_ring=False,
    # g1_ks_outer: emit GEMM1's D-contraction outermost so its accumulator chains
    # interleave instead of running one dependent MFMA after another. See _gemm_qk.
    # On for D128 and for the fused body; forcing it off there is 881.6 / 877.6 (-1.1%).
    g1_ks_outer=None,  # None = on for D128
    varlen=False,  # ragged / block-causal: per-segment [tok_base,tok_end) from cu_seqlens
    square=True,  # caller guarantees Sq==Skv (causal_offset==0); gates the FQ_PAIR windowed
    # optimization, which is only correct for square shapes (see FQ_PAIR).
    kv_halves=1,
    wsq_pad=0,  # padding bytes between dQ partial band groups (see _WSQ_BAND_PAD)
    wsq_ilv=1,  # adjacent bands sharing one partial row (see _WSQ_BAND_ILV)
    wsq_ring=0,  # >0: band groups reuse this many workspace slots (see _wsq_ring_for)
    wsq_pair=0,  # >0: total band groups, folded in pairs g / ng-g (see _wsq_pair_ok)
    # wsq_a16: atomics into a band-less bf16 image instead of split-K partials; the caller
    # owes the zeroing and the un-permute (see _dq_a16_for, FILL_IMG).
    wsq_a16=False,
    # band_span: >0 = this launch owns ONE GROUP of that many kv bands (see _band_span_for).
    # K/V/DK/DV still span the whole kv axis; the group's first kv row arrives as a device
    # scalar in the CuSeqKv slot, and seq_len_k is the group's own extent, so the grid, the
    # band decode and the workspace all size themselves to the group.
    band_span=0,
    # band_pair: persistent band-pair grid (see BPAIR); the caller guarantees an even band
    # count and an XCD-divisible B*Hkv.
    band_pair=False,
    k_reg=True,  # feed GEMM1a's B from the K register packs, not the LDS tile (see K_REG)
    # g3_kreg: hold GEMM3's whole K^T fragment set live for the band instead of reading it
    # back per head-step. K^T is head-invariant, so this is pure read removal. See G3_KREG.
    g3_kreg=False,
    g3_dbat=None,
    # g1_pf: GEMM2 d-tiles of cover to give the next q-half's GEMM1 A reads (0 = off).
    # See G1_PF.
    g1_pf=0,
    g3d=None,  # GEMM3 kstep prefetch ring depth (None = 6, capped by G3_KSTEPS). See G3D.
    # iglp: LLVM IGroupLP strategy handed the head-step region (None = 2). See EXP_IGLP.
    iglp=None,
    # q_pref: stage the Q/dO tiles through VGPRs and issue head h+1's fetch at the top of
    # head-step h, so a whole head-step covers it. See Q_PREF.
    q_pref=False,
    # g3_defer: run GEMM3 one head-step late off a second dS slot. See G3_DEFER.
    g3_defer=True,
    g3_st_at=None,
    g3_st_n=None,
    # g3_st_hs: hand a head-step's dQ partial stores to the next head-step. See G3_ST_HS.
    g3_st_hs=False,
    # g3_st_g2: issue the handed-on stores one per GEMM2 d-tile. See G3_ST_G2.
    g3_st_g2=False,
    # g3_st_w: dQ rows per hand-off, 0 = a whole emission at a time. See G3_ST_W.
    g3_st_w=0,
    g3_sb=None,
    # g2_half: flush GEMM2 per q-half instead of once per q-loop trip (None = fused only).
    # It shortens the pack live ranges, which is what lets BLOCK_Q grow past 64. See G2_HALF.
    g2_half=None,
    # g2_hsx: GEMM2 d-tiles a fused-half (G2_KVFUSE) head-step hands to the NEXT head-step's
    # deferred GEMM3 (0 = off). See G2_HSX.
    g2_hsx=0,
    # g2_fill: hand the dS pack and its LDS publish to GEMM2 so they land under its MFMA
    # run instead of in the bare window ahead of it. See G2_FILL.
    g2_fill=False,
    # g2_weave: interleave the dS blocks g2_fill parks with GEMM2's first d-tile instead of
    # emitting them as one block ahead of its MFMA run. See G2_WEAVE.
    g2_weave=False,
    # g2_hs: GEMM2 d-tiles handed across the dS fence, to cover GEMM3's read burst with
    # MFMAs that do not read it (0 = off). See G2_HS.
    g2_hs=0,
    # g2_kvfuse: emit the kv halves' GEMM2 d-tile loops as one, sharing the transpose
    # reads they both contract. See G2_KVFUSE.
    g2_kvfuse=False,
    # qdo_tail: two-slot Q/dO ring under the deferred GEMM3. Head h+1's tile is committed at
    # the end of head-step h (qdo_tail_dt < 0) or inside its GEMM2 at d-tile qdo_tail_dt, so
    # one [drain, barrier] per head-step publishes both it and the deferred dS. See QDO_TAIL.
    qdo_tail=False,
    qdo_tail_dt=-1,
    # qdo_dma: under QDO_TAIL, stage heads 1.. of a q-block straight into their ring slot with
    # buffer_load ... lds instead of VGPRs + a ds_write commit. See QDO_DMA.
    qdo_dma=False,
    g3_kpre=False,
    # g1_kvfuse: the kv halves also share GEMM1a's A fragments, on top of the fused GEMM2
    # they need to be emitted as one chain per q-half. See G1_KVFUSE.
    g1_kvfuse=False,
    # g1_dosh: share GEMM1b's dO A-fragments across the kv halves too. See G1_DOSH.
    g1_dosh=0,
    # qsp_lo/n_qsp: dispatch only the q_split sub-range [qsp_lo, qsp_lo+n_qsp) instead of
    # all q_split subsets. A split owns the q blocks with (q/BLOCK_Q) % q_split == split
    # in EVERY band, so a sub-range launch completes those q rows' dQ partials outright
    # and its reduce can start while the remaining splits still run. Grid, slot indices
    # and per-work-group work are otherwise untouched, so dQ/dK/dV stay bitwise identical.
    qsp_lo=0,
    n_qsp=None,  # None = all q_split subsets (single whole-band dispatch)
    bat_lo=0,
    # flat_wg: work-group size, and on this part it is really a REGISTER-FILE choice.
    # 512 (8 waves) puts two waves on every SIMD, capping each at 256 architected
    # registers; 256 (4 waves, one per SIMD) opens the whole 512-register file to a
    # single wave via AGPRs. The wide fused band needs the second form: its wider
    # accumulator set only fits spill-free there, and one wave per SIMD also doubles
    # ROWS_PER_WAVE_KV so each transpose-read feeds more MFMAs. The two forms trade
    # per-cycle efficiency against clock roughly evenly on their own; what makes the
    # four-wave form the right pick is the registers per SIMD it leaves free, which is
    # what lets the dQ reduce co-reside (see `_dq_partial_ws` / `_fused_pipelined`).
    flat_wg=256,
):
    """Build the dK/dV KV-outer backward launcher (clean mirror of the forward).

    One work-group owns BLOCK_KV rows of one kv-head and loops the GQA group's
    q-heads and causal q-blocks, accumulating dK/dV in registers. q_split splits
    the q-loop deterministically: cyclic subsets, reduced afterwards.
    """
    gpu_arch = get_hip_arch()
    assert gpu_arch.startswith("gfx950"), "bwd dkdv kernel targets gfx950"
    assert dtype_str == "bf16", "bwd dkdv kernel targets bf16"
    assert causal, "bwd dkdv kernel is causal-only for the GPT-OSS campaign"

    # Q arrives prescaled by sm*log2e (see _prescale_q) and -log2e*lse is folded into GEMM1a's
    # MFMA C-init, so the accumulator already IS the base-2 softmax exponent. Not combinable with Schraudolph:
    # its lse*2^23+bias addend loses the low mantissa bits through the f32 MFMA accumulator.
    # buffer_load_dwordx4 ... lds (16B DMA-to-LDS) needs gfx950+ (gfx94x has only
    # the 4B dword variant). DMA bypasses the VGPR staging of the Q/dO tile loads,
    # relieving register pressure on this VGPR-locked (236 VGPR, occ ~2) kernel.
    ENABLE_DMA = not gpu_arch.startswith("gfx942")

    if num_kv_heads is None:
        num_kv_heads = num_heads
    assert num_heads % num_kv_heads == 0

    BLOCK_Q = _BWD_BLOCK_Q if block_q is None else int(block_q)
    WARP_SIZE = 64
    NUM_XCD = _NUM_XCD
    BLOCK_KV = block_kv
    Q_SPLIT = q_split
    assert q_split >= 1
    N_QSP = Q_SPLIT if n_qsp is None else n_qsp
    QSP_LO = qsp_lo
    BAT_LO = int(bat_lo)
    BPAIR = bool(band_pair)
    assert not BPAIR or (num_kv_heads % NUM_XCD == 0 and window_left < 0 and not varlen and not band_span)
    assert 1 <= N_QSP <= Q_SPLIT and 0 <= QSP_LO <= Q_SPLIT - N_QSP
    assert BAT_LO == 0 or (batch_size is not None and 0 < BAT_LO < batch_size)
    flat_work_group_size = flat_wg
    NUM_WAVES = flat_work_group_size // WARP_SIZE
    BLOCK_SIZE = flat_work_group_size
    KV_HALVES = max(1, int(kv_halves))
    assert KV_HALVES == 1 or BLOCK_KV % (KV_HALVES * NUM_WAVES * 16) == 0
    BKV_H = BLOCK_KV // KV_HALVES
    ROWS_PER_WAVE_KV = BKV_H // NUM_WAVES

    # ---- 16x16x32 bf16 MFMA tiling (M=N=16, K=32): four independent 16x16 accumulator
    # chains at the same accumulator VGPR total (dkdv is MFMA dep-wait bound). Lane layout:
    # lane%16 = M/N index, lane//16 = K-subgroup (4 x 8 = K32) and, on the C output, the
    # M-block ((lane//16)*4 + t, t in 0..3 -> 4 f32/lane).
    # 32x32x16 buys nothing here: LDS traffic per carrier is the same either way, so the
    # wider MFMA only halves instruction count where issue is nowhere near a limit, and
    # GEMM2 cannot even take it -- P/dS sit in the GEMM1 C-layout, which is not
    # lane-uniform the way 32x32x16 needs without a cross-lane shuffle or a second LDS trip. ----
    M_TILE = 16
    N_TILE = 16
    D_TILE = 16
    K_STEP_QK = 32  # K=32 per GEMM1 MFMA (contract over D)
    K_STEPS_QK = head_dim // K_STEP_QK  # d64 -> 2
    NT = ROWS_PER_WAVE_KV // N_TILE  # kv 16-tiles per wave: 32/16 = 2
    MT = BLOCK_Q // M_TILE  # q 16-tiles: 64/16 = 4
    # The rotation granule must stay INSIDE the tile: too wide runs a wave's dS rows into the
    # next wave's, and only dQ goes wrong.
    G3S_SWZ = min(BLOCK_Q, 64) // 8 - 1
    DT = head_dim // D_TILE  # D 16-tiles: 64/16 = 4
    PV_K_STEP = 32  # K=32 per GEMM2 MFMA (contract over q)
    PV_K_STEPS = BLOCK_Q // PV_K_STEP  # 64/32 = 2
    assert PV_K_STEPS >= 1, "BLOCK_Q must cover one GEMM2 K-step (>= 2 * N_TILE q rows)"

    # ---- Fifth GEMM (dQ). dQ^T[m=D][n=q] = K^T @ dS^T contracts over the block's kv
    # rows, so both operands need the kv axis as the MFMA k axis: the prescaled K tile
    # ([kv][D]) and a dS staging tile ([kv][BLOCK_Q]) both live in LDS in the Q/dO tile
    # layout and are read transposed (ds_read_tr16). The two reads share one row->k
    # mapping, so the kv permutation the transpose imposes cancels out. Each wave owns a
    # G3_DT x G3_QT patch of the DT x MT output tiles and contracts the WHOLE band, so no
    # cross-wave reduction is needed (only the RAW barrier on the dS tile). ----
    WSQ_PAD = int(wsq_pad)
    WSQ_ILV = int(wsq_ilv)
    WSQ_RING = int(wsq_ring)
    WSQ_PAIR = int(wsq_pair)
    assert not WSQ_PAIR or (not WSQ_RING and window_left < 0 and WSQ_PAIR % 2 == 0)
    WSQ_A16 = bool(wsq_a16)
    A16_NATIVE = WSQ_A16 and head_dim == 64
    # A band group only shifts where this launch's kv rows sit; every other assumption of the
    # body has to still hold, so it rides the plain full-causal path only -- square SBHD, or
    # ragged (whose bands are per segment).
    BAND_SPAN = int(band_span)
    assert not BAND_SPAN or (window_left < 0 and (varlen or (sbhd and square)))
    # Where the group's kv rows are addressed FROM is what the two carriers differ in. A dense
    # launch is handed the group's own kv extent, so its rows are group-local and every causal
    # term is lifted back onto the axis. A ragged launch reads its extent from cu_seqlens and
    # addresses kv by the row's absolute position in the segment either way, so there the group
    # shifts the band INDEX alone and the rest of the body is already exact.
    BAND_LIFT = BAND_SPAN and not varlen
    # K has to be in LDS for GEMM3; V only ever feeds GEMM1b, so staging it too is purely
    # a register trade. It wins by a wide margin: leaving the V packs in registers costs
    # 16 VGPR for the whole kernel and measured 225 spill dwords (vs 36) and -6%.
    G3_KSTEPS = BLOCK_KV // PV_K_STEP  # kv 32-steps per band
    G3D = min(6 if g3d is None else int(g3d), G3_KSTEPS)
    MFMA_TIE = int(mfma_tie or 0)
    MFMA_TIE_CONS = _MFMA_TIE_CONS[int(mfma_tie_cons)]
    DV_PIN = (NT >= 3) if dv_pin is None else bool(dv_pin)
    G3_WAVES = min(NUM_WAVES, max(1, DT * MT // min(4, DT * MT)))  # waves carrying GEMM3
    G3_TILES = max(1, DT * MT // G3_WAVES)  # output tiles per carrier wave
    # Re-pricing GEMM3's patch shape once K^T is band-resident (G3_KRT) is bound by the
    # co-residency budget, not by LDS read count: growing G3_DT multiplies every wave's
    # resident set, not just its read count, so shrinking the patch only pays off if it
    # frees enough registers for the co-resident dQ-reduce wave (`_dq_partial_ws`) to fit.
    G3_QT = min(MT, 2 if G3_TILES >= 2 else 1)  # q 16-tiles per wave
    G3_DT = G3_TILES // G3_QT  # D 16-tiles per wave
    G3_DBAT = G3_DT if g3_dbat is None else int(g3_dbat)
    G3_QGRP = MT // G3_QT  # q-tile groups; wave -> (D group, q group)
    # G3_SPLIT: run GEMM3 as one pass per q-half instead of once at the head-step's end,
    # to fill this body's one bare-MFMA VALU window. Disabled: LLVM hoists the early
    # pass's MFMAs to the top of its emission region instead of leaving them where aimed,
    # so the bare run grows instead of shrinking.
    G3_SPLIT = False
    G3_SPL_STRIDE = G3_QGRP if G3_SPLIT else 1  # q-tile stride within a wave's patch
    G3_SPL_AT = 1  # q-half whose GEMM1 the early pass is emitted after
    G3D_E = 3  # kstep prefetch depth of the early split pass
    # window_left>=0 (SWA) rides the fused path too: the G3 q-loop takes the windowed
    # upper bound (_qhi) and the reduce clamps the band range with a lower edge (g_lo).
    # Ragged varlen rides it as well: every base, descriptor and loop bound below is
    # already shadowed to the segment, so only the dQ workspace has to move from a
    # per-batch slab to rows packed by q token (see _wsq_band).
    assert head_dim in (64, 128)
    assert DT * MT == G3_WAVES * G3_DT * G3_QT, "GEMM3 tiles must partition over carriers"
    # A wave's D-tiles must pair up (and start even) for the permuted partial layout
    # the store in _gemm3_tiles and the reduce in build_flash_attn_bwd_dqred_module
    # both assume; G3_DT even makes _g3d0 = (wave/G3_QGRP)*G3_DT even too.
    assert G3_DT % 2 == 0, "permuted dQ partial layout needs an even G3_DT"
    assert G3_DBAT % 2 == 0 and G3_DT % G3_DBAT == 0, "a D-tile group holds whole pairs"
    assert BLOCK_KV % PV_K_STEP == 0
    assert batch_size is not None, "fused dQ needs compile-time B for the workspace stride"
    # D128's occ-1 recipe (dma_grp=2 + pf_ring) does not port here even though the
    # fused body is now one wave per SIMD too: the dS ring has no fence of its own,
    # it rides the PER-HEAD Q/dO staging barrier pair, and both alternatives either
    # trip this assert (dma_grp=2, which pays that pair once per two heads instead)
    # or fail the bitwise-determinism gate (pf_ring). See QDO_TAIL for why giving the
    # ring its own fence loses on this body's fence-trading economics.
    assert dma_grp == 1 or (head_dim == 128 and not g3_defer), (
        "fused dQ rides the per-head Q/dO staging barriers as the dS WAR fence"
    )

    # EXP_IGLP: at one wave/SIMD there's no sibling wave to hide exp2 latency under, so
    # hand the head-step region to an IGroupLP exp-interleave strategy instead of
    # hand-placed barriers. Gated to NUM_WAVES == 4 (see _dq_partial_ws for the call count).
    EXP_IGLP = NUM_WAVES == 4
    # LLVM IGLPStrategyID: 2 = MFMAExpInterleave, 3 = MFMAExpSimpleInterleave -- two pipelines
    # out of one region, so the id is a scheduling choice, not a tuning constant. Id 1
    # (MFMASmallGemmSingleWave) asserts in the pass on this body and is not selectable.
    IGLP_EXP_INTERLEAVE = 2 if iglp is None else int(iglp)
    # G2_HALF: run GEMM2 once per q-half instead of once per head-step. Fused-only -- the
    # split bodies keep the single call so their ISA stays byte-identical; see the
    # emission point in _head_step_lds for what it buys.
    G2_HALF = True if g2_half is None else bool(g2_half)
    # G2_FILL: the dS pack and its LDS publish are the tail of a bare VALU window, and the
    # writes then stand alone before the head-step's drain. Emitted between the first d-tile's
    # dV and dK groups they gain that run as cover, still ahead of the dK MFMAs that read them.
    G2_FILL = bool(g2_fill) and G2_HALF and not G3_SPLIT
    # G2_WEAVE: as one block the parked dS scale-and-pack chain reaches the ISA with no MFMA in
    # flight, and it cannot be covered from outside (every value descends from this half's
    # GEMM1). It does split per kv tile: tile nt's block feeds only tile nt's dK MFMA.
    G2_WEAVE = bool(g2_weave) and G2_FILL
    # G2_HS: GEMM2's last d-tiles close the head-step as a bare MFMA run -- their operands
    # are long since read, so the run issues in a quarter of the time it occupies the matrix
    # pipe. Handed across the dS fence they instead cover GEMM3's transpose-read burst.
    G2_HS = int(g2_hs or 0) if (G2_HALF and not g3_defer and KV_HALVES == 1 and G3_WAVES == NUM_WAVES) else 0
    assert G2_HS < DT, "a handed-on GEMM2 tail must leave the d-tile ring a step to run"
    # G1_PF: GEMM2 and GEMM3 read a step ahead of their MFMAs; GEMM1's A fragments have no ring,
    # so their batch opens each q-half with the whole LDS latency and no matrix work in flight.
    # Issued from the previous half's GEMM2 that latency lands under the run, at equal dwords.
    G1_PF = (0 if g1_pf is None else int(g1_pf)) if G2_HALF else 0
    G1_PF_AT = DT - G1_PF  # GEMM2 d-tile the reads are issued from
    # G2_KVFUSE: the kv halves contract the SAME Q/dO fragments against different packs, so
    # one fused d-tile loop reads each fragment once and doubles the MFMA run between two
    # reads (see K_REG). The price is half one's packs living across half two.
    G2_KVFUSE = bool(g2_kvfuse) and KV_HALVES > 1 and G2_HALF and not G3_SPLIT and not G2_FILL and G2_HS == 0
    assert not (G2_KVFUSE and (DV_PIN or G1_PF)), "a fused-half GEMM2 has one pack set per half"
    # G1_KVFUSE: GEMM1's A fragments are q-half state, not kv-half state, so the second
    # half re-reads what the first already holds. Sharing GEMM1a's set deletes those reads
    # and the file absorbs it; GEMM1b's would have to cross a whole GEMM1a and does not fit.
    # G2_HSX: the deferred GEMM3 opens with its transpose-read burst and nothing in flight to
    # cover it, while the fused GEMM2 closes the head-step with a run whose operands are long
    # since read. Handing GEMM2's last d-tile(s) across the head boundary lands them inside
    # the next head-step's GEMM3 read burst. Every accumulator still takes head h's term
    # before head h+1's, so dK/dV stay bitwise; the last head of a q block emits its own.
    G2_HSX = int(g2_hsx or 0) if (G2_KVFUSE and g3_defer and G3_WAVES == NUM_WAVES and G2_HS == 0) else 0
    assert G2_HSX < DT, "a handed-on GEMM2 tail must leave the d-tile ring a step to run"
    G1_KVFUSE = (int(g1_kvfuse) & 1) != 0 and G2_KVFUSE
    G1_IPRE = (int(g1_kvfuse) & 2) != 0 and G2_KVFUSE
    # G1_DOSH: GEMM1b's dO A-fragments are q-half state too. Running both kv halves' S GEMMs
    # first and then both halves' dP GEMMs reads them once per q-half instead of once per kv
    # half, without holding Q's and dO's sets live at the same time.
    # The lse / -delta C-inits are q-half state as well, so the same order lets one read of
    # each feed both halves (bits 16/32) -- unlike G1_IPRE, nothing has to cross a GEMM1a.
    G1_DOSH = (int(g1_dosh) & 1) != 0 and G1_KVFUSE and not G1_IPRE
    G1_DOSH_SB = (int(g1_dosh) & 2) != 0  # sched_barrier between the S and dP runs
    G1_DOSH_IG2 = (int(g1_dosh) & 4) != 0  # second IGroupLP region over the dP run
    G1_DOSH_IL = (int(g1_dosh) & 8) != 0  # softmax of half h right behind dP of half h
    G1_DOSH_LI = (int(g1_dosh) & 16) != 0  # one lse C-init read for both halves
    G1_DOSH_DI = (int(g1_dosh) & 32) != 0  # one -delta C-init read for both halves
    G1_DOSH_EA = (int(g1_dosh) & 64) != 0  # read the dO set ahead of the S run
    G1_PIN = (int(g1_dosh) >> 8) & 0xFF if G1_DOSH else 0
    # sched_barrier mask between pinned (MFMA, exp) pairs: LDS, VMEM and SALU may cross.
    G1_PIN_MASK = 0x314 | (0x2 if (G1_PIN & 2) else 0)
    # FQ_PAIR: the fused body's four staggered waves attend q ranges one half-tile apart,
    # so a paired trip carries two of them in one tile (see _dma_bases's poff).
    FQ_PAIR = (
        window_left >= 0
        and square
        and head_dim == 64
        and NUM_WAVES == 4
        and Q_SPLIT == 1
        and ENABLE_DMA
        and not bool(pf_ring)
        and PV_K_STEPS == 2
        and BLOCK_Q // 2 == PV_K_STEP
        and ROWS_PER_WAVE_KV == BLOCK_Q // 2
        and BLOCK_KV == NUM_WAVES * (BLOCK_Q // 2)
        and window_left % BLOCK_Q == 0
        and window_left // (BLOCK_Q // 2) >= NUM_WAVES - 2
        and G3_QT * 2 == MT
    )
    FQ_HALF = BLOCK_Q // 2
    FQ_PAIR_POFF = ((window_left // FQ_HALF) + 1) * FQ_HALF if FQ_PAIR else 0
    FQ_PAIR_NX = (NUM_WAVES - 1) if FQ_PAIR else 0  # paired trips (one per stagger step)
    FQ_PAIR_NF = (((window_left // FQ_HALF) - NUM_WAVES + 2) // 2) if FQ_PAIR else 0
    # Q_BOUND: the windowed q-loop grid is BLOCK_KV-aligned, not BLOCK_Q-aligned, so when
    # BLOCK_Q doesn't divide BLOCK_KV (or FQ_PAIR fixes the trip count at NB) the band
    # nearest the sequence end walks past real rows and needs an explicit mask term.
    Q_BOUND = window_left >= 0 and (BLOCK_KV % BLOCK_Q != 0 or FQ_PAIR)
    # WIN_DIST: mask off one live band-relative distance instead of a live compare pair per element.
    WIN_DIST = window_left >= 0
    # WIN_KV_BELOW: a rectangle's low kv rows fall out of every q row's window, so give their K/V
    # a ZERO num_records to skip DRAM, and renumber kv_tile_idx among the live tiles so the
    # dispatch order stays dense over what is left. Both halves are priced by ONE rectangle:
    # the tile count they centre the renumbering on is the grid's, which on a ragged batch is
    # the PADDED count of the longest segment rather than this segment's own -- so a short
    # segment's live bands get renumbered towards the far end of its dispatch run, and the
    # machine walks that segment's empty tiles first. The ragged branch keeps the dense
    # ascending walk, where a band's neighbours are the ones re-reading its q rows.
    WIN_KV_BELOW = window_left >= 0 and not square and not varlen
    # WIN_XCD: give each XCD a contiguous dispatch run so its re-read bands stay in one L2 slice.
    WIN_XCD = window_left >= 0 and N_QSP == 1
    # s_waitcnt SIMM16 selecting lgkmcnt(0) alone: vmcnt/expcnt stay at their maxima, so the
    # wait retires the LDS traffic without also retiring in-flight global stores.
    WAIT_LGKM = 0xC07F

    def _lgkm_wait(n):
        # s_waitcnt lgkmcnt(n), vmcnt/expcnt left open (the gfx9 encoding of WAIT_LGKM).
        return WAIT_LGKM | (int(n) << 8)

    assert BKV_H % NUM_WAVES == 0
    assert ROWS_PER_WAVE_KV % N_TILE == 0
    assert BLOCK_Q % M_TILE == 0
    assert head_dim % 32 == 0 and head_dim >= 64

    if sm_scale is None:
        sm_scale = 1.0 / host_math.sqrt(head_dim)

    NUM_HEADS_Q = num_heads
    NUM_HEADS_KV = num_kv_heads
    GQA_GROUP_SIZE = NUM_HEADS_Q // NUM_HEADS_KV
    HEAD_DIM = head_dim
    STRIDE_TOKEN_Q = NUM_HEADS_Q * HEAD_DIM
    STRIDE_TOKEN_KV = NUM_HEADS_KV * HEAD_DIM
    # SBHD [S,B,H,D]: per-token seq step is B*H*D (batch interleaved in the seq axis)
    # while the per-batch base is only H*D. THD/BSHD keep RD==STRIDE (dense). The
    # dk/dv workspace is reorganized to [q_split, Skv, B, Hkv, D] so the host's
    # slot reduction (sum over the leading q_split axis) yields SBHD contiguously.
    if sbhd:
        assert batch_size is not None, "SBHD dkdv needs compile-time batch_size"
    RD_STRIDE_Q = (batch_size * STRIDE_TOKEN_Q) if sbhd else STRIDE_TOKEN_Q
    RD_STRIDE_KV = (batch_size * STRIDE_TOKEN_KV) if sbhd else STRIDE_TOKEN_KV

    Q_STRIDE = HEAD_DIM
    LDS_TILE = BLOCK_Q * Q_STRIDE
    LDS_DO_BASE = LDS_TILE
    LDS_TOTAL = 2 * LDS_TILE
    # DMA_GRP heads share one Q/dO staging round-trip (see _q_body). One LDS slot per
    # head of the group; occ is register-bound at 1 for D128, so the extra LDS is free.
    DMA_GRP = max(1, int(dma_grp))
    assert GQA_GROUP_SIZE % DMA_GRP == 0, "dma_grp must divide the GQA group"
    # PF_RING doubles the ring so a group's tiles are staged one group-step before they
    # are read. The slots a refill overwrites were then last read a whole group earlier,
    # so ONE barrier both publishes the pending group and fences those slots -- the WAR
    # barrier of the pair disappears. That single barrier is parked on the last GEMM2
    # step of the group's last head rather than at the head boundary, which is what
    # actually pays: it leaves every head boundary fence-free, so head h+1's GEMM1 and
    # exp2 chain schedule into head h's GEMM2 shadow.
    PF_RING = bool(pf_ring) and ENABLE_DMA
    # Q_PREF: fetch the Q/dO tile into VGPRs and ds_write it, instead of buffer_load ... lds.
    # The DMA route cannot be given a shadow at all: a pending buffer_load ... lds forces
    # vmcnt(0) before every later ds_read of the same LDS allocation, so wherever the issue
    # point is moved the drain reappears at the next LDS read (see G3_SHADOW, q_dbuf,
    # dma_grp=2 -- all measured losses). Through VGPRs the fetch is an ordinary VMEM load
    # with no LDS dependence, so head h+1's tile is issued at the top of head-step h and
    # only waited on at its ds_write one head-step later. Runs at LDS_SLOTS == 1: a 2-slot
    # ring would retire the staging pair's WAR barrier too, but the register cost of a
    # second live slot outweighs that barrier's price on this body.
    Q_PREF = bool(q_pref) and ENABLE_DMA and not PF_RING and DMA_GRP == 1
    # gfx950 has one in-order vmcnt, so D128 issues this fetch at point 0 to keep the dQ partial
    # stores in flight. D64 issues it at the head-step top instead: the tile is waited on a whole
    # head-step later, three times the cover, and the extra live loads do not move the count.
    QPF_AT = 0 if HEAD_DIM == 128 else 1
    # PF_QB: the LAST head-step of a q-block has no next head to fetch for, so it issues
    # head 0's fetch of the NEXT q-block instead -- Q/dO and the group's (-delta, lse) --
    # riding the q-loop's iter_args. The fused body runs ONE work-group per CU, so nothing
    # else is resident to cover a q-block prologue; the last head-step is also where
    # register pressure is lowest, so the extra live values land in the cheapest spot.
    # A paired trip has no single next q block to prefetch, so FQ_PAIR opts out.
    PF_QB = Q_PREF and not FQ_PAIR
    # MASK_SKIP: let a wave sit out a diagonal q-block whose kv rows it cannot see. Its
    # P and dS are zero there, so this only removes work -- the output is bitwise equal.
    MASK_SKIP = window_left < 0
    # MASK_ALIGN: resolve the diagonal q-block's wave classes per wave instead of masking every
    # live wave's whole tile set. Every MFMA it drops had an exactly-zero B operand, so dK/dV/dQ
    # stay bitwise equal. Square-only: _kv_first_q's clamp, BAND_LIFT and FQ_PAIR re-base q.
    MASK_ALIGN = (
        MASK_SKIP
        and (square and not varlen and not BAND_SPAN and not FQ_PAIR)
        and ROWS_PER_WAVE_KV == BLOCK_Q
    )
    QDESC = window_left < 0
    QDESC_R = 2 if (WSQ_A16 and HEAD_DIM == 128) else max(1, GQA_GROUP_SIZE // 2)
    # GEMM1 emits ks-outer: the four kv tiles of one k-step first, so consecutive MFMAs
    # write different accumulators and the next one issues without waiting on the last
    # one's result. At D128 (one wave per SIMD) there is no sibling wave to cover that
    # latency at all; at D64 it still pays, together with PF_QB.
    G1_KS_OUTER = (HEAD_DIM == 128) if g1_ks_outer is None else bool(g1_ks_outer)
    # QSP_ABS: phase the q-split onto ABSOLUTE q blocks (split s owns (q/BLOCK_Q) % Q_SPLIT == s)
    QSP_ABS = _qsp_absolute(HEAD_DIM, BLOCK_KV, Q_SPLIT, BLOCK_Q)
    # QDO_TAIL: publish head h+1's Q/dO tile at the END of head-step h instead of at its
    # own start, so the drain + barrier that already fences dS publishes BOTH and the
    # head boundary's own pair disappears (2 rendezvous per head-step become 1). Needs a
    # second slot on each of the Q/dO and dS rings, since the writer is now a head ahead
    # of the reader. Off for the undeferred body: even with the extra slot funded back out of GEMM3's
    # resident K^T set, a barrier is still cheaper here than any structure that removes
    # one -- the same conclusion G3_DEFER reaches independently below.
    # Deferred-GEMM3 form (qdo_tail): the single dS fence is already gone, so the head-step's
    # own [WAR barrier, commit, drain, publish barrier] is the only rendezvous left. With a
    # second Q/dO slot the commit moves to the END of the previous head-step and that pair
    # becomes one [drain, barrier], which also publishes the deferred dS slot.
    QDO_RING = bool(qdo_tail) and Q_PREF and bool(g3_defer) and DMA_GRP == 1 and not PF_RING and not FQ_PAIR
    QDO_TAIL = QDO_RING  # the merged publish the second slots exist for
    QDO_TAIL_DT = int(qdo_tail_dt)
    # QDO_DMA: the QDO_TAIL ring's slot for head h+1 is free from head-step h's leading barrier
    # on, so its tile can go there by buffer_load ... lds at the same issue point the VGPR fetch
    # uses, and the next head-step's drain (now with a vmcnt wait) publishes it. The load is
    # emitted as inline asm so the waitcnt pass does not see an LDS DMA: as an intrinsic it
    # would plant vmcnt(0) ahead of the very next ds_read (see the Q_PREF note), while the
    # slot it fills is disjoint from everything read before that publish. Frees the 16 B per
    # tensor per batch of VGPRs the fetch held across GEMM2 and the commit's ds_writes.
    QDO_DMA = bool(qdo_dma) and QDO_TAIL and bool(g3_defer) and HEAD_DIM == 128
    # Heads 1.. publish with vmcnt(QDO_DMA_VM), not vmcnt(0): every head-step issues its deferred
    # GEMM3's dQ atomics (BLOCK_Q*D bf16 pairs over the work-group, one per lane each) AFTER the
    # next head's DMA in program order -- the asm's memory clobber pins that order -- so the
    # in-order counter has retired the DMA once at most that many younger ops remain. Head 0
    # keeps vmcnt(0): a band's first trip has no atomics behind its prologue DMA.
    QDO_DMA_VM = min(15, (BLOCK_Q * HEAD_DIM * 2) // (BLOCK_SIZE * 4)) if WSQ_A16 else 0
    QDO_PP = False
    LDS_SLOTS = (2 * DMA_GRP) if PF_RING else (2 if QDO_RING else DMA_GRP)
    assert GQA_GROUP_SIZE % LDS_SLOTS == 0
    # Whole-window residency (the shape dq uses) does NOT port here: keeping a head's
    # Q/dO extent resident needs LDS this body doesn't have room for without dropping a
    # work-group per CU, so the occupancy loss outweighs the fence/code-size savings.
    DMA_SHARED_PTR = HEAD_DIM == 128

    VEC_WIDTH = 16
    THREADS_PER_ROW_LOAD = HEAD_DIM // VEC_WIDTH
    ROWS_PER_BATCH_LOAD = BLOCK_SIZE // THREADS_PER_ROW_LOAD
    if ENABLE_DMA:
        # DMA path tiles the Q/dO copy by NUM_DMA_Q batches (BLOCK_Q independent of
        # ROWS_PER_BATCH_LOAD); the VGPR-staged _coop_load fallback is unused.
        NUM_BATCHES_Q = 1
        Q_NEEDS_GUARD = False
    else:
        assert ROWS_PER_BATCH_LOAD >= BLOCK_Q and ROWS_PER_BATCH_LOAD % BLOCK_Q == 0
        NUM_BATCHES_Q = 1
        Q_NEEDS_GUARD = ROWS_PER_BATCH_LOAD > BLOCK_Q

    # LDS staging region for (-delta, lse) of the whole GQA group's q-block. One
    # cooperative vec fetch per array (LD_ARR/BLOCK_SIZE loads) replaces MT per-head
    # buffer_loads carried in registers, and each use point re-reads straight from
    # LDS -- removing the +MT*2 v4f32 register carry that pinned dkdv at spill.
    # Layout-agnostic (delta/lse are [B,Hq,S] batch-major in both THD and SBHD).
    LD_HEAD_ELEMS = BLOCK_Q
    LD_ARR_ELEMS = GQA_GROUP_SIZE * LD_HEAD_ELEMS
    LD_ELEMS = 2 * LD_ARR_ELEMS
    LD_THREADS_PER_HEAD = min(BLOCK_SIZE // GQA_GROUP_SIZE, LD_HEAD_ELEMS)
    LD_VEC = LD_HEAD_ELEMS // LD_THREADS_PER_HEAD
    LD_ACTIVE = GQA_GROUP_SIZE * LD_THREADS_PER_HEAD
    assert BLOCK_SIZE % GQA_GROUP_SIZE == 0 and LD_HEAD_ELEMS % LD_THREADS_PER_HEAD == 0
    # buffer_load takes power-of-two vectors up to dwordx4, so a per-thread run that is not
    # one (block_q=96 leaves 6 floats) is issued as its greedy power-of-two pieces.
    LD_CHUNKS = []
    _ld_rem = LD_VEC
    while _ld_rem:
        _ld_c = min(4, 1 << (_ld_rem.bit_length() - 1))
        LD_CHUNKS.append((LD_VEC - _ld_rem, _ld_c))
        _ld_rem -= _ld_c

    # The Q/dO slot ring, the K, V and dS tiles all share one element-indexed
    # view so every reader (_a_idx / _read_tr / _kv_lds_idx / _g3s_idx) addresses them the
    # same way.
    LDS_VIEW_ELEMS = LDS_TOTAL * LDS_SLOTS
    V_LDS = False
    # K_REG: GEMM3 transpose-reads the staged K tile, but GEMM1a's B operand can come
    # from the register packs that filled it instead of being re-read from LDS once per
    # q-half (the LDS copy stays -- this is a read-side choice, not a staging one). This
    # is the one asymmetry in this body's LDS accounting: deleting reads elsewhere is
    # free, but adding these back costs, because they would land inside GEMM1's MFMA run
    # as fresh SrcB dependencies and break its issue density. What this body pays for is
    # MFMA-run density, not LDS latency or read count.
    K_REG = bool(k_reg)
    G3_KREG = bool(g3_kreg)
    # D-tiles of the band-resident K^T set; the rest are re-read every head-step.
    G3_KRT = G3_DT if G3_KREG else 0
    G3K_BASE = LDS_VIEW_ELEMS  # prescaled K [BLOCK_KV][HEAD_DIM]
    G3V_BASE = G3K_BASE + BLOCK_KV * HEAD_DIM  # V [BLOCK_KV][HEAD_DIM]
    G3S_BASE = G3V_BASE + (BLOCK_KV * HEAD_DIM if V_LDS else 0)
    G3S_SLOT_ELEMS = BKV_H * BLOCK_Q
    G3S_GRP_ELEMS = KV_HALVES * G3S_SLOT_ELEMS
    # g3_defer: let GEMM3 lag one head-step behind the head that produced dS and read the
    # OTHER slot, so its RAW edge is covered by the head boundary's own staging barrier
    # pair (drain + publish) and its WAR edge by the pair one step later. Both dS fences
    # per head-step then disappear, for the price of a second dS slot. That trade paid
    # while the body ran eight waves per work-group and loses at four: the extra slot's
    # registers and LDS have no sibling MFMA run left to hide the retired fences under.
    G3_DEFER = bool(g3_defer)
    # G3_QCARRY: carry the deferral across the q-loop trip too, so the last head's dQ rides the
    # next trip's first head-step instead of a naked [drain, barrier, GEMM3] tail. Atomic image
    # only -- the split-K store side needs its own OOB argument for the unwritten priming slot.
    G3_QCARRY = G3_DEFER and WSQ_A16
    G3_AT = 0
    # The dQ partial stores are spread over the head-step's phase boundaries from G3_ST_AT
    # on, G3_ST_N at a time, instead of issuing as one burst out of GEMM3's epilogue.
    G3_ST_AT = -1 if g3_st_at is None else int(g3_st_at)
    G3_ST_N = G3_DT // 2 * G3_QT if g3_st_n is None else int(g3_st_n)
    assert G3_ST_AT < 0 or G3_WAVES == NUM_WAVES
    # G3_ST_HS: the spreading above only reaches a DEFERRED GEMM3. An undeferred one ends at the
    # head-step's tail with no matrix work to cover its atomic burst, so the stores go to the NEXT
    # head-step: only the packed 16 B lives across, and the requests themselves are unchanged.
    G3_ST_HS = bool(g3_st_hs) and not G3_DEFER
    # G3_ST_G2: GEMM2 beats the phase boundaries as a spreading site -- DT d-tiles per q-half is
    # exactly one position per store, each between two MFMA groups. Reaching it from a DEFERRED
    # GEMM3 instead costs spill: the payload would live across a whole GEMM1 and softmax.
    G3_ST_G2 = G3_ST_HS and bool(g3_st_g2)
    assert not G3_ST_HS or G3_ST_G2 or G3_ST_AT >= 0, "the handed-on stores need a site"
    # G3_ST_W: a whole emission is four dQ rows, so one hand-off per emission still issues four
    # atomics back to back. Pairs match the hand-off count to ONE q-half's d-tile sites; finer
    # reaches the second half and puts a vm op in every d-tile, costing more of GEMM1's cover.
    G3_ST_W = int(g3_st_w) if G3_ST_G2 else 0
    assert G3_ST_W in (0, 1, 2), "a hand-off carries one row, a pair, or the whole emission"
    G3_SB = 0 if g3_sb is None else int(g3_sb)
    G3S_SLOTS = 2 if (G3_DEFER or QDO_RING or DMA_GRP > 1) else 1
    # G3_PAIR: the deferred GEMM3 runs every OTHER head-step, over dS(h-2) and dS(h-1) together,
    # so each K^T fragment read feeds 64 q rows instead of 32 (ds_read_b64_tr 768 -> 640 per
    # trip; GEMM3 was the LDS-bound phase). The odd head-steps run no dQ pass. A third dS slot
    # (+16 KB) keeps every slot's writer a barrier behind its last reader: with the map below the
    # slot written at head h is never one the pass in that head-step reads, and an odd head-step
    # only overwrites a slot whose pass ran a head-step earlier. dK/dV are bitwise unchanged; dQ
    # takes the same terms through the same atomics. Only the a16 paired QDO_DMA body (the
    # training shape) takes it: its vmcnt publish has to know which head-steps issue atomics.
    G3_PAIR = (
        G3_DEFER
        and WSQ_A16
        and not A16_NATIVE
        and QDO_DMA
        and KV_HALVES > 1
        and NUM_HEADS_Q // NUM_HEADS_KV == 8
    )
    if G3_PAIR:
        G3S_SLOTS = 3
        # The pass now emits twice the dQ stores; flushing them two per hook keeps them on the
        # same early hooks the one-head pass uses (1 per hook measured 7-8 us slower, 4 at hook 0
        # +41 us), so no payload lives across the softmax.
        G3_ST_N = 2 * G3_ST_N
    _G3_SLOT_MAP = (0, 1, 2, 0, 1, 0, 2, 1)

    def _g3slot(h):
        return _G3_SLOT_MAP[h] if G3_PAIR else h % G3S_SLOTS

    # G3_SHADOW: emit the deferred GEMM3 INSIDE the rendezvous, between the Q/dO DMA issue
    # and its drain, since GEMM3 is the only work that reads neither the slot being filled
    # nor GEMM1's output. Disabled: a pending buffer_load ... lds forces vmcnt(0) before
    # every later ds_read of the same LDS allocation, and LLVM plants that wait at GEMM3's
    # first transpose-read, so the shadow never materialises -- the same blocker as
    # G3_SHADOW's DMA path applies even through the VGPR-staged Q_PREF route, because
    # publishing dS at the WAR barrier instead of at the drain needs its own retire there.
    G3_SHADOW = False
    # HS_WAR_BAR: whether the head-step still needs its own leading WAR barrier before
    # overwriting the Q/dO slot. With the undeferred GEMM3 the PREVIOUS head-step already
    # ends in [lgkmcnt(0) drain, barrier] to publish dS, and that drain retires every
    # wave's GEMM2 reads of the slot, so the WAR edge is discharged before this head-step
    # begins. Keeping the barrier anyway is then pure rendezvous cost plus a scheduling
    # wall between GEMM3's MFMAs and the ds_write pair that refills the slot.
    HS_WAR_BAR = G3_DEFER and not QDO_TAIL and not QDO_PP
    # G3_KPRE: issue the deferred GEMM3's first-ring K^T reads ahead of the head boundary's
    # barrier. K^T is band-static, so only the dS reads have to follow the publish.
    G3_KPRE = (
        bool(g3_kpre)
        and QDO_TAIL
        and G3_DEFER
        and G3_WAVES == NUM_WAVES
        and not G3_KREG
        and 2 * G3_DBAT * G3D <= 15
    )
    LDS_VIEW_ELEMS = max(
        G3S_BASE + G3S_SLOTS * G3S_GRP_ELEMS, G3V_BASE + (BLOCK_KV * HEAD_DIM if V_LDS else 0)
    )

    allocator = SmemAllocator(None, arch=gpu_arch, global_sym_name="flash_attn_bwd_smem_dkdv")
    lds_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = lds_off + LDS_VIEW_ELEMS * 2
    ld_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = ld_off + LD_ELEMS * 4

    @flyc.kernel(name="flash_attn_bwd_dkdv_kernel", known_block_size=[BLOCK_SIZE, 1, 1])
    def flash_attn_bwd_dkdv_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        DELTA: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        CuSeqQ: fx.Tensor,  # varlen: cu_seqlens_q [num_seg+1] i32; else unused placeholder slot
        CuSeqKv: fx.Tensor,  # varlen: cu_seqlens_kv [num_seg+1] i32; else unused placeholder slot
        WSQ: fx.Tensor,  # dQ partials [kv_band, B, Sq, Hq, D] bf16
        seq_len_q: fx.Int32,
        seq_len_k: fx.Int32,
        total_kv: fx.Int32,  # whole kv axis: dk/dv slot stride when this launch owns a slice of it
    ):
        elem_dtype = dtype_to_elem_type(dtype_str)
        elem_type = elem_dtype.ir_type
        q_ptr = _extract_aligned_pointer(Q)
        do_ptr = _extract_aligned_pointer(DO)

        fm_fast = fx.arith.FastMathFlags.fast
        v4f16_type = Vec.make_type(4, elem_dtype)
        v8f16_type = Vec.make_type(8, elem_dtype)
        v4f32_type = Vec.make_type(4, fx.Float32)
        mfma_pack_type = v8f16_type
        MFMA_LANE_K = 8  # 8 bf16/lane; 4 lane-groups (lane//16) -> K=32

        def _mfma(mfma_fn, a, b, c):
            return mfma_fn(v4f32_type, [a, b, c])

        def _fmul(a, b):
            return arith.mulf(_raw(a), _raw(b), fastmath=fm_fast)

        def mfma_acc(a, b, c):
            return _mfma(rocdl.mfma_f32_16x16x32_bf16, a, b, c)

        # A GLOBAL tie is dead: v_cvt_pk_bf16_f32 cannot read AGPR, so a tied S/dP chain lands there.
        _tie_ty = ir.Type.parse("vector<4xf32>")

        def mfma_tied(a, b, c):
            return ArithValue(
                llvm.inline_asm(
                    _tie_ty,
                    [_raw(a), _raw(b), _raw(c)],
                    "v_mfma_f32_16x16x32_bf16 $0, $1, $2, $0",
                    MFMA_TIE_CONS,
                    has_side_effects=False,
                )
            )

        mfma_dv = mfma_tied if (MFMA_TIE & 1) else mfma_acc
        mfma_dk = mfma_tied if (MFMA_TIE & 2) else mfma_acc

        seq_len_q_v = fx.Index(seq_len_q)
        seq_len_k_v = fx.Index(seq_len_k)
        causal_off_i32 = fx.Int32(seq_len_k) - fx.Int32(seq_len_q)
        base_ptr = allocator.get_base()
        lds = SmemPtr(base_ptr, lds_off, elem_type, shape=(LDS_VIEW_ELEMS,)).get()

        block_id = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        wave_id = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        lane16 = lane % 16  # M/N index within a 16-tile
        kg = lane // 16  # 0..3: K-subgroup (inputs) / M-block (C output)

        def ds_read_tr_v4f16(lds_elem_idx, const_elem_off=0):
            # const_elem_off is a compile-time element offset that the backend folds into the
            # ds_read offset field, letting a family of reads share one address register.
            byte_offset = lds_elem_idx * 2 + lds_off
            ptr = buffer_ops.create_llvm_ptr(fx.Int64(byte_offset), address_space=3)
            if const_expr(const_elem_off != 0):
                ptr = buffer_ops.get_element_ptr(ptr, fx.Int64(const_elem_off), elem_type=elem_type)
            return rocdl.ds_read_tr16_b64(v4f16_type, ptr).result

        # block_id decode. The dispatcher round-robins work-groups over the XCDs and each XCD
        # owns a private L2 slice, so XCD-major decode gives each XCD a whole (batch, kv-head)
        # chunk: its L2 streams one kv-head's K/V and the GQA work-groups reading byte-identical
        # rows stay co-resident. Bijective when B*NUM_HEADS_KV % NUM_XCD == 0; WIN_XCD gets the
        # same locality via xcd_remap_pid when it doesn't, else falls back to the plain decode.
        num_kv_tiles = (seq_len_k_v + BLOCK_KV - 1) // BLOCK_KV
        if const_expr(NUM_HEADS_KV % NUM_XCD != 0 and WIN_XCD):
            _lin = fx.Index(xcd_remap_pid(block_id, fx.Index(gpu.grid_dim.x), NUM_XCD))
            split_idx = fx.Index(QSP_LO)
            kv_tile_idx = _lin % num_kv_tiles
            _u = _lin // num_kv_tiles
            kv_head_idx = _u % NUM_HEADS_KV
            batch_idx = _u // NUM_HEADS_KV
        elif const_expr(NUM_HEADS_KV % NUM_XCD == 0):
            _xcd = block_id % fx.Index(NUM_XCD)
            _slot = block_id // fx.Index(NUM_XCD)
            # The q_split axis is deliberately the FASTEST after the XCD term: all Q_SPLIT
            # work-groups of a band then walk interleaved q-blocks of the same band, so a
            # resident window covers every q-block of a whole band group with Q_SPLIT
            # readers each. Both alternative orderings (band slowest or band fastest)
            # measured worse -- whatever the dispatch order is worth here is spent on L2
            # sharing, not on makespan.
            if const_expr(N_QSP > 1):
                split_idx = _slot % fx.Index(N_QSP) + fx.Index(QSP_LO)
                _slot = _slot // fx.Index(N_QSP)
            else:
                split_idx = fx.Index(QSP_LO)
            if const_expr(BPAIR):
                _n_pairs = num_kv_tiles // fx.Index(2)
                kv_tile_idx = _slot % _n_pairs
                _bp_tiles = [kv_tile_idx, num_kv_tiles - fx.Index(1) - kv_tile_idx]
                _u = _slot // _n_pairs
            else:
                kv_tile_idx = _slot % num_kv_tiles
                _u = _slot // num_kv_tiles
            _bkv = _u * fx.Index(NUM_XCD) + _xcd
            kv_head_idx = _bkv % NUM_HEADS_KV
            batch_idx = _bkv // NUM_HEADS_KV
        else:
            kv_head_idx = block_id % NUM_HEADS_KV
            _rest = block_id // NUM_HEADS_KV
            if const_expr(N_QSP > 1):
                split_idx = _rest % fx.Index(N_QSP) + fx.Index(QSP_LO)
                _rest = _rest // fx.Index(N_QSP)
            else:
                split_idx = fx.Index(QSP_LO)
            kv_tile_idx = _rest % num_kv_tiles
            batch_idx = _rest // num_kv_tiles
        if const_expr(BAT_LO):
            batch_idx = batch_idx + fx.Index(BAT_LO)
        # SHADOW seq_len_q_v/k_v to the per-segment length so downstream base/SRD/loop-bounds follow the segment (byte-identical when uniform; grid tiles were fixed from max above).
        if const_expr(varlen):
            _seg = batch_idx
            _cuq_rsrc = buffer_ops.create_buffer_resource(CuSeqQ, max_size=True)
            _cukv_rsrc = buffer_ops.create_buffer_resource(CuSeqKv, max_size=True)
            _qb_i = fx.Int32(buffer_ops.buffer_load(_cuq_rsrc, _seg, vec_width=1, dtype=fx.Int32))
            _qe_i = fx.Int32(
                buffer_ops.buffer_load(_cuq_rsrc, _seg + fx.Index(1), vec_width=1, dtype=fx.Int32)
            )
            _kb_i = fx.Int32(buffer_ops.buffer_load(_cukv_rsrc, _seg, vec_width=1, dtype=fx.Int32))
            _ke_i = fx.Int32(
                buffer_ops.buffer_load(_cukv_rsrc, _seg + fx.Index(1), vec_width=1, dtype=fx.Int32)
            )
            q_tok_base = fx.Index(_qb_i)
            kv_tok_base = fx.Index(_kb_i)
            seq_len_q_v = fx.Index(_qe_i) - q_tok_base
            seq_len_k_v = fx.Index(_ke_i) - kv_tok_base
            causal_off_i32 = (_ke_i - _kb_i) - (_qe_i - _qb_i)
            # Packed dQ partials stride by the WHOLE q token axis, whose length is the
            # last cu_seqlens entry -- one more wave-uniform scalar load, rather than an
            # argument slot every non-fused body would have to carry as well.
            total_q_v = fx.Index(
                fx.Int32(buffer_ops.buffer_load(_cuq_rsrc, fx.Index(batch_size), vec_width=1, dtype=fx.Int32))
            )
            if const_expr(BAND_SPAN):
                # This pass's first band, one entry past the segment table (see _cu_band_rows).
                band_lo_v = fx.Index(
                    fx.Int32(
                        buffer_ops.buffer_load(
                            _cukv_rsrc, fx.Index(batch_size + 1), vec_width=1, dtype=fx.Int32
                        )
                    )
                )
        else:
            q_tok_base = batch_idx * seq_len_q_v
            kv_tok_base = batch_idx * seq_len_k_v
        causal_offset = seq_len_k_v - seq_len_q_v
        if const_expr(BAND_LIFT):
            # Band group: seq_len_k is the GROUP's kv extent, so every kv row this body sees
            # is group-local and sits _kv_lift rows further down the real kv axis. The causal
            # edge follows: a local row attends q >= local + lift. causal_offset (group extent
            # minus Sq) is negative here and unusable as an unsigned index, so the shift is
            # kept positive and added on the kv side instead, and the signed mask offset --
            # the only causal term the body evaluates per element -- is just its negation.
            _kv_lift = (
                fx.Index(
                    fx.Int32(
                        buffer_ops.buffer_load(
                            buffer_ops.create_buffer_resource(CuSeqKv, max_size=True),
                            fx.Index(0),
                            vec_width=1,
                            dtype=fx.Int32,
                        )
                    )
                )
                * BLOCK_KV
            )
            causal_off_i32 = fx.Int32(0) - fx.Int32(_kv_lift)
        seq_len_q_i32 = fx.Int32(seq_len_q_v)
        if const_expr(WIN_KV_BELOW):
            _dead = fx.Index(
                ArithValue(causal_offset > fx.Index(window_left)).select(
                    causal_offset - fx.Index(window_left), fx.Index(0)
                )
            ) // fx.Index(BLOCK_KV)
            _live = ArithValue(kv_tile_idx >= _dead)
            _lpt_i = fx.Index(_live.select(kv_tile_idx - _dead, fx.Index(0)))
            _lpt_mid = (num_kv_tiles - _dead) // fx.Index(2)
            _lpt_h = _lpt_i // fx.Index(2)
            _lpt_j = fx.Index(
                ArithValue((_lpt_i & fx.Index(1)) == fx.Index(0)).select(
                    _lpt_mid + _lpt_h, _lpt_mid - fx.Index(1) - _lpt_h
                )
            )
            kv_tile_idx = fx.Index(_live.select(_dead + _lpt_j, kv_tile_idx))
        # BPAIR: one persistent work-group per (pair, split, kv-head) walks band p, then band
        # n_tiles-1-p, so every work-group owns the same causal area and there is no second
        # dispatch round for the in-order dispatcher to stall.
        for _bp in range_constexpr(2 if BPAIR else 1):
            # The second band of a pair starts when the first ends, which is a band-dependent
            # time; walking it UP from its diagonal puts every work-group of the XCD on the same
            # q block at once (q = 64*t - const for all pairs), where a descending walk would
            # leave them all on different ones.
            _qasc = BPAIR and _bp == 1
            if const_expr(BPAIR):
                kv_tile_idx = _bp_tiles[_bp]
                if const_expr(_bp > 0):
                    # WAR: the previous band's LDS tiles are still being read by other waves.
                    rocdl.s_waitcnt(WAIT_LGKM)
                    gpu.barrier()
            if const_expr(BAND_SPAN and varlen):
                # The group owns the segment's bands [lo, lo+span): only the tile index is
                # group-local, the kv rows it names are the segment's own. Its dQ partial slot
                # stays the group-local one (see the WSQ descriptor), which is what bounds the
                # workspace to the group, while anything keyed on WHICH band this is (the q-loop
                # rotation below) has to stay keyed on the band's place in the whole axis.
                kv_band_idx = kv_tile_idx + band_lo_v
            else:
                kv_band_idx = kv_tile_idx
            kv_start = kv_band_idx * BLOCK_KV
            # This wave owns ROWS_PER_WAVE_KV kv rows, split into NT 16-wide N-tiles.
            # In the 16x16 layout the owned kv row for a lane is nt*16 + lane16.
            kv_row_wave = kv_start + wave_id * ROWS_PER_WAVE_KV

            def global_idx_kv(token_idx, col):
                return token_idx * RD_STRIDE_KV + kv_head_idx * HEAD_DIM + col

            def kv_row_of(nt, h=0):
                return kv_row_wave + fx.Index(h * BKV_H + nt * N_TILE) + lane16

            def kv_row_i32_of(nt, h=0):
                return fx.Int32(kv_row_of(nt, h))

            # Per-batch base (elements). SBHD: batch inside the seq axis -> base is only
            # H*D. THD: dense per-batch block -> base is seq*H*D.
            if const_expr(sbhd):
                _q_ptr_batch_off = batch_idx * fx.Index(STRIDE_TOKEN_Q)
            else:
                _q_ptr_batch_off = q_tok_base * fx.Index(STRIDE_TOKEN_Q)

            if const_expr(_bp == 0):
                # Rebase once: both passes of a band pair share the batch.
                q_ptr = buffer_ops.get_element_ptr(q_ptr, _q_ptr_batch_off, elem_type=elem_type)
                do_ptr = buffer_ops.get_element_ptr(do_ptr, _q_ptr_batch_off, elem_type=elem_type)

            load_row_in_batch = tid // THREADS_PER_ROW_LOAD
            load_lane_in_row = tid % THREADS_PER_ROW_LOAD
            load_col_base = load_lane_in_row * VEC_WIDTH

            def global_idx_q(token_idx, col, q_head):
                return token_idx * RD_STRIDE_Q + q_head * HEAD_DIM + col

            def _q_row_clamp(row_idx):
                last = seq_len_q_v - fx.Index(1)
                return fx.Index(ArithValue(row_idx < seq_len_q_v).select(row_idx, last))

            def _load_global_vec(ptr, base_idx, vec_elems):
                gep = buffer_ops.get_element_ptr(ptr, fx.Int64(base_idx), elem_type=elem_type)
                return _pointer_load(Vec.make_type(vec_elems, elem_dtype), gep)

            # A vector fptrunc selects the same v_cvt_pk_bf16_f32 pairs as the inline-asm
            # intrinsic, but as a scored op: the backend sees the VGPR def and places the
            # pack-to-MFMA wait states itself, so the GEMM2 consumers need no hand fence.
            # The asm form hides the def from GCNHazardRecognizer, which is why the D64 path
            # (kept bit-identical) still pays for one. Same rounding -> identical bits.
            # The fused body needs the scored form for a second reason: the pack feeds GEMM2's
            # SrcB, so with the def hidden the ONLY thing satisfying that hazard is the
            # incidental instruction distance the default schedule happens to leave. Any
            # reschedule of the head-step then loses bitwise determinism.
            SCORED_PACK = True
            # A ds_read offset immediate is 16-bit unsigned, so once the top slot of the ring
            # reaches 65536 bytes the backend can no longer carry a tile base in the offset
            # field and materialises a separate live address per A-fragment family, which on
            # this register-full body spills badly. Pinning one address per tile removes that.
            # Below the limit the compile-time form is cheaper, and pinning only the
            # overflowing slots is worse than pinning all of them (mixed addressing modes
            # give the allocator two live-range shapes to juggle).
            A_PIN = HEAD_DIM == 128 and (
                lds_off + ((LDS_SLOTS - 1) * LDS_TOTAL + LDS_DO_BASE + LDS_TILE) * 2 > 65536
            )

            def bf16_trunc_pack_v8(f32_vals):
                if const_expr(SCORED_PACK):
                    f32_vec = Vec.from_elements([_raw(v) for v in f32_vals], fx.Float32)
                    trunc = llvm.FPTruncOp(Vec.make_type(8, elem_dtype), _raw(f32_vec))
                    trunc.operation.attributes["fastmathFlags"] = ir.Attribute.parse("#llvm.fastmath<fast>")
                    return trunc.result
                pairs = [
                    rocdl.cvt_pk_bf16_f32(_raw(f32_vals[j * 2]), _raw(f32_vals[j * 2 + 1]))
                    for j in range_constexpr(4)
                ]
                return (
                    Vec.from_elements([fx.Int32(_raw(p)) for p in pairs], fx.Int32)
                    .bitcast(elem_dtype)
                    .ir_value()
                )

            def bf16_trunc_scored_v4(f32_vec4):
                """Scored f32x4 -> bf16x4 pack, returned as the 2 dwords a dwordx2 store wants.

                GEMM3 reads its MFMA accumulator in the same instruction group that produced
                it, so the pack MUST be a scored op: the inline-asm form hides the read from
                GCNHazardRecognizer, which then emits no wait states and lets src0 (t=0,2)
                latch the pre-MFMA value while src1 (t=1,3) latches the new one.
                """
                trunc = llvm.FPTruncOp(Vec.make_type(4, elem_dtype), _raw(Vec(f32_vec4)))
                trunc.operation.attributes["fastmathFlags"] = ir.Attribute.parse("#llvm.fastmath<fast>")
                return Vec(trunc.result).bitcast(fx.Int32)

            # D64 packs 2 real rows into one 128-wide LDS block (low r&4=0 -> [0,64),
            # high -> [64,128)); D128 is already 128-wide, so one row == one block.
            PACK_2ROW = HEAD_DIM == 64  # host bool; gate tracer branches with const_expr()
            PBLK = 128 if PACK_2ROW else HEAD_DIM

            def _pblk(row_idx):
                if const_expr(PACK_2ROW):
                    return ((row_idx >> fx.Index(3)) << fx.Index(2)) | (row_idx & fx.Index(3))
                return row_idx

            # Row-blocks one N_TILE row step advances the LDS image by. A tile step is a
            # multiple of 8 rows, so _pblk splits into a tile term and a lane term --
            # _pblk(t*N_TILE + lane16) == t*ROW_BLK + _pblk(lane16) -- which is what lets a
            # pinned base reach its whole tile family by a compile-time offset.
            ROW_BLK = (N_TILE // 2) if PACK_2ROW else N_TILE
            # LDS element delta of one half-tile of q rows (FQ_PAIR): whole 8-row groups, so the
            # packed image steps by ROW_BLK blocks per N_TILE rows.
            FQ_PAIR_HALF = (BLOCK_Q // 2 // N_TILE) * ROW_BLK * PBLK
            # _g3_tr steps the packed image by ROW_BLK*PBLK per N_TILE rows: PBLK//2 at D64 (2 rows
            # per 128 block) but full PBLK at D128 (one row per block); a literal PBLK//2 halves the D128 read.
            G3_KROW_STRIDE = ROW_BLK * PBLK // N_TILE

            def _swizzle(row_idx, col_idx):
                mask = (row_idx & fx.Index(7)) << fx.Index(4)
                return col_idx ^ mask

            def _kv_lds_idx(base, nt, ks, col=None):
                """Owned-K/V LDS slot of B[k=D=ks*32+kg*8][n=kv=nt*16+lane16], one v8 per lane.

                Same [row][col] Q/dO tile layout as the Q/dO DMA, so the fragment round-trips
                bit-exactly; ``col`` overrides the lane's D column for the native-dQ K copy.
                """
                _r = wave_id * ROWS_PER_WAVE_KV + fx.Index(nt * N_TILE) + lane16
                _c = fx.Index(ks * K_STEP_QK) + kg * fx.Index(MFMA_LANE_K) if col is None else col
                return fx.Index(base) + _pblk(_r) * fx.Index(PBLK) + _swizzle(_r, _c)

            def _coop_load(src_ptr, base, tile_start, q_head):
                """Cooperative row-major XOR-swizzled load of a BLOCK_Q x head_dim tile."""
                for batch in range_constexpr(NUM_BATCHES_Q):
                    row_offset = batch * ROWS_PER_BATCH_LOAD
                    row_idx = _q_row_clamp(tile_start + load_row_in_batch + row_offset)
                    lds_row = load_row_in_batch + row_offset
                    if const_expr(Q_NEEDS_GUARD):
                        if load_row_in_batch < fx.Index(BLOCK_Q):
                            g_idx = global_idx_q(row_idx, load_col_base, q_head)
                            swz_col = _swizzle(lds_row, load_col_base)
                            vec = _load_global_vec(src_ptr, g_idx, VEC_WIDTH)
                            Vec(vec).store(lds, [base + lds_row * Q_STRIDE + swz_col])
                    else:
                        g_idx = global_idx_q(row_idx, load_col_base, q_head)
                        swz_col = _swizzle(lds_row, load_col_base)
                        vec = _load_global_vec(src_ptr, g_idx, VEC_WIDTH)
                        Vec(vec).store(lds, [base + lds_row * Q_STRIDE + swz_col])

            # ---- Per-batch descriptors (batch base folded into SRD base). ----
            _q_nrec_bytes = _raw(seq_len_q_v * fx.Index(RD_STRIDE_Q * 2))
            _q_batch_byte_off = _raw(_q_ptr_batch_off * fx.Index(2))
            _kv_nrec_bytes = _raw(seq_len_k_v * fx.Index(RD_STRIDE_KV * 2))
            if const_expr(sbhd and BAND_LIFT):
                # The group enters K/V at its own first kv row; num_records then covers exactly
                # the group, so the loads of a band that the causal edge leaves empty fall out.
                _kv_batch_byte_off = _raw(
                    (batch_idx * fx.Index(STRIDE_TOKEN_KV) + _kv_lift * fx.Index(RD_STRIDE_KV)) * fx.Index(2)
                )
            elif const_expr(sbhd):
                _kv_batch_byte_off = _raw(batch_idx * fx.Index(STRIDE_TOKEN_KV * 2))
            else:
                _kv_batch_byte_off = _raw(kv_tok_base * fx.Index(STRIDE_TOKEN_KV * 2))
            _kv_rd_nrec = _kv_nrec_bytes
            if const_expr(WIN_KV_BELOW):
                _win_dead_end = ArithValue(causal_offset > fx.Index(window_left)).select(
                    causal_offset - fx.Index(window_left), fx.Index(0)
                )
                _kv_rd_nrec = _raw(
                    fx.Index(
                        ArithValue(kv_start + fx.Index(BLOCK_KV) > _win_dead_end).select(
                            seq_len_k_v * fx.Index(RD_STRIDE_KV * 2), fx.Index(0)
                        )
                    )
                )
            k_rsrc = buffer_ops.create_buffer_resource(
                K, max_size=False, num_records_bytes=_kv_rd_nrec, base_byte_offset=_kv_batch_byte_off
            )
            v_rsrc = buffer_ops.create_buffer_resource(
                V, max_size=False, num_records_bytes=_kv_rd_nrec, base_byte_offset=_kv_batch_byte_off
            )
            # DK/DV point at this split's slot of the [B, q_split, S, Hkv, D] workspace
            # (slot index = batch*q_split + split_idx); one WG writes it exactly once.
            if const_expr(sbhd and BAND_LIFT):
                # Same slot, but a band group's launch only knows its OWN kv extent, while the
                # slot stride is the whole axis -- which is what total_kv carries here.
                _dkv_ws_byte_off = _raw(
                    (
                        (split_idx * fx.Index(total_kv) + _kv_lift) * fx.Index(RD_STRIDE_KV)
                        + batch_idx * fx.Index(STRIDE_TOKEN_KV)
                    )
                    * fx.Index(2)
                )
            elif const_expr(sbhd):
                # [q_split, Skv, B, Hkv, D]: slot base = split*Skv*(B*Hkv*D) + batch*(Hkv*D).
                # Token stride inside a slot is RD_STRIDE_KV (B*Hkv*D) == global_idx_kv step.
                _dkv_ws_byte_off = _raw(
                    (split_idx * seq_len_k_v * fx.Index(RD_STRIDE_KV) + batch_idx * fx.Index(STRIDE_TOKEN_KV))
                    * fx.Index(2)
                )
            elif const_expr(varlen):
                # Packed [q_split,total_kv,Hkv,D]: slot base = (split*total_kv + kv_tok_base); host sum(dim=0) -> packed dk/dv.
                _dkv_ws_byte_off = _raw(
                    (split_idx * fx.Index(total_kv) + kv_tok_base) * fx.Index(STRIDE_TOKEN_KV * 2)
                )
            else:
                _ws_slot = batch_idx * fx.Index(Q_SPLIT) + split_idx
                _dkv_ws_byte_off = _raw(_ws_slot * seq_len_k_v * fx.Index(STRIDE_TOKEN_KV * 2))
            dk_rsrc = buffer_ops.create_buffer_resource(
                DK, max_size=False, num_records_bytes=_kv_nrec_bytes, base_byte_offset=_dkv_ws_byte_off
            )
            dv_rsrc = buffer_ops.create_buffer_resource(
                DV, max_size=False, num_records_bytes=_kv_nrec_bytes, base_byte_offset=_dkv_ws_byte_off
            )
            # This band's slot for THIS q slice, whose num_records also clips the store of
            # the tail q-block when the slice is not a whole number of BLOCK_Q.
            # Dense: a band holds one slab per batch. Ragged: rows are packed by q token, so
            # a band spans total_q rows and the segment enters at its own token base --
            # exactly the shift dk/dv take above, and the same one-writer-per-slot property.
            _wsq_row = fx.Index(NUM_HEADS_Q * HEAD_DIM * 2 * WSQ_ILV)
            _wsq_slice = seq_len_q_v * _wsq_row
            if const_expr(varlen):
                _wsq_band = total_q_v * _wsq_row + fx.Index(WSQ_PAD)
                _wsq_off = q_tok_base * _wsq_row
            else:
                _wsq_band = _wsq_slice * fx.Index(batch_size or 1) + fx.Index(WSQ_PAD)
                _wsq_off = batch_idx * _wsq_slice
            _wsq_grp = kv_tile_idx // fx.Index(WSQ_ILV) if WSQ_ILV > 1 else kv_tile_idx
            if const_expr(WSQ_RING):
                _wsq_grp = _wsq_grp % fx.Index(WSQ_RING)
            if const_expr(WSQ_PAIR):
                _hi = ArithValue(_wsq_grp * fx.Index(2) > fx.Index(WSQ_PAIR))
                _wsq_shift = fx.Index(
                    _hi.select(_wsq_grp * fx.Index(WSQ_ILV * BLOCK_KV) * _wsq_row, fx.Index(0))
                )
                _wsq_grp = fx.Index(_hi.select(fx.Index(WSQ_PAIR) - _wsq_grp, _wsq_grp))
                _wsq_base = _wsq_grp * _wsq_band + _wsq_off - _wsq_shift
            else:
                _wsq_base = _wsq_grp * _wsq_band + _wsq_off
            wsq_rsrc = buffer_ops.create_buffer_resource(
                WSQ,
                max_size=False,
                num_records_bytes=_raw(_wsq_slice),
                base_byte_offset=_raw(_wsq_base),
            )
            if const_expr(WSQ_A16):
                _wsq16_slice = seq_len_q_v * fx.Index(NUM_HEADS_Q * HEAD_DIM * 2)
                if const_expr(A16_NATIVE):
                    # WSQ *is* dQ: its SBHD rows span every batch, so the batch is an address term.
                    wsq16_rsrc = buffer_ops.create_buffer_resource(WSQ, max_size=True)
                else:
                    wsq16_rsrc = buffer_ops.create_buffer_resource(
                        WSQ,
                        max_size=False,
                        num_records_bytes=_raw(_wsq16_slice),
                        base_byte_offset=_raw(batch_idx * _wsq16_slice),
                    )
            _lse_per_batch = seq_len_q_v * fx.Index(NUM_HEADS_Q)
            _lse_nrec_bytes = _raw(_lse_per_batch * fx.Index(4))
            if const_expr(varlen):
                _lse_batch_byte_off = _raw(q_tok_base * fx.Index(NUM_HEADS_Q) * fx.Index(4))
            else:
                _lse_batch_byte_off = _raw(batch_idx * _lse_per_batch * fx.Index(4))
            lse_rsrc = buffer_ops.create_buffer_resource(
                LSE, max_size=False, num_records_bytes=_lse_nrec_bytes, base_byte_offset=_lse_batch_byte_off
            )
            delta_rsrc = buffer_ops.create_buffer_resource(
                DELTA, max_size=False, num_records_bytes=_lse_nrec_bytes, base_byte_offset=_lse_batch_byte_off
            )

            # ---- DMA-to-LDS for the Q/dO tiles (buffer_load_dwordx4 ... lds). ----
            # Q_STRIDE == head_dim, so the swizzled LDS layout matches the forward's K
            # DMA path verbatim (LDS[row][c] = Global[row][c ^ ((row&3)<<4)]); both the
            # normal read (_a_idx) and the transpose read (_read_tr) expect that layout.
            if const_expr(ENABLE_DMA):
                q_rsrc = buffer_ops.create_buffer_resource(
                    Q, max_size=False, num_records_bytes=_q_nrec_bytes, base_byte_offset=_q_batch_byte_off
                )
                do_rsrc = buffer_ops.create_buffer_resource(
                    DO, max_size=False, num_records_bytes=_q_nrec_bytes, base_byte_offset=_q_batch_byte_off
                )
                lds_base_idx = buffer_ops.extract_base_index(lds, address_space=3)
                DMA_BYTES = 16
                DMA_BATCH_BYTES = BLOCK_SIZE * DMA_BYTES
                # D64: (BLOCK_Q/2) blocks, 2 rows each. D128: BLOCK_Q blocks, 1 row each.
                # BLOCK_Q*HEAD_DIM*2 covers both (D64: 64*64*2 == 32*128*2).
                Q_TILE_BYTES = BLOCK_Q * HEAD_DIM * 2
                NUM_DMA_Q = Q_TILE_BYTES // DMA_BATCH_BYTES
                ROWS_PER_DMA_BATCH = DMA_BATCH_BYTES // (128 * 2)  # 128-wide blocks per batch
                _dma_size = fx.Int32(DMA_BYTES)
                _dma_soff = fx.Int32(0)
                _dma_off = fx.Int32(0)
                _dma_aux = 1  # an i32 attribute (immediate), so a Python int: a DSL value is silently dropped

                def _dma_lds_ptrs(lds_byte_base):
                    # LDS write pointer is loop/head-invariant, but readfirstlane is not
                    # LICM-hoistable -> precompute the per-d SGPR pointers once.
                    ptrs = []
                    for d in range_constexpr(NUM_DMA_Q):
                        lds_addr = (
                            lds_byte_base
                            + wave_id * fx.Index(WARP_SIZE * DMA_BYTES)
                            + fx.Index(d * DMA_BATCH_BYTES)
                        )
                        lds_lane0 = rocdl.readfirstlane(fx.Int64.ir_type, fx.Int64(lds_addr))
                        ptrs.append(buffer_ops.create_llvm_ptr(lds_lane0, address_space=3))
                    return ptrs

                # Every Q/dO DMA destination is this wave's LDS write base plus a compile-time
                # byte offset (batch, Q vs dO, slot), and the destination reaches the hardware
                # through m0. Materialising one uniform pointer per destination pins an SGPR
                # pair each; folding the offsets into the SALU add that feeds m0 keeps a single
                # pair live, which is what lets the slot count grow past two.
                if const_expr(DMA_SHARED_PTR):
                    _dma_lds_base = buffer_ops.create_llvm_ptr(
                        rocdl.readfirstlane(
                            fx.Int64.ir_type,
                            fx.Int64(lds_base_idx + wave_id * fx.Index(WARP_SIZE * DMA_BYTES)),
                        ),
                        address_space=3,
                    )

                def _dma_bases(tile_start, poff=None):
                    """Head-independent part of the Q/dO DMA byte offset, one per batch.

                    Only the q_head term differs between GQA heads sharing a q-block, so hoisting
                    the row/swizzle/column derivation collapses each head's DMA to a single add
                    and takes the kernel's scratch spill to zero.

                    poff (FQ_PAIR) sources the tile's second half-tile poff rows further on
                    instead of BLOCK_Q/2, pairing two non-adjacent halves in one tile.
                    """
                    bases = []
                    for d in range_constexpr(NUM_DMA_Q):
                        block = tid // fx.Index(16) + fx.Index(d * ROWS_PER_DMA_BATCH)
                        lane_in_block = tid % fx.Index(16)
                        position = lane_in_block * fx.Index(8)  # swiz col within 128-block
                        if const_expr(PACK_2ROW):
                            # D64: block holds 2 rows; 8 lanes/half, real col in [0,64).
                            half = lane_in_block // fx.Index(8)
                            row_in_tile = (
                                fx.Index(8) * (block >> fx.Index(2))
                                + (block & fx.Index(3))
                                + half * fx.Index(4)
                            )
                        else:
                            # D128: block == row; 16 lanes span the full 128-wide row.
                            row_in_tile = block
                        xor_mask = (row_in_tile & fx.Index(7)) << fx.Index(4)
                        unsw_col_f16 = position ^ xor_mask  # real col (1x HBM)
                        col_byte = unsw_col_f16 * 2
                        _src_row = tile_start + row_in_tile
                        if const_expr(poff is not None and d >= NUM_DMA_Q // 2):
                            _src_row = _src_row + poff - fx.Index(BLOCK_Q // 2)
                        bases.append(_src_row * fx.Index(RD_STRIDE_Q * 2) + col_byte)
                    return bases

                if const_expr(not DMA_SHARED_PTR):
                    q_lds_ptrs = [
                        _dma_lds_ptrs(lds_base_idx + fx.Index(sl * LDS_TOTAL * 2))
                        for sl in range_constexpr(LDS_SLOTS)
                    ]
                    do_lds_ptrs = [
                        _dma_lds_ptrs(lds_base_idx + fx.Index((sl * LDS_TOTAL + LDS_DO_BASE) * 2))
                        for sl in range_constexpr(LDS_SLOTS)
                    ]

                def coop_dma_tile(src_rsrc, lds_dst, bases, q_head):
                    """DMA a BLOCK_Q x head_dim Q/dO tile into the swizzled LDS layout.

                    lds_dst is either the per-batch pointer list or, on the shared-pointer
                    path, the tile's compile-time byte offset off _dma_lds_base.

                    Address math is recomputed per tile on purpose: keeping the offsets live
                    across the k_tr peak pushes VGPRs past the occ-2 boundary.
                    """
                    _qoff = q_head * fx.Index(HEAD_DIM * 2)
                    for d in range_constexpr(NUM_DMA_Q):
                        if const_expr(DMA_SHARED_PTR):
                            _dst = buffer_ops.get_element_ptr(_dma_lds_base, lds_dst + d * DMA_BATCH_BYTES)
                        else:
                            _dst = lds_dst[d]
                        rocdl.raw_ptr_buffer_load_lds(
                            src_rsrc,
                            _dst,
                            _dma_size,
                            fx.Int32(bases[d] + _qoff),
                            _dma_soff,
                            _dma_off,
                            _dma_aux,
                        )

            # ---- Owned K,V B-operand packs: B[k=D][n=kv], n=lane16, k=kg*8+s. Per wave
            # NT kv 16-tiles x K_STEPS_QK D-steps; k_b_packs[nt][ks] is a v8 bf16. ----
            k_b_packs = [
                [[None] * K_STEPS_QK for _ in range_constexpr(NT)] for _ in range_constexpr(KV_HALVES)
            ]
            v_b_packs = [
                [[None] * K_STEPS_QK for _ in range_constexpr(NT)] for _ in range_constexpr(KV_HALVES)
            ]
            for h in range_constexpr(KV_HALVES):
                for nt in range_constexpr(NT):
                    _kvr = kv_row_of(nt, h)
                    for ks in range_constexpr(K_STEPS_QK):
                        kv_col = fx.Index(ks * K_STEP_QK) + kg * MFMA_LANE_K
                        k_b_packs[h][nt][ks] = buffer_ops.buffer_load(
                            k_rsrc, global_idx_kv(_kvr, kv_col), vec_width=MFMA_LANE_K, dtype=elem_dtype
                        )
                        v_b_packs[h][nt][ks] = buffer_ops.buffer_load(
                            v_rsrc, global_idx_kv(_kvr, kv_col), vec_width=MFMA_LANE_K, dtype=elem_dtype
                        )

            # GEMM3 contracts over kv, so its A operand is K^T: stage the owned K (and, for
            # GEMM1b, V) into LDS as [kv][D] in the Q/dO tile layout and transpose-read it
            # back, once per kv-block -- a pure register->LDS repack that takes both B
            # operands off the register file for the whole kernel, avoiding the spill
            # cliff. The sm*log2e fold lands HERE rather than on the shared k_b_packs, so the
            # score GEMM contracts against K exactly as the forward saw it (the scale rides in
            # on Q instead -- see _prescale_q) -- but only while this tile is GEMM3's alone.
            # Without K_REG the score GEMM's B operand IS this tile, so it goes in raw and the
            # fold moves to the dQ reduce, which reads `dkdv_l.dq_scale` instead of assuming.
            if const_expr(not K_REG):
                # Native dQ cannot land here: it only builds at D=64, whose band never pairs.
                assert not A16_NATIVE, "native dQ needs a scaled LDS K tile, which GEMM1a cannot share"
                _g3ks_v8 = None
            elif const_expr(A16_NATIVE):
                # Native dQ wants k*sm, which it used to reach by scaling an ALREADY-rounded
                # k*sm*log2e back down by 1/log2e -- two roundings where one will do.
                _g3ks_v8 = Vec.filled(MFMA_LANE_K, sm_scale, fx.Float32)
            else:
                _g3ks_v8 = Vec.filled(MFMA_LANE_K, sm_scale * _LOG2E, fx.Float32)
            for h in range_constexpr(KV_HALVES):
                _kb_h, _vb_h = G3K_BASE + h * BKV_H * HEAD_DIM, G3V_BASE + h * BKV_H * HEAD_DIM
                for nt in range_constexpr(NT):
                    for ks in range_constexpr(K_STEPS_QK):
                        if const_expr(A16_NATIVE):
                            # Native dQ runs GEMM3's n index d EVEN-then-ODD, so the v8 splits.
                            _kv8 = Vec(
                                (Vec(k_b_packs[h][nt][ks]).to(fx.Float32) * _g3ks_v8)
                                .to(elem_dtype)
                                .ir_value()
                            )
                            for hf in range_constexpr(2):
                                Vec(_kv8.shuffle(_kv8, [hf, hf + 2, hf + 4, hf + 6]).ir_value()).store(
                                    lds,
                                    [
                                        _kv_lds_idx(
                                            _kb_h,
                                            nt,
                                            ks,
                                            fx.Index(ks * K_STEP_QK + hf * D_TILE)
                                            + kg * fx.Index(MFMA_LANE_K // 2),
                                        )
                                    ],
                                )
                            continue
                        _kst = k_b_packs[h][nt][ks]
                        if const_expr(_g3ks_v8 is not None):
                            _kst = (Vec(_kst).to(fx.Float32) * _g3ks_v8).to(elem_dtype).ir_value()
                        Vec(_kst).store(lds, [_kv_lds_idx(_kb_h, nt, ks)])
                        if const_expr(V_LDS):
                            Vec(v_b_packs[h][nt][ks]).store(lds, [_kv_lds_idx(_vb_h, nt, ks)])
            if const_expr(not K_REG):
                k_b_packs = [G3K_BASE + h * BKV_H * HEAD_DIM for h in range_constexpr(KV_HALVES)]
            if const_expr(V_LDS):
                v_b_packs = [G3V_BASE + h * BKV_H * HEAD_DIM for h in range_constexpr(KV_HALVES)]

            # ---- Constants ----
            c_neg_inf = fx.Float32(float("-inf"))
            c_zero_f = fx.Float32(0.0)
            c_zero_v4f32 = Vec.filled(4, 0.0, fx.Float32)

            def _vexp_intrin(x):
                # Backend-visible 2^x: a compiler-visible read of the MFMA accumulator, so unlike
                # opaque inline asm it carries the MFMA->VALU hazard itself.
                return fx.Float32(
                    llvm.call_intrinsic(ir.F32Type.get(), "llvm.amdgcn.exp2.f32", [_raw(x)], [], [])
                )

            # A-operand read (Q/dO from LDS): A[m=q=lane16][k=D=kg*8+s]. mt selects the
            # 16-q tile (row = mt*16 + lane16), ks the D 32-step (D = ks*32 + kg*8).
            a_swz_mask = (lane16 & fx.Index(7)) << fx.Index(4)

            def _a_pin(a_base):
                """The (mt=0, ks=0) A-fragment address of one LDS tile (D128 only).

                Every other fragment of the tile is this address XOR a compile-time column
                term and PLUS a compile-time row term: ks*K_STEP_QK occupies bits 5-6, the
                swizzle mask occupies bits 4-6 and nothing else in the address reaches that
                field, so the XOR reproduces (col ^ mask) exactly. Holding the tile base in
                the register rather than in the ds_read offset immediate is what lets the
                slot ring grow past the 16-bit offset field (a base >= 64 KB otherwise forces
                a separate live address per slot, which this kernel has no registers for).
                """
                return _opaque_idx(a_base + lane16 * fx.Index(PBLK) + (kg * MFMA_LANE_K ^ a_swz_mask))

            def _a_idx(a_base, mt, ks, pin=None):
                if const_expr(pin is not None):
                    base = pin if const_expr(ks == 0) else pin ^ fx.Index(ks * K_STEP_QK)
                    return base + fx.Index(mt * M_TILE * PBLK)
                row = fx.Index(mt * M_TILE) + lane16
                col = fx.Index(ks * K_STEP_QK) + kg * MFMA_LANE_K
                return a_base + _pblk(row) * fx.Index(PBLK) + (col ^ a_swz_mask)

            def _barrier_nofence():
                """s_barrier with the caller owning the LDS wait (see G3_KPRE). The memory
                clobber keeps every LDS access on its side at the IR and MI levels."""
                llvm.inline_asm(
                    ir.IntegerType.get_signless(32),
                    [],
                    "s_barrier",
                    "=v,~{memory}",
                    has_side_effects=True,
                )

            def _keepalive_v4(v4list):
                """Pin the -lse C-init registers live past GEMM1a.

                Without a later use the RA may reuse them as a later nt's MFMA output D while
                an earlier nt still reads them as C -- a WAR the hardware cannot guard. Empty
                side-effecting asm: no instruction emitted, liveness constraint only.

                The operands are "v"-constrained, so on the accumulator path each one costs a
                v_accvgpr_read. Naming one element instead of four already pins the whole
                4-aligned tuple against reuse, but only trims 55 of 1534 v_accvgpr moves and
                measures -0.2%, so all four are named.
                """
                for v4 in v4list:
                    llvm.inline_asm(
                        ir.IntegerType.get_signless(32),
                        [_raw(fx.Float32(Vec(v4)[t])) for t in range_constexpr(4)],
                        "",
                        "=v,v,v,v,v",
                        has_side_effects=True,
                    )

            def _read_a(a_base, mts, pin=None):
                """One q-half's A fragments of an LDS tile, keyed by q-tile (see G1_PF)."""
                return {
                    mt: [
                        Vec.load(mfma_pack_type, lds, [_a_idx(a_base, mt, ks, pin)])
                        for ks in range_constexpr(K_STEPS_QK)
                    ]
                    for mt in mts
                }

            def _gemm_qk(a_base, b_packs, inits=None, mts=None, pin=None, drop=None, a_pre=None, fill=None):
                """S[mt][nt] (v4f32) = A(Q/dO)[mt] @ B(owned K/V)[nt]^T over D. inits[mt]
                optionally pre-loads the accumulator (folds -delta into the dP GEMM for free).
                mts restricts work to a subset of the MT q-tiles (per-half GEMM1); the
                output is keyed by mt so [2,3] halves index correctly.

                b_packs is either a register list or, for a tile staged in LDS, its base: the
                fragments are then re-read per head-step so they are live only across this GEMM
                rather than across the whole kernel.

                A(Q) arrives already scaled by sm*log2e (see _prescale_q), so the score GEMM's
                accumulator is the base-2 exponent with nothing left to apply per fragment."""
                _mts = list(range_constexpr(MT)) if mts is None else list(mts)
                _nts = {
                    mt: [nt for nt in range_constexpr(NT) if drop is None or not drop(mt, nt)] for mt in _mts
                }
                if const_expr(isinstance(b_packs, int)):
                    b_packs = [
                        [
                            Vec.load(mfma_pack_type, lds, [_kv_lds_idx(b_packs, nt, ks)])
                            for ks in range_constexpr(K_STEPS_QK)
                        ]
                        for nt in range_constexpr(NT)
                    ]
                a = _read_a(a_base, _mts, pin) if const_expr(a_pre is None) else a_pre
                out = {mt: [None] * NT for mt in _mts}
                if const_expr(G1_KS_OUTER):
                    # Emit the D-contraction outermost so the len(_mts)*NT accumulator chains
                    # interleave: consecutive MFMAs are independent instead of being the next
                    # link of the same chain. At one wave per SIMD there is no sibling wave to
                    # cover an MFMA's result latency, so the chains have to cover each other.
                    # Each accumulator still sees ks in order -> bit-identical.
                    for mt in _mts:
                        for nt in _nts[mt]:
                            out[mt][nt] = c_zero_v4f32 if inits is None else inits[mt]
                    for ks in range_constexpr(K_STEPS_QK):
                        for mt in _mts:
                            for nt in _nts[mt]:
                                out[mt][nt] = mfma_acc(a[mt][ks], b_packs[nt][ks], out[mt][nt])
                                if const_expr(fill is not None and len(fill) > 0):
                                    _fth = fill.pop(0)
                                    if const_expr(_fth is not None):
                                        _fth()
                                        rocdl.sched_barrier(G1_PIN_MASK)
                else:
                    for mt in _mts:
                        for nt in _nts[mt]:
                            acc = c_zero_v4f32 if inits is None else inits[mt]
                            for ks in range_constexpr(K_STEPS_QK):
                                acc = mfma_acc(a[mt][ks], b_packs[nt][ks], acc)
                            out[mt][nt] = acc
                return out

            def _opaque_idx(v):
                """Identity that LICM cannot hoist (empty asm, output tied to input).

                The transpose-read addresses are q-loop invariant, so the whole (dt, pks, side)
                set -- 64 values -- is hoisted into the preheader and kept live for the entire
                loop; the allocator parks it in the AGPR file and reads it back per use. Pinning
                the four bases inside the loop makes every address a short-lived XOR off a live
                base instead. Only worth it from NT=2 up, where the dK/dV accumulators leave no
                room for the hoisted set (at NT=2: 512 VGPR / 1305 AGPR moves -> 331 / 111, and
                it is what lets NT=3 fit at all); at NT=1 the set fits and the recompute is a
                pure cost (measured -1.7% on the short-Skv tile).
                """
                if const_expr(NT < 2):
                    return v
                r = llvm.inline_asm(
                    ir.IntegerType.get_signless(32),
                    [_raw(fx.Int32(v))],
                    "",
                    "=v,0",
                    has_side_effects=True,
                )
                return fx.Index(r)

            # A transpose read is keyed by (dt, pks, row-half); with PV_K_STEP == 2*N_TILE its
            # row is i*N_TILE for i = 2*pks + row-half, so the four (pks, row-half) variants sit
            # a compile-time row stride apart. N_TILE is a multiple of 8, hence row&7 -- the
            # swizzle mask -- is the same for all four and the stride survives as a pure element
            # offset that the backend folds into the ds_read offset field.
            assert PV_K_STEP == 2 * N_TILE

            # TR_PIN: reach GEMM2's transpose reads from one pinned base per tile instead of a
            # separate loop-invariant address per (dt, pks, row-half). D128 needs it because its
            # slot ring overflows the ds_read offset field; the fused D64 body wants it for the
            # registers -- it runs at NT=2 with a full file, which is exactly the regime
            # _opaque_idx describes.
            TR_PIN = True
            # See _pin_bases: hoist the pinned bases themselves out of the q-loop. Needs a
            # single Q/dO slot, so the base is not a function of the head.
            HOIST_PIN = LDS_SLOTS == 1 or QDO_RING or QDO_PP

            def _tr_off(i):
                return i * ROW_BLK * PBLK

            def _tr_base(a_base):
                """The (dt=0, pks=0, row-half=0) transpose-read address.

                Every other dt is this base XOR (dt*D_TILE): the swizzle mask (row&7)<<4 and
                the column term dt*16 occupy the same bit field, while the row stride (128),
                the tile base (multiple of BLOCK_Q*128) and the lane column (bits 2-3) all
                avoid it -- so bits 4-6 of the base are exactly row&7 and XORing dt in
                reproduces col ^ mask. The other (pks, row-half) reads ride _tr_off as ds_read
                offset immediates, so one XOR per (tile, dt) feeds all four reads and a single
                loop-invariant address per tile stays live instead of one per (dt, pks).

                pks only shifts the row by PV_K_STEP, and _pblk is affine in whole 8-row groups
                (32*pks rows -> 16*pks blocks), so the D64 packed layout rides the same offsets.
                """
                row = kg * fx.Index(4) + (lane16 // fx.Index(4))
                return _opaque_idx(
                    a_base
                    + _pblk(row) * fx.Index(PBLK)
                    + ((row & fx.Index(7)) << fx.Index(4))
                    + (lane % fx.Index(4)) * fx.Index(4)
                )

            def _read_tr(a_base, dt, pks, base=None, soff=0):
                """Transpose-read Q/dO -> GEMM2 A-operand [m=D=dt*16+lane16][k=q=kg*8+s].
                Two ds_read_tr16 (4 q each): read0->s0..3 (q=pks*32+kg*4+j), read1->s4..7
                (q=pks*32+16+kg*4+j). soff: a whole-tile element offset off the pinned base
                (QDO_RING reaches every slot and dO from slot 0's Q pin this way)."""
                if const_expr(base is not None):
                    b_dt = base ^ fx.Index(dt * D_TILE)
                    v0 = ds_read_tr_v4f16(b_dt, soff + _tr_off(2 * pks))
                    v1 = ds_read_tr_v4f16(b_dt, soff + _tr_off(2 * pks + 1))
                    return Vec(v0).shuffle(Vec(v1), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()
                col = fx.Index(dt * D_TILE) + (lane % fx.Index(4)) * fx.Index(4)
                row0 = fx.Index(pks * PV_K_STEP) + kg * fx.Index(4) + (lane16 // fx.Index(4))
                row1 = row0 + fx.Index(N_TILE)
                v0 = ds_read_tr_v4f16(a_base + _pblk(row0) * fx.Index(PBLK) + _swizzle(row0, col))
                v1 = ds_read_tr_v4f16(a_base + _pblk(row1) * fx.Index(PBLK) + _swizzle(row1, col))
                return Vec(v0).shuffle(Vec(v1), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()

            # ---- GEMM3 (dQ) operands. Both are transpose-reads over the kv axis, so the kv
            # permutation ds_read_tr16 imposes is identical on the two sides and cancels in the
            # contraction. Wave w owns a G3_DT x G3_QT patch of the DT x MT output and contracts
            # the whole band -> no cross-wave reduction. ----
            def _g3_wave_tiles():
                # Under G3_SPLIT the wave's q-tiles are strided by G3_QGRP so it owns one tile
                # per q-half; otherwise they are the contiguous G3_QT run. Either way the
                # (D group, q group) product is a partition of the DT x MT output tiles.
                return (
                    (wave_id // fx.Index(G3_QGRP)) * fx.Index(G3_DT),
                    (wave_id % fx.Index(G3_QGRP)) * fx.Index(1 if G3_SPLIT else G3_QT),
                )

            # Every GEMM3 transpose-read address is q-loop invariant, so left alone LICM would
            # hoist the whole address set into the preheader and keep it all live across the
            # loop body. Instead one base per operand family is pinned inside the body (see
            # `_opaque_idx`), and every read reaches it by a compile-time element offset plus,
            # for the tile index, one XOR (the tile index lands in bits 4-5 of the swizzled
            # column, disjoint from the lane column's bits 2-3, so `column + tile == column
            # XOR tile`).
            def _g3_row0():
                return kg * fx.Index(4) + (lane16 // fx.Index(4))

            def _g3_kbase(tile0):
                """Pinned (kk=0, row-half=0, tile=tile0) K/V transpose-read address."""
                _r = _g3_row0()
                return _opaque_idx(
                    fx.Index(G3K_BASE)
                    + _pblk(_r) * fx.Index(PBLK)
                    + (
                        (tile0 * fx.Index(D_TILE))
                        ^ ((lane % fx.Index(4)) * fx.Index(4))
                        ^ ((_r & fx.Index(7)) << fx.Index(4))
                    )
                )

            def _g3_tr(base, tile, kk, row_stride, off=0):
                """Transpose-read a [kv][col] LDS tile -> operand [m/n=col=tile*16+lane16][k=kv].

                base is a pinned family base, tile the compile-time index within the family.
                """
                _b = base ^ fx.Index(tile * D_TILE) if const_expr(tile) else base
                _o = off + kk * PV_K_STEP * row_stride
                _v0 = ds_read_tr_v4f16(_b, _o)
                _v1 = ds_read_tr_v4f16(_b, _o + N_TILE * row_stride)
                return Vec(_v0).shuffle(Vec(_v1), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()

            # dS staging layout [kv][qp] with a qp ^= 8*(kv&7) swizzle to avoid the bank
            # conflict the raw MFMA C-layout would hit under the Q/dO tiles' mask. qp permutes
            # q so the eight dS values a lane packs become contiguous, turning a ds_write_b64
            # pair into one ds_write_b128:
            #   q  = [a c b1 b0 d1 d0]  (mt = 2a+c, kg = b, t = d)
            #   qp = [a b1 b0 c d1 d0]  -> qp = 32*(mt//2) + 8*kg + 4*(mt%2) + t
            # GEMM3 contracts over kv, so the permuted n axis only permutes dQ output rows;
            # `_g3_qrow` inverts it at the partial store and every value stays bit-identical.
            def _g3s_addr(r, qp):
                """dS element offset of (kv row ``r``, already-swizzled q column ``qp``)."""
                return r * fx.Index(BLOCK_Q) + qp

            def _g3s_swz(r):
                """dS staging swizzle mask (elements) of kv row ``r``.

                At BLOCK_Q == 32 a row is 64 B (16 banks), so rows r and r+4 share their bank
                range and the mask has to set them apart: the q-half bit (16 elements) follows
                row bit 2 and bit 3 (8 elements) row bit 1. The older (r & 3) * 8 mask left rows
                r, r+4 on the same banks -- a 2-way conflict on every dS ds_write_b128 and every
                GEMM3 dS ds_read_b64_tr (measured: 34.8 vs 21.7 cycles per tr read, 72.5 vs 58.9
                per write at 16 waves; both equal the linear pattern with this mask). Offsets of
                whole 16-row tiles leave bits 1-2 alone, so the mask still rides with the base.
                """
                if const_expr(G3S_SWZ == 3):
                    return ((r >> fx.Index(1)) & fx.Index(3)) * fx.Index(8)
                return (r & fx.Index(G3S_SWZ)) * fx.Index(8)

            def _g3s_wbase():
                """Pinned (nt=0, q-run=0, slot=0) dS write address for this lane's kv row.

                The C-layout write is the same family as the reads above: the kv row's swizzle
                mask is 8*(lane16&7), the q run occupies bit 5 of the column and the lane's kg
                bits 3-4, so the run index is one XOR off the base and (nt, slot) are element
                offsets folded into the ds_write offset field.
                """
                _r = wave_id * fx.Index(ROWS_PER_WAVE_KV) + lane16
                return _opaque_idx(fx.Index(G3S_BASE) + _g3s_addr(_r, (kg * fx.Index(8)) ^ _g3s_swz(lane16)))

            def _g3_qrow(tile):
                """q row of GEMM3's n index ``tile*16 + lane16`` -- the inverse of the qp
                permutation the dS staging applies (see _g3s_wbase)."""
                return (
                    ((tile >> fx.Index(1)) << fx.Index(5))
                    + ((tile & fx.Index(1)) << fx.Index(3))
                    + (((lane16 >> fx.Index(2)) & fx.Index(1)) << fx.Index(4))
                    + ((lane16 >> fx.Index(3)) << fx.Index(2))
                    + (lane16 & fx.Index(3))
                )

            def _ds_write_vec(lds_elem_idx, const_elem_off, val):
                """LDS store reached through a pinned base + compile-time element offset."""
                ptr = buffer_ops.create_llvm_ptr(fx.Int64(lds_elem_idx * 2 + lds_off), address_space=3)
                if const_expr(const_elem_off != 0):
                    ptr = buffer_ops.get_element_ptr(ptr, fx.Int64(const_elem_off), elem_type=elem_type)
                llvm.StoreOp(_raw(val), ptr)

            def _g3_sbase(tile0):
                """Pinned (kk=0, row-half=0, slot=0, tile=tile0) dS transpose-read address."""
                _r = _g3_row0()
                return _opaque_idx(
                    fx.Index(G3S_BASE)
                    + _g3s_addr(
                        _r,
                        (tile0 * fx.Index(D_TILE)) ^ ((lane % fx.Index(4)) * fx.Index(4)) ^ _g3s_swz(_r),
                    )
                )

            def _gemm3(
                q_start,
                head_local,
                slot,
                drain=None,
                qsel=None,
                depth=None,
                st_sink=None,
                poff=None,
                pre=None,
                kpre=None,
                head2=None,
            ):
                """Run the dQ pass on its carrier waves (see G3_WAVES).

                The guard is wave-uniform, so it costs one s_cbranch and leaves the carriers'
                MFMA count per SIMD unchanged; only the LDS traffic drops. drain, when given,
                is the enclosing rendezvous' wait: it is emitted after the MFMA run but BEFORE
                the dQ partial stores, so the fetch it waits on gets GEMM3 as its shadow while
                the stores stay out of the wait (see G3_SHADOW). The non-carriers owe the same
                wait, hence the complementary guard rather than an else.
                """
                if const_expr(G3_WAVES < NUM_WAVES):
                    if wave_id < fx.Index(G3_WAVES):
                        _gemm3_tiles(q_start, head_local, slot, drain, qsel, depth, poff=poff)
                    if const_expr(drain is not None):
                        if wave_id >= fx.Index(G3_WAVES):
                            drain()
                else:
                    _gemm3_tiles(
                        q_start, head_local, slot, drain, qsel, depth, st_sink, poff, pre, kpre, head2
                    )

            def _gemm3_tiles(
                q_start,
                head_local,
                slot,
                drain=None,
                qsel=None,
                depth=None,
                st_sink=None,
                poff=None,
                pre=None,
                kpre=None,
                head2=None,
            ):
                """dQ^T[m=D][n=q] += K^T . dS^T over this band's kv rows, for ONE head.

                Both operands are transpose-reads over kv, so the kv permutation ds_read_tr16
                imposes is identical on the two sides and cancels in the contraction. K^T stays
                in LDS: hoisting it into registers measured neutral at BLOCK_KV=64 and +0.44 ms
                / 413 spill at 128. The caller owns the fence -- see G3S_SLOTS.
                """
                _g3d0, _g3q0 = _g3_wave_tiles()
                if const_expr(HOIST_PIN):
                    _kb, _sb = _pins["g3k"], _pins["g3s"]
                else:
                    _kb, _sb = _g3_kbase(_g3d0), _g3_sbase(_g3q0)
                _soff = slot * G3S_GRP_ELEMS
                # qsel picks ONE of the wave's q-tiles (its dS columns come from that q-half
                # alone), so the pass can run as soon as that half's softmax has published.
                _qs = list(range_constexpr(G3_QT)) if qsel is None else [qsel]

                def _g3_frags(kk, dsel, qp):
                    # GEMM3's transpose reads are free, like GEMM1's and GEMM2's: a probe that
                    # pairs the ksteps so the odd one's reads CSE onto the even one's (wrong dQ,
                    # but 1536 -> 1024 tr at an untouched MFMA count) measures 6/11 -- the last
                    # read family this body had not priced. Do not spend a round on read count.
                    # K^T is head-INVARIANT, so G3_KREG holds all G3_DT*G3_KSTEPS fragments live
                    # for the band and reads them once instead of once per head-step.
                    _ka = [
                        _g3kt[kk][i]
                        if const_expr(G3_KREG and i < G3_KRT)
                        else _g3_tr(_kb, i, kk, G3_KROW_STRIDE)
                        for i in dsel
                    ]
                    if const_expr(head2 is not None):
                        _so2 = head2[1] * G3S_GRP_ELEMS
                        return (
                            _ka,
                            [_g3_tr(_sb, j * G3_SPL_STRIDE, kk, BLOCK_Q, _soff) for j in qp]
                            + [_g3_tr(_sb, j * G3_SPL_STRIDE, kk, BLOCK_Q, _so2) for j in qp],
                        )
                    return _ka, [_g3_tr(_sb, j * G3_SPL_STRIDE, kk, BLOCK_Q, _soff) for j in qp]

                # kstep prefetch ring, depth G3D: kk+G3D's transpose-reads are issued before
                # kk's MFMAs so the ds_read_tr16 latency lands in the MFMA shadow instead of at
                # every kstep's first MFMA -- the same trade GEMM2's g2d ring makes, paid for by
                # the registers the pinned bases above freed. Unlike GEMM2's ring, this one
                # wants no sched_group_barrier or s_setprio around it: both cost more in spill
                # or scheduling freedom than they save, since the scheduler's own default burst
                # already keeps the run's lgkmcnt deep. An early split pass carries its ring
                # across the softmax it covers, so its depth is priced against that live range.
                _gd = const_expr(G3D if depth is None else min(depth, G3_KSTEPS))
                _dgs = [list(range_constexpr(_g, _g + G3_DBAT)) for _g in range_constexpr(0, G3_DT, G3_DBAT)]
                # Store the partial out of the dQ^T C-layout, a PAIR of D-tiles per store.
                # The C-layout alone hands a lane only 32 B of a q row per instruction -- half
                # of a 64 B request slot, doubling fabric traffic. A wave's G3_DT tiles are
                # adjacent and even-aligned, so the workspace's D axis is instead PERMUTED to
                # dperm = I*16 + kg*8 + p*4 + t for tile I+p (see `_dq_partial_ws`): a lane's 8
                # bf16 become contiguous and the 4 kg lanes of a row cover a full 64 B in ONE
                # dwordx4, with no LDS trip or barrier needed to get there.
                # The store stays CACHED: the partials are read back by the reduce, and a
                # non-temporal policy would lose the L2 write-combining the 64 B pairing sets up.

                _g3qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head_local)

                def _g3_elem(i, j):
                    """This store's element offset into the partial slot (see the D permutation)."""
                    _g3t = _g3q0 + fx.Index(j * G3_SPL_STRIDE)
                    _g3row = q_start + _g3_qrow(_g3t)
                    if const_expr(poff is not None):
                        _g3row = _g3row + (_g3t >> fx.Index(1)) * (poff - fx.Index(BLOCK_Q // 2))
                    _g3col = (_g3d0 + fx.Index(i)) * fx.Index(D_TILE) + kg * fx.Index(8)
                    _g3qrow = _g3row * fx.Index(NUM_HEADS_Q) + _g3qh
                    if const_expr(WSQ_ILV > 1):
                        _g3qrow = _g3qrow * fx.Index(WSQ_ILV) + kv_tile_idx % fx.Index(WSQ_ILV)
                    return _g3qrow * fx.Index(HEAD_DIM) + _g3col

                def _g3_store(_g3p, i, j, qh=None):
                    buffer_ops.buffer_store(
                        _g3p.ir_value(),
                        wsq_rsrc,
                        _g3_elem(i, j) * fx.Index(2),
                        offset_is_bytes=True,
                    )

                def _g3_a16(_g3p, i, j, qh=None):
                    """The store's own 16 B, added in as four packed-bf16 atomics. A store's lanes
                    coalesce into one line write, but an atomic is a line RMW per lane group."""
                    # Coalesced image: byte = blk*1024 + w*256 + lane*4 with blk = (qtile_g*Hq
                    # + qh)*NPAIR + dpair. build_flash_attn_bwd_dqa16_module inverts exactly this.
                    _qt = (q_start >> fx.Index(4)) + _g3q0 + fx.Index(j * G3_SPL_STRIDE)
                    _blk = (_qt * fx.Index(NUM_HEADS_Q) + (_g3qh if qh is None else qh)) * fx.Index(
                        DT // 2
                    ) + ((_g3d0 + fx.Index(i)) >> fx.Index(1))
                    _a16 = ArithValue(_raw(_blk * fx.Index(1024) + lane * fx.Index(4))).index_cast(
                        fx.Int32.ir_type
                    )
                    _step = 256
                    _pk = Vec(_g3p)
                    # An sc0 bit here would silently drop most of the atomic updates.
                    for _w in range_constexpr(4):
                        rocdl.raw_ptr_buffer_atomic_fadd(
                            _pk.shuffle(_pk, [_w]).bitcast(elem_dtype).ir_value(),
                            wsq16_rsrc,
                            _a16,
                            _step * _w,
                            0,
                        )

                def _g3_nat(_tv, i, j, lo=0, n=4):
                    """Add this emission's 16 B into dQ at its own native SBHD address.

                    C is [m=q][n=d] and SBHD puts consecutive q a whole B*Hq*D apart, so the
                    dword index is a uniform soffset and every lane term folds into a voffset.
                    lo/n restrict the call to a run of the four dQ rows (see G3_ST_W).
                    """
                    _t = _g3q0 + fx.Index(j * G3_SPL_STRIDE)
                    _row = (
                        q_start
                        + ((_t >> fx.Index(1)) << fx.Index(5))
                        + ((_t & fx.Index(1)) << fx.Index(3))
                        + ((kg & fx.Index(1)) << fx.Index(4))
                        + ((kg >> fx.Index(1)) << fx.Index(2))
                    )
                    _e0 = (
                        ((_row * fx.Index(batch_size) + batch_idx) * fx.Index(NUM_HEADS_Q) + _g3qh)
                        * fx.Index(HEAD_DIM)
                        + ((_g3d0 + fx.Index(i)) >> fx.Index(1)) * fx.Index(32)
                        + lane16 * fx.Index(2)
                    )
                    _adr = ArithValue(_raw(_e0 * fx.Index(2))).index_cast(fx.Int32.ir_type)
                    _rstep = batch_size * NUM_HEADS_Q * HEAD_DIM * 2
                    for _w in range_constexpr(lo, lo + n):
                        rocdl.raw_ptr_buffer_atomic_fadd(
                            _tv.shuffle(_tv, [_w]).bitcast(elem_dtype).ir_value(),
                            wsq16_rsrc,
                            _adr,
                            _rstep * _w,
                            0,
                        )

                for _pi in range_constexpr(len(_dgs)):
                    _dg = _dgs[_pi]
                    _NQ = len(_qs)
                    _g3 = [
                        [c_zero_v4f32 for _ in range_constexpr(_NQ * (2 if head2 is not None else 1))]
                        for _ in range_constexpr(len(_dg))
                    ]
                    _ring = [_g3_frags(kk, _dg, _qs) for kk in range_constexpr(_gd)]
                    if const_expr(kpre is not None and _pi == 0):
                        # K^T is band-static: the first ring's K fragments were issued ahead of
                        # the head boundary's barrier (see G3_KPRE); only the dS reads follow it.
                        _ring = [(kpre[kk], _ring[kk][1]) for kk in range_constexpr(_gd)]
                    if const_expr(pre is not None and _pi == 0):
                        # The handed-on GEMM2 d-tiles (see G2_HS): they read neither operand of
                        # this pass, so the ring's read burst retires under their MFMAs instead
                        # of at this pass's first one.
                        for _fn in pre:
                            _fn()
                        del pre[:]
                    for _kk in range_constexpr(G3_KSTEPS):
                        _g3k, _g3s = _ring[_kk % _gd]
                        if const_expr(_kk + _gd < G3_KSTEPS):
                            _ring[_kk % _gd] = _g3_frags(_kk + _gd, _dg, _qs)
                        for i in range_constexpr(len(_dg)):
                            for jj in range_constexpr(len(_g3s)):
                                if const_expr(A16_NATIVE):
                                    # Same atom/shape/accumulation, A and B swapped: C is [m=q][n=d].
                                    _g3[i][jj] = mfma_acc(_g3s[jj], _g3k[i], _g3[i][jj])
                                else:
                                    _g3[i][jj] = mfma_acc(_g3k[i], _g3s[jj], _g3[i][jj])
                    if const_expr(drain is not None and _pi == 0):
                        drain()
                    for _hx in range_constexpr(2 if head2 is not None else 1):
                        _qhx = (
                            _g3qh
                            if const_expr(_hx == 0)
                            else kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head2[0])
                        )
                        for i2 in range_constexpr(len(_dg) // 2):
                            i = 2 * i2
                            for jj0 in range_constexpr(len(_qs)):
                                jj = jj0 + _hx * _NQ
                                j = _qs[jj0]
                                _gd0 = _dg[i]
                                if const_expr(A16_NATIVE):
                                    # The pair holds the even and the odd d of one q row's 32-d group.
                                    _ev, _od = Vec(_g3[i][jj]), Vec(_g3[i + 1][jj])
                                    _tv = Vec(
                                        bf16_trunc_pack_v8(
                                            [
                                                fx.Float32((_ev if w % 2 == 0 else _od)[w // 2])
                                                for w in range_constexpr(8)
                                            ]
                                        )
                                    ).bitcast(fx.Int32)
                                    if const_expr(st_sink is None):
                                        _g3_nat(_tv, _gd0, j)
                                    elif const_expr(G3_ST_W):
                                        for _w in range_constexpr(0, 4, G3_ST_W):
                                            st_sink.append(
                                                lambda p=_tv, _i=_gd0, _j=j, _l=_w: _g3_nat(
                                                    p, _i, _j, _l, G3_ST_W
                                                )
                                            )
                                    else:
                                        st_sink.append(lambda p=_tv, _i=_gd0, _j=j: _g3_nat(p, _i, _j))
                                    continue
                                _g3p = bf16_trunc_scored_v4(_g3[i][jj]).shuffle(
                                    bf16_trunc_scored_v4(_g3[i + 1][jj]), [0, 1, 2, 3]
                                )
                                # Bound as a default below so a deferred store keeps its own emitter.
                                _st_fn = _g3_a16 if const_expr(WSQ_A16) else _g3_store
                                if const_expr(st_sink is None):
                                    _st_fn(_g3p, _gd0, j, _qhx)
                                else:
                                    st_sink.append(
                                        lambda p=_g3p, _i=_gd0, _j=j, _f=_st_fn, _q=_qhx: _f(p, _i, _j, _q)
                                    )

            # HOIST_PIN: the pinned bases are functions of wave_id and lane only, invariant
            # over the whole q-loop. `_opaque_idx` stops LICM from hoisting the individual
            # read addresses, but it also re-emits the bases every head-step; emitting them
            # once ahead of the q-loop deletes those instructions at zero register cost.
            _pins = {}

            def _g3_kpre():
                """GEMM3 pass 0's first-ring K^T fragments, issued early (see G3_KPRE)."""
                _kb = _pins["g3k"]
                return [
                    [_g3_tr(_kb, i, kk, G3_KROW_STRIDE) for i in range_constexpr(G3_DBAT)]
                    for kk in range_constexpr(G3D)
                ]

            def _pin_bases():
                # One base per Q/dO ring slot: the slot offset is a whole-tile stride, far
                # above the swizzle's bit field, so each slot is just another pinned base.
                if const_expr(QDO_RING):
                    # One base reaches every slot and dO through the offset field (see _read_tr).
                    _pins["q"] = [_tr_base(fx.Index(0))]
                    _pins["do"] = []
                else:
                    _pins["q"] = [_tr_base(fx.Index(s * LDS_TOTAL)) for s in range_constexpr(LDS_SLOTS)]
                    _pins["do"] = [
                        _tr_base(fx.Index(s * LDS_TOTAL + LDS_DO_BASE)) for s in range_constexpr(LDS_SLOTS)
                    ]
                _g3d0, _g3q0 = _g3_wave_tiles()
                _pins["g3w"] = _g3s_wbase()
                _pins["g3k"] = _g3_kbase(_g3d0)
                _pins["g3s"] = _g3_sbase(_g3q0)

            if const_expr(HOIST_PIN):
                _pin_bases()

            # G3_KREG: GEMM3's A operand is the band's prescaled K tile, which no head-step
            # writes, so its whole fragment set can be read ONCE per band and kept live over
            # the q-loop. The extra live registers this costs are only affordable while the
            # dQ reduce still co-resides in what is left of the 512-dword pool (see
            # `_reduce_dq_partials`). The band prologue's LDS store of the tile needs its own
            # publish barrier here -- every other read of it sits behind a head-step's fence.
            _g3kt = None
            if const_expr(G3_KREG):
                rocdl.s_waitcnt(WAIT_LGKM)
                gpu.barrier()
                _g3kb = _pins["g3k"] if const_expr(HOIST_PIN) else _g3_kbase(_g3_wave_tiles()[0])
                _g3kt = [
                    [_g3_tr(_g3kb, i, kk, G3_KROW_STRIDE) for i in range_constexpr(G3_KRT)]
                    for kk in range_constexpr(G3_KSTEPS)
                ]

            H_ACCS = KV_HALVES * DT * NT
            dv_accs = [c_zero_v4f32 for _ in range_constexpr(H_ACCS)]
            dk_accs = [c_zero_v4f32 for _ in range_constexpr(H_ACCS)]

            # Bottom-right causal: first query attending this kv-tile = max(0, kv_start-offset).
            # A band group's rows are square-causal against q = local row + lift (see _kv_lift).
            if const_expr(BAND_LIFT):
                _kv_first_q = kv_start + _kv_lift
            else:
                _kv_first_q = ArithValue(kv_start >= causal_offset).select(
                    kv_start - causal_offset, fx.Index(0)
                )
            if const_expr(QSP_ABS):
                _qsp_ph = (_kv_first_q // fx.Index(BLOCK_Q)) % fx.Index(Q_SPLIT)
                _q_loop_start = _kv_first_q + (
                    (split_idx + fx.Index(Q_SPLIT) - _qsp_ph) % fx.Index(Q_SPLIT)
                ) * fx.Index(BLOCK_Q)
            else:
                _q_loop_start = _kv_first_q + split_idx * fx.Index(BLOCK_Q)
            _kv_end = kv_start + fx.Index(BLOCK_KV)
            _kv_end_c = ArithValue(_kv_end < seq_len_k_v).select(_kv_end, seq_len_k_v)
            _step = Q_SPLIT * BLOCK_Q
            if const_expr(BAND_LIFT):
                _masked_upper = _kv_end_c + _kv_lift
            else:
                _masked_upper = ArithValue(_kv_end_c >= causal_offset).select(
                    _kv_end_c - causal_offset, fx.Index(0)
                )
            # Masked q-blocks this split visits = ceil((_masked_upper - _q_loop_start)/_step): the
            # masked band is BLOCK_KV wide, so for q_split=1 (_step=BLOCK_Q < band) it spans more
            # than one q-block and a plain "+_step" would reprocess a diagonal block unmasked.
            # for every q_split and reduces to the old value when the band is one block wide.
            _masked_span = ArithValue(_masked_upper > _q_loop_start).select(
                _masked_upper - _q_loop_start, fx.Index(0)
            )
            _unmask_start = _q_loop_start + (
                (_masked_span + fx.Index(_step - 1)) // fx.Index(_step)
            ) * fx.Index(_step)
            if const_expr(QDESC):
                _u_span = ArithValue(seq_len_q_v > _unmask_start).select(
                    seq_len_q_v - _unmask_start, fx.Index(0)
                )
                _u_trips = (_u_span + fx.Index(_step - 1)) // fx.Index(_step)
                _u_nb = fx.Index(ArithValue(_u_trips > fx.Index(0)).select(_u_trips, fx.Index(1)))
                _u_top = _unmask_start + (_u_nb - fx.Index(1)) * fx.Index(_step)
                _rot = kv_band_idx % fx.Index(QDESC_R)

                def _desc_q(trip):
                    return _u_top - ((trip + _rot) % _u_nb) * fx.Index(_step)

            # The GQA head axis is unrolled INSIDE each q_start body so head h+1's GEMM1/exp2 is
            # emitted in the same straight-line block as head h's GEMM2 and schedules into its
            # MFMA shadow; accumulating dv/dk across heads is a pure reassociation (det-neutral).
            ld_lds = SmemPtr(base_ptr, ld_off, fx.Float32.ir_type, shape=(LD_ELEMS,)).get()
            # Thread t owns LD_VEC consecutive q of one GQA head.
            _ld_tid = tid if const_expr(LD_ACTIVE == BLOCK_SIZE) else (tid % fx.Index(LD_ACTIVE))
            _ld_head = _ld_tid // fx.Index(LD_THREADS_PER_HEAD)
            _ld_q = (tid % fx.Index(LD_THREADS_PER_HEAD)) * fx.Index(LD_VEC)

            def _stage_ld_issue(q_start, poff=None):
                # Issued BEFORE the Q/dO DMA so both HBM streams are in flight together;
                # the LDS commit lands after the DMA, so its vmcnt wait does not serialise
                # them (gfx950 has no vmcnt subset wait, but the counter is in-order).
                if const_expr(poff is not None):
                    # Second half-tile: same source shift as the Q/dO DMA (see _dma_bases).
                    q_start = q_start + ArithValue(_ld_q >= fx.Index(BLOCK_Q // 2)).select(
                        poff - fx.Index(BLOCK_Q // 2), fx.Index(0)
                    )
                if const_expr(varlen):
                    # Packed [total_q,Hq]: consecutive q for a fixed head are stride-NUM_HEADS_Q apart, so gather scalars (uniform head-major loads a single vec below).
                    _qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + _ld_head
                    _q0 = q_start + _ld_q
                    return [
                        Vec.from_elements(
                            [
                                fx.Float32(
                                    buffer_ops.buffer_load(
                                        rsrc,
                                        (_q0 + fx.Index(j)) * fx.Index(NUM_HEADS_Q) + _qh,
                                        vec_width=1,
                                        dtype=fx.Float32,
                                    )
                                )
                                for j in range_constexpr(_o, _o + _c)
                            ],
                            fx.Float32,
                        ).ir_value()
                        for rsrc in (delta_rsrc, lse_rsrc)
                        for _o, _c in LD_CHUNKS
                    ]
                _g = (kv_head_idx * fx.Index(GQA_GROUP_SIZE) + _ld_head) * seq_len_q_v + q_start + _ld_q
                _v = [
                    buffer_ops.buffer_load(rsrc, _g + fx.Index(_o), vec_width=_c, dtype=fx.Float32)
                    for rsrc in (delta_rsrc, lse_rsrc)
                    for _o, _c in LD_CHUNKS
                ]
                if const_expr(LD_VEC == 1):
                    # An 8-wave group leaves one element per thread; vec_width=1 lowers to a
                    # scalar, and the LDS commit below stores vectors.
                    _v = [Vec.from_elements([fx.Float32(x)], fx.Float32).ir_value() for x in _v]
                return _v

            def _stage_ld_commit(vals):
                _lds_i = _ld_head * fx.Index(LD_HEAD_ELEMS) + _ld_q
                for arr in range_constexpr(2):
                    for i, (_o, _c) in enumerate(LD_CHUNKS):
                        Vec(vals[arr * len(LD_CHUNKS) + i]).store(
                            ld_lds, [fx.Index(arr * LD_ARR_ELEMS + _o) + _lds_i]
                        )

            def _ld_read(head_local, mt, arr, qoff=None):
                # v4f32 at q = head's q-block + mt*M_TILE + kg*4 (+t), matching the GEMM1
                # accumulator C layout; lane16 is absent -> a 16-way LDS broadcast.
                # arr=0 -> -delta (GEMM1b init), arr=1 -> prescaled lse (GEMM1a init/masked add).
                # qoff (FQ_PAIR half-step) selects the tile half this wave is running.
                _i = fx.Index(arr * LD_ARR_ELEMS + head_local * LD_HEAD_ELEMS + mt * M_TILE) + kg * fx.Index(
                    4
                )
                if const_expr(qoff is not None):
                    _i = _i + qoff
                return Vec.load(v4f32_type, ld_lds, [_i]).ir_value()

            def _dma_head(head_local, bases):
                """Issue (no wait) the Q/dO DMA for head_local into its LDS slot."""
                sl = head_local % LDS_SLOTS
                _qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head_local)
                if const_expr(DMA_SHARED_PTR):
                    coop_dma_tile(q_rsrc, sl * LDS_TOTAL * 2, bases, _qh)
                    coop_dma_tile(do_rsrc, (sl * LDS_TOTAL + LDS_DO_BASE) * 2, bases, _qh)
                else:
                    coop_dma_tile(q_rsrc, q_lds_ptrs[sl], bases, _qh)
                    coop_dma_tile(do_rsrc, do_lds_ptrs[sl], bases, _qh)

            def _qdo_src_elem(q_start, head_local, d, poff=None):
                """Element index of this thread's 16 B slice of copy batch d, DMA lane mapping.

                Mirrors _dma_bases exactly, so the LDS image -- and therefore every reader and
                the kernel's output -- is unchanged; only the transport differs. poff pairs the
                tile's two half-tiles from non-adjacent q offsets, as _dma_bases does.
                """
                if const_expr(poff is not None and d >= NUM_DMA_Q // 2):
                    q_start = q_start + poff - fx.Index(BLOCK_Q // 2)
                _blk = tid // fx.Index(16) + fx.Index(d * ROWS_PER_DMA_BATCH)
                if const_expr(PACK_2ROW):
                    _row = (
                        fx.Index(8) * (_blk >> fx.Index(2))
                        + (_blk & fx.Index(3))
                        + ((tid % fx.Index(16)) // fx.Index(8)) * fx.Index(4)
                    )
                else:
                    _row = _blk
                _col = ((tid % fx.Index(16)) * fx.Index(8)) ^ ((_row & fx.Index(7)) << fx.Index(4))
                _qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head_local)
                return global_idx_q(q_start + _row, _col, _qh)

            def _qdo_issue(q_start, head_local, poff=None):
                """Issue (no wait) head_local's Q/dO tile pair into VGPRs."""
                return [
                    buffer_ops.buffer_load(
                        rsrc, _qdo_src_elem(q_start, head_local, d, poff), vec_width=8, dtype=elem_dtype
                    )
                    for d in range_constexpr(NUM_DMA_Q)
                    for rsrc in (q_rsrc, do_rsrc)
                ]

            if const_expr(QDO_DMA):
                # This wave's DMA window base, uniform: m0 = base + slot/tensor/batch offset.
                _qdo_m0 = rocdl.readfirstlane(
                    fx.Int32.ir_type, fx.Int32(lds_base_idx + wave_id * fx.Index(WARP_SIZE * DMA_BYTES))
                )

            def _qdo_dma_issue(q_start, head_local, poff=None):
                """Issue (no wait) head_local's Q/dO tile pair straight into its ring slot."""
                _sl = (head_local % LDS_SLOTS) * LDS_TOTAL * 2
                for d in range_constexpr(NUM_DMA_Q):
                    _voff = fx.Int32(_qdo_src_elem(q_start, head_local, d, poff) * fx.Index(2))
                    for _rs, _tb in ((q_rsrc, 0), (do_rsrc, LDS_DO_BASE * 2)):
                        _m0 = fx.Int32(_qdo_m0) + fx.Int32(_sl + _tb + d * DMA_BATCH_BYTES)
                        llvm.inline_asm(
                            ir.IntegerType.get_signless(32),
                            [_raw(_m0), _raw(_voff), _rs],
                            "s_mov_b32 m0, $1\n\tbuffer_load_dwordx4 $2, $3, 0 offen lds",
                            "=v,s,v,s,~{m0},~{memory}",
                            has_side_effects=True,
                        )

            def _qdo_commit(vals, slot):
                """Publish a prefetched Q/dO tile pair into the LDS slot."""
                for d in range_constexpr(NUM_DMA_Q):
                    _i = slot + fx.Index(d * (DMA_BATCH_BYTES // 2)) + tid * fx.Index(8)
                    Vec(vals[2 * d]).store(lds, [_i])
                    Vec(vals[2 * d + 1]).store(lds, [fx.Index(LDS_DO_BASE) + _i])

            def _vgpr_load_head(head_local, q_start):
                """VGPR-staged fallback for _dma_head (ENABLE_DMA off)."""
                sl = fx.Index((head_local % LDS_SLOTS) * LDS_TOTAL)
                _qh = kv_head_idx * fx.Index(GQA_GROUP_SIZE) + fx.Index(head_local)
                _coop_load(q_ptr, sl, q_start, _qh)
                _coop_load(do_ptr, sl + fx.Index(LDS_DO_BASE), q_start, _qh)

            def _head_step_lds(
                q_start,
                apply_mask,
                head_local,
                dv_cur,
                dk_cur,
                bases=None,
                stage_heads=None,
                mid_pf=None,
                qdo=None,
                ldv=None,
                poff=None,
                half=False,
                hsel=None,
                nq=None,
                st_io=None,
                g2_io=None,
                g3_prev=None,
            ):
                # The next head's Q/dO fetch: the earlier it is issued the more of this step
                # covers it, and the longer its 16 B per tensor stay live over the body's
                # register peak (GEMM2's accumulators). QPF_AT picks that trade.
                # [0] = Q/dO for the next head-step, [1] = (-delta, lse) for the next q-block.
                _qdo_next = [None, None]
                _g3_kp = [None]  # GEMM3's early K^T fragments (see G3_KPRE)

                def _qdo_pf(at=0):
                    if const_expr(not Q_PREF or at != QPF_AT):
                        return
                    if const_expr(head_local + 1 < GQA_GROUP_SIZE):
                        if const_expr(QDO_DMA):
                            _qdo_dma_issue(q_start, head_local + 1, poff)
                        else:
                            _qdo_next[0] = _qdo_issue(q_start, head_local + 1, poff)
                    elif const_expr(PF_QB):
                        # Same issue point, next q-block's head 0. Rows past the sequence end
                        # are clamped by the slice's num_records (they read 0 and the block
                        # they belong to never runs), so the tail iteration needs no guard.
                        _nq = q_start + fx.Index(_step) if nq is None else nq
                        if const_expr(QDO_DMA):
                            # Slot 0 was last read by head GQA-2, before this step's barrier.
                            _qdo_dma_issue(_nq, 0)
                            _qdo_next[0] = []
                        else:
                            _qdo_next[0] = _qdo_issue(_nq, 0)
                        _qdo_next[1] = _stage_ld_issue(_nq)

                def _qdo_tail_commit():
                    # Deferred QDO_TAIL: write head h+1's prefetched tile into its ring slot. That
                    # slot was last read by head h-1, whose reads all precede this head-step's
                    # leading [drain, barrier]; the next head-step's one publishes the write.
                    if const_expr(
                        QDO_TAIL and G3_DEFER and head_local + 1 < GQA_GROUP_SIZE and _qdo_next[0] is not None
                    ):
                        _qdo_commit(_qdo_next[0], fx.Index(((head_local + 1) % LDS_SLOTS) * LDS_TOTAL))
                        _qdo_next[0] = None

                q_start_i32 = fx.Int32(q_start)
                kg_off_i32 = fx.Int32(kg) * fx.Int32(4)
                _slot_lds = fx.Index((head_local % LDS_SLOTS) * LDS_TOTAL)
                q_lds = _slot_lds
                # FQ_PAIR: the paired trip's second half-tile holds rows q_start + poff instead
                # of the contiguous q_start + BLOCK_Q/2, and each wave runs only its own half,
                # so the LDS base, (-delta, lse) rows and mask q index all shift accordingly.
                _pk_list = [0] if const_expr(half) else list(range_constexpr(PV_K_STEPS))
                _hq = None
                _hs = None
                if const_expr(half):
                    _hs = wave_id if const_expr(hsel is None) else hsel
                    _hq = _hs * fx.Index(BLOCK_Q // 2)
                    q_lds = q_lds + _hs * fx.Index(FQ_PAIR_HALF)
                do_lds = q_lds + fx.Index(LDS_DO_BASE)

                def _ld_rd(mt, arr):
                    return _ld_read(head_local, mt, arr, _hq)

                def _q_slot_i32(mt):
                    if const_expr(half):
                        return q_start_i32 + fx.Int32(_hs * poff) + fx.Int32(mt * M_TILE)
                    _o = fx.Int32(mt * M_TILE)
                    if const_expr(poff is not None and mt >= MT // 2):
                        _o = _o + fx.Int32(poff) - fx.Int32(BLOCK_Q // 2)
                    return q_start_i32 + _o

                if const_expr(Q_PREF):
                    # qdo already holds this head's tile, fetched one head-step ago. The
                    # ds_write is the only point that waits on it, and the next head's fetch
                    # is issued right after so it gets this whole step as its shadow.
                    _ldv = None
                    if const_expr(head_local == 0):
                        _ldv = ldv if const_expr(PF_QB) else _stage_ld_issue(q_start, poff)
                    if const_expr(HS_WAR_BAR or (QDO_TAIL and G3_DEFER and head_local == 0)):
                        # WAR: the previous head's GEMM2 still read this slot. Under the deferred
                        # QDO_TAIL ring only head 0 keeps it, for the (-delta, lse) staging the
                        # previous trip's last head still read.
                        gpu.barrier()
                    # Under QDO_TAIL only head 0 publishes here; every later head's tile was
                    # committed at the end of the previous head-step and published by that
                    # step's dS barrier.
                    if const_expr(QDO_DMA and head_local == 0 and PF_QB):
                        # Head 0's tile already sits in slot 0 by DMA (issued a head-step ago);
                        # retire it, then issue head 1's behind the publish so it is not waited on.
                        qdo = None
                        _stage_ld_commit(_ldv)
                        rocdl.s_waitcnt(0x0070)
                        gpu.barrier()
                        _qdo_pf(0)
                    elif const_expr(not QDO_TAIL or head_local == 0):
                        _qdo_commit(qdo, _slot_lds)
                        qdo = None
                        _qdo_pf(0)
                        if const_expr(head_local == 0):
                            _stage_ld_commit(_ldv)
                        rocdl.s_waitcnt(WAIT_LGKM)  # retire ds_writes; the loads stay in flight
                        gpu.barrier()  # Q/dO + ld_lds commit visible before GEMM1 reads
                    else:
                        if const_expr(G3_DEFER):
                            # Head h's tile was committed at the end of head-step h-1 into the
                            # other slot; one drain + barrier publishes it and dS(h-1) together.
                            if const_expr(G3_KPRE and not (G3_PAIR and head_local % 2 == 1)):
                                # K^T reads need no fence: issue them first, then retire only what
                                # precedes them. LDS returns in order, so lgkmcnt(n) covers every
                                # earlier write; the sched_barrier keeps the reads behind them.
                                # gpu.barrier()'s release fence would force lgkmcnt(0) instead.
                                rocdl.sched_barrier(0)
                                _g3_kp[0] = _g3_kpre()
                                # QDO_DMA: vmcnt(0) too -- head h's tile landed by LDS DMA.
                                _w = _lgkm_wait(2 * G3_DBAT * G3D)
                                # G3_PAIR: an even head-step's DMA was issued by the odd step before it,
                                # which emits no dQ atomics behind it, so only vmcnt(0) retires it.
                                _vmx = 0 if const_expr(G3_PAIR and head_local % 2 == 0) else QDO_DMA_VM
                                rocdl.s_waitcnt((_w & ~0xC00F) | _vmx if const_expr(QDO_DMA) else _w)
                                _barrier_nofence()
                            else:
                                _vmx = 0 if const_expr(G3_PAIR and head_local % 2 == 0) else QDO_DMA_VM
                                rocdl.s_waitcnt((0x0070 | _vmx) if const_expr(QDO_DMA) else WAIT_LGKM)
                                gpu.barrier()
                        _qdo_pf(0)
                elif const_expr(PF_RING):
                    pass  # the rendezvous sits inside the GEMM2 loop below
                elif const_expr(stage_heads is not None):
                    # Group leader: stage this group's whole set of Q/dO tiles in one shot.
                    # The rendezvous (WAR barrier + drain + publish barrier) is then paid once
                    # per DMA_GRP heads instead of per head, and the group's tiles are in flight
                    # together so their HBM latencies overlap instead of serialising. Followers
                    # read an already-published slot and need no fence at all.
                    # (-delta, lse) for the whole GQA group rides head 0's barrier pair;
                    # heads 1..7 re-read straight from LDS.
                    _ldv = None
                    if const_expr(head_local == 0):
                        _ldv = _stage_ld_issue(q_start, poff)
                    _shadow = G3_SHADOW and head_local > 0
                    if const_expr(_shadow):
                        # The barrier below now publishes the dS tile GEMM3 is about to read,
                        # so the write side has to retire first; the same wait also fences the
                        # slot's last GEMM2 reads against the DMA that overwrites it.
                        rocdl.s_waitcnt(WAIT_LGKM)
                    gpu.barrier()  # WAR: the slots this group overwrites were read last group
                    if const_expr(ENABLE_DMA):
                        for _sh in stage_heads:
                            _dma_head(_sh, bases)
                        if const_expr(head_local == 0):
                            _stage_ld_commit(_ldv)

                        def _rdv_drain():
                            rocdl.s_waitcnt(0)

                        if const_expr(_shadow):
                            _gemm3(
                                q_start,
                                head_local - 1,
                                _g3slot(head_local - 1),
                                _rdv_drain,
                                poff=poff,
                            )
                        else:
                            _rdv_drain()
                    else:
                        for _sh in stage_heads:
                            _vgpr_load_head(_sh, q_start)
                        if const_expr(head_local == 0):
                            _stage_ld_commit(_ldv)
                    gpu.barrier()  # DMA + ld_lds commit visible before GEMM1 reads

                # The previous head-step's dQ stores, if it handed them over (see G3_ST_HS).
                _g3_pend = list(st_io) if const_expr(G3_ST_HS and st_io is not None) else []
                if const_expr(G3_ST_HS and st_io is not None):
                    del st_io[:]
                _g3_call = []

                def _hs_hook(pos):
                    """A phase boundary of this head-step, numbered in program order."""
                    if const_expr(G3_AT == pos and len(_g3_call) > 0):
                        _g3_call.pop()()
                    if const_expr(G3_ST_AT >= 0 and pos >= G3_ST_AT):
                        _hs_flush(G3_ST_N)

                def _hs_flush(n=None):
                    """Issue up to n of the handed-on dQ stores, or all of them."""
                    _n = len(_g3_pend) if n is None else min(n, len(_g3_pend))
                    for _i in range_constexpr(_n):
                        _g3_pend[_i]()
                    del _g3_pend[:_n]

                def _hs_drain():
                    # Whatever the hooks did not take still has to issue in this head-step.
                    if const_expr(len(_g3_call) > 0):
                        _g3_call.pop()()
                    _hs_flush()

                # At head 0 the predecessor is the LAST head of the PREVIOUS trip (see G3_QCARRY);
                # its slot is the other one, so the same two-slot argument holds across the trip.
                _g3_h = const_expr((head_local - 1) % GQA_GROUP_SIZE)
                _g3_q = g3_prev if const_expr(head_local == 0) else q_start
                if const_expr(G3_PAIR and head_local % 2 == 1 and g2_io is not None and len(g2_io) > 0):
                    # No dQ pass on an odd head-step: the handed-on GEMM2 d-tiles run here alone.
                    _g2_odd = list(g2_io)
                    del g2_io[:]
                    if const_expr(G3_SB & 1):
                        rocdl.sched_barrier(0)
                    for _fn in _g2_odd:
                        _fn()
                if const_expr(
                    G3_DEFER
                    and not G3_SHADOW
                    and (head_local > 0 or g3_prev is not None)
                    and not (G3_PAIR and head_local % 2 == 1)
                ):
                    # The PREVIOUS head's dQ, emitted at the TOP of this head-step. Its dS tile
                    # was published by the staging pair above, so GEMM3 needs no fence of its
                    # own, and the same pair one step later fences the read against the head
                    # that reuses the slot. Positioned here for two reasons: the dQ partial
                    # stores get a whole GEMM1+GEMM2 of slack before the next drain retires
                    # them (gfx950 shares one vmcnt between loads and stores), and GEMM3's ring
                    # and accumulators die before GEMM1a's fragments go live, so the two
                    # register peaks no longer add -- which is what pays for the ring depth.
                    # The previous head-step's handed-on GEMM2 d-tiles (see G2_HSX) cover this
                    # GEMM3's read burst.
                    _g2_in = list(g2_io) if const_expr(g2_io is not None) else []
                    if const_expr(g2_io is not None):
                        del g2_io[:]
                    _g3_call.append(
                        lambda _q=_g3_q, _h=_g3_h, _pre=_g2_in: _gemm3(
                            _q,
                            _h - 1 if const_expr(G3_PAIR) else _h,
                            const_expr(_g3slot(_h - 1 if G3_PAIR else _h)),
                            head2=(_h, _g3slot(_h)) if const_expr(G3_PAIR) else None,
                            st_sink=_g3_pend if const_expr(G3_ST_AT >= 0) else None,
                            pre=_pre if const_expr(len(_pre) > 0) else None,
                            kpre=_g3_kp[0],
                        )
                    )
                    if const_expr(G3_SB & 1):
                        rocdl.sched_barrier(0)
                    _hs_hook(0)
                    if const_expr(G3_SB & 2):
                        rocdl.sched_barrier(0)

                _qdo_pf(1)

                # GEMM1a/exp2/GEMM1b/dS/pack per q-HALF (one pks = two mt packing into one
                # GEMM2 K=32 step): processing 2 of the MT q-tiles at a time halves the live
                # S/dP/P/dS transient that pinned dkdv at spill, so the kernel fits spill-free.
                # lse/-delta are pulled from LDS at their use points (only the 2 v4f32 this
                # half consumes are ever live). Pure re-ordering -> bit-identical, det-neutral.
                p_pack = [
                    [[None] * NT for _ in range_constexpr(PV_K_STEPS)] for _ in range_constexpr(KV_HALVES)
                ]
                ds_pack = [
                    [[None] * NT for _ in range_constexpr(PV_K_STEPS)] for _ in range_constexpr(KV_HALVES)
                ]
                _g2_fill_q = []  # dS pack + publish blocks parked for GEMM2 (see G2_FILL)
                _g2_hs_q = []  # GEMM2 d-tiles parked for the dQ pass (see G2_HS)
                _H = [0]
                if const_expr(HOIST_PIN):
                    _g3wb = _pins["g3w"]
                else:
                    _g3wb = _g3s_wbase()

                def _flat_accs():
                    _h = _H[0]
                    return [
                        dv_cur[_h][dt][nt] for dt in range_constexpr(DT) for nt in range_constexpr(NT)
                    ] + [dk_cur[_h][dt][nt] for dt in range_constexpr(DT) for nt in range_constexpr(NT)]

                def _set_accs(vals):
                    _h = _H[0]
                    for dt in range_constexpr(DT):
                        for nt in range_constexpr(NT):
                            dv_cur[_h][dt][nt] = vals[dt * NT + nt]
                            dk_cur[_h][dt][nt] = vals[DT * NT + dt * NT + nt]

                def _gemm2(pk_list, do_ring, q_ring, carry_rdv, a_pf=None, tail_sink=None, hs=None):
                    """GEMM2a dV^T += dO_tr @ P ; GEMM2b dK^T += Q_tr @ dS over the DT d-tiles.

                    pk_list selects which q-halves this pass consumes; a depth-g2d dt prefetch
                    ring issues dt+g2d's transpose-reads before dt's MFMAs so the ds_read_tr16
                    LDS latency hides in the MFMA shadow. g2d=1 -> depth-1 baseline.

                    hs selects the kv halves whose packs this pass consumes, each against its
                    own accumulator set and in ascending order -> bit-identical (see G2_KVFUSE).
                    The parked dS blocks land on the first d-tile, as one run or woven through
                    its MFMAs (see G2_FILL, G2_WEAVE); tail_sink takes the last d-tiles' MFMA
                    groups instead of emitting them here (see G2_HS).
                    """
                    _nk = len(pk_list)
                    _hl = [_H[0]] if const_expr(hs is None) else list(hs)
                    # PF_RING rendezvous, parked on the LAST GEMM2 step rather than at the head
                    # boundary: by here the head has issued every read of its own slot (the
                    # transpose-read ring runs g2d ahead and stops at DT-1-g2d), so the drain
                    # retires them and the slot it refills is free. An earlier dt is not legal
                    # (its reads are still to come) and hoisting the last dt's reads instead to
                    # move the rendezvous off DT-1 loses, since their live range then crosses
                    # it on an already-full register file.
                    _dvh, _dkh = dv_cur[_hl[0]], dk_cur[_hl[0]]
                    _mid_dt = (DT - 1) if const_expr(carry_rdv) else -1
                    _n_out = 2  # sched-hint scale: 1 op-stream per output (dV + dK)

                    def _rendezvous():
                        rocdl.s_setprio(0)
                        rocdl.s_waitcnt(0)
                        gpu.barrier()
                        for _sh in mid_pf:
                            _dma_head(_sh, bases)
                        rocdl.s_setprio(1)

                    def _mfma_grp(dt, tr, accs, packs, mfma_fn, tail=None):
                        """One d-tile's MFMA group for one output, over the kv halves in hs."""
                        for _h in _hl:
                            _ah, _ph = accs[_h], packs[_h]
                            for i in range_constexpr(_nk):
                                for nt in range_constexpr(NT):
                                    if const_expr(_ph[pk_list[i]][nt] is None):
                                        continue  # zero pack (see MASK_ALIGN)
                                    _ah[dt][nt] = mfma_fn(tr[i], _ph[pk_list[i]][nt], _ah[dt][nt])
                        if const_expr(tail is not None):
                            tail()

                    def _rd_hints():
                        # Grouping the whole read set ahead of the run loses (the burst blocks MFMA issue) and
                        # dropping the hints is worse still, so the pair is load-bearing. One group per read keeps
                        # the fused halves' shared read as the drip granularity.
                        _hn = sum(
                            1
                            for _i in range_constexpr(_nk)
                            for _n in range_constexpr(NT)
                            if p_pack[_hl[0]][pk_list[_i]][_n] is not None
                        )
                        for _ in range_constexpr(_n_out * _hn):
                            rocdl.sched_mfma(len(_hl))
                            rocdl.sched_dsrd(1)

                    # The priority pair de-phases a SIMD's two waves so the sibling's exp chain drifts into this
                    # MFMA run instead of contending with it, and it bounds a scheduling region: dropping it
                    # merges GEMM2 into its neighbours and doubles the head-step's full LDS drains.
                    rocdl.s_setprio(1)
                    for dt in range_constexpr(DT):
                        if const_expr(dt == _mid_dt):
                            _rendezvous()
                        if const_expr(dt == 1 and pk_list[-1] == _pk_list[-1]):
                            _qdo_pf(3)
                        if const_expr(dt == QDO_TAIL_DT and pk_list[-1] == _pk_list[-1] and not apply_mask):
                            # Unmasked only: a masked trip's GEMM2 may sit inside a per-wave branch
                            # (MASK_SKIP), and the commit is a cooperative whole-tile write.
                            _qdo_tail_commit()
                        if const_expr(dt == G1_PF_AT and a_pf is not None):
                            a_pf()
                        _slot = dt % g2d
                        do_tr = do_ring[_slot]
                        q_tr = q_ring[_slot]
                        _rd_next = dt + g2d < DT
                        if const_expr(_rd_next):
                            do_tr_n = [
                                _read_tr(do_lds, dt + g2d, pk_list[i], _do_trb, _do_soff)
                                for i in range_constexpr(_nk)
                            ]

                        if const_expr(DV_PIN):
                            # NT>=3 pins the packs' liveness hard enough that the RA sinks the
                            # pack next to the MFMA that reads it as SrcB. Pinning the dV group
                            # live past its MFMAs blocks that sinking, which reduces spill even
                            # now that the scored pack makes the sink itself legal. Naming fewer
                            # than all four elements of each tuple saves v_accvgpr reads but
                            # measures neutral, so all four stay; the pin is dV-only (dK regresses).
                            def _dv_pin(dt=dt):
                                _keepalive_v4([_dvh[dt][nt] for nt in range_constexpr(NT)])
                        else:
                            _dv_pin = None

                        def _read_q_next(dt=dt):
                            return [
                                _read_tr(q_lds, dt + g2d, pk_list[i], _q_trb, _q_soff)
                                for i in range_constexpr(_nk)
                            ]

                        # The parked dS blocks (see G2_FILL) belong to the first d-tile: they
                        # must precede the dK group that reads their packs, and everything
                        # after this step is cover for their LDS writes.
                        _fill = _g2_fill_q if const_expr(dt == 0) else []

                        def _dt_mfma(dt=dt, do_tr=do_tr, q_tr=q_tr, _dv_pin=_dv_pin):
                            """This d-tile's two MFMA groups, for a caller that re-times them."""
                            _mfma_grp(dt, do_tr, dv_cur, p_pack, mfma_dv, _dv_pin)
                            _mfma_grp(dt, q_tr, dk_cur, ds_pack, mfma_dk)

                        if const_expr(tail_sink is not None and dt >= DT - (G2_HS if G2_HS > 0 else G2_HSX)):
                            if const_expr(_rd_next):
                                q_tr_n = _read_q_next()
                            tail_sink.append(_dt_mfma)
                        elif const_expr(G2_WEAVE and len(_fill) > 0):
                            if const_expr(_rd_next):
                                q_tr_n = _read_q_next()
                            _pk, _pw, _dw = pk_list[0], p_pack[_hl[0]], ds_pack[_hl[0]]
                            for nt in range_constexpr(NT):
                                if const_expr(nt):
                                    # Emission order alone does not survive: the scheduler pulls every dS block into one run
                                    # whatever order they are written in. Fencing the tiles off each other pins the split;
                                    # letting MFMA cross keeps the run free to close ranks.
                                    rocdl.sched_barrier(_SB_MFMA_ONLY)
                                if const_expr(_pw[_pk][nt] is not None):
                                    _dvh[dt][nt] = mfma_dv(do_tr[0], _pw[_pk][nt], _dvh[dt][nt])
                                _fill[nt]()
                                if const_expr(_dw[_pk][nt] is not None):
                                    _dkh[dt][nt] = mfma_dk(q_tr[0], _dw[_pk][nt], _dkh[dt][nt])
                            if const_expr(_dv_pin is not None):
                                _dv_pin()
                        else:
                            _mfma_grp(dt, do_tr, dv_cur, p_pack, mfma_dv, _dv_pin)
                            for _fb in _fill:
                                _fb()
                            if const_expr(_rd_next):
                                q_tr_n = _read_q_next()
                            _mfma_grp(dt, q_tr, dk_cur, ds_pack, mfma_dk)
                        del _fill[:]
                        if const_expr(G3_ST_G2):
                            # One handed-on dQ store per d-tile (see G3_ST_G2): it issues
                            # between this step's dK group and the next step's dV group.
                            _hs_flush(1)
                        if const_expr(_rd_next):
                            _rd_hints()
                            do_ring[_slot] = do_tr_n
                            q_ring[_slot] = q_tr_n
                    rocdl.s_setprio(0)

                _q_soff, _do_soff = 0, 0
                if const_expr(HOIST_PIN):
                    _slot_pin = const_expr(head_local % LDS_SLOTS)
                    if const_expr(QDO_RING):
                        # One pinned base for the whole ring: slot and dO ride the offset field.
                        _q_trb, _do_trb = _pins["q"][0], _pins["q"][0]
                        _q_soff = _slot_pin * LDS_TOTAL
                        _do_soff = _slot_pin * LDS_TOTAL + LDS_DO_BASE
                    else:
                        _q_trb, _do_trb = _pins["q"][_slot_pin], _pins["do"][_slot_pin]
                    if const_expr(half):
                        _q_trb = _q_trb + _hs * fx.Index(FQ_PAIR_HALF)
                        _do_trb = _do_trb + _hs * fx.Index(FQ_PAIR_HALF)
                else:
                    _q_trb = _tr_base(q_lds) if const_expr(TR_PIN) else None
                    _do_trb = _tr_base(do_lds) if const_expr(TR_PIN) else None
                _q_apin = _a_pin(q_lds) if const_expr(A_PIN) else None
                _do_apin = _a_pin(do_lds) if const_expr(A_PIN) else None

                def _gemm_dp(half, drop=None, a_pre=None, inits=None, fill=None):
                    return _gemm_qk(
                        do_lds,
                        v_b_packs[_H[0]],
                        inits={mt: _ld_rd(mt, 0) for mt in half} if const_expr(inits is None) else inits,
                        mts=half,
                        pin=_do_apin,
                        drop=drop,
                        a_pre=a_pre,
                        fill=fill,
                    )

                def _read_a_half(half):
                    """A q-half's Q and dO A fragments, read ahead of its GEMM1 (see G1_PF)."""
                    return (_read_a(q_lds, half, _q_apin), _read_a(do_lds, half, _do_apin))

                def _half_gemm1(half, cls, a_pre=None, i_pre=None):
                    """The MFMA-only front of a q-half: S = Q@K^T and, fused, dP = dO@V^T.

                    dP does not depend on P, so at D128 it is issued FIRST: its MFMA run then
                    covers the quarter-rate exp2 chain that GEMM1a's accumulators feed, instead
                    of trailing it. D128 is occ=1 (no sibling wave to hide the exps) and PMC puts
                    it at MFMA 51% / VALU 29%, so that overlap is worth having. The split D64
                    body runs at occ=2 and keeps the legacy order -> byte-identical. The FUSED
                    body is occ=2 as well but all 8 waves are barrier-locked into the same
                    head-step, so the siblings reach their exp chain together and cover nothing
                    for each other -- it takes the D128 order (arithmetic unchanged either way).
                    Pipelining the dS/pack block that follows against MFMA is a measured loss in
                    both directions: splitting dP per kv 16-tile so each tile's VALU trails the
                    next tile's MFMAs costs 4.0% (two accumulator chains cannot cover an MFMA's
                    result latency), and deferring a whole half's block into the next half's
                    GEMM1a costs 0.9% (its P/dP stay live across those 24 MFMAs).
                    """
                    if const_expr(EXP_IGLP):
                        # One call per q-half: the region's MFMA -> exp chain is per half, and
                        # two calls is where the register outcome lands right (see EXP_IGLP).
                        rocdl.iglp_opt(IGLP_EXP_INTERLEAVE)

                    def _drop(mt, nt):
                        return cls(mt, nt) == 2

                    _st = _gemm_qk(
                        q_lds,
                        k_b_packs[_H[0]],
                        inits={mt: _ld_rd(mt, 1) for mt in half} if const_expr(i_pre is None) else i_pre[0],
                        mts=half,
                        pin=_q_apin,
                        drop=_drop,
                        a_pre=None if const_expr(a_pre is None) else a_pre[0],
                    )
                    _dpt = _gemm_dp(
                        half,
                        _drop,
                        None if const_expr(a_pre is None) else a_pre[1],
                        None if const_expr(i_pre is None) else i_pre[1],
                    )
                    # Extending the GEMM2 s_setprio(1) pair over this run too (so a SIMD's two
                    # waves also de-phase across GEMM1) is 7/11 then 6/11 = noise, even though it
                    # halves the hazard nops (198 -> 102): the pair only pays where one wave has
                    # an MFMA run its sibling does not, which is GEMM2 and the carriers' GEMM3.
                    return _st, _dpt

                # Only the masked tiles consult it (see _mask_lanes), so an interior q block does
                # not pay for the chain.
                if const_expr(WIN_DIST and apply_mask):
                    _wdist = [
                        kv_row_i32_of(0, _h)
                        - _q_slot_i32(0)
                        - kg_off_i32
                        - causal_off_i32
                        + fx.Int32(window_left)
                        for _h in range_constexpr(KV_HALVES)
                    ]

                def _mask_lanes(mt, nt, t):
                    """Lanes of one GEMM1a accumulator element that must not contribute.

                    Head-invariant, so the compares hoist out of the unrolled GQA head loop and
                    only the resulting lane masks are carried through it.
                    """
                    if const_expr(WIN_DIST):
                        _off = fx.Int32(mt * M_TILE + t - nt * N_TILE)
                        _dd = _wdist[_H[0]] - _off
                        _mm = ArithValue(
                            arith.ori(
                                _raw(ArithValue(_dd > fx.Int32(window_left))),
                                _raw(ArithValue(_dd < fx.Int32(0))),
                            )
                        )
                        if const_expr(Q_BOUND):
                            _qs = _q_slot_i32(mt) + kg_off_i32 + fx.Int32(t)
                            _mm = ArithValue(arith.ori(_raw(_mm), _raw(ArithValue(_qs >= seq_len_q_i32))))
                        return _mm
                    q_slot = _q_slot_i32(mt) + kg_off_i32 + fx.Int32(t)
                    _up = ArithValue(kv_row_i32_of(nt, _H[0]) > q_slot + causal_off_i32)
                    if const_expr(window_left < 0):
                        return _up
                    _lo = ArithValue(
                        kv_row_i32_of(nt, _H[0]) < q_slot + causal_off_i32 - fx.Int32(window_left)
                    )
                    _mm = ArithValue(arith.ori(_raw(_up), _raw(_lo)))
                    if const_expr(Q_BOUND):
                        _mm = ArithValue(arith.ori(_raw(_mm), _raw(ArithValue(q_slot >= seq_len_q_i32))))
                    return _mm

                def _exp_fill(s_tiles, half):
                    """One exp2 thunk per P element of a q-half (for _gemm_qk's fill)."""
                    _P = [[None] * NT for _ in range_constexpr(MT)]
                    _th = []
                    for mt in half:
                        for nt in range_constexpr(NT):
                            _P[mt][nt] = [None] * 4
                            for t in range_constexpr(4):

                                def _e(mt=mt, nt=nt, t=t):
                                    _P[mt][nt][t] = _vexp_intrin(fx.Float32(Vec(s_tiles[mt][nt])[t]))

                                _th.append(_e)
                    return _P, _th

                def _half_soft(
                    pks, half, s_tiles, dp_tiles, cls, prime=True, P_pre=None, defer=None, pp_done=False
                ):
                    """softmax -> dS -> bf16 pack (-> dS publish) for one q-half.

                    Returns the GEMM2 transpose-read ring this half primed, or None; under
                    G2_KVFUSE only the last kv half primes it, since both read the same tiles.
                    """
                    ma, mb = half
                    _h0 = const_expr(_H[0])
                    _pw, _dw = p_pack[_h0], ds_pack[_h0]
                    P = [[None] * NT for _ in range_constexpr(MT)] if const_expr(P_pre is None) else P_pre
                    for mt in [] if P_pre is not None else half:
                        for nt in range_constexpr(NT):
                            if const_expr(cls(mt, nt) == 2):
                                continue  # P == 0: no exp2, no dS, no pack (see MASK_ALIGN)
                            s_v = Vec(s_tiles[mt][nt])
                            if const_expr(cls(mt, nt) == 1):
                                P[mt][nt] = [
                                    _vexp_intrin(_mask_lanes(mt, nt, t).select(c_neg_inf, fx.Float32(s_v[t])))
                                    for t in range_constexpr(4)
                                ]
                            else:
                                P[mt][nt] = [_vexp_intrin(fx.Float32(s_v[t])) for t in range_constexpr(4)]

                    # Hoist the first g2d dt's GEMM2 transpose-reads into the LAST half's
                    # dS/pack shadow: the ds_read_tr16 LDS latency overlaps that VALU block
                    # instead of exposing at GEMM2's first MFMA. dV reads dO_tr, dK reads Q_tr.
                    _pk_seg = [pks] if const_expr(G2_HALF) else list(_pk_list)
                    _rings = None
                    if const_expr(prime and (G2_HALF or pks == _pk_list[-1])):
                        _rings = (
                            [
                                [_read_tr(do_lds, _d, _p, _do_trb, _do_soff) for _p in _pk_seg]
                                for _d in range_constexpr(g2d)
                            ],
                            [
                                [_read_tr(q_lds, _d, _p, _q_trb, _q_soff) for _p in _pk_seg]
                                for _d in range_constexpr(g2d)
                            ],
                        )

                    for nt in range_constexpr(NT):
                        if const_expr(P[ma][nt] is None and P[mb][nt] is None):
                            # GEMM3 contracts the WHOLE band: a skipped zero pack still publishes zeros.
                            _pw[pks][nt] = None
                            _dw[pks][nt] = None
                            _scale, _ds = None, None
                        else:
                            _z4 = [c_zero_f for _ in range_constexpr(4)]

                            def _scale(nt=nt, _z4=_z4):
                                """dS = P * dP for kv tile nt."""
                                return [
                                    [
                                        _fmul(P[mt][nt][t], Vec(dp_tiles[mt][nt])[t])
                                        for t in range_constexpr(4)
                                    ]
                                    if const_expr(P[mt][nt] is not None)
                                    else _z4
                                    for mt in half
                                ]

                            # Woven, the product issues next to the pack that consumes it, one
                            # kv tile at a time (see G2_WEAVE); left here the allocator sinks it
                            # to the same place on its own, but as one undivided block.
                            if const_expr(defer is not None):
                                _dst = [None, None]

                                def _t_pp(nt=nt, _z4=_z4):
                                    _pw[pks][nt] = bf16_trunc_pack_v8(
                                        (P[ma][nt] if const_expr(P[ma][nt] is not None) else _z4)
                                        + (P[mb][nt] if const_expr(P[mb][nt] is not None) else _z4)
                                    )

                                def _t_m(i, nt=nt, _dst=_dst):
                                    _mt = half[i]
                                    _dst[i] = [
                                        _fmul(P[_mt][nt][t], Vec(dp_tiles[_mt][nt])[t])
                                        for t in range_constexpr(4)
                                    ]

                                _ds = _dst
                                defer.append(lambda _t=_t_m: _t(0))
                                defer.append(lambda _t=_t_m: _t(1))
                                defer.append(_t_pp)
                            elif const_expr(pp_done):
                                _ds = None if const_expr(G2_WEAVE) else _scale()
                            else:
                                _ds = None if const_expr(G2_WEAVE) else _scale()
                                _pw[pks][nt] = bf16_trunc_pack_v8(
                                    (P[ma][nt] if const_expr(P[ma][nt] is not None) else _z4)
                                    + (P[mb][nt] if const_expr(P[mb][nt] is not None) else _z4)
                                )

                        def _publish(nt=nt, _scale=_scale, _ds=_ds):
                            """Scale, pack and publish kv tile nt's dS as [kv][qp] for GEMM3.

                            The v8 pack is q = {ma,mb}*16 + kg*4 + t of ONE kv row, which the qp
                            permutation lays out as ONE 8-wide run -> a single ds_write_b128 (see
                            _g3s_wbase). The run index is bit 5 of the column, hence pks*32.
                            """
                            if const_expr(_scale is None):
                                _dsv = Vec.from_elements(
                                    [fx.Int32(0) for _ in range_constexpr(4)], fx.Int32
                                ).bitcast(elem_dtype)
                            else:
                                if const_expr(_ds is None):
                                    _ds = _scale()
                                _dw[pks][nt] = bf16_trunc_pack_v8(_ds[0] + _ds[1])
                                _dsv = _dw[pks][nt]
                            _g3wo = (
                                nt * N_TILE * BLOCK_Q
                                + _g3slot(head_local) * G3S_GRP_ELEMS
                                + _h0 * G3S_SLOT_ELEMS
                            )
                            if const_expr(FQ_PAIR and _hs is not None):
                                _qx = _hs * fx.Index(2 * M_TILE)
                                _ds_write_vec(_g3wb ^ _qx, _g3wo, _dsv)
                                _ds_write_vec(
                                    (_g3wb ^ _qx) ^ fx.Index(2 * M_TILE),
                                    _g3wo,
                                    Vec.from_elements(
                                        [fx.Int32(0) for _ in range_constexpr(4)], fx.Int32
                                    ).bitcast(elem_dtype),
                                )
                            else:
                                _ds_write_vec(_g3wb ^ fx.Index(pks * 2 * M_TILE), _g3wo, _dsv)

                        # G2_FILL parks the dS block for GEMM2 to emit under its MFMA run;
                        # without it it stays in the bare window that precedes GEMM2.
                        if const_expr(defer is not None):
                            defer.append(_publish)
                        elif const_expr(G2_FILL):
                            _g2_fill_q.append(_publish)
                        else:
                            _publish()

                    return _rings

                # GEMM2 per q-half, consuming a half's packs as soon as they exist. The
                # per-accumulator half order stays pks-ascending -> bit-identical, and the read
                # and MFMA counts are untouched. Two things move: the packs die a half earlier,
                # relieving the next half's GEMM1 register peak, and a half's GEMM2 MFMAs land
                # next to the NEXT half's GEMM1a and exp chain, filling what the ISA otherwise
                # shows as a bare VALU window. Flushing GEMM2 later still -- once that next
                # half's MFMA pipe is already full -- loses outright, so it is adjacency plus
                # the register relief that pays here, not interleaving for its own sake.
                def _pks_chain(pf=True, g3_split=False, hooks=False, mcls=None, tail=None):
                    cls = mcls
                    if const_expr(cls is None):

                        def cls(mt, nt):
                            return 1 if const_expr(apply_mask) else 0

                    _rings = None
                    _apf = [None]  # the next half's A fragments, read under this half's GEMM2
                    for pks in _pk_list:
                        half = [2 * pks, 2 * pks + 1]
                        _at = 3 * pks
                        # Half pks-1's dQ pass, emitted one q-half after its dS was published:
                        # its 16 MFMAs are the only independent matrix work available to the
                        # last half's softmax tail. AT=0 puts it ahead of this half's GEMM1,
                        # AT=1 between GEMM1 and the softmax it is meant to cover.
                        if const_expr(g3_split and pks > 0 and G3_SPL_AT == 0):
                            _gemm3(q_start, head_local, 0, qsel=pks - 1, depth=G3D_E)
                        _st, _dpt = _half_gemm1(half, cls, _apf[0])
                        _apf[0] = None
                        if const_expr(g3_split and pks > 0 and G3_SPL_AT == 1):
                            _gemm3(q_start, head_local, 0, qsel=pks - 1, depth=G3D_E)
                        if const_expr(hooks):
                            _hs_hook(_at + 1)
                        _rings = _half_soft(pks, half, _st, _dpt, cls)
                        if const_expr(hooks):
                            _hs_hook(_at + 2)
                        if const_expr(g3_split and pks < PV_K_STEPS - 1):
                            rocdl.s_waitcnt(WAIT_LGKM)
                            gpu.barrier()  # RAW: this half's dS columns feed every wave
                        if const_expr(G2_HALF):
                            _last = const_expr(pks == _pk_list[-1])
                            if const_expr(_last and pf):
                                _qdo_pf(2)

                            def _a_pf(n0=2 * pks + 2):
                                _apf[0] = _read_a_half([n0, n0 + 1])

                            _gemm2(
                                [pks],
                                _rings[0],
                                _rings[1],
                                const_expr(PF_RING and mid_pf is not None and _last),
                                a_pf=_a_pf if const_expr(G1_PF > 0 and not _last) else None,
                                tail_sink=tail if const_expr(G2_HS > 0 and _last) else None,
                            )
                            if const_expr(hooks):
                                _hs_hook(_at + 3)

                    if const_expr(not G2_HALF):
                        if const_expr(pf):
                            _qdo_pf(2)
                        _gemm2(
                            list(_pk_list),
                            _rings[0],
                            _rings[1],
                            const_expr(PF_RING and mid_pf is not None),
                        )

                def _kvf_chain():
                    """The same chain with the kv halves' GEMM2 emitted as one (see G2_KVFUSE).

                    Every half runs its own GEMM1 and softmax, then one d-tile loop contracts
                    the shared Q/dO fragments against both halves' packs. Unmasked blocks only.
                    """

                    def cls(mt, nt):
                        return 0

                    _hl = list(range_constexpr(KV_HALVES))
                    _rings = None
                    for pks in _pk_list:
                        half = [2 * pks, 2 * pks + 1]
                        _at = 3 * pks
                        if const_expr(G1_DOSH):
                            # Both halves' S GEMMs off one Q fragment set, then both halves' dP
                            # GEMMs off one dO fragment set: the dO A-fragments are read once per
                            # q-half instead of once per kv half. Each accumulator's MFMA chain
                            # is unchanged, so S/dP (and everything downstream) stay bitwise.
                            def _nodrop(mt, nt):
                                return False

                            if const_expr(EXP_IGLP and not G1_PIN):
                                rocdl.iglp_opt(IGLP_EXP_INTERLEAVE)
                            _qa = _read_a(q_lds, half, _q_apin)
                            _da = _read_a(do_lds, half, _do_apin) if const_expr(G1_DOSH_EA) else None
                            _lsei = {mt: _ld_rd(mt, 1) for mt in half} if const_expr(G1_DOSH_LI) else None
                            _sts = []
                            _ppre = [None for _ in _hl]
                            for _h in _hl:
                                _H[0] = _h
                                _fl = None
                                if const_expr(G1_PIN and _h == 1 and G1_DOSH_IL):
                                    _ppre[0], _fl = _exp_fill(_sts[0], half)
                                _sts.append(
                                    _gemm_qk(
                                        q_lds,
                                        k_b_packs[_h],
                                        inits=_lsei
                                        if const_expr(G1_DOSH_LI)
                                        else {mt: _ld_rd(mt, 1) for mt in half},
                                        mts=half,
                                        pin=_q_apin,
                                        drop=_nodrop,
                                        a_pre=_qa,
                                        fill=_fl,
                                    )
                                )
                            if const_expr(G1_DOSH_SB):
                                rocdl.sched_barrier(0)
                            if const_expr(EXP_IGLP and G1_DOSH_IG2 and not G1_PIN):
                                rocdl.iglp_opt(IGLP_EXP_INTERLEAVE)
                            if const_expr(not G1_DOSH_EA):
                                _da = _read_a(do_lds, half, _do_apin)
                            _dli = {mt: _ld_rd(mt, 0) for mt in half} if const_expr(G1_DOSH_DI) else None
                            if const_expr(G1_DOSH_IL):
                                _dfr = None
                                for _h in _hl:
                                    _H[0] = _h
                                    _fl = None
                                    if const_expr(G1_PIN and _h == 0 and len(_hl) > 1):
                                        _ppre[1], _fl = _exp_fill(_sts[1], half)
                                    if const_expr(_dfr is not None):
                                        _fl = []
                                        _ppk = []
                                        if const_expr(G1_PIN & 16):
                                            for _nt in range_constexpr(NT):

                                                def _t_p1(_nt=_nt, _hh=_h):
                                                    p_pack[_hh][pks][_nt] = bf16_trunc_pack_v8(
                                                        _ppre[_hh][half[0]][_nt] + _ppre[_hh][half[1]][_nt]
                                                    )

                                                _ppk.append(_t_p1)
                                        _pads = len(half) * NT * K_STEPS_QK - len(_dfr) - len(_ppk)
                                        for _x in _dfr + _ppk:
                                            _fl.append(_x)
                                            if const_expr((G1_PIN & 8) and _pads > 0):
                                                _fl.append(None)
                                                _pads -= 1
                                    _dp = _gemm_dp(half, _nodrop, _da, _dli, fill=_fl)
                                    if const_expr(_dfr is not None):
                                        assert len(_fl) == 0
                                        _hs_hook(_at + 1)
                                    _dfr_h = None
                                    if const_expr((G1_PIN & 4) and _h == 0 and len(_hl) > 1):
                                        _dfr_h = []
                                    _r = _half_soft(
                                        pks,
                                        half,
                                        _sts[_h],
                                        _dp,
                                        cls,
                                        prime=const_expr(_h == _hl[-1]),
                                        P_pre=_ppre[_h],
                                        defer=_dfr_h,
                                        pp_done=const_expr(
                                            bool(G1_PIN & 16) and _h == 1 and _dfr is not None
                                        ),
                                    )
                                    _dfr = _dfr_h
                                    if const_expr(_r is not None):
                                        _rings = _r
                                    if const_expr(_dfr is None):
                                        _hs_hook(_at + 1 + _h)
                            _dps = []
                            for _h in [] if G1_DOSH_IL else _hl:
                                _H[0] = _h
                                _dps.append(_gemm_dp(half, _nodrop, _da))
                            for _h in [] if G1_DOSH_IL else _hl:
                                _H[0] = _h
                                _r = _half_soft(
                                    pks, half, _sts[_h], _dps[_h], cls, prime=const_expr(_h == _hl[-1])
                                )
                                if const_expr(_r is not None):
                                    _rings = _r
                                _hs_hook(_at + 1 + _h)
                        _apre = (
                            (_read_a(q_lds, half, _q_apin), None)
                            if const_expr(G1_KVFUSE and not G1_DOSH)
                            else None
                        )
                        _ipre = (
                            ({mt: _ld_rd(mt, 1) for mt in half}, {mt: _ld_rd(mt, 0) for mt in half})
                            if const_expr(G1_IPRE)
                            else None
                        )
                        for _h in [] if G1_DOSH else _hl:
                            if const_expr(_h):
                                rocdl.sched_barrier(0)
                            _H[0] = _h
                            _st, _dpt = _half_gemm1(half, cls, _apre, _ipre)
                            if const_expr(_h == 0):
                                _hs_hook(_at + 1)
                            _r = _half_soft(pks, half, _st, _dpt, cls, prime=const_expr(_h == _hl[-1]))
                            if const_expr(_r is not None):
                                _rings = _r
                            if const_expr(_h == 0):
                                _hs_hook(_at + 2)
                        if const_expr(pks == _pk_list[-1]):
                            _qdo_pf(2)
                        _hsx = (
                            g2_io
                            if const_expr(
                                G2_HSX > 0 and g2_io is not None and head_local + 1 < GQA_GROUP_SIZE
                            )
                            else None
                        )
                        _gemm2([pks], _rings[0], _rings[1], False, hs=_hl, tail_sink=_hsx)
                        if const_expr(_hsx is not None):
                            # The handed-on d-tile's operands were read from this head's Q/dO slot; retire
                            # them before the next head-step's WAR barrier lets that slot be overwritten.
                            rocdl.s_waitcnt(WAIT_LGKM)
                        _hs_hook(_at + 3)

                def _split_chain():
                    """One chain per kv half, each with its own GEMM2 (the default)."""
                    for _h in range_constexpr(KV_HALVES):
                        if const_expr(_h):
                            rocdl.sched_barrier(0)
                        _H[0] = _h
                        _last_pass = const_expr(_h == KV_HALVES - 1)
                        if const_expr(MASK_SKIP and apply_mask):
                            _hs_drain()
                            if const_expr(_last_pass):
                                _qdo_pf(2)

                            _base = [_flat_accs()]

                            def _live():
                                _pks_chain(pf=False)
                                return _flat_accs()

                            def _arm(mcls, _base=_base):
                                """One wave class's chain, accumulating onto the class before it."""

                                def _run():
                                    _set_accs(_base[0])
                                    _pks_chain(pf=False, mcls=mcls)
                                    return _flat_accs()

                                return _run

                            def _keep(_base=_base):
                                return _base[0]

                            def _dead():
                                _z = Vec.from_elements(
                                    [fx.Int32(0) for _ in range_constexpr(4)], fx.Int32
                                ).bitcast(elem_dtype)
                                for nt in range_constexpr(NT):
                                    _zo = (
                                        nt * N_TILE * BLOCK_Q
                                        + _g3slot(head_local) * G3S_GRP_ELEMS
                                        + _H[0] * G3S_SLOT_ELEMS
                                    )
                                    for pks in range_constexpr(PV_K_STEPS):
                                        _ds_write_vec(_g3wb ^ fx.Index(pks * 2 * M_TILE), _zo, _z)

                            if const_expr(BAND_LIFT):
                                # q_start >= _kv_first_q >= _kv_lift, so this stays non-negative.
                                _q_first = q_start - _kv_lift
                            else:
                                _q_first = q_start + causal_offset
                            _q_last = _q_first + fx.Index(BLOCK_Q - 1)
                            _kvw = kv_row_wave if const_expr(_h == 0) else kv_row_wave + fx.Index(_h * BKV_H)
                            _cond = ArithValue(_kvw <= _q_last)
                            if const_expr(MASK_ALIGN):
                                _bcond = ArithValue(_kvw + fx.Index(ROWS_PER_WAVE_KV - 1) <= _q_first)
                                _base[0] = _if_wave(_bcond, _base[0], _arm(_mc_clear), _keep)
                                _dcond = ArithValue(_kvw == _q_first)
                                _base[0] = _if_wave(_dcond, _base[0], _arm(_mc_diag), _keep)
                                _set_accs(_if_wave(_cond, _base[0], _keep, _dead))
                            else:
                                _set_accs(_if_wave(_cond, _base[0], _live, _dead))
                        else:
                            _pks_chain(
                                pf=const_expr(_last_pass),
                                g3_split=const_expr(G3_SPLIT),
                                hooks=const_expr(_h == 0),
                                tail=_g2_hs_q,
                            )

                if const_expr(G2_KVFUSE and not apply_mask):
                    _kvf_chain()
                else:
                    _split_chain()
                _hs_drain()
                _qdo_tail_commit()
                if const_expr(not G3_DEFER):
                    # Undeferred: dS is read in the head-step that wrote it, so this head-step
                    # pays its own RAW fence. gpu.barrier() alone is not a fence -- retire the
                    # ds_writes first with lgkmcnt only (a full drain would also wait on the
                    # previous head-step's dQ partial stores, which nothing here reads).
                    # Emitting GEMM3 here rather than before GEMM2 keeps its transpose-reads'
                    # live ranges off GEMM2's, which loses on a full register file.
                    if const_expr(QDO_TAIL and head_local + 1 < GQA_GROUP_SIZE and _qdo_next[0] is not None):
                        # Head h+1's tile rides this fence. Its ring slot was last read by
                        # head h-1, whose reads all precede the previous head-step's barrier.
                        _qdo_commit(_qdo_next[0], fx.Index(((head_local + 1) % LDS_SLOTS) * LDS_TOTAL))
                        _qdo_next[0] = None
                    rocdl.s_waitcnt(WAIT_LGKM)
                    gpu.barrier()  # RAW: every wave's dS rows feed every wave's GEMM3
                    _gemm3(
                        q_start,
                        head_local,
                        const_expr(_g3slot(head_local)),
                        qsel=const_expr(
                            PV_K_STEPS - 1 if (G3_SPLIT and not (MASK_SKIP and apply_mask)) else None
                        ),
                        poff=poff,
                        # The last head-step of a q-block has no successor to hand them to.
                        st_sink=(
                            st_io
                            if const_expr(G3_ST_HS and st_io is not None and head_local + 1 < GQA_GROUP_SIZE)
                            else None
                        ),
                        pre=_g2_hs_q if const_expr(G2_HS > 0) else None,
                    )
                    assert not _g2_hs_q, "a handed-on GEMM2 d-tile was never emitted"
                return dv_cur, dk_cur, (_qdo_next if const_expr(Q_PREF) else [qdo, None])

            def _q_body(q_start, inner, apply_mask, poff=None, half=False, hsel=None, nq=None):
                # inner (loop-carried) = [dv accs][dk accs] (+ [prev q under G3_QCARRY])
                # (+ [Q/dO][-delta, lse] under PF_QB).
                _dk_base = H_ACCS
                dv_cur = [
                    [
                        [inner[(h * DT + dt) * NT + nt] for nt in range_constexpr(NT)]
                        for dt in range_constexpr(DT)
                    ]
                    for h in range_constexpr(KV_HALVES)
                ]
                dk_cur = [
                    [
                        [inner[_dk_base + (h * DT + dt) * NT + nt] for nt in range_constexpr(NT)]
                        for dt in range_constexpr(DT)
                    ]
                    for h in range_constexpr(KV_HALVES)
                ]
                # Head-invariant DMA offsets: computed once per q-block, reused by all heads.
                _bases = _dma_bases(q_start, poff) if const_expr(ENABLE_DMA and not Q_PREF) else None
                _ldv = None
                _g3_prev = inner[2 * H_ACCS] if const_expr(G3_QCARRY) else None
                if const_expr(PF_QB):
                    _pfb = 2 * H_ACCS + (1 if G3_QCARRY else 0)
                    _nqd = 0 if const_expr(QDO_DMA) else 2 * NUM_DMA_Q
                    _qdo = list(inner[_pfb : _pfb + _nqd])
                    _ldv = list(inner[_pfb + _nqd :])
                else:
                    _qdo = _qdo_issue(q_start, 0, poff) if const_expr(Q_PREF) else None
                if const_expr(PF_RING):
                    # Prime the whole ring up front; every later refill rides a rendezvous
                    # parked inside a GEMM2 run (see _head_step_lds).
                    _ldv = _stage_ld_issue(q_start)
                    gpu.barrier()  # WAR: the previous q-block read these slots and the lse staging
                    for _sh in range_constexpr(LDS_SLOTS):
                        _dma_head(_sh, _bases)
                    _stage_ld_commit(_ldv)
                    rocdl.s_waitcnt(0)
                    gpu.barrier()
                # dQ stores a head-step hands to the next one (see G3_ST_HS); the last head-step
                # of the q-block has no successor to hand them to and emits its own.
                _st_carry = []
                _g2_carry = []  # GEMM2 d-tiles handed to the next head-step's GEMM3 (see G2_HSX)
                for head_local in range_constexpr(GQA_GROUP_SIZE):
                    # Only the leader of each DMA_GRP-sized head group stages tiles; the rest
                    # consume slots this group already published.
                    _sh = None
                    if const_expr(head_local % DMA_GRP == 0 and not PF_RING):
                        _sh = list(range_constexpr(head_local, head_local + DMA_GRP))
                    _mid = None
                    if const_expr(PF_RING and head_local % DMA_GRP == DMA_GRP - 1):
                        # The last head of a group carries the rendezvous: it publishes the
                        # NEXT group (already in flight) and refills the slots the group before
                        # this one vacated, which is one full group of slack on each edge.
                        _first = head_local + 1 + (LDS_SLOTS - DMA_GRP)
                        if const_expr(head_local + 1 < GQA_GROUP_SIZE):
                            # The tail groups have nothing left to refill, but their barrier is
                            # still what publishes the previous group's tiles (empty mid_pf).
                            _mid = list(
                                range_constexpr(
                                    min(_first, GQA_GROUP_SIZE), min(_first + DMA_GRP, GQA_GROUP_SIZE)
                                )
                            )
                    dv_cur, dk_cur, _pf = _head_step_lds(
                        q_start,
                        apply_mask,
                        head_local,
                        dv_cur,
                        dk_cur,
                        bases=_bases,
                        stage_heads=_sh,
                        mid_pf=_mid,
                        qdo=_qdo,
                        ldv=_ldv,
                        poff=poff,
                        half=half,
                        hsel=hsel,
                        nq=nq,
                        st_io=_st_carry,
                        g2_io=_g2_carry,
                        g3_prev=_g3_prev,
                    )
                    _qdo = _pf[0]
                    if const_expr(_pf[1] is not None):
                        _ldv = _pf[1]
                assert not _g2_carry, "a handed-on GEMM2 d-tile was never emitted"
                if const_expr(G3_DEFER and not G3_QCARRY):
                    # The last head has no successor head-step to ride, so it pays the only
                    # explicit dS fence left in the kernel: one per q-block instead of one per
                    # head-step. gpu.barrier() alone is not a fence -- retire the ds_writes.
                    rocdl.s_waitcnt(WAIT_LGKM)
                    gpu.barrier()  # RAW: every wave's dS rows feed every wave's GEMM3
                    _gemm3(q_start, GQA_GROUP_SIZE - 1, _g3slot(GQA_GROUP_SIZE - 1))
                out = [
                    dv_cur[h][dt][nt]
                    for h in range_constexpr(KV_HALVES)
                    for dt in range_constexpr(DT)
                    for nt in range_constexpr(NT)
                ]
                out += [
                    dk_cur[h][dt][nt]
                    for h in range_constexpr(KV_HALVES)
                    for dt in range_constexpr(DT)
                    for nt in range_constexpr(NT)
                ]
                if const_expr(G3_QCARRY):
                    out += [q_start]
                if const_expr(PF_QB):
                    out += list(_qdo) + list(_ldv)
                return out

            # The q loop walks UP from the band's own first query, which staggers band b by
            # 4b q-blocks and causes repeated cross-band re-reads of the same Q/dO tiles.
            # Walking DOWN instead (every band's range ends at seq_len, so descending puts
            # concurrent work-groups on the same q-block) does cut DRAM traffic, but loses on
            # the wall: the added cross-work-group sharing is itself a contention hotspot. Not
            # worth re-walking for bytes alone -- this kernel is nowhere near DRAM-bandwidth
            # bound; only revisit for latency, and then the access phase must be spread first
            # (e.g. rotate the GQA head order by band) to avoid a same-cycle hotspot.
            _carry = dv_accs + dk_accs
            if const_expr(G3_QCARRY):
                # Priming trip: one q row past the sequence end, so the dQ atomics of the
                # not-yet-written dS slot every first head-step reads all clip on num_records.
                _carry = _carry + [seq_len_q_v]
            if const_expr(PF_QB):
                # Prologue fetch for the first q-block; every later one is issued a head-step
                # early inside the body. The masked loop hands its pending fetch to the
                # unmasked loop: _unmask_start is exactly the last masked q_start + _step (and
                # _q_loop_start itself when the masked loop is empty), so the carry stays valid.
                _pf0 = _q_loop_start
                if const_expr(QDESC and not _qasc):
                    _pf0 = fx.Index(
                        ArithValue(_q_loop_start < _masked_upper).select(_q_loop_start, _desc_q(fx.Index(0)))
                    )
                if const_expr(QDO_DMA):
                    assert 2 * H_ACCS > 32, "vmcnt(32) below relies on the dK/dV stores behind the DMA"
                    if const_expr(_bp > 0):
                        # The previous band's last trip DMA'd a dead tile into slot 0; it is older
                        # than that band's 2*H_ACCS dK/dV stores, so vmcnt(32) has retired it.
                        rocdl.s_waitcnt(0x8F70)
                    _qdo_dma_issue(_pf0, 0)
                    _carry = _carry + _stage_ld_issue(_pf0)
                else:
                    _carry = _carry + _qdo_issue(_pf0, 0) + _stage_ld_issue(_pf0)
            loop_results = _carry

            if const_expr(FQ_PAIR):
                _fp = fx.Index(FQ_PAIR_POFF)
                # A band's FAR half-tile and the next band's NEAR half-tile one trip later are the
                # same q rows, so phasing each band's paired walk by its own index puts the two on
                # that tile at once and the second read is an L2 hit (band-relative order only).
                _prot = kv_band_idx % fx.Index(FQ_PAIR_NX)
                for _t, inner in range(fx.Index(0), fx.Index(FQ_PAIR_NX), 1, init=_carry):
                    _tp = (_t + _prot) % fx.Index(FQ_PAIR_NX)
                    loop_results = yield _q_body(
                        _q_loop_start + _tp * fx.Index(FQ_HALF),
                        inner,
                        True,
                        poff=_fp,
                        half=True,
                        hsel=fx.Index(ArithValue(wave_id > _tp).select(fx.Index(1), fx.Index(0))),
                    )
                _fq0 = _q_loop_start + fx.Index((NUM_WAVES - 1) * FQ_HALF)
                for q_start, inner in range(
                    _fq0, _fq0 + fx.Index(FQ_PAIR_NF * BLOCK_Q), _step, init=loop_results
                ):
                    loop_results = yield _q_body(q_start, inner, True)
            elif const_expr(window_left >= 0):
                # Fused SWA: three regions per band, mirroring the full-causal masked/unmask split
                # but bounded by BOTH window edges -- upper-causal-masked | interior UNMASKED |
                # lower-window-masked. A q-block is masked only where the band straddles a window
                # boundary; the interior runs the fast apply_mask=False path. (Running every block
                # apply_mask=True -- the scalar per-element exp path -- was the 15x fused-SWA
                # regression: 85% of time sat in the dkdv body's masked path while full-causal ran
                # its bulk unmasked.) Coverage is byte-identical to a single [_q_loop_start,_qhi)
                # masked walk -- only interior blocks flip to unmasked -- so the reduce's g_lo/g
                # coupling (which q wrote which band) is unchanged.
                # _qhi = min(seq_len_q, _kv_end + W - off): last q whose window still reaches this
                # band's top key. A rectangular LOW band has _kv_end + W < off (window too far
                # below), so NO q attends it; clamp the unsigned underflow to 0 (empty loop).
                _qtop = _kv_end_c + fx.Index(window_left)
                _qhi = ArithValue(_qtop >= causal_offset).select(_qtop - causal_offset, fx.Index(0))
                _qhi = fx.Index(ArithValue(_qhi < seq_len_q_v).select(_qhi, seq_len_q_v))
                # Lower window edge: q needs the lower mask once the band's first key drops out of
                # its window -- kv_start < q + off - W  <=>  q > kv_start + W - off (= _lo_edge). A
                # q-block [qs,qs+step) is lower-safe iff qs+step-1 <= _lo_edge; num_safe counts the
                # lower-safe blocks from _q_loop_start (floor((_lo_span+1)/_step) folds the +step-1
                # rounding), and _lo_masked_start is the block where masking resumes. Same unsigned
                # underflow guard as _qhi: if _lo_edge < _q_loop_start no block is lower-safe.
                _lo_top = kv_start + fx.Index(window_left)
                _lo_edge = fx.Index(
                    ArithValue(_lo_top >= causal_offset).select(_lo_top - causal_offset, fx.Index(0))
                )
                _num_safe = fx.Index(
                    ArithValue(_lo_edge >= _q_loop_start).select(
                        (_lo_edge - _q_loop_start + fx.Index(1)) // fx.Index(_step), fx.Index(0)
                    )
                )
                _lo_masked_start = _q_loop_start + _num_safe * fx.Index(_step)
                # interior end = _lo_masked_start clamped into [_unmask_start, _qhi]: interior may
                # be empty (narrow W: the two masked edges meet) or full (wide W past seq end).
                _int_end = fx.Index(ArithValue(_lo_masked_start < _qhi).select(_lo_masked_start, _qhi))
                _int_end = fx.Index(ArithValue(_int_end > _unmask_start).select(_int_end, _unmask_start))
                for q_start, inner in range(_q_loop_start, _masked_upper, _step, init=_carry):
                    loop_results = yield _q_body(q_start, inner, True)
                for q_start, inner in range(_unmask_start, _int_end, _step, init=loop_results):
                    loop_results = yield _q_body(q_start, inner, False)
                for q_start, inner in range(_int_end, _qhi, _step, init=loop_results):
                    loop_results = yield _q_body(q_start, inner, True)
            elif const_expr(QDESC and not _qasc):
                for q_start, inner in range(_q_loop_start, _masked_upper, _step, init=_carry):
                    _m_nxt = q_start + fx.Index(_step)
                    loop_results = yield _q_body(
                        q_start,
                        inner,
                        True,
                        nq=fx.Index(ArithValue(_m_nxt < _masked_upper).select(_m_nxt, _desc_q(fx.Index(0)))),
                    )
                for q_start, inner in range(_unmask_start, seq_len_q_v, _step, init=loop_results):
                    _t = (q_start - _unmask_start) // fx.Index(_step)
                    loop_results = yield _q_body(_desc_q(_t), inner, False, nq=_desc_q(_t + fx.Index(1)))
            else:
                for q_start, inner in range(_q_loop_start, _masked_upper, _step, init=_carry):
                    loop_results = yield _q_body(q_start, inner, True)
                for q_start, inner in range(_unmask_start, seq_len_q_v, _step, init=loop_results):
                    loop_results = yield _q_body(q_start, inner, False)
            if const_expr(G3_QCARRY):
                # The last trip has no successor to ride, so the band pays the tail fence ONCE
                # instead of once per q-block -- which is the whole point of carrying it.
                rocdl.s_waitcnt(WAIT_LGKM)
                gpu.barrier()  # RAW: every wave's dS rows feed every wave's GEMM3
                _gemm3(
                    loop_results[2 * H_ACCS],
                    GQA_GROUP_SIZE - (2 if G3_PAIR else 1),
                    _g3slot(GQA_GROUP_SIZE - (2 if G3_PAIR else 1)),
                    head2=(GQA_GROUP_SIZE - 1, _g3slot(GQA_GROUP_SIZE - 1)) if const_expr(G3_PAIR) else None,
                )
            _dk_base = H_ACCS
            dv_accs = [loop_results[i] for i in range_constexpr(H_ACCS)]
            dk_accs = [loop_results[_dk_base + i] for i in range_constexpr(H_ACCS)]

            # ---- Store dV[kv,D], dK[kv,D]. The 16x16 C-layout gives each lane 4
            # CONTIGUOUS D values (D = dt*16 + kg*4 + t) at kv = nt*16 + lane16, so the
            # store is direct (no permlane32 transpose needed, unlike the 32x32 path). ----
            # Q came in prescaled by sm*log2e (see _prescale_q), so dK's fold is 1/log2e.
            dk_fold_v4 = Vec.from_elements([fx.Float32(1.0 / _LOG2E)], fx.Float32).broadcast_to(4)

            def _store(accs, rsrc, scale):
                for h in range_constexpr(KV_HALVES):
                    for dt in range_constexpr(DT):
                        for nt in range_constexpr(NT):
                            v = Vec(accs[(h * DT + dt) * NT + nt])
                            if const_expr(scale):
                                v = v * dk_fold_v4
                            lo = rocdl.cvt_pk_bf16_f32(v[0], v[1])
                            hi = rocdl.cvt_pk_bf16_f32(v[2], v[3])
                            o_pack = Vec.from_elements([fx.Int32(_raw(lo)), fx.Int32(_raw(hi))], fx.Int32)
                            d_col = fx.Index(dt * D_TILE) + kg * fx.Index(4)
                            g_idx = global_idx_kv(kv_row_of(nt, h), d_col)
                            buffer_ops.buffer_store(o_pack, rsrc, g_idx * fx.Index(2), offset_is_bytes=True)

            if const_expr(MFMA_TIE):
                # An inline-asm MFMA is invisible to GCNHazardRecognizer, so nothing else inserts these waits.
                rocdl.sched_barrier(0)
                rocdl.s_nop(15)
                rocdl.s_nop(15)
            _store(dv_accs, dv_rsrc, False)
            _store(dk_accs, dk_rsrc, True)
            if const_expr(QDO_DMA and _bp == (1 if BPAIR else 0)):
                # The last trip's dead slot-0 DMA must land before the work-group's LDS is freed.
                rocdl.s_waitcnt(0x8F70)

    @flyc.jit
    def launch_flash_attn_bwd_dkdv(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        DELTA: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        WSQ: fx.Tensor,
        batch_size: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_k: fx.Int32,
        total_kv: fx.Int32,
        stream: fx.Stream,
    ):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()

        _wpe_dkdv = waves_per_eu
        bs_idx = fx.Index(batch_size)
        sl_idx = fx.Index(seq_len_k)
        num_kv_tiles = (sl_idx + BLOCK_KV - 1) // BLOCK_KV
        grid_x = bs_idx * (num_kv_tiles // 2 if BPAIR else num_kv_tiles) * NUM_HEADS_KV * N_QSP

        passthrough_entries = (
            [
                ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(True)
            else []
        )
        if const_expr(agpr != 0):
            passthrough_entries = passthrough_entries + [
                ["amdgpu-agpr-alloc", f"{int(agpr)},{int(agpr)}"],
                ["amdgpu-mfma-vgpr-form", "false"],
            ]
        # amdgpu-mfma-vgpr-form on its own (agpr=0, i.e. the deployed 4-wave body) is inert:
        # forced true and forced false both emit BYTE-IDENTICAL ISA to the default, because
        # the accumulators are already past the 256 arch-VGPR line, so the 343 accvgpr moves
        # are the register file's shape, not this flag's choice.
        flash_attn_bwd_dkdv_kernel(
            Q,
            K,
            V,
            DO,
            LSE,
            DELTA,
            DK,
            DV,
            CuSeqQ,
            CuSeqKv,
            WSQ,
            seq_len_q,
            seq_len_k,
            total_kv,
            value_attrs={
                "rocdl.waves_per_eu": _wpe_dkdv,
                "rocdl.flat_work_group_size": f"{int(flat_work_group_size)},{int(flat_work_group_size)}",
                "llvm.passthrough": passthrough_entries,
            },
        ).launch(
            grid=(grid_x, 1, 1),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        # Backward is VALU/exp2-issue-bound with the MFMA pipe mostly idle; post-RA
        # misched hides the gradient-GEMM MFMAs in the exp2/reduce VALU shadow.
        # post-misched is load-bearing on the four-wave fused body: dropping it measures
        # 892.5 against 918.9, and every amdgpu-sched-strategy override is worse still
        # (max-memory-clause 863.0, max-ilp 888.4) -- the hand-placed sched_mfma/sched_dsrd
        # structure is what the default scheduler is being asked to preserve.
        "llvm_options": {"enable-post-misched": True, "lsr-drop-solution": True},
    }
    _compiled: dict = {}

    def _launch(*args, **kwargs):
        return _cached_launch(_compiled, launch_flash_attn_bwd_dkdv, _hints, args, kwargs)

    def _compile(*args):
        with CompilationContext.compile_hints(_hints):
            return flyc.compile(launch_flash_attn_bwd_dkdv, *args)

    _launch.compile = _compile
    return _launch


# ===========================================================================
# Host-side varlen backward orchestration (odo + dq + dkdv split-K reduce).
# Deterministic drop-in for the CK hd64 FMHA varlen backward; the build_* module
# factories above are called directly (same module).
# ===========================================================================


def _qsplit_for(Sq, window_left=-1, head_dim=64):
    # q_split fans the dK/dV KV-owner WGs across the CU grid; the optimum rises with
    # Sq before split-reduction overhead dominates. Re-swept once the fused path started
    # dispatching one batch at a time (fewer work-groups per dispatch, so list-scheduling
    # slack matters more): 4 still wins; wider only adds dk/dv slots for the slot reduce
    # to fold. It holds past 8192, which used to take a narrower 3 unmeasured: on the fused
    # D128 arm that costs several percent, since a split count that tiles the q blocks is
    # also what lets the pipeline cut them (see _qsp_cuttable).
    if window_left >= 0:
        # Sliding window: a band's whole q range is only BLOCK_KV+W rows, so splitting it
        # hands the SAME work to q_split times as many work-groups and multiplies the
        # dk/dv workspace. One slot avoids both the redundant prologues and the slot reduce.
        return 1
    if head_dim >= 128:
        return 2
    return 4


def _fuse_qsplit_for(max_sq, total_kv, num_kv_heads, block_kv, window_left, block_q=_BWD_BLOCK_Q):
    """q-loop splits for the FUSED ragged path (the split pair keeps _qsplit_for).

    A windowed band walks BLOCK_KV+W q rows whatever the sequence length is, so a ragged
    dispatch is only ``(kv tokens / BLOCK_KV) * Hkv`` work-groups wide -- one band per
    segment row of the packed kv axis -- where a dense shape gets a batch axis on top of
    that. Below the CU array that leaves at most one band per CU, so the wall is the
    LONGEST band's walk, and on ragged segments the longest is far above the mean (a band
    inside a short segment stops at its segment's end). Splitting the walk hands the same
    work to more work-groups, so that tail averages out instead of draining alone; it
    costs no extra MFMA, only one more staging of the band's K/V per split. So split only
    while the dispatch is narrower than the array: once it covers the array a split buys
    a round it has to pay for as well, and at the narrow bands (where a band's whole walk
    is a few q blocks) the extra stagings already outweigh the tail. That leaves a split
    on the table for a dispatch that covers the array at the WIDEST band, whose walk is
    long enough to survive being cut again. Kept to what the band's q blocks divide by,
    since a split's band-relative blocks have to be its absolute ones for the reduce to
    see one writer per slot.
    """
    if window_left < 0:
        return _qsplit_for(max_sq, window_left)
    q_split, bands = 1, max(1, total_kv // block_kv) * num_kv_heads
    while q_split * 2 <= block_kv // block_q and bands * q_split < _NUM_CU:
        q_split *= 2
    return q_split


def _assert_fusable(Hq, D):
    """Every shape that reaches this backward emits dQ from the KV-outer body.

    The dQ reduce tiles a work-group's chunk out of 2*Hq*D elements, which needs Hq*D to be
    a multiple of 128 -- D128 always is, D64 needs Hq >= 2. That is not a case to branch on:
    _gqa_group_ok screens it out, so every shape that reaches here satisfies it. Asserted
    rather than assumed because it is the whole reason the Q-outer dq kernel could be
    deleted -- if the backend ever admits a shape that fails it, this fires here instead of
    silently reducing a partial dQ.
    """
    assert (Hq * D) % 128 == 0, (
        f"the fused dQ reduce needs Hq*D % 128 == 0, got Hq={Hq} D={D}; _gqa_group_ok is "
        "supposed to refuse these shapes before the backend is chosen"
    )


def _fuse_blockkv_for(Skv, D=64, window_left=-1):
    """kv band for the fused path. The dQ split-K traffic is (Skv/BLOCK_KV)/2 * |dQ| in
    each direction, so unlike the split path -- where BLOCK_KV only trades grid width
    against per-tile cost -- the fused path pays for a narrow band in DRAM bytes and
    wants the widest band the register file takes.
    """
    # 256 only fits because the K/V B-operands live in LDS (see `_kv_lds_idx`): it
    # doubles the dK/dV accumulators, and the packs it displaces are exactly what pays
    # for them (with the packs still in registers this spilled catastrophically). 512
    # would halve the band count again, but its dK/dV accumulators alone exceed even the
    # four-wave body's whole register file, so the band stays 256.
    # Register cost is `dk+dv dwords = D*block_kv/(32*waves)`; D128's non-accumulator state caps it at 128.
    if window_left >= 0:
        # A window wants the widest FILLED band; round W down to a power of two, capped by LDS/wave count.
        cap = 128 if D == 128 else 256
        return min(cap, max(32, 1 << max(0, int(window_left).bit_length() - 1)))
    if Skv >= 4096:
        return 128 if D == 128 else 256
    # The band count is what the fused path pays for on a small shape -- the reduce's
    # (Skv/BLOCK_KV)/2*|dQ| of DRAM traffic is the whole reason it can lose to the split pair
    # there -- so take the widest band before the wider tile thins the grid past the win.
    # D64 reaches its 256 as soon as the sequence is longer than one 1024-row square; D128,
    # whose band is halved for its dK/dV accumulators, stays at 128 all the way down.
    if D == 128:
        return 128
    return 256 if Skv > 1024 else 128


# ---- a16: dQ as buffer_atomic_pk_add_bf16, no split-K workspace and no fold -----------
# Accumulating in place makes dQ NOT bitwise reproducible; it is affordable because the image
# layout puts an atomic's 64 lanes on a quarter of a plain store's cache lines.
_A16_BLOCK_Q = 32
# a16 only pays at a WIDE band, where a q row takes half as many atomic contributions.
_A16_BLOCK_KV = 256
_A16_Q_SPLIT = 2
# Batch chunks let the delta ride under a body it does not depend on -- a pure GRID
# restriction, never a change to the summands an output collects. Chunk count, the two END
# chunks' size and the queue's lead are ONE setting: all three trade the same exposure.
_A16_CHUNK_WGS = 512
# Work-groups a chunk must still hold to be worth splitting AGAIN (see _a16_bat_chunks).
_A16_SPLIT_WGS = 8 * _NUM_CU
_A16_MIN_BAT = 4
_A16_MAX_CHUNKS = 4
# Batches the FIRST and LAST chunk keep; the rest of their share moves to the middle chunks.
# 0 (or any value the batch-pair granule rejects) keeps every chunk the same size. See
# _a16_bat_plan.
_A16_END_BAT = 2
# Deltas the side queue keeps in front of the body that reads one. >= the chunk count enqueues
# every one of them before the first body.
_A16_ODO_AHEAD = 2
_A16_EVENTS: dict = {}


def _a16_bat_chunks(D, B, Skv, block_kv, Hkv, q_split):
    """How many batch sub-range launches the a16 body is dispatched in.
    D64 only; halve while the chunk still fills the machine."""
    if D != 64 or B < _A16_MIN_BAT:
        return 1
    per_bat, n = (Skv // block_kv) * Hkv * q_split, 1
    # Evenness is correctness: _a16_bat_plan hands out B // n, so a remainder would never run.
    while n < _A16_MAX_CHUNKS and B % (n * 2) == 0:
        # A further split halves what is still exposed -- chunk 0's delta -- while the grid
        # tail it adds to every body keeps its size, so one is only taken while the chunk it
        # would halve still covers several passes of the machine.
        if per_bat * (B // (n * 2)) < (_A16_CHUNK_WGS if n == 1 else _A16_SPLIT_WGS):
            break
        n *= 2
    return n


def _a16_bat_plan(D, B, Skv, block_kv, Hkv, q_split):
    """(bat_lo, n_bat) of every a16 launch triple (delta, body, fold), in dispatch order.

    The two ENDS of the plan are the exposed pieces: chunk 0's delta is due before any body has
    started and the last chunk's fold has no body left to ride, and each costs its chunk's share
    of a pass at the HBM floor. So both ends keep only _A16_END_BAT batches and hand the rest to
    the MIDDLE chunks, every one of which a neighbouring body covers. Which launch covers a batch
    does not change the summands of any output, whatever the sizes.
    """
    n = _a16_bat_chunks(D, B, Skv, block_kv, Hkv, q_split)
    per = B // n
    sizes = [per] * n
    # The fold tiles a work-group over a chunk's whole element run (see _slot_sub_plan), and
    # the batch pair is the granule every run of this family shares, so sizes move in twos.
    if n > 2 and 0 < _A16_END_BAT < per and (per - _A16_END_BAT) % 2 == 0:
        for end in (0, n - 1):
            sizes[end] = _A16_END_BAT
        for p in range((per - _A16_END_BAT) // 2 * 2):
            sizes[1 + p % (n - 2)] += 2
    assert sum(sizes) == B, "a16 batch plan must cover every batch"
    lo, plan = 0, []
    for size in sizes:
        plan.append((lo, size))
        lo += size
    return plan


def _a16_block_q(D):
    """BLOCK_Q on the a16 path. D128-only: the narrow tile is what lets the wide BLOCK_KV allocate
    spill-free with g3_defer; at D64 the accumulators are half the size and the wide band already
    builds at the default tile. The image layout itself is BLOCK_Q generic."""
    return _A16_BLOCK_Q if D == 128 else _BWD_BLOCK_Q


def _a16_qsplit(Hq, Hkv, D, B, Skv):
    """q_split on the a16 path; it tracks the GQA GROUP, the way QDESC_R does.
    A work-group holds one q block for GQA_GROUP_SIZE head-steps, so a wider group piles twice as
    many concurrent bands on one q block and wants the q axis cut twice as finely (see _get_bwd).
    The cut is read off the launch plan rather than assumed: it is taken only while the dispatch
    still holds fewer work-groups than a couple of passes of the machine. Past that bar it only
    doubles the dK/dV slot workspace and the fold that reads it back (see _a16_bat_chunks -- at
    D64 the two are one setting, and the cut only stops paying once the chunking is in)."""
    q = _A16_Q_SPLIT
    wgs = (Skv // _A16_BLOCK_KV) * Hkv * B
    # What the fill cut buys scales with the GQA group -- that is how many concurrent bands the
    # group piles on one q block -- while the dK/dV slot fold it is paid for in is priced off the
    # kv axis alone and so costs the same either way. A narrow group declines the widening.
    # D128 declines the cut once the grid already holds a work-group per CU: there the
    # wider fill bought nothing measurable against the doubled slot workspace and fold
    # (B1 S8192 Hq64/Hkv8: q_split 4 -> 2 took slotred 32.6 -> 20.0 us and the body ~1%).
    if D == 64 or (Hq // Hkv >= 8 and not (D == 128 and wgs >= _NUM_CU)):
        while q * 2 <= _A16_BLOCK_KV // _a16_block_q(D) and wgs * q < 2 * _A16_CHUNK_WGS:
            q *= 2
    return q


_A16_IMAGE: dict = {}


def _dq_a16_for(B, Sq, Skv, Hq, Hkv, D, window_left, sbhd, varlen):
    """Whether this shape takes the a16 dQ path.
    Restricted to the dense square full-causal SBHD case: the image's flat index is a pure bit
    permutation, so every axis has to be a power of two and the q tile has to divide Sq."""
    return (
        D in (64, 128)
        and sbhd
        and not varlen
        and window_left < 0
        and Sq == Skv
        and Skv % _A16_BLOCK_KV == 0
        and Sq % (_a16_block_q(D) * _a16_qsplit(Hq, Hkv, D, B, Skv)) == 0
        and (B * (Sq // 16) * Hq) % (_A16_BLOCK // 64 * (4 if D == 64 else 1)) == 0
    )


def _a16_image(B, Sq, Hq, D, device, dtype):
    """The band-less bf16 dQ image, exactly |dQ|; cached because it is otherwise reallocated per
    call. It must be zeroed per call since the atomics accumulate into it, and that zeroing rides
    the odo pass (see FILL_IMG) -- only the once-per-shape priming call issues one here."""
    key = (B, Sq, Hq, D, device, dtype)
    img = _A16_IMAGE.get(key)
    if img is None:
        _A16_IMAGE.clear()
        img = torch.empty(B * Sq * Hq * D, device=device, dtype=dtype)
        _A16_IMAGE[key] = img
    return img


def _unpermute_dq_a16(img, dq, B, Sq, Hq, D, scale, stream):
    key = (B, Sq, Hq, D, scale)
    launch = _DQA16_CACHE.get(key)
    if launch is None:
        if len(_DQA16_CACHE) >= 16:
            _DQA16_CACHE.clear()
        launch = build_flash_attn_bwd_dqa16_module(B, Sq, Hq, D, scale)
        _DQA16_CACHE[key] = launch
    launch(img, dq.reshape(-1), stream)


_BWD_CACHE: dict = {}
_DQRED_CACHE: dict = {}
_DQRED_CACHE_MAX = 256


def _cu_placeholder(device):
    """Unused cu_seqlens argument slot (read only under ``const_expr(varlen)``).
    Left uninitialised: no reader means the fill is pure cost, and it is a whole dispatch
    sitting in front of every backward."""
    return torch.empty(1, device=device, dtype=torch.int32)


def _dq_partial_ws(nb, B, Sq, hd, device, dtype, pad_bytes=0, ilv=1, carry=False, pair=False):
    """dQ split-K workspace [bands/ilv, B, Sq, Hq*D*ilv] for the fused KV-outer kernel.

    Returns (workspace, carry): ``carry`` is the fp32 running dQ sum the reduce hands from one
    band group to the next, or None when the whole band axis fits one workspace.

    ``ilv`` adjacent bands share a row and are interleaved at D granularity rather than
    getting a slab each; ``ilv=1`` is the plain [bands, B, Sq, Hq*D]. See _WSQ_BAND_ILV
    for why, and _wsq_ilv for what bounds it.

    Its D axis is PERMUTED, and both writer and reader must agree: within each aligned
    32-element run, element ``dperm`` holds real D index
    ``d = (dperm & ~31) | ((dperm & 24) >> 1) | ((dperm & 4) << 2) | (dperm & 3)``,
    i.e. bit 4 of D sits at bit 2 of the stored position. That is exactly the order the
    dQ^T MFMA C-layout hands a pair of D-tiles to a lane, so the fused kernel's partial
    store covers a full 64 B of a q row per instruction instead of 32 B (see the store in
    _gemm3_tiles), and the reduce below un-permutes on its own store side. Measured with
    TCP_TCC counters: this roughly halves TCP->TCC write requests at unchanged DRAM
    traffic (byte-identical reads/EA-writes), which shows up as a clock-leg gain on a
    kernel already close to the power cap rather than a per-cycle efficiency change.

    One slot per kv band, so a band's contribution to a q row is written by exactly one
    work-group (no atomics, bitwise-reproducible). Cached, since the full workspace is
    far too large to reallocate per call. The causal trim means only ~half of it is ever
    touched, and that read is bandwidth-bound, so it can only be made cheaper in BYTES,
    or hidden. Folding band pairs by letting one band ACCUMULATE INTO its partner's slot
    does not remove bytes: the accumulating band still has to read that slot, which only
    trades dqred reads for dkdv reads (net loss). Folding them by giving one work-group
    both bands does remove bytes, and is priced further down.

    WHAT THESE BYTES COST, measured by subtraction on the scored shape (D128, 6.78 ms):
    dropping the partial store alone takes the wall to 4.91 ms and dropping the reduce
    with it to 4.18 ms, while D64's own compute phase doubled is 4.25 ms. So the fused
    D128 body is ALREADY at D64's per-flop efficiency everywhere except this workspace --
    the whole remaining gap is these partials, and nothing else in the body is worth
    attacking until they shrink. Splitting the store cost further: writing the partials to
    a single aliased slab (wrong dQ, pricing only) recovers 0.60 ms, so ~1.06 ms of it is
    memory traffic (~0.12 ms/GB at 8.7 GB, well under the 0.161 ms/GB roofline price
    because it overlaps compute) and ~0.79 ms is GEMM3 plus store issue. Halving the
    partial count is therefore worth ~0.9 ms on the write side plus a MEASURED 0.34 ms on
    the read side (running the reduce over half as many bands), i.e. ~+18%.

    Folding the pair IN REGISTERS instead -- one work-group owning two adjacent bands and
    writing a q row's slot once -- does halve the slots and both request counts, but it is
    priced by the dK/dV accumulators, not by dQ, and either loop ordering needs them live
    twice over. The accumulator is BLOCK_KV*D*2/256 = 128 dwords at bkv=128 and is
    invariant to how the work is split across waves, q blocks or heads, so a pair costs a
    flat +128 dwords against the 52 this body has spare (460 of 512, with two 24-dword
    reduce waves in the rest). Nothing smaller than that buys the fold: q-outer needs both
    bands live across the q block, band-outer cannot share the dQ accumulator at all, and
    flushing the second band's dK/dV to LDS or to a slot per q block costs orders of
    magnitude more traffic than the partials it saves. Halving these request counts
    therefore needs a fold whose unit is NOT a second dK/dV accumulator set. The routes
    that survive that constraint all pay in RECOMPUTE -- e.g. one work-group owning the
    pair's dK and dQ while a sibling owns its dV, which duplicates only GEMM1 (+20% flops
    for -1.25 ms) -- so the next round's job is to price that recompute against the
    compute phase, not to re-attempt the register fold.

    Hiding it is what pays, and it is a REGISTER question, not a scheduling one. An
    eight-wave fused work-group fills its SIMDs solid, so no dqred wave can land beside
    it and a dependency-free two-stream arm barely overlaps at all. The four-wave
    geometry (see _fused_pipelined) leaves enough of the 512-dword pool free for the
    reduce's waves to co-reside per SIMD, and that overlap is where the real win is.

    So the fused body's register allocation is priced by what the SIBLING kernel needs,
    not by this kernel's own spill, and the budget is negotiable from BOTH sides: a body
    change that looks like a pure ISA improvement (fewer spills) can still lose if it
    pushes the allocation past the point where two reduce waves fit per SIMD, and a leaner
    reduce (fewer per-thread accumulators, see build_flash_attn_bwd_dqred_module) can buy
    back headroom the body spent elsewhere. Rule of thumb before spending a register on
    either kernel: check whether 512 - waves_per_simd(body)*alloc(body) still covers
    n*alloc(dqred) for the co-resident wave count you want -- dump both kernels' VGPR/AGPR
    counts first, since "spill == 0" alone no longer proves an arm has passed once two
    kernels share the pool. The permuted store above costs a modest AGPR
    increase on the fused body and still wins outright at the resulting allocation; buying
    a second reduce wave back after that is not worth it here since no available register
    donor is large enough to clear the threshold without a body-side regression.
    """
    assert nb % ilv == 0, "the band interleave must divide the band count"
    ng, ghd = nb // ilv, hd * ilv
    if pair:
        ng = ng // 2 + 1
    slab = B * Sq * ghd
    pad = pad_bytes // dtype.itemsize
    assert pad * dtype.itemsize == pad_bytes, "band padding must be a whole element count"
    # The band-group carry (fp32, one dQ image) is the tail of this same allocation: it
    # is the other half of the same workspace decision and has to be freed with it.
    tail = (B * Sq * hd * 4 // dtype.itemsize) if carry else 0
    if pad or tail:
        flat = torch.empty(ng * (slab + pad) + tail, device=device, dtype=dtype)
        ws = (
            flat[: ng * (slab + pad)].as_strided((ng, B, Sq, ghd), (slab + pad, Sq * ghd, ghd, 1)),
            flat[ng * (slab + pad) :].view(torch.float32) if tail else None,
        )
    else:
        ws = (torch.empty(ng, B, Sq, ghd, device=device, dtype=dtype), None)
    return ws


_SLOTRED_CACHE: dict = {}
# (block, uc, vec) the slot fold may be built with, in preference order (see _slotred_cfg).
_SLOTRED_CFGS = ((256, 1, 4), (256, 2, 8), (256, 1, 8), (128, 1, 4))


def _slotred_cfg(span, rows):
    """(block, uc, vec) for a fold of ``rows`` runs of ``span`` elements: the first shape
    that tiles the run and fills the machine, else the first that tiles at all. None when
    nothing tiles, which sends the caller to torch's strided sum.

    The narrow-vector shape leads: it is the faster of the two on this part AND the only
    one whose register count stays under the fused body's co-residency line, which is what
    lets a chunk's fold run under the next chunk's body instead of behind it."""
    fits = [c for c in _SLOTRED_CFGS if span % (c[0] * c[1] * c[2]) == 0]
    for cfg in fits:
        if rows * (span // (cfg[0] * cfg[1] * cfg[2])) >= _NUM_CU:
            return cfg
    return fits[0] if fits else None


def _slot_sub_plan(plan, rows, n_bat, hd):
    """Per-chunk ``sub`` for folding the dK/dV slots of ONE batch chunk at a time.

    The SBHD workspace is [q_split, Skv, B, Hkv*D], so the chunk at ``bat_lo`` owns a run of
    ``n_bat*hd`` elements in each of the ``rows`` kv rows -- strided, but the chunks
    together still partition the element axis exactly, so the chunked folds write what
    the single whole-tensor fold would. None when a run does not tile a work-group."""
    subs = [(rows, n_bat * hd, lo * hd, size * hd) for lo, size in plan]
    if any(_slotred_cfg(sub[3], rows) is None for sub in subs):
        return None
    return subs


def _reduce_dkdv_slots(ws_dk, ws_dv, n_slots, n_groups, stream, sub=None, out=None):
    """dk/dv = Sum over the q_split slot axis, in one FlyDSL pass over both tensors.

    ``ws_*`` are viewed as [n_groups, n_slots, n_elems]; the returned tensors are
    [n_groups, n_elems] and the caller reshapes them to the layout the workspace was
    built for (THD [B,q_split,Skv,Hkv,D] -> [B*Skv,Hkv,D], SBHD [q_split,...] with
    n_groups=1). Falls back to torch when the element count does not tile.

    ``sub`` folds one strided sub-range into the caller's ``out`` instead of the whole
    tensor (see _slot_sub_plan); the sub-ranges of a plan partition the element axis, so
    the results are those of the single fold, element for element.
    """
    if n_slots == 1:
        # Nothing to fold: the single slot IS the result (one writer per element, so this
        # is bitwise what the reduce would have produced). Skips a full-workspace
        # DRAM round trip that the reduce cannot hit in L2.
        return ws_dk.reshape(-1), ws_dv.reshape(-1)
    n_elems = ws_dk.numel() // (n_slots * n_groups)
    cfg = _slotred_cfg(*((sub[3], sub[0]) if sub is not None else (n_elems, n_groups)))
    if cfg is None:
        # Fold the slot axis of the same [n_groups, n_slots, n_elems] view the reduce uses: with
        # one group the THD workspace still leads with its batch axis, so dim 0 is not the slots.
        return tuple(w.view(n_groups, n_slots, n_elems).sum(dim=1).reshape(-1) for w in (ws_dk, ws_dv))
    if out is None:
        out = tuple(torch.empty(n_groups * n_elems, device=w.device, dtype=w.dtype) for w in (ws_dk, ws_dv))
    dk, dv = out
    key = (n_slots, n_groups, n_elems, cfg, sub)
    launcher = _SLOTRED_CACHE.get(key)
    if launcher is None:
        if len(_SLOTRED_CACHE) >= 32:
            _SLOTRED_CACHE.clear()
        launcher = build_flash_attn_bwd_slotred_module(
            n_slots=n_slots,
            n_groups=n_groups,
            n_elems=n_elems,
            block=cfg[0],
            uc=cfg[1],
            vec=cfg[2],
            sub=sub,
        )
        _SLOTRED_CACHE[key] = launcher
    launcher(ws_dk.reshape(-1), dk, ws_dv.reshape(-1), dv, stream)
    return dk, dv


def _reduce_dq_partials(
    ws,
    dq,
    block_kv,
    num_heads,
    head_dim,
    scale,
    stream,
    bat_lo=0,
    n_bat=None,
    qsp=(1, 0, None),
    causal_offset=0,
    window_left=-1,
    sbhd=False,
    cu=None,  # (cu_seqlens_q, cu_seqlens_kv): ragged rows, band window per segment
    band=None,  # (band_span, cu_seqlens_kv slot, carry): fold ONE band group (see _band_span_for)
    band_ring=0,  # >0: bands share workspace slots modulo this (see _wsq_ring_for)
    band_pair=0,  # >0: total band groups, folded in pairs g / ng-g (see _wsq_pair_ok)
    ph=None,  # the caller's unused-slot placeholder, if it already has one (see below)
):
    """dQ[q] = scale * Sum_{b : b*BLOCK_KV <= q} ws[b][q], in ascending band order.

    A kv band only writes the q rows that causally see it, so the bands ABOVE q's own
    band hold stale data and are skipped -- which is also what keeps the traffic at the
    causal half. Fixed band order and fp32 accumulation -> bitwise deterministic.

    ``scale`` is whatever the body left on its dQ partials, so take it from the builder
    (`dkdv_l.dq_scale`): the fused kernel's fifth GEMM contracts against the LDS K tile, and
    whether that tile carries sm*log2e depends on whether the score GEMM has to share it.

    Band count is what this costs, and on the fused D128 body it is ALL that is left.
    Widening the reduce's band unit N-fold so it reads 1/N of the bands (diagnostic only,
    wrong dQ) prices it exactly linear in bytes on the scored shape: 8.72 GB -> 6.569 ms,
    4.36 -> 6.186, 2.18 -> 6.002, none -> 5.749, i.e. 0.086 ms per logical GB with no
    fixed part, which is 6.0 TB/s over the ~50% of those bytes that miss cache = the
    fabric roofline. Two consequences worth keeping:
      * with the reduce off the D128 body runs 956.5 TF against the D64 fused arm's
        915.9 -- the BODY is already 1.04x D64 per flop, so no lever inside it can close
        the score gap because the gap is not there;
      * closing the remaining gap needs -0.55 of these 0.82 ms, i.e. a third fewer
        partial bytes or a third more cache absorption. Absorption is capacity-bound
        (1.07 GB pipeline chunk against a 256 MB MALL), so the byte count is the
        only remaining term -- and it is (Skv/BLOCK_KV)*|dQ|/2, set by the band width.

    The work-group SHAPE sweep above only covers a q row reading every band below it; a
    window leaves each row a fixed handful of bands, favoring more walks in flight over a
    wide load per walk (see the chunk choice below).
    """
    _, B, Sq, _ = ws.shape
    band_pad = _WSQ_BAND_PAD if head_dim == 128 else 0
    band_ilv = ws.shape[3] // (num_heads * head_dim)
    # Ragged rows are packed q tokens whose segment base has no alignment, so a work-group
    # takes ONE row there (a pair could straddle a segment boundary); see the build. A pair
    # also shares one band range, taken from its first row: an odd Sq lets it straddle two
    # batches, and an odd causal offset hands the second row a diagonal band the first lacks,
    # so those take one row per work-group as well.
    num_seg = (cu[0].numel() - 1) if cu is not None else 1
    rpw = 1 if (cu is not None or Sq % 2 or causal_offset % 2) else 2
    rpw_hd = rpw * num_heads * head_dim
    # rows_per_wg*Hq*D must tile the reduce's block*vec8*uc chunk; any tiling uc/block is
    # bitwise-identical (see build), trading only the co-resident register footprint. The
    # narrowest chunk that still tiles wins at both head dims (more walks in flight per CU).

    block, uc = (256, 1) if rpw_hd % 2048 == 0 else (None, None)
    # A window leaves each q row a fixed handful of bands, which is what makes more walks in
    # flight worth a narrower load; full causal reads every band below the row and keeps the
    # swept width, so the re-tile is windowed-only.
    if block is not None and window_left >= 0:
        _n_chunk, _xcd_block = rpw_hd // (block * 8), rpw_hd // (_NUM_XCD * 8)
        if (
            _n_chunk % _NUM_XCD != 0
            and _NUM_XCD % _n_chunk != 0
            and _xcd_block % 64 == 0
            and _xcd_block <= 1024
        ):
            block, uc = _xcd_block, 1
    key = (
        num_heads,
        head_dim,
        B,
        Sq,
        block_kv,
        scale,
        bat_lo,
        n_bat,
        qsp,
        causal_offset,
        window_left,
        sbhd,
        band_pad,
        band_ilv,
        band_ring,
        band_pair,
        num_seg if cu is not None else None,
        band[0] if band is not None else 0,
    )
    launcher = _DQRED_CACHE.get(key)
    if launcher is None:
        if len(_DQRED_CACHE) >= _DQRED_CACHE_MAX:
            _DQRED_CACHE.clear()
        launcher = build_flash_attn_bwd_dqred_module(
            num_heads=num_heads,
            head_dim=head_dim,
            batch_size=B,
            seq_len_q=Sq,
            block_kv=block_kv,
            sm_scale=scale,
            block=block,
            rows_per_wg=rpw,
            uc=uc,
            bat_lo=bat_lo,
            n_bat=n_bat,
            q_split=qsp[0],
            qsp_lo=qsp[1],
            n_qsp=qsp[2],
            causal_offset=causal_offset,
            window_left=window_left,
            sbhd=sbhd,
            band_pad=band_pad,
            band_ilv=band_ilv,
            band_ring=band_ring,
            band_pair=band_pair,
            varlen=cu is not None,
            num_seg=num_seg,
            band_span=band[0] if band is not None else 0,
        )
        _DQRED_CACHE[key] = launcher
    # Pass ONE band slice: the descriptor is rebased per band with a 64-bit offset, and
    # the whole workspace overflows a flat memref's i32 element count.
    if ph is None and cu is None:
        ph = _cu_placeholder(dq.device)
    dqf = dq.reshape(-1)
    if band is not None:
        # A group's first band arrives in the cu_seqlens_kv slot: alone on a dense launch,
        # appended to the segment table on a ragged one (see _cu_band_rows).
        launcher(ws[0].reshape(-1), dqf, band[2], cu[0] if cu is not None else ph, band[1], stream)
    else:
        launcher(ws[0].reshape(-1), dqf, dqf, *(cu or (ph, ph)), stream)


# Overlap the dQ reduce with the fused kernel by running the backward in chunks
# (see _fused_pipelined). Off keeps the single whole-batch dispatch pair, which is what
# the eight-wave geometry had to use since it leaves no room for a co-resident reduce
# wave; the pipeline is only worth its chunking overhead at the four-wave geometry,
# where the fused work-group leaves enough registers for a reduce work-group to land.
_DQ_PIPE = True
# Causal area at which chunking stops paying. At and below it a chunk's own compute no longer
# dwarfs the dispatch it costs and the overlap is a double-digit loss, whatever the batch or
# head count -- and the fewer heads, the worse, until the fixed cost is the whole backward.
# Above it the measured spread is a few percent either way with no shape term behind it
# (area, workspace size and band interleave all fail to predict the sign), so it stays on.
_DQ_PIPE_AREA_FLOOR = 2048 * 2048
_DQ_PIPE_FILLS = 4
_DQ_TAIL_CUT_FILLS = 2
_DQ_CHUNK_FOLD_BYTES = 1 << 30
_DQ_FOLD_SLICES = 16
_DQ_FOLD_SLICE_BYTES = 1 << 27
_SIDE_STREAM: dict = {}
_PIPE_EVENTS: dict = {}


def _dq_pipe_fills(block_kv):
    """Fills of the CU array one chunk must be worth, at THIS band width (see _DQ_PIPE_FILLS)."""
    return max(1, _DQ_PIPE_FILLS * block_kv // 256)


def _dq_pipe_qsp(wgs, q_split, block_kv, batch=1):
    """q_split subsets one chunk must hold to be worth the fill rule; 0 = do not pipe.
    ``wgs`` is one subset's whole-batch grid. Widening stops at two chunks -- below that no fold has
    a body to hide under -- and past the rule only while _dq_tail_cut answers the wider EXPOSED tail."""
    floor = _dq_pipe_fills(block_kv) * _NUM_CU
    per = 1
    while per * 2 <= q_split and wgs * per < floor:
        per *= 2
    if wgs * per < floor and per * 2 > q_split:
        return 0
    while per * 4 <= q_split and _dq_tail_cut(wgs, batch, per * 2, block_kv) >= 2 * _dq_tail_cut(
        wgs, batch, per, block_kv
    ):
        per *= 2
    return per


def _dq_tail_cut(wgs, batch, n_qsp, block_kv):
    """Batch pieces the exposed tail chunk is dispatched in (see _DQ_TAIL_CUT_FILLS).
    ``wgs`` is one subset's whole-batch grid; halving continues while a piece is still worth
    _DQ_TAIL_CUT_FILLS fills and while the batch divides EVENLY, or a remainder goes unrun."""
    if block_kv < 256:
        return 1
    floor = _DQ_TAIL_CUT_FILLS * _NUM_CU
    cut = 1
    while cut * 2 <= batch and batch % (cut * 2) == 0 and wgs * n_qsp // (cut * 2) >= floor:
        cut *= 2
    return cut


def _dq_grid_cut(wgs, batch, n_qsp, block_kv, fold_bytes):
    """Batch pieces EVERY chunk of the plan is dispatched in (see _DQ_CHUNK_FOLD_BYTES).
    A non-tail piece must still HIDE a fold, so the cut only pays when every chunk takes it; it is
    taken at the NARROW band only, and halving stops on fold bytes, chunk width and an even batch."""
    if block_kv >= 256:
        return 1
    floor = _dq_pipe_fills(block_kv) * _NUM_CU
    cut = 1
    while (
        cut * 2 <= batch
        and batch % (cut * 2) == 0
        and wgs * n_qsp // (cut * 2) >= floor
        and fold_bytes // (cut * 2) >= _DQ_CHUNK_FOLD_BYTES
    ):
        cut *= 2
    return cut


def _pipe_chunks(B, q_split, block_kv, seq_len_q, head_dim=64, sbhd=False, wgs=None):
    """Pipeline stages as (batch, qsp_lo, n_qsp), in dispatch order; batch None = all; ``wgs``:
    see _dq_pipe_qsp. A split cut is legal only where every band starts on a q_split boundary or the
    body re-phases onto the absolute map (_qsp_absolute); D128's halved band is why it cuts per batch."""
    if sbhd:
        per = _dq_pipe_qsp(wgs, q_split, block_kv, B) if wgs else 1
        if per > 1:
            return [(None, s, min(per, q_split - s)) for s in range(0, q_split, per)]
        if q_split < 4 or block_kv < 256:
            return [(None, s, 1) for s in range(q_split)]
        return [(None, 0, 1), (None, 1, 2)] + [(None, s, 1) for s in range(3, q_split)]
    abs_map = block_kv % (q_split * _BWD_BLOCK_Q) == 0 or _qsp_absolute(head_dim, block_kv, q_split)
    sub = abs_map and _qsp_cuttable(seq_len_q, q_split)
    if head_dim == 128 and sub:
        return [(b, s, 1) for b in range(B) for s in range(q_split)]
    h = q_split // 2
    cut = q_split % 2 == 0 and sub
    return [(b, 0, None) for b in range(B - 1)] + (
        [(B - 1, 0, h), (B - 1, h, h)] if cut else [(B - 1, 0, None)]
    )


def _dq_fold_bytes(n_bat, Sq, Hq, D, Skv, block_kv, q_split, n_qsp):
    """What one chunk's dQ fold reads: the causal half of the bands, times the dQ image the
    chunk's batches hold, times its share of the q blocks. Gates _dq_grid_cut and _fold_slices."""
    return (Skv // block_kv) // 2 * (n_bat * Sq * Hq * D * 2) * (n_qsp or q_split) // q_split


def _fold_slices(B, Sq, q_split, lo, n, fold_bytes, bat_lo=0, n_bat=None):
    """One hidden dQ fold as ``(batch kwargs, qsp)`` slices, at most _DQ_FOLD_SLICES of them.
    Batch axis first, then q: split ``s`` of ``q_split`` is exactly splits ``{s, s+q_split}`` of
    ``2*q_split``, so the rows are unchanged; a split that no longer tiles (_qsp_cuttable) loses a block."""
    nb = B if n_bat is None else n_bat
    qs = [(q_split, lo, q_split if n is None else n)]
    while (
        nb * len(qs) * 2 <= _DQ_FOLD_SLICES
        and _qsp_cuttable(Sq, q_split * len(qs) * 2)
        and fold_bytes >= _DQ_FOLD_SLICE_BYTES * nb * len(qs) * 2
    ):
        qs = [(q * 2, l + j * q, m) for q, l, m in qs for j in (0, 1)]
    if nb > 1:
        bats = [dict(bat_lo=bat_lo + j, n_bat=1) for j in range(nb)]
    else:
        bats = [{}] if n_bat is None else [dict(bat_lo=bat_lo, n_bat=1)]
    return [(bat, q) for bat in bats for q in qs]


def _fused_pipelined(
    dkdv_l,
    odo_l,
    bufs,
    ws_dq,
    dq,
    B,
    Sq,
    Skv,
    block_kv,
    Hq,
    Hkv,
    D,
    q_split,
    stream,
    window_left=-1,
    sbhd=False,
    band_ring=0,
    band_pair=0,
):
    """Run the fused kernel in chunks -- on BATCH and on the q_split SUBSET -- and hide each chunk's
    dQ reduce under the next. A batch chunk needs a token-major layout (batch b contiguous); strides
    stay whole-batch, so dQ is bitwise. Return: join before reading dQ, slot reduce enqueued first."""
    qf, kf, vf, dof, o16, lsef, df, wk, wv, cu_ph = bufs
    # Both queues stay at the DEFAULT priority. A reduce launch is many tiny work-groups
    # against a fused chunk's few large ones, so every CU slot the fused body frees is
    # taken by a reduce work-group before the next fused chunk lands, and the two
    # co-resident kernels do measurably interfere. Skewing HSA queue priority to fix it
    # loses both ways (starving either side costs more than the current balance), so
    # the interference has to be attacked by shrinking the reduce, not by re-arbitrating.
    side = _SIDE_STREAM.get(dq.device)
    if side is None:
        side = torch.cuda.Stream(device=dq.device)
        _SIDE_STREAM[dq.device] = side
    wgs = (Skv // block_kv) * Hkv * B
    plan = _pipe_chunks(B, q_split, block_kv, Sq, D, sbhd, wgs=wgs)
    chunks = [c + (0, None) for c in plan]
    cuttable = sbhd and chunks[-1][0] is None
    n_tail = chunks[-1][2] or q_split
    uniform = len(chunks) > 1 and len({c[2] for c in chunks}) == 1
    grid_cut = (
        _dq_grid_cut(wgs, B, n_tail, block_kv, _dq_fold_bytes(B, Sq, Hq, D, Skv, block_kv, q_split, n_tail))
        if cuttable and uniform
        else 1
    )
    tail_cut = _dq_tail_cut(wgs, B, n_tail, block_kv) if cuttable and grid_cut == 1 else 1
    if grid_cut > 1:
        per = B // grid_cut
        chunks = [(b, lo, n, j * per, per) for b, lo, n, _, _ in chunks for j in range(grid_cut)]
    elif tail_cut > 1:
        b, lo, n, _, _ = chunks[-1]
        per = B // tail_cut
        chunks = chunks[:-1] + [(b, lo, n, j * per, per) for j in range(tail_cut)]
    nc = len(chunks)
    evs = _PIPE_EVENTS.get(nc)
    if evs is None:
        evs = [torch.cuda.Event() for _ in range(nc + 2)]
        _PIPE_EVENTS[nc] = evs
    ev_delta, ev_join = evs[nc], evs[nc + 1]
    per_batch = chunks[0][0] is not None
    cut_odo = False
    if per_batch:

        def _bat(t):
            """Batch b's contiguous block (only a token-major layout has one, see above)."""
            return list(t.view(B, -1))

        qb, dob = (_bat(t) for t in (qf, dof))
        kb, vb, wkb, wvb = (_bat(t) for t in (kf, vf, wk, wv))
        lb, db, ob = _bat(lsef), _bat(df), _bat(o16)
        odo_l(ob[0], dob[0], db[0], 1, Sq, stream)
        side.wait_stream(stream)
        for b in range(1, B):
            odo_l(ob[b], dob[b], db[b], 1, Sq, side)
        ev_delta.record(side)
    else:
        cut_odo = odo_l.chunk is not None and nc > 1 and chunks[0][2] not in (None, q_split)
        odo_first = odo_l.chunk(chunks[0][1], chunks[0][2]) if cut_odo else odo_l
        odo_first(o16, dof, df, B, Sq, stream)
        side.wait_stream(stream)
        if cut_odo:
            rest = chunks[0][1] + chunks[0][2]
            odo_l.chunk(rest, q_split - rest)(o16, dof, df, B, Sq, side)
            ev_delta.record(side)
    for i, (b, lo, n, blo, nbt) in enumerate(chunks):
        if i == 1 and (per_batch or cut_odo):
            stream.wait_event(ev_delta)
        if per_batch:
            args = (qb[b], kb[b], vb[b], dob[b], lb[b], db[b], wkb[b], wvb[b])
            ws_arg, nb, bat = ws_dq[0, b], 1, dict(bat_lo=b, n_bat=1)
        else:
            args = (qf, kf, vf, dof, lsef, df, wk, wv)
            ws_arg, nb = ws_dq[0, 0], B if nbt is None else nbt
            bat = {} if nbt is None else dict(bat_lo=blo, n_bat=nbt)
        red_q = stream if (not per_batch and i == nc - 1) else side
        body = dkdv_l if (not blo and n in (None, q_split)) else dkdv_l.chunk(lo, n, blo)
        body(
            *args,
            cu_ph,
            cu_ph,
            ws_arg.reshape(-1),
            nb,
            Sq,
            Skv,
            0,
            stream,
        )
        if red_q is not stream:
            evs[i].record(stream)
            red_q.wait_event(evs[i])
        fold_bytes = _dq_fold_bytes(nbt or B, Sq, Hq, D, Skv, block_kv, q_split, n)
        slices = (
            _fold_slices(B, Sq, q_split, lo, n, fold_bytes, bat_lo=blo, n_bat=nbt)
            if not per_batch and (n is not None or nbt is not None) and i < nc - 1
            else [(bat, (q_split, lo, n))]
        )
        for bat_kw, qsp in slices:
            _reduce_dq_partials(
                ws_dq,
                dq,
                block_kv,
                Hq,
                D,
                dkdv_l.dq_scale,
                red_q,
                qsp=qsp,
                causal_offset=Skv - Sq,
                window_left=window_left,
                sbhd=sbhd,
                band_ring=band_ring,
                band_pair=band_pair,
                ph=cu_ph,
                **bat_kw,
            )
    ev_join.record(side)
    return ev_join


def _fused_bandgroups(
    dkdv_l, bufs, ws_dq, carry, dq, B, Sq, total_kv, block_kv, Hq, D, band_span, n_bands, stream, cu=None
):
    """Run the fused kernel one BAND GROUP at a time, carrying the dQ sum between groups.

    The dQ partial workspace is bands*|dQ|, i.e. quadratic in the context, and it is the only
    thing the split pair still wins on at a long context (its Q-outer dq kernel needs no
    workspace at all). A group launch owns ``band_span`` bands, so the workspace it needs is
    the group's, not the axis's; what crosses a group boundary is one fp32 dQ image, which the
    reduce reads at the start of a group and writes back at the end unless the group holds the
    row's top band. Ascending groups, ascending bands within a group, one writer per slot and
    an fp32 accumulator that is only ever spilled and reloaded exactly -- so the result is
    bitwise what the single-group path produces, which is worth testing that way.

    ``cu`` switches the same walk onto a RAGGED batch, where the bands are per segment and the
    rows are packed q tokens. A group then owns bands [lo, lo+span) OF EVERY SEGMENT: the
    segments occupy disjoint rows of each slot, so one writer per slot survives untouched, and
    a segment whose kv length stops below the group simply has no live tile there. Because the
    kv extent comes from cu_seqlens rather than from the group, the span need not tile the band
    axis -- the last group's surplus bands sit above every segment and retire empty.

    The groups run back to back on ONE stream. A second set of slots would let a group's reduce
    run beside the next group's body, but at this context the body already has the memory system
    saturated writing its own partials, so the two only contend; the slots buy more as a longer
    group, which is what shrinks the carry.
    """
    qf, kf, vf, dof, lsef, df, wk, wv, cu_q = bufs
    # The group's first band rides a tensor slice, not a scalar argument, so the launch cache
    # does not see a new signature per group (see _band_lo_table); a ragged launch needs the
    # segment table in that same slot and appends the band to it (see _cu_band_rows).
    slots = (
        _cu_band_rows(cu[1], n_bands, band_span)
        if cu is not None
        else _band_lo_table(n_bands, band_span, dq.device).unsqueeze(1)
    )
    for g in range(slots.shape[0]):
        lo = slots[g]
        dkdv_l(
            qf,
            kf,
            vf,
            dof,
            lsef,
            df,
            wk,
            wv,
            cu_q,
            lo,
            ws_dq[0, 0].reshape(-1),
            B,
            Sq,
            band_span * block_kv,
            total_kv,
            stream,
        )
        _reduce_dq_partials(
            ws_dq,
            dq,
            block_kv,
            Hq,
            D,
            dkdv_l.dq_scale,
            stream,
            causal_offset=0,
            sbhd=cu is None,
            cu=cu,
            band=(band_span, lo, carry),
            ph=cu_q,
        )


# GEMM1 operand sharing on the a16 D128 paired body (see G1_DOSH), a bit set, chosen at
# B1 S8192 Hq64/Hkv8 D128 (graph replay):
#   bit 1   S0 and S1 issued together (alone it is slower; it pays with bit 8)
#   bit 8   S0,S1, then dP0 + softmax0, dP1 + softmax1
#   bits 16/32  one shared lse / -delta C-init read
#   bit 4   a second IGroupLP region over the dP run
#   bit 2 (sched_barrier between the S and dP runs) and bit 64 (dO set read ahead of the S run,
#   which spills) are slower and stay off.
#   bits 8+ (G1_PIN) replace the IGroupLP regions with sched_barrier-pinned placement: +1 h0's exps
#   under S(h1), h1's exps under dP(h0); +4 h0's P pack, dS multiplies and dS publish pinned under
#   dP(h1) (dK/dV bitwise either way). +2, +8 and +16 are slower and stay off.
_A16_G1_DOSH = 61 | (5 << 8)


# The a16 D128 SBHD delta pass (q and lse folds): Q prescale + image zeros in their own leading
# work-groups (qs_split = (uc, q load policy, qf store policy)), O/dO loads at ld_cm.
# ld_alloc: the first 4/32 of the odo work-groups load O/dO allocating (32 MiB of the 256 MiB), which
# stays MALL-resident beside the dQ image and the slots (_A16_POST_CFG); more thrashes the image.
# lse_wg: the lse transpose-prescale in its own leading work-groups instead of a scattered 4 B load
# per odo work-group.
_ODO_FOLD_CFG = dict(qs_split=(8, 3, 3), ld_cm=3, waves_per_eu=8, ld_alloc=4, lse_wg=True)


def _get_bwd(
    Hq,
    Hkv,
    D,
    scale,
    window_left,
    q_split,
    block_kv,
    batch_size=None,
    sbhd=False,
    varlen=False,
    square=True,
    wsq_ilv=1,
    wsq_ring=0,
    wsq_pair=0,
    band_span=0,
    a16=False,
    band_pair=False,
):
    # batch_size stays in the key on every layout, because every body bakes it: SBHD into its
    # seq-step stride (RD_STRIDE_*), and THD into the fused dQ workspace -- the dense body's
    # band stride (one slab per batch) and the ragged body's reads of cu_seqlens[num_seg]
    # (total_q) and of the band-group row one entry past the kv table. Dropping it for THD
    # trips the builder's "fused dQ needs compile-time B" assert. THD therefore builds one
    # module per batch size / segment count.
    key = (
        Hq,
        Hkv,
        D,
        scale,
        window_left,
        q_split,
        block_kv,
        batch_size,
        sbhd,
        varlen,
        square,
        wsq_ilv,
        wsq_ring,
        wsq_pair,
        band_span,
        a16,
        band_pair,
    )
    launchers = _BWD_CACHE.get(key)
    if launchers is None:
        common = dict(
            num_heads=Hq,
            head_dim=D,
            causal=True,
            dtype_str="bf16",
            sm_scale=scale,
            num_kv_heads=Hkv,
            window_left=window_left,
        )
        _swa = window_left >= 0
        # dkdv's read/MFMA ratio favors a wide tile, but that only fits spill-free at
        # waves_per_eu=1; dma_grp/pf_ring amortize the Q/dO staging rendezvous, at LDS cost
        # only the wide-tile (one wave per SIMD) configuration has spare. The fused
        # wide-band body needs one wave per SIMD for its dK/dV accumulators regardless,
        # which is also what lets the dQ reduce co-reside (see `_fused_pipelined`).
        _fuse_wide = D * block_kv >= 16384
        _fuse_d128 = _fuse_wide and D == 128
        _fuse_halves = max(1, D * block_kv // 16384)
        _pair = _fuse_halves > 1
        # A windowed band's q loop is three blocks long, so a second wave per SIMD has
        # nothing left to interleave with: asking for one buys the body the whole
        # register budget instead (the two-wave group below is already the occupancy).
        dkdv_wpe, dkdv_dma_grp = 1 if (_fuse_wide or _swa) else 2, 1
        dkdv_g2d = 2 if _fuse_d128 else 1
        dkdv_pf_ring = False
        # The fused body keeps V's B-operand in registers; spending the LDS that frees on
        # a second Q/dO slot (q_dbuf, or dma_grp=2) loses both ways, and fence-trading
        # loses here even more than on the split D64 body. Every knob here was
        # independently re-swept on the four-wave fused arm, since a verdict taken at two
        # waves per SIMD does not automatically survive the move to one.
        dkdv_kw = dict(
            q_split=q_split,
            block_kv=block_kv,
            batch_size=batch_size,
            sbhd=sbhd,
            waves_per_eu=dkdv_wpe,
            g2d=dkdv_g2d,
            dma_grp=dkdv_dma_grp,
            pf_ring=dkdv_pf_ring,
            varlen=varlen,
            square=square,
            kv_halves=_fuse_halves,
            wsq_pad=(_WSQ_BAND_PAD if D == 128 else 0),
            wsq_ilv=wsq_ilv,
            wsq_ring=wsq_ring,
            wsq_pair=wsq_pair,
            band_span=band_span,
            q_pref=(not _pair) or a16,
            g3_defer=_fuse_d128,
            # Tie both GEMM2 chains to their own accumulators so the allocator stops routing
            # them through a scratch pool. A fused-half GEMM2 keeps two pack sets live, and
            # leaving either chain untied makes the allocator pay for that in accumulator moves.
            mfma_tie=3 if a16 else 0,
            # An "a"-constrained A operand is materialised in the acc heap, which only has seats
            # at the wide band -- a narrow-band D64 shape fails to BUILD, so the gate is
            # load-bearing. D128 opts out: its two pack sets want those seats instead.
            mfma_tie_cons=1 if (a16 and D == 64 and _fuse_wide) else 0,
            dv_pin=False if (a16 and D == 64) else None,
            g3_dbat=2 if (_fuse_d128 and not _pair) else None,
            g3_kreg=_fuse_wide and not _pair,
            # The wide band takes IGroupLP's SIMPLE exp-interleave pipeline: at this MFMA-to-exp mix the
            # full one spends hazard nops and architected registers on a schedule it cannot use. The
            # narrow band and D128 keep the default, whose mix is not the wide band's.
            iglp=3 if (a16 and D == 64 and _fuse_wide) else None,
            # Parking the dS chain inside GEMM2's MFMA run instead of the bare stretch ahead of
            # it costs a few dwords of liveness across that run, which every D64 band has the
            # room for; D128's pool answers the same request with spill and scratch.
            g2_fill=D == 64,
            g2_weave=D == 64,
            g2_hs=1 if (a16 and D == 64 and _fuse_wide) else 0,
            # A paired band's two halves read the same Q/dO transpose fragments, so their
            # GEMM2 runs as one pass over the d-tiles instead of two (see G2_KVFUSE).
            g2_kvfuse=_pair,
            g1_kvfuse=_pair,
            g1_dosh=_A16_G1_DOSH if (a16 and D == 128 and _pair) else 0,
            # One rendezvous per head-step on the a16 D128 paired body (see QDO_TAIL).
            qdo_tail=bool(a16 and D == 128 and _pair and _fuse_d128),
            # Commit point inside GEMM2: d-tile 3 measured best of {0, 3, 5, 6, end}.
            qdo_tail_dt=3,
            qdo_dma=bool(a16 and D == 128 and _pair and _fuse_d128 and band_pair),
            g3_kpre=True,
            k_reg=not _pair,
            # The band-pair grid (training a16 D128 shape) measured best at a 1-deep GEMM3 kstep
            # ring (2.452 vs 2.472 ms at 2; 3 was 2.485); every other paired body keeps 2.
            g3d=(1 if band_pair else 2) if _pair else (_G3D_FULL_BAND if (a16 and D == 64) else None),
            # The dQ partial store is this path's one uncovered burst: emitted inside GEMM3 it
            # lands where the carrier wave has no MFMA left to hide it, and at one wave per SIMD
            # there is no sibling wave to cover it either. Hand it to the head-step hook instead,
            # which spreads the same stores two at a time across the softmax run that follows,
            # and keep the sched_barrier so LLVM cannot sink them back into one burst.
            g3_st_at=(0 if a16 else 2) if _fuse_d128 else None,
            # g3_st_at and g3_st_n are ONE setting -- never move one without the other.
            g3_st_n=(1 if a16 else 2) if _fuse_d128 else None,
            g3_sb=1 if _fuse_d128 else None,
            # The wide D64 band runs GEMM3 undeferred, so its stores are in hand only at the head-step's
            # tail, past every hook the setting above spreads over. Handing them on brings them back in
            # reach, and GEMM2's d-tiles are the better site: one per store, between two MFMA groups.
            g3_st_hs=a16 and D == 64 and _fuse_wide,
            g3_st_g2=a16 and D == 64 and _fuse_wide,
            g3_st_w=2,
            # Only this path runs GEMM2 per q-half, so only here is there a covered site to
            # read the next half's GEMM1 fragments from; the extra dwords also only fit in
            # the wide band's accumulator budget.
            g1_pf=3 if (a16 and D == 64 and _fuse_wide) else 0,
            # A windowed band is only BLOCK_KV + W q rows wide, so the default four-wave
            # split gives each wave a single kv tile and a repeated Q/dO fragment read;
            # halving to two waves shares that fragment read across two tiles per wave.
            flat_wg=256 if (not _swa or block_kv >= 128) else 128,
            # Every knob below was independently re-swept on the FQ_PAIR body since its
            # register pressure differs from the 64-row band; verdicts held except
            # g2_half (now a loss) and block_q (now fails the ISA occupancy gate).
            block_q=_a16_block_q(D) if a16 else None,
            g2_half=None,
            # Hand the fused GEMM2's last d-tile to the next head-step's deferred GEMM3 so its
            # read burst opens under MFMAs (see G2_HSX). Measured at 1 tile: 2 tiles is a wash.
            g2_hsx=1 if (a16 and D == 128) else 0,
            g1_ks_outer=None,
            agpr=_DKDV_AGPR,
            wsq_a16=a16,
            band_pair=band_pair,
            **common,
        )
        dkdv_l = build_flash_attn_bwd_dkdv_module(**dkdv_kw)
        _dkdv_subs: dict = {}

        def _dkdv_chunk(qsp_lo, n_qsp, bat_lo=0):
            """Same body, dispatching only the q_split / batch sub-range (see _fused_pipelined)."""
            sub = _dkdv_subs.get((qsp_lo, n_qsp, bat_lo))
            if sub is None:
                sub = build_flash_attn_bwd_dkdv_module(qsp_lo=qsp_lo, n_qsp=n_qsp, bat_lo=bat_lo, **dkdv_kw)
                _dkdv_subs[(qsp_lo, n_qsp, bat_lo)] = sub
            return sub

        dkdv_l.chunk = _dkdv_chunk
        # What the dQ partials still carry, published by the builder rather than assumed by
        # the reduce: a paired body shares its LDS K tile with the score GEMM, so that tile
        # stays raw and the sm fold lands here instead of being divided back out.
        dkdv_l.dq_scale = scale if _pair else 1.0 / _LOG2E
        # DELTA has no other producer, so the standalone odo pass runs; ragged wants it
        # packed by token, the layout its LSE has.
        odo_kw = dict(
            num_heads=Hq,
            head_dim=D,
            sbhd=sbhd,
            token_major=varlen,
            fill_img=bool(a16),
        )
        # The a16 D128 single-launch plan folds the lse transpose-prescale into this pass.
        _lse_fold = bool(a16 and D == 128 and sbhd)
        odo_l = build_flash_attn_bwd_odo_module(
            q_split=q_split if sbhd else 1,
            lse_fold=_lse_fold,
            q_fold=(scale * _LOG2E) if _lse_fold else None,
            **odo_kw,
            **(_ODO_FOLD_CFG if _lse_fold else {}),
        )
        # Both folds ride the one launch the a16 D128 single-chunk plan makes of this pass.
        odo_l.lse_fold = _lse_fold
        _odo_subs: dict = {}

        def _odo_chunk(qsp_lo, n_qsp):
            """Same delta pass, dispatching only the q_split sub-range (see _fused_pipelined)."""
            sub = _odo_subs.get((qsp_lo, n_qsp))
            if sub is None:
                sub = build_flash_attn_bwd_odo_module(q_split=q_split, qsp_lo=qsp_lo, n_qsp=n_qsp, **odo_kw)
                _odo_subs[(qsp_lo, n_qsp)] = sub
            return sub

        odo_l.chunk = _odo_chunk if sbhd and q_split > 1 else None
        _odo_bats: dict = {}

        def _odo_bat(bat_lo):
            """Same delta pass, dispatching only a batch sub-range (see _a16_bat_chunks)."""
            sub = _odo_bats.get(bat_lo)
            if sub is None:
                sub = build_flash_attn_bwd_odo_module(
                    q_split=q_split if sbhd else 1,
                    bat_lo=bat_lo,
                    bat_all=batch_size,
                    **odo_kw,
                )
                _odo_bats[bat_lo] = sub
            return sub

        odo_l.bat = _odo_bat if a16 else None
        launchers = (dkdv_l, odo_l)
        _BWD_CACHE[key] = launchers
    return launchers


_PLAN_CACHE: dict = {}


def _band_pair_for(B, Skv, Hkv, D, block_kv, q_split, a16, sbhd, wl):
    """Whether the a16 D128 body runs the persistent band-pair grid (see BPAIR).

    Taken only where the plain grid is exactly two passes of the machine: there the long-first
    order is LPT-perfect on paper (band b and band n-1-b sum to the same area), and walking the
    pair inside one work-group removes the second dispatch round, which the in-order cross-XCD
    dispatcher otherwise serves late. Every band's summands are unchanged."""
    n_bands = Skv // block_kv
    return bool(
        a16
        and D == 128
        and sbhd
        and wl < 0
        and Skv % block_kv == 0
        and n_bands % 2 == 0
        and (B * Hkv) % _NUM_XCD == 0
        and B * Hkv * q_split * n_bands == 2 * _NUM_CU
    )


def _dense_plan(B, Sq, Skv, Hq, Hkv, D, scale, window_left, sbhd, deterministic):
    """Every dispatch decision the dense backward makes, as one memoised lookup.

    The backward is timed per call and none of this can be overlapped -- it all sits in
    front of the first kernel, where the queue is empty -- so the routing itself is exposed
    wall on every shape. It is a pure function of these arguments and ends in launchers
    that are cached anyway, so the whole block is taken once per shape.
    """
    key = (B, Sq, Skv, Hq, Hkv, D, scale, window_left, sbhd, deterministic)
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    if len(_PLAN_CACHE) >= 64:
        _PLAN_CACHE.clear()
    # W >= Skv-1 makes the window's lower bound vacuous -- the shape is full causal, so
    # normalize to -1 and take the faster full-causal path instead of the windowed q-loop
    # (which pins q_split=1 and cannot fuse). Bit-identical: no key is ever outside.
    wl = -1 if Skv - 1 <= window_left else window_left
    q_split = _qsplit_for(Sq, wl, D)
    # Every causal shape rides the fused path: ceil-counted bands keep a ragged top band,
    # rectangular causal needs nothing extra (G3 and the reduce are causal_offset-aware), and the
    # reduce auto-tiles whatever Hq arrives. SWA rides it too, const_expr-wrapped for equal ISA.
    _assert_fusable(Hq, D)
    block_kv = _fuse_blockkv_for(Skv, D, wl)
    # Atomics accumulate in arrival order, so a caller that demands bitwise reproducibility keeps split-K.
    a16 = not deterministic and _dq_a16_for(B, Sq, Skv, Hq, Hkv, D, wl, sbhd, False)
    if a16:
        block_kv, q_split = _A16_BLOCK_KV, _a16_qsplit(Hq, Hkv, D, B, Skv)
    # ceil so a non-aligned Skv keeps its ragged top band (the body ceil-grids kv and
    # masks OOB keys; only the workspace band count was floor).
    n_bands = (Skv + block_kv - 1) // block_kv
    # ilv packing assumes whole band groups; a non-aligned Skv's ragged top band breaks
    # it, so interleave only when Skv tiles the band exactly (D128 or windowed only).
    wsq_ilv = (
        1
        if a16
        else (_wsq_ilv(n_bands, B, Sq, Hq * D) if Skv % block_kv == 0 and (D == 128 or wl >= 0) else 1)
    )
    # Long context: the dQ partial workspace is bands*|dQ| and outgrows the card, so walk the
    # band axis in groups instead of asking for all of it at once (see _band_span_for).
    pair_ng = _wsq_pair_ok(n_bands, wsq_ilv, block_kv, Sq, Skv, wl, sbhd, 0, 0)
    axis_bytes = (pair_ng // 2 + 1) * wsq_ilv * B * Sq * Hq * D * 2 if pair_ng else None
    band_span = (
        0
        if a16
        else (
            _band_span_for(n_bands, B * Sq * Hq * D * 2, wsq_ilv, axis_bytes=axis_bytes)
            if sbhd and wl < 0 and Sq == Skv and Skv % block_kv == 0
            else 0
        )
    )
    # A window bounds the band span a q block writes, so the same footprint problem is
    # answered without any pass structure at all: the bands share slots (see _wsq_ring_for).
    wsq_ring = 1 if a16 else _wsq_ring_for(n_bands, block_kv, wl, wsq_ilv)
    wsq_pair = pair_ng if not band_span and not wsq_ring else 0
    # A ring is whole band groups, so an interleave only rounds it up and re-spends the bytes it saved.
    if wsq_ring and not a16:
        wsq_ilv = 1
        wsq_ring = _wsq_ring_for(n_bands, block_kv, wl, 1)
    dkdv_l, odo_l = _get_bwd(
        Hq,
        Hkv,
        D,
        scale,
        wl,
        q_split,
        block_kv,
        batch_size=B,
        sbhd=sbhd,
        square=(Sq == Skv),
        wsq_ilv=wsq_ilv,
        wsq_ring=wsq_ring,
        wsq_pair=wsq_pair,
        band_span=band_span,
        a16=a16,
        band_pair=_band_pair_for(B, Skv, Hkv, D, block_kv, q_split, a16, sbhd, wl),
    )
    # The pipeline overlaps each chunk's dQ reduce with the next chunk's compute; it only pays
    # when the chunk's own compute dwarfs the dispatch it costs (see _DQ_PIPE_AREA_FLOOR).
    pipe = (
        _DQ_PIPE
        and not a16  # a16 has no fold to hide, so it has nothing to pipeline against
        and not band_span  # band groups drive their own dispatch order (see _fused_bandgroups)
        # a ragged top band makes the split->q-block map band-dependent (see _pipe_chunks),
        # so a non-aligned Skv must take the single whole-batch dispatch.
        and Skv % block_kv == 0
        and Sq * (Skv if wl < 0 else wl + block_kv) > _DQ_PIPE_AREA_FLOOR
        and (
            (
                q_split > 1
                and (block_kv % (q_split * _BWD_BLOCK_Q) == 0 or _qsp_absolute(D, block_kv, q_split))
                and _qsp_cuttable(Sq, q_split)
                and _dq_pipe_qsp(n_bands * Hkv * B, q_split, block_kv) > 0
            )
            if sbhd
            else B > 1
        )
    )
    plan = (
        wl,
        q_split,
        block_kv,
        n_bands,
        a16,
        a16 and D == 64,  # dQ ITSELF is the image, so no separate image and no un-permute
        wsq_ilv,
        wsq_ring,
        wsq_pair,
        band_span,
        pipe,
        dkdv_l,
        odo_l,
        _a16_bat_plan(D, B, Skv, block_kv, Hkv, q_split) if a16 else (),
    )
    _PLAN_CACHE[key] = plan
    return plan


_LSET_TILE = 32
_LSET_CACHE: dict = {}


def _prescale_q(q, sm_scale):
    """Q scaled by sm*log2e, rounded to bf16 exactly as the forward's own prescale rounds it.

    The score the backward exponentiates is taken against an LSE the forward built from ITS
    prescaled Q, so the two have to round the same way -- rounding the K side instead perturbs
    the score by an amount that grows with |score|, which the exp2 turns into a multiplicative
    error on P. Doing it here rather than on the fragments keeps it off the VALU-bound inner
    loop: one pass over Q against the eight the kv-outer body already makes.

    dK then comes out scaled by sm*log2e instead of sm, which its store divides back down.
    """
    return torch.mul(q, sm_scale * _LOG2E).reshape(-1)


def _prescale_lse(lse_bhsq, stream):
    """Fold -log2e into lse host-side so the kernel's exp2 argument is a bare fma.

    The uniform path hands over a [B,Sq,Hq] -> [B,Hq,Sq] view, so this pass is a transpose
    as well as a scale. torch fuses the two but reduces the strided axis with 4 B accesses
    and runs at 1.1 TB/s; the LDS-tiled kernel below makes both sides 128 B contiguous.
    Other layouts (the packed ragged lse, native SBHD [B,Hq,Sq]) need no transpose and keep
    the plain ``mul`` -- which must still write a fresh contiguous buffer, since ``mul``
    would otherwise propagate the input's stride order to its output.
    """
    src = lse_bhsq.float()
    if src.dim() == 3:
        B, Hq, Sq = src.shape
        if src.stride() == (Sq * Hq, 1, Hq) and Sq % _LSET_TILE == 0 and Hq % _LSET_TILE == 0:
            out = torch.empty(B, Hq, Sq, device=src.device, dtype=src.dtype)
            key = (B, Sq, Hq)
            launcher = _LSET_CACHE.get(key)
            if launcher is None:
                if len(_LSET_CACHE) >= 32:
                    _LSET_CACHE.clear()
                launcher = build_flash_attn_bwd_lset_module(B=B, Sq=Sq, Hq=Hq, scale=-_LOG2E)
                _LSET_CACHE[key] = launcher
            # permute back to the contiguous [B,Sq,Hq] storage this view is built on
            launcher(src.permute(0, 2, 1).reshape(-1), out.reshape(-1), stream)
            return out
    return torch.mul(src, -_LOG2E, out=torch.empty(src.shape, device=src.device, dtype=src.dtype))


# ============================================================================
# kernel: dsink (attention-sink gradient)
# ============================================================================

_DSINK_THREADS = 256


def build_flash_dsink_module(B, Sq, Hq):
    """d_sink[h] = sum over all (b, s) of exp(sink_h - lse[b,h,s]) * delta[b,h,s].

    LSE is the raw sink-inclusive natural-log softmax LSE and DELTA is the flash
    identity delta = -sum_d O_s[b,s,h,d]*dO[b,s,h,d] (already negated by the dq kernel),
    both fp32 [B,Hq,Sq] with the same flat layout (b*Hq+h)*Sq+s. Because delta carries
    the negation, no final negate is applied (unlike sparse's build_dsink_reduce).

    One WG per q-head (grid=(Hq,1,1)); the WG's 256 threads stride the head's B*Sq
    scalars, accumulate in fp32, then thread 0 sums the LDS partials and writes d_sink[h].
    Deterministic (fixed fp32 reduction order, no atomics)."""
    THREADS = _DSINK_THREADS
    NCHUNK = (Sq + THREADS - 1) // THREADS
    allocator = SmemAllocator(None, arch=get_hip_arch(), global_sym_name="flash_attn_bwd_dsink_smem")
    lds_off = allocator._align(allocator.ptr, 16)
    allocator.ptr = lds_off + THREADS * 4

    @flyc.kernel(name="flash_attn_bwd_dsink_kernel", known_block_size=[THREADS, 1, 1])
    def k_fn(SINK: fx.Tensor, LSE: fx.Tensor, DELTA: fx.Tensor, DSINK: fx.Tensor):
        lds = SmemPtr(allocator.get_base(), lds_off, fx.Float32.ir_type, shape=(THREADS,)).get()
        h = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        Hqn = fx.Index(Hq)
        Sqn = fx.Index(Sq)
        total_elems = fx.Index(B) * Hqn * Sqn

        sink_rsrc = buffer_ops.create_buffer_resource(
            SINK, max_size=False, num_records_bytes=_raw(Hqn * fx.Index(4))
        )
        lse_rsrc = buffer_ops.create_buffer_resource(
            LSE, max_size=False, num_records_bytes=_raw(total_elems * fx.Index(4))
        )
        delta_rsrc = buffer_ops.create_buffer_resource(
            DELTA, max_size=False, num_records_bytes=_raw(total_elems * fx.Index(4))
        )
        dsink_rsrc = buffer_ops.create_buffer_resource(
            DSINK, max_size=False, num_records_bytes=_raw(Hqn * fx.Index(4))
        )
        c_log2e = fx.Float32(_LOG2E)
        c_zero = fx.Float32(0.0)
        sink_h = fx.Float32(buffer_ops.buffer_load(sink_rsrc, h, vec_width=1, dtype=fx.Float32))

        acc = fx.Float32(0.0)
        for b in range_constexpr(B):
            head_base = (fx.Index(b) * Hqn + h) * Sqn  # first scalar of (b, h) row
            for c in range_constexpr(NCHUNK):
                s = fx.Index(c * THREADS) + tid
                in_range = ArithValue(s < Sqn)
                # clamp OOB tail to element 0 of the row (in-buffer, contribution masked)
                g = head_base + fx.Index(in_range.select(s, fx.Index(0)))
                lse_g = fx.Float32(buffer_ops.buffer_load(lse_rsrc, g, vec_width=1, dtype=fx.Float32))
                delta_g = fx.Float32(buffer_ops.buffer_load(delta_rsrc, g, vec_width=1, dtype=fx.Float32))
                e = fx.Float32(rocdl.exp2(fx.Float32.ir_type, _raw((sink_h - lse_g) * c_log2e)))
                term = e * delta_g
                acc = fx.Float32(
                    arith.AddFOp(_raw(acc), _raw(fx.Float32(in_range.select(term, c_zero)))).result
                )

        Vec.from_elements([acc], fx.Float32).store(lds, [tid])
        gpu.barrier()
        # thread 0 sums the 256 partials serially (one WG per head; tiny, deterministic).
        total = fx.Float32(0.0)
        for j in range_constexpr(THREADS):
            total = fx.Float32(
                arith.AddFOp(
                    _raw(total), _raw(Vec.load(Vec.make_type(1, fx.Float32), lds, [fx.Index(j)])[0])
                ).result
            )
        buffer_ops.buffer_store(
            total,
            dsink_rsrc,
            h * fx.Index(4),
            mask=_raw(arith.CmpIOp(arith.CmpIPredicate.eq, _raw(tid), _raw(fx.Index(0))).result),
            offset_is_bytes=True,
        )

    @flyc.jit
    def launch(SINK, LSE, DELTA, DSINK, stream):
        allocator.finalized = False
        with ir.InsertionPoint(CompilationContext.get_current().gpu_module_body):
            allocator.finalize()
        k_fn(SINK, LSE, DELTA, DSINK).launch(grid=(fx.Index(Hq), 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


_DSINK_CACHE: dict = {}


def _flash_dsink(sink, lse_bhsq, delta, B, Hq, Sq, stream):
    """Launch the dsink reduction. ``sink``:[Hq] f32, ``lse_bhsq``/``delta``:[B,Hq,Sq] f32
    (raw sink-inclusive natural-log LSE and the already-negated identity delta). Returns
    d_sink:[Hq] f32."""
    d_sink = torch.empty(Hq, device=sink.device, dtype=torch.float32)
    args = (
        sink.reshape(-1),
        lse_bhsq.reshape(-1).contiguous(),
        delta.reshape(-1),
        d_sink,
        stream,
    )
    key = (B, Hq, Sq)
    compiled = _DSINK_CACHE.get(key)
    if compiled is None:
        if len(_DSINK_CACHE) >= 64:
            _DSINK_CACHE.clear()
        compiled = flyc.compile(build_flash_dsink_module(B, Sq, Hq), *args)
        _DSINK_CACHE[key] = compiled
    compiled(*args)
    return d_sink


def _flydsl_varlen_backward_mlperf(
    dout,
    q,
    k,
    v,
    out,
    lse_bhsq,
    B,
    Sq,
    Skv,
    Hq,
    Hkv,
    D,
    scale,
    window_left=-1,
    sbhd=False,
    sink=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    deterministic=False,
):
    """Run the 16x16x32 flydsl bwd.
    THD (sbhd=False): q,dout,dq,out:[B*Sq,Hq,D]; k,v,dk,dv:[B*Skv,Hkv,D].
    SBHD (sbhd=True): q,dout,dq,out:[Sq,B,Hq,D]; k,v,dk,dv:[Skv,B,Hkv,D] (native,
    no permute/copy anywhere -- the kernels address SBHD directly and the dk/dv
    workspace is laid out [q_split,Skv,B,Hkv,D] so the slot reduction is contiguous).
    lse_bhsq:[B,Hq,Sq] f32 (batch-major, layout-independent).
    window_left>=0 = sliding-window causal (valid q+off-W < kv <= q+off).
    ``sink`` (optional [Hq] f32): learned per-q-head attention sink. dQ/dK/dV are
    sink-agnostic (lse_bhsq is already sink-inclusive from the forward); when given, a
    dedicated reduction kernel also returns dsink[h]=Sum_i exp(sink_h-lse_i)*delta_flash
    (delta_flash is already -rowsum(O_s.dO), so no final negate), and the result is the
    4-tuple (dq,dk,dv,dsink) instead of (dq,dk,dv).

    Ragged / block-causal (cu_seqlens_q given, THD only): q/k/v/dq/dk/dv and lse_bhsq
    all packed; each segment [cu[i],cu[i+1]) is an independent document (per-segment
    bottom-right causal + cross-segment masking). Grid tiles by max_seqlen_q/kv. D in
    {64,128}; no learned sink on this path."""
    varlen = cu_seqlens_q is not None
    st = torch.cuda.current_stream()
    kf, vf, dof = k.reshape(-1), v.reshape(-1), dout.reshape(-1)
    o16 = out.to(q.dtype).reshape(-1)

    if varlen:
        qf = _prescale_q(q, scale)
        assert not sbhd, "ragged / block-causal backward is THD only"
        assert sink is None, "ragged / block-causal backward does not support learned sink"
        num_seg = cu_seqlens_q.numel() - 1
        total_q, total_kv = q.shape[0], k.shape[0]
        max_sq = int(max_seqlen_q) if max_seqlen_q is not None else Sq
        max_skv = int(max_seqlen_kv) if max_seqlen_kv is not None else Skv
        # The ragged body already reads its segment bounds from cu_seqlens; what the fusion
        # adds is a dQ partial workspace packed by q TOKEN, whose band a segment enters at its
        # own token base, and a reduce that derives each row's band window from that row's
        # segment.
        _assert_fusable(Hq, D)
        block_kv = _fuse_blockkv_for(max_skv, D, window_left)
        q_split = _fuse_qsplit_for(max_sq, total_kv, Hkv, block_kv, window_left)
        n_bands = (max_skv + block_kv - 1) // block_kv
        # Packed rows make the workspace bands*total_q, which a long ragged batch outgrows the
        # same way a long dense one does. A window bounds the bands a q block writes, so its
        # slots can be shared (see _wsq_ring_for); full causal has no such bound and walks the
        # band axis in groups instead (see _band_span_for). Rows are packed, so ilv stays 1.
        band_bytes = total_q * Hq * D * 2
        wsq_ring = _wsq_ring_for(n_bands, block_kv, window_left, 1)
        band_span = _band_span_for(n_bands, band_bytes, 1, whole=False) if window_left < 0 else 0
        dkdv_l, odo_l = _get_bwd(
            Hq,
            Hkv,
            D,
            scale,
            window_left,
            q_split,
            block_kv,
            batch_size=num_seg,
            sbhd=False,
            varlen=True,
            square=False,
            wsq_ring=wsq_ring,
            band_span=band_span,
        )
        delta = torch.empty(total_q, Hq, device=q.device, dtype=torch.float32)
        dq = torch.empty_like(q)
        ws_dk = torch.zeros(q_split, total_kv, Hkv, D, device=q.device, dtype=k.dtype)
        ws_dv = torch.zeros(q_split, total_kv, Hkv, D, device=q.device, dtype=v.dtype)
        lsef, df = _prescale_lse(lse_bhsq, st).reshape(-1), delta.reshape(-1)
        # The grid tiles kv by max_seqlen_kv, so the band count follows it; a segment
        # neither writes nor reads the bands above its own kv length (its rows stop at
        # g = (Sq_seg-1+off)/block_kv), so those slots need no fill.
        # dQ needs no reduction over q_split either: the splits of one band own disjoint
        # q blocks, so every (band, packed row) slot still has exactly one writer and the
        # band-ascending fp32 sum below is the only accumulation dQ ever sees.
        ws_dq, ws_carry = _dq_partial_ws(
            band_span or wsq_ring or n_bands,
            1,
            total_q,
            Hq * D,
            q.device,
            q.dtype,
            _WSQ_BAND_PAD if D == 128 else 0,
            carry=bool(band_span),
        )
        odo_l(o16, dof, df, 1, total_q, st)
        if band_span:
            _fused_bandgroups(
                dkdv_l,
                (qf, kf, vf, dof, lsef, df, ws_dk.reshape(-1), ws_dv.reshape(-1), cu_seqlens_q),
                ws_dq,
                ws_carry,
                dq,
                num_seg,
                max_sq,
                total_kv,
                block_kv,
                Hq,
                D,
                band_span,
                n_bands,
                st,
                cu=(cu_seqlens_q, cu_seqlens_kv),
            )
        else:
            dkdv_l(
                qf,
                kf,
                vf,
                dof,
                lsef,
                df,
                ws_dk.reshape(-1),
                ws_dv.reshape(-1),
                cu_seqlens_q,
                cu_seqlens_kv,
                ws_dq[0, 0].reshape(-1),
                num_seg,
                max_sq,
                max_skv,
                total_kv,
                st,
            )
            _reduce_dq_partials(
                ws_dq,
                dq,
                block_kv,
                Hq,
                D,
                dkdv_l.dq_scale,
                st,
                window_left=window_left,
                cu=(cu_seqlens_q, cu_seqlens_kv),
                band_ring=wsq_ring,
            )
        dk = ws_dk.sum(dim=0)
        dv = ws_dv.sum(dim=0)
        return dq, dk, dv

    (
        window_left,
        q_split,
        block_kv,
        n_bands,
        a16,
        a16_nat,
        wsq_ilv,
        wsq_ring,
        wsq_pair,
        band_span,
        pipe,
        dkdv_l,
        odo_l,
        _plan,
    ) = _dense_plan(B, Sq, Skv, Hq, Hkv, D, scale, window_left, sbhd, deterministic)
    # identity delta = -rowsum(O.dO); the body centers dP by it (exact).
    delta = torch.empty(B, Hq, Sq, device=q.device, dtype=torch.float32)
    # The odo pass is what zeroes the image, so the image has to exist before it. Only the
    # native image IS dQ; every other shape allocates dQ behind the pass (see below).
    dq = torch.empty_like(q) if a16_nat else None
    img = (dq.view(-1) if a16_nat else _a16_image(B, Sq, Hq, D, q.device, q.dtype)) if a16 else None
    dof16 = dof if dout.dtype == q.dtype else dout.to(q.dtype).reshape(-1)
    df = delta.reshape(-1)
    # a16 walks the batch in chunks whose deltas fall due one at a time (see _a16_bat_plan),
    # but a single-chunk plan has nothing to stage. Queueing the delta pass here, ahead of the
    # workspace and the lse fold, puts the launcher's remaining host time in its shadow.
    _odo_now = not pipe and (not a16 or len(_plan) == 1)
    lsef = None
    _lse_io = None
    _q_io = None
    if _odo_now and odo_l.lse_fold:
        if not (lse_bhsq.dtype == torch.float32 and lse_bhsq.stride() == (Sq * Hq, 1, Hq)):
            # The fold reads lse as the [B,Sq,Hq] buffer flash_attn_interface passes (permuted to
            # [B,Hq,Sq]); any other layout, e.g. a contiguous [B,Hq,Sq], is copied into that one.
            _lse_bsh = torch.empty(B, Sq, Hq, device=q.device, dtype=torch.float32)
            _lse_bsh.copy_(lse_bhsq.permute(0, 2, 1))
            lse_bhsq = _lse_bsh.permute(0, 2, 1)
        assert q.is_contiguous()
        lsef = torch.empty(B * Hq * Sq, device=q.device, dtype=torch.float32)
        _lse_io = (lse_bhsq.permute(0, 2, 1).reshape(-1), lsef)
        qf = torch.empty(q.numel(), device=q.device, dtype=q.dtype)
        _q_io = (q.reshape(-1), qf)
    else:
        qf = _prescale_q(q, scale)
    if _odo_now:
        odo_l(o16, dof16, df, B, Sq, st, img=img, lse=_lse_io, qio=_q_io)
    if dq is None:
        dq = torch.empty_like(q)
    # SBHD workspace [q_split,Skv,B,Hkv,D]: summing the leading q_split axis yields
    # [Skv,B,Hkv,D] contiguous == native SBHD dk/dv (no permute). THD keeps
    # [B,q_split,Skv,Hkv,D] -> sum(dim=1) -> [B*Skv,Hkv,D].
    if sbhd:
        ws_dk = torch.empty(q_split, Skv, B, Hkv, D, device=q.device, dtype=k.dtype)
        ws_dv = torch.empty(q_split, Skv, B, Hkv, D, device=q.device, dtype=v.dtype)
    else:
        ws_dk = torch.empty(B, q_split, Skv, Hkv, D, device=q.device, dtype=k.dtype)
        ws_dv = torch.empty(B, q_split, Skv, Hkv, D, device=q.device, dtype=v.dtype)
    # Only the body reads the scaled lse, so the fold is queued AFTER the delta pass: the
    # launcher's remaining host time then runs in that pass's shadow rather than in front of
    # an idle queue, which a per-call-timed backward pays for in full.
    if lsef is None:
        lsef = _prescale_lse(lse_bhsq, st).reshape(-1)
    cu_ph = _cu_placeholder(q.device)
    ws_dq, ws_carry = (
        (None, None)
        if a16
        else _dq_partial_ws(
            band_span or wsq_ring * wsq_ilv or n_bands,
            B,
            Sq,
            Hq * D,
            q.device,
            q.dtype,
            _WSQ_BAND_PAD if D == 128 else 0,
            wsq_ilv,
            carry=bool(band_span),
            pair=bool(wsq_pair),
        )
    )
    _slot_out = None  # set when the slot fold was already run, chunk by chunk, above
    if a16:
        _bufs = (qf, kf, vf, dof, lsef, df, ws_dk.reshape(-1), ws_dv.reshape(-1), cu_ph, cu_ph, img)
        # A compiled launcher dispatches its grid TWICE on its first call, which an accumulated
        # image would double: burn and re-zero every launcher.
        _nbc = len(_plan)
        _bodies = [(dkdv_l if lo == 0 else dkdv_l.chunk(0, None, lo)) for lo, _ in _plan]
        _primed = dkdv_l.__dict__.setdefault("_a16_primed", set())
        _pk = (B, Sq, Skv, Hq, D)
        if _pk not in _primed:
            _primed.add(_pk)
            for _body, (_, _n) in zip(_bodies, _plan):
                _body(*_bufs, _n, Sq, Skv, 0, st)
            img.zero_()
        if _nbc == 1:
            _bodies[0](*_bufs, B, Sq, Skv, 0, st)
            if not a16_nat and sbhd and q_split > 1:
                # dQ's un-permute and the whole dK/dV slot fold, as one interleaved launch. (A side-queue
                # fork of the fold never overlapped the un-permute under graph replay: a HIP graph ran
                # the two back to back, so the fork bought only its two event edges.)
                _slot_out = _post_body_a16(img, dq, ws_dk, ws_dv, q_split, B, Sq, Hq, D, dkdv_l.dq_scale, st)
                if _slot_out is None:
                    _slot_out = _reduce_dkdv_slots(ws_dk, ws_dv, q_split, 1, st)
                    _unpermute_dq_a16(img, dq, B, Sq, Hq, D, dkdv_l.dq_scale, st)
            elif not a16_nat:
                _unpermute_dq_a16(img, dq, B, Sq, Hq, D, dkdv_l.dq_scale, st)
        else:
            # Only chunk 0's delta is due before any body, and a chunk's rows are final when it retires.
            _odos = [odo_l.bat(lo) for lo, _ in _plan]
            _side = _SIDE_STREAM.get(dq.device)
            if _side is None:
                _side = torch.cuda.Stream(device=dq.device)
                _SIDE_STREAM[dq.device] = _side
            _dev, _sev = (
                _A16_EVENTS.setdefault(k, [torch.cuda.Event() for _ in range(_nbc)])
                for k in ((_nbc, "d"), (_nbc, "s"))
            )
            # A chunk's dK/dV rows are final when its body retires, so every fold but the
            # last rides the side queue under the NEXT body instead of the dispatch tail.
            _slot_plan = _slot_sub_plan(_plan, Skv, B, Hkv * D) if sbhd and q_split > 1 else None
            if _slot_plan is not None:
                _slot_out = tuple(
                    torch.empty(w.numel() // q_split, device=w.device, dtype=w.dtype) for w in (ws_dk, ws_dv)
                )
            # The side queue runs _A16_ODO_AHEAD deltas in front of the body that reads them, so
            # each one rides a body rather than every one of them queueing behind chunk 0's.
            _odos[0](o16, dof16, df, _plan[0][1], Sq, st, img=img)
            _side.wait_stream(st)
            _queued = min(_A16_ODO_AHEAD, _nbc)
            for j in range(1, _queued):
                _odos[j](o16, dof16, df, _plan[j][1], Sq, _side, img=img)
                _dev[j].record(_side)
            for j, _body in enumerate(_bodies):
                if j:
                    st.wait_event(_dev[j])  # chunk j reads the delta the side queue already made
                _body(*_bufs, _plan[j][1], Sq, Skv, 0, st)
                if j == _nbc - 1:
                    break
                _sev[j].record(st)
                _side.wait_event(_sev[j])
                if _queued < _nbc:
                    _odos[_queued](o16, dof16, df, _plan[_queued][1], Sq, _side, img=img)
                    _dev[_queued].record(_side)
                    _queued += 1
                if _slot_plan is not None:
                    _reduce_dkdv_slots(ws_dk, ws_dv, q_split, 1, _side, _slot_plan[j], _slot_out)
            if _slot_plan is not None:
                _reduce_dkdv_slots(ws_dk, ws_dv, q_split, 1, st, _slot_plan[-1], _slot_out)
                _sev[-1].record(_side)
                st.wait_event(_sev[-1])
    elif band_span:
        _fused_bandgroups(
            dkdv_l,
            (qf, kf, vf, dof, lsef, df, ws_dk.reshape(-1), ws_dv.reshape(-1), cu_ph),
            ws_dq,
            ws_carry,
            dq,
            B,
            Sq,
            Skv,
            block_kv,
            Hq,
            D,
            band_span,
            n_bands,
            st,
        )
    elif pipe:
        bufs = (
            qf,
            kf,
            vf,
            dof,
            o16,
            lsef,
            df,
            ws_dk.reshape(-1),
            ws_dv.reshape(-1),
            cu_ph,
        )
        join_ev = _fused_pipelined(
            dkdv_l,
            odo_l,
            bufs,
            ws_dq,
            dq,
            B,
            Sq,
            Skv,
            block_kv,
            Hq,
            Hkv,
            D,
            q_split,
            st,
            window_left=window_left,
            sbhd=sbhd,
            band_ring=wsq_ring,
            band_pair=wsq_pair,
        )
    else:
        # Pass ONE (band, batch) slice: the kernel rebases the SRD to its own slice with
        # a 64-bit offset, and the whole workspace overflows a flat memref's i32 count.
        dkdv_l(
            qf,
            kf,
            vf,
            dof,
            lsef,
            df,
            ws_dk.reshape(-1),
            ws_dv.reshape(-1),
            cu_ph,
            cu_ph,
            ws_dq[0, 0].reshape(-1),
            B,
            Sq,
            Skv,
            0,
            st,
        )
        _reduce_dq_partials(
            ws_dq,
            dq,
            block_kv,
            Hq,
            D,
            dkdv_l.dq_scale,
            st,
            causal_offset=Skv - Sq,
            window_left=window_left,
            sbhd=sbhd,
            band_ring=wsq_ring,
            band_pair=wsq_pair,
            ph=cu_ph,
        )
    if sbhd:
        dk, dv = _slot_out or _reduce_dkdv_slots(ws_dk, ws_dv, q_split, 1, st)
        dk = dk.reshape(Skv, B, Hkv, D)  # SBHD contiguous
        dv = dv.reshape(Skv, B, Hkv, D)
    else:
        dk, dv = _reduce_dkdv_slots(ws_dk, ws_dv, q_split, B, st)
        dk = dk.reshape(B * Skv, Hkv, D)
        dv = dv.reshape(B * Skv, Hkv, D)
    if pipe:
        # Joined only here: the slot reduce above needs no dQ, so it runs against the
        # last batch's dQ reduce instead of behind it.
        st.wait_event(join_ev)
    if sink is not None:
        # dsink[h] = Sum_i exp(sink_h - lse_i) * delta_flash[b,h,i], with delta already
        # -rowsum(O_s.dO) (negated) and lse_bhsq the raw sink-inclusive natural-log LSE.
        # Both are [B,Hq,Sq] with the same flat layout (b*Hq+h)*Sq+s.
        d_sink = _flash_dsink(sink, lse_bhsq, delta, B, Hq, Sq, st)
        return dq, dk, dv, d_sink
    return dq, dk, dv


# ---- dispatcher path (PRIMUS_TURBO_ATTN_BWD_IMPL=mlperf, see flash_attn_bwd.py) ----------------
# This fork carries the MLPerf Llama2-70B LoRA backward work (bf16, Hq 64 / Hkv 8, D 128, S 8192,
# dense causal SBHD, the a16 dQ path). Its body is the backward as of #633 (c3503f6 plus the
# FlyDSL 0.3.4.1 migration, #545, #604), whose kernels at that shape compile to the current
# flash_attn_bwd_stock's ISA up to the dK/dV prologue's scalar register assignment (the later stock
# changes, #707 / #708, generalise the body for MLA and persistent callers). Only that shape class
# runs here; every other backward (THD / varlen, D 64, windowed, sink, Sq != Skv, deterministic,
# non-bf16) is the current stock module's.
from . import flash_attn_bwd_stock as _stock  # noqa: E402


def _mlperf_shape(
    q, Sq, Skv, Hq, Hkv, D, window_left, sbhd, sink, cu_seqlens_q, cu_seqlens_kv, deterministic
):
    """The shape class this fork was tuned and validated at; anything else goes to stock."""
    return (
        sbhd
        # GQA with an even group: the paired dK/dV body keeps a two-slot Q/dO ring per kv head,
        # so it asserts GQA_GROUP_SIZE % 2 == 0. MHA (and odd groups) are stock's.
        and Hkv > 0
        and Hq % Hkv == 0
        and (Hq // Hkv) % 2 == 0
        and cu_seqlens_q is None
        and cu_seqlens_kv is None
        and q.dtype == torch.bfloat16
        and D == 128
        and Sq == Skv
        and (window_left < 0 or window_left >= Skv - 1)
        and sink is None
        and not deterministic
    )


def flydsl_varlen_backward(
    dout,
    q,
    k,
    v,
    out,
    lse_bhsq,
    B,
    Sq,
    Skv,
    Hq,
    Hkv,
    D,
    scale,
    window_left=-1,
    sbhd=False,
    sink=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    deterministic=False,
):
    """The fork's backward for its shape class (see _mlperf_shape), else the stock module's."""
    run = (
        _flydsl_varlen_backward_mlperf
        if _mlperf_shape(
            q, Sq, Skv, Hq, Hkv, D, window_left, sbhd, sink, cu_seqlens_q, cu_seqlens_kv, deterministic
        )
        else _stock.flydsl_varlen_backward
    )
    return run(
        dout,
        q,
        k,
        v,
        out,
        lse_bhsq,
        B,
        Sq,
        Skv,
        Hq,
        Hkv,
        D,
        scale,
        window_left=window_left,
        sbhd=sbhd,
        sink=sink,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        deterministic=deterministic,
    )
