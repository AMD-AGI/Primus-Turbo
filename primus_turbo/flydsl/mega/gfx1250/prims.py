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

"""Device primitives of the gfx1250 Mega MoE kernels: wave32, the gfx12 split wait counters and
cache-policy encoding. The gfx9 kernels use ``primus_turbo.flydsl.utils.prims``."""

from types import MappingProxyType
from typing import Optional, Tuple, Union

import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.utils.arith import ArithValue

from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
    create_llvm_ptr,
    get_element_ptr,
)
from primus_turbo.flydsl.utils.prims import _readlane_i32

WAVE = 32  # lanes of one hardware wave
_WARP = 64  # lanes of a copy_warp by default: two waves
_COPY_VEC_I32 = 4  # 4 i32 = 16 B (b128) per lane per step
_I32_BYTES = 4  # word stride: i32-word offset -> byte address

# Watchdog budget for cross-rank / grid spin loops (realtime clock cycles).
SPIN_TIMEOUT_CYCLES = 3_000_000_000

# Buffer load / store cache policy (the ``aux`` operand of the raw buffer intrinsics), gfx12
# spelling ``TH | (SCOPE << 3)``: TH NT = 1; SCOPE 0 CU, 1 SE, 2 device, 3 system. A gfx9 value
# here silently means something else (19 would read as TH 3 at device scope), so a cross-rank
# publish would lose system visibility without any error.
_TH_NT = 1
_SCOPE_DEV = 2 << 3
_SCOPE_SYS = 3 << 3
# coherent across the device (no stale line of this CU's caches), regular temporal hint
CPOL_DEVICE = _SCOPE_DEV
# the same at system scope: the line may hold a store of a peer GPU
CPOL_SYSTEM = _SCOPE_SYS
# non-temporal, coherent across the device: data another CU of this GPU produced
CPOL_DEVICE_STREAM = _SCOPE_DEV | _TH_NT
# non-temporal, coherent at system scope: a store a peer GPU reads, or a peer's store read here
CPOL_SYSTEM_STREAM = _SCOPE_SYS | _TH_NT

# stores retire on storecnt, which loadcnt does not cover
_WAIT_ALL = "s_wait_dscnt 0\n\ts_wait_kmcnt 0\n\ts_wait_loadcnt 0\n\ts_wait_storecnt 0"


def read_clock() -> ArithValue:
    # Realtime counter for spin-wait watchdogs; unsigned so deltas compare right.
    asm = "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_wait_kmcnt 0"
    op = llvm.inline_asm(fx.T.i64, [], asm, "=s", has_side_effects=True)
    return fx.arith.ArithValue(op, signed=False)


def wait_mem_all() -> None:
    """Retire every outstanding memory op of this wave, stores included (e.g. before a flag publish)."""
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=_WAIT_ALL,
        constraints="~{memory}",
        has_side_effects=True,
    )


def spin_timed_out(spin_start: ArithValue, timeout: int = SPIN_TIMEOUT_CYCLES) -> ArithValue:
    # Pure predicate (raw cmpi) for the watchdog `if`; the loop must stay inline for the AST rewriter (spin_start is loop-carried).
    return (read_clock() - spin_start) > fx.Int64(timeout)


def cast(val: Union[int, ArithValue], dtype) -> ArithValue:
    # Cast a scalar to dtype, picking the right widen/narrow/convert op.
    if hasattr(dtype, "ir_type"):
        dtype = dtype.ir_type
    signed = getattr(val, "signed", True)
    src = _as_value(val)  # bare python int -> i32 constant
    src_ty = src.type
    if src_ty == dtype:
        return fx.arith.ArithValue(src, signed=signed)

    src_int, dst_int = isinstance(src_ty, ir.IntegerType), isinstance(dtype, ir.IntegerType)
    src_idx, dst_idx = isinstance(src_ty, ir.IndexType), isinstance(dtype, ir.IndexType)
    src_flt, dst_flt = isinstance(src_ty, ir.FloatType), isinstance(dtype, ir.FloatType)

    if src_idx or dst_idx:
        op = std_arith.IndexCastOp(dtype, src)
    elif src_int and dst_int:
        if dtype.width > src_ty.width:
            op = (std_arith.ExtSIOp if signed else std_arith.ExtUIOp)(dtype, src)
        else:
            op = std_arith.TruncIOp(dtype, src)
    elif src_flt and dst_flt:
        op = (std_arith.ExtFOp if dtype.width > src_ty.width else std_arith.TruncFOp)(dtype, src)
    elif src_int and dst_flt:
        op = (std_arith.SIToFPOp if signed else std_arith.UIToFPOp)(dtype, src)
    elif src_flt and dst_int:
        op = (std_arith.FPToSIOp if signed else std_arith.FPToUIOp)(dtype, src)
    else:
        raise ValueError(f"cannot cast {src_ty} to {dtype}")
    return fx.arith.ArithValue(op.result, signed=signed)


_ADDR_SPACES = MappingProxyType({"global": 1, "gmem": 1, "lds": 3, "shared": 3, "smem": 3})
_ATOMIC_ORDERINGS = MappingProxyType(
    {
        "relaxed": llvm.AtomicOrdering.monotonic,
        "acquire": llvm.AtomicOrdering.acquire,
        "release": llvm.AtomicOrdering.release,
        "acq_rel": llvm.AtomicOrdering.acq_rel,
        "seq_cst": llvm.AtomicOrdering.seq_cst,
    }
)


def _unwrap_scope(scope: Optional[str]) -> Optional[str]:
    if scope == "sys":
        return None
    return scope


def _unwrap_space(space: Union[int, str]) -> int:
    if isinstance(space, int):
        return space
    try:
        return _ADDR_SPACES[space]
    except KeyError:
        raise ValueError(f"bad space {space!r}; expected one of {sorted(_ADDR_SPACES)} or an int") from None


def _unwrap_order(order: Optional[str]) -> llvm.AtomicOrdering:
    if order is None:
        return llvm.AtomicOrdering.monotonic
    try:
        return _ATOMIC_ORDERINGS[order]
    except KeyError:
        raise ValueError(
            f"bad order {order!r}; expected None or one of {sorted(_ATOMIC_ORDERINGS)}"
        ) from None


def _as_value(v: Union[int, ArithValue]) -> ir.Value:
    # Coerce python int / ArithValue / raw ir value to a raw ir value (bare int -> i32; pass typed for i64).
    if isinstance(v, int):
        return std_arith.constant(fx.T.i32, v)
    return fx.as_ir_value(v)


def memory_fence(order: Optional[str] = None, scope: Optional[str] = None) -> None:
    order_enum = _unwrap_order(order)
    llvm.fence(order_enum, syncscope=_unwrap_scope("agent" if scope is None else scope))


def elem_ptr(
    base: Union[int, ArithValue],
    idx: Union[int, ArithValue],
    space: Union[int, str],
    elem_bytes: int = 4,
) -> ir.Value:
    ptr = create_llvm_ptr(base, _unwrap_space(space))
    idx_val = fx.as_ir_value(idx)
    if isinstance(idx_val.type, ir.IndexType):
        idx_val = std_arith.IndexCastOp(fx.T.i64, idx_val).result
    elif isinstance(idx_val.type, ir.IntegerType) and idx_val.type.width < 64:
        idx_val = std_arith.ExtSIOp(fx.T.i64, idx_val).result
    byte_off = std_arith.MulIOp(idx_val, std_arith.constant(fx.T.i64, elem_bytes)).result
    return get_element_ptr(ptr, byte_offset=byte_off, elem_type=fx.T.i8)


def atomic_add(
    base: Union[int, ArithValue],
    offset: Union[int, ArithValue],
    val: Union[int, ArithValue],
    scope: str = "agent",
    space: Union[int, str] = "global",
    order: str = "relaxed",
) -> ArithValue:
    val = _as_value(val)
    elem_bytes = val.type.width // 8
    ptr = elem_ptr(base, offset, space, elem_bytes)
    res = llvm.atomicrmw(
        llvm.AtomicBinOp.add,
        ptr,
        val,
        _unwrap_order(order),
        syncscope=_unwrap_scope(scope),
        alignment=elem_bytes,
    )
    return fx.arith.ArithValue(res, signed=True)


def ld(
    base: Union[int, ArithValue],
    offset: Union[int, ArithValue],
    *,
    scope: str = "agent",
    space: Union[int, str] = "global",
    order: str = "relaxed",
    dtype: Optional[object] = None,
) -> ArithValue:
    if dtype is None:
        dtype = fx.T.i32
    elif hasattr(dtype, "ir_type"):
        dtype = dtype.ir_type
    elem_bytes = dtype.width // 8
    ptr = elem_ptr(base, offset, space, elem_bytes)
    op = llvm.LoadOp(
        dtype,
        ptr,
        ordering=_unwrap_order(order),
        syncscope=_unwrap_scope(scope),
        alignment=elem_bytes,
    )
    return fx.arith.ArithValue(op.result, signed=True)


def st(
    base: Union[int, ArithValue],
    offset: Union[int, ArithValue],
    val: Union[int, ArithValue],
    *,
    scope: str = "agent",
    space: Union[int, str] = "global",
    order: str = "relaxed",
) -> None:
    val = _as_value(val)
    elem_bytes = val.type.width // 8
    ptr = elem_ptr(base, offset, space, elem_bytes)
    llvm.StoreOp(
        val, ptr, ordering=_unwrap_order(order), syncscope=_unwrap_scope(scope), alignment=elem_bytes
    )


def copy_warp(
    dst: Union[int, ArithValue],
    src: Union[int, ArithValue],
    nbytes: int,
    dst_off: Union[int, ArithValue] = 0,
    src_off: Union[int, ArithValue] = 0,
    load_cache_modifier: int = 0,
    store_cache_modifier: int = 0,
    warp: int = _WARP,
) -> None:
    def _addr_i64(addr: Union[int, ArithValue]) -> ArithValue:
        if isinstance(addr, int):
            return fx.Int64(addr)
        v = fx.as_ir_value(addr)
        if isinstance(v.type, ir.IndexType):
            v = std_arith.IndexCastOp(fx.T.i64, v).result
        elif isinstance(v.type, ir.IntegerType) and v.type.width < 64:
            v = std_arith.ExtSIOp(fx.T.i64, v).result
        return fx.arith.ArithValue(v, signed=True)

    def _copy_operand(
        operand: Union[int, ArithValue], word_off: Union[int, ArithValue], nbytes: int
    ) -> Tuple[ArithValue, ArithValue]:
        if "ptr" in str(fx.as_ir_value(operand).type):
            return operand, fx.Int32(word_off) if isinstance(word_off, int) else word_off
        base = _addr_i64(operand) + _addr_i64(word_off) * fx.Int64(_I32_BYTES)
        return create_buffer_resource_from_addr(base, num_records_bytes=nbytes), fx.Int32(0)

    assert nbytes % (_COPY_VEC_I32 * _I32_BYTES) == 0, "copy_warp nbytes must be a multiple of 16"
    cols = warp * _COPY_VEC_I32
    num_full_chunks = nbytes // _I32_BYTES // cols
    tail_words = nbytes // _I32_BYTES - num_full_chunks * cols
    # A ragged tail parks its idle lanes' stores one row past the end, which only the
    # num_records of an address-built dst resource turns into a dropped store.
    assert not tail_words or "ptr" not in str(fx.as_ir_value(dst).type), (
        "a ragged copy needs dst as an address"
    )
    src, src_off = _copy_operand(src, src_off, nbytes)
    dst, dst_off = _copy_operand(dst, dst_off, nbytes)
    lane_off = (fx.thread_idx.x % fx.Int32(warp)) * fx.Int32(_COPY_VEC_I32)
    offs = [fx.Int32(c * cols) + lane_off for c in range_constexpr(num_full_chunks)]
    load_offs = list(offs)
    if tail_words:
        in_tail = lane_off < fx.Int32(tail_words)
        tail_off = fx.Int32(num_full_chunks * cols) + lane_off
        load_offs.append(arith.select(in_tail, tail_off, fx.Int32(0)))
        offs.append(arith.select(in_tail, tail_off, fx.Int32(nbytes // _I32_BYTES)))
    vals = [
        buffer_load(
            src, src_off + o, vec_width=_COPY_VEC_I32, dtype=fx.T.i32, cache_modifier=load_cache_modifier
        )
        for o in load_offs
    ]
    for o, v in zip(offs, vals):
        buffer_store(v, dst, dst_off + o, cache_modifier=store_cache_modifier)


def tdm_move_bytes(store: bool, lds_addr, global_addr, num_bytes: int, cache_policy: int = 0) -> None:
    """One Tensor Data Mover op of the calling wave: ``num_bytes`` (a multiple of 8) between LDS byte address
    ``lds_addr`` (i32) and global ``global_addr`` (i64), both wave-uniform, as a 1 x n tile of 8-byte
    elements; ``store`` moves LDS -> global. Completion is ``tdm_ops.tensor_wait``. The op is followed by an
    ``s_wait_xcnt 0`` until it has read its descriptor: the compiler emits none and may rewrite the
    descriptor's SGPRs right after the op."""
    elems = num_bytes // 8
    assert num_bytes % 8 == 0 and 0 < elems < (1 << 15)
    i32 = fx.T.i32
    addr = fx.arith.ArithValue(fx.as_ir_value(global_addr), signed=False)
    lo = fx.arith.trunci(i32, fx.as_ir_value(addr))
    hi = fx.arith.ArithValue(fx.arith.trunci(i32, fx.as_ir_value(addr >> fx.Int64(32))), signed=False)
    hi = hi | fx.Int32(-(1 << 31))  # descriptor type 2 in [31:30]
    group0 = vector.from_elements(
        fx.T.vec(4, i32), [fx.as_ir_value(v) for v in (fx.Int32(1), lds_addr, lo, hi)]
    )
    words = (
        3 << 16,  # 8-byte elements
        elems << 16,  # tensor dim0 [15:0]
        1 << 16,  # tensor dim0 [31:16] = 0, tensor dim1 = 1
        elems << 16,  # tile dim0
        1,  # tile dim1
        elems,  # dim0 stride
        0,
        0,
    )
    group1 = vector.from_elements(fx.T.vec(8, i32), [fx.as_ir_value(fx.Int32(w)) for w in words])
    desc = tdm_ops.TDMDescriptor2D(dgroup0=group0, dgroup1=group1)
    (tdm_ops.tensor_store_2d if store else tdm_ops.tensor_load_2d)(desc, cache_policy=cache_policy)
    llvm.inline_asm(
        res=None,
        operands_=[fx.as_ir_value(desc.dgroup0), fx.as_ir_value(desc.dgroup1)],
        asm_string="s_wait_xcnt 0x0",
        constraints="s,s,~{memory}",
        has_side_effects=True,
    )


def wave_match_rank(key: ArithValue):
    """``(rank, is_last)`` of this lane's i32 ``key`` within its hardware wave: how many lower lanes hold the same
    key, and whether no higher lane does. A negative key is no key (``is_last`` false). It goes by lane number, so
    unlike the values an atomic add returns it is the same in every run. Call it with every lane of the wave
    active: it reads the other lanes' keys."""
    lane = fx.Int32(fx.thread_idx.x) % fx.Int32(WAVE)
    rank = fx.Int32(0)
    num_after = fx.Int32(0)
    for other_lane in range(WAVE):
        same = _readlane_i32(key, fx.Int32(other_lane)) == key
        rank = rank + arith.select(same & (lane > fx.Int32(other_lane)), fx.Int32(1), fx.Int32(0))
        num_after = num_after + arith.select(same & (lane < fx.Int32(other_lane)), fx.Int32(1), fx.Int32(0))
    return rank, (key >= fx.Int32(0)) & (num_after == fx.Int32(0))


def ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _readfirstlane_i32(v):
    """Force a wave-uniform-in-value i32 into an SGPR via s_readfirstlane.

    A value the compiler's divergence analysis cannot prove uniform lands in VGPRs, and a
    buffer descriptor built from one puts every store behind a readfirstlane/saveexec
    waterfall. Pinning the value collapses the SRD to scalar regs and drops the waterfall."""
    op = rocdl.readfirstlane(res=_raw(v).type, src=_raw(v))
    return ArithValue(op.result if hasattr(op, "result") else op)


# The NT / NN weight, and the variable-K output, may come in up to this many segments (the launchers'
# segment arguments): each segment is a [G_s, ...] tensor holding groups [sum(G_0..G_{s-1}),
# sum(G_0..G_s)), e.g. an MoE layer's own experts and its replica slots (or their main_grads). Group g
# is addressed from one segment's pointer plus a 64-bit offset written into the TDM descriptor or the
# store address, so the segments may sit anywhere.
MAX_SEGMENTS = 4


def _segments(x, who: str, what: str, unit: int = 1):
    """``(ref, G, seg_args, n_segs)`` for a 3D tensor or a sequence of segments that agree in every dim
    but the first, in dtype, device and (if they hold groups) strides. ``ref`` is the first segment that
    holds groups, whose address and strides the kernel takes: it reaches group g at ``ref.data_ptr() +
    (g * group size + seg_delta(g)) * unit`` bytes. ``G`` is the total group count and ``seg_args`` the
    launchers' ``seg_first1..3, seg_delta1..3``, the offsets in ``unit`` bytes (0: the element size)."""
    if isinstance(x, torch.Tensor):
        return x, x.shape[0], (0, 0, 0, 0, 0, 0), 1
    segs = list(x)
    if not 1 <= len(segs) <= MAX_SEGMENTS:
        raise ValueError(f"{who}: 1 to {MAX_SEGMENTS} {what} segments, got {len(segs)}")
    # An empty segment is never read, and its strides are whatever the allocator left.
    ref = next((s for s in segs if s.dim() == 3 and s.shape[0] > 0), segs[0])
    for s in segs:
        if s.dim() != 3 or s.shape[1:] != ref.shape[1:] or (s.shape[0] and s.stride() != ref.stride()):
            raise ValueError(
                f"{who}: {what} segments must be 3D and agree in shape and strides but for the "
                f"group count; got {tuple(s.shape)} / {tuple(s.stride())} against "
                f"{tuple(ref.shape)} / {tuple(ref.stride())}"
            )
        if s.dtype != ref.dtype or s.device != ref.device:
            raise ValueError(f"{who}: {what} segments differ in dtype or device")
        if s.shape[0] and s.data_ptr() % 16:
            raise ValueError(f"{who}: every {what} segment must be 16-byte aligned")
    grp_bytes = ref.stride(0) * ref.element_size()
    unit = unit or ref.element_size()
    # The segments before `ref` are empty, so `ref` starts at group 0 and its own offset is 0.
    base = ref.data_ptr()
    firsts, deltas, G = [], [], segs[0].shape[0]
    for s in segs[1:]:
        firsts.append(G)
        # Exact: every address and the group size are multiples of 16 bytes and unit divides 16.
        deltas.append((s.data_ptr() - base - G * grp_bytes) // unit)
        G += s.shape[0]
    # Unused slots are never read (`n_segs` gates them at compile time).
    pad = MAX_SEGMENTS - len(segs)
    return ref, G, tuple(firsts + [0] * pad + deltas + [0] * pad), len(segs)
