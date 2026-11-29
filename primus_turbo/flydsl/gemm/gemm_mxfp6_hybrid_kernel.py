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

"""MXFP6 (A6W6) dense NT GEMM for gfx950: C[M, N] = A[M, K] @ B[N, K]^T (+ bias), bf16 out.

Both operands are E2M3 (FP6) with one E8M0 scale per 32 K values; the product is the
16x16x128 ``v_mfma_scale_f32_16x16x128_f8f6f4`` MFMA, accumulated in fp32 one K128 step at a
time and rounded once (RNE) to bf16. With ``bias`` the store computes fp32(acc) + fp32(bias)
and rounds once.

Operand layouts
---------------
The MFMA takes a 6-VGPR FP6 operand: a lane holds 32 consecutive K values of one row as a
24-byte little-endian 6-bit stream (value i at bits 6i..6i+5). The kernel reads it as two
planes: C0 = bytes 0-15 of each 32-value group (``ds_read_b128``) and C1 = bytes 16-23
(``ds_read_b64``).

* ``layout="aiter"`` (the public entry, ``gemm_mxfp6_hybrid_flydsl_kernel``): AITER's
  ``mxfp6_c0c1_256_padk2`` blobs, what ``aiter.quant_mxfp6_gemm`` returns for ``aiter.gemm_a6w6``.
  Per 256-row tile and K128 step one 24 KiB unit [C0 16 KiB | C1 8 KiB], already in MFMA lane
  order, ``ceil(K, 128) / 128 + 2`` steps per tile row (the last two are padding); scales one
  1 KiB unit per (tile, step). Rows are padded to 256 by the packer, so M is free.
* ``layout="kblk"`` (``gemm_mxfp6_kblk_hybrid_flydsl_kernel``): the planes as row tensors, K128
  blocked (C0 ``[M/16, K/128, 16, 64]``, C1 ``[M/32, K/128, 32, 32]``, see ``kblk_planes``),
  so each LDS-DMA instruction reads one contiguous KiB; scales in the MXFP4 kernel's packed
  layout (``preshuffle_mxfp6_scales``). The LDS image is swizzled for conflict-free reads.

Kernel
------
256x256 output tile, 4 waves (2x2), a wave owns 128 rows x (2 x 64) columns: 8x8 MFMA quads,
256 fp32 accumulators in AGPRs. The K loop runs K128 steps through three LDS stages
(144 KiB) with the global->LDS DMA of step b+3 issued during step b; every ``s_waitcnt`` is
derived from an issue-order model of the vmcnt / lgkmcnt counters, not from timing. Two
steps share one packed scale load (two VGPR sets, ping-pong). Steady-state steps form a
hardware loop with a 12-step period (3 stages x 2 scale sets x 2 steps). The C store
(``v_cvt_pk_bf16_f32`` + ``v_permlane16_swap`` + ``buffer_store_dwordx4``) is folded into the
last K128 step as the accumulators retire. The whole tile body is one inline-asm block. The block's text is written
by ``gemm_mxfp6_hybrid_asm`` (plain Python, shared pieces in ``gemm_mxfp6_hybrid_common``); this module is the
FlyDSL kernel around it and the host entries.

Wait states: LLVM's hazard recognizer does not look inside an inline-asm block, so the generator pads. It places no
``s_nop`` itself: the schedule is built without any, and the text ends in ``asm_block.fill_hazards``, which inserts the
smallest padding that satisfies the gfx950 rules of LLVM's ``GCNHazardRecognizer`` as ``asm_block.WaitStates`` models
them (MFMA result -> VALU / memory read, permlane operand, SALU write of M0 -> LDS-DMA). Where the order leaves a
pair short the model pads it (the first three accumulator reads of a no-bias epilogue, every ``v_permlane16_swap``,
the 36 prologue DMAs); everything else is already far enough apart. The wait states of earlier hand-placed versions
(5 around each swap, 32 before the last stores, M0 right before its DMA) are gone: LLVM has no rule for a permlane
result read by a store or a VALU result used as a buffer address, and the MFMA rule needs at most 8.

One tile per workgroup. (A persistent walk of several tiles per workgroup, the next tile's operands prefetched
across the boundary, was faster on an idle GPU for some shapes and lost badly when the GPU is shared with
communication kernels; neither entry used it and it is gone.)

Shape constraints (checked by the entries, see ``gemm_mxfp6_check_shape``): N % 256 == 0 and
K padded to 128 a multiple of 256; M is free in the
aiter layout, a multiple of 256 in kblk; the output and each operand below 2 GiB. Every
operand, scale and output buffer must start 16-byte aligned, the bias 4-byte aligned.

Compilation: one kernel serves every shape that passes the check, but the grid and the buffer
ranges are baked in at compile time, so each distinct (M, N, K) (and bias,
device) is compiled once and cached for the process. A caller with a varying token count M
pays one compile per new M. The kernel takes its operands as device addresses with the kernarg
layout of tensor arguments (``gemm_helper.address_kernel``), so a launch builds no tensor views and
FlyDSL packs integers.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T

# The scale repack is the MXFP4 kernel's preshuffle with every layout parameter given here (256 tile, B interleave
# off), so no MXFP4 default reaches it.
# The stock module, not the selector: FLUX_* settings must not swap a Flux fork or the P3 backend under the MXFP6 paths.
from primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock import (
    grouped_xcd_pid,
    preshuffle_mxfp4_scales_for_tile,
)
from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_asm import (
    AITER_PADK,
    AITER_SC_UNIT,
    AITER_UNIT,
    k_supported,
    mxfp6_hybrid_asm,
)
from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_common import (
    A0_STAGE,
    A1_STAGE,
    B0_STAGE,
    B1_STAGE,
    BM,
    BN,
    NS_A0,
    NS_A1,
    NS_B0,
    NS_B1,
    NSTAGE,
    NTA,
    NTB,
    c0_g2s_src,
    c0_read_off,
    c1_g2s_src,
    c1_read_off,
)
from primus_turbo.flydsl.utils import buffer_ops
from primus_turbo.flydsl.utils.gemm_helper_stock import (
    address_kernel,
    current_stream,
    ir_value,
)
from primus_turbo.flydsl.utils.prims import ceildiv, udiv, umod

__all__ = [
    "gemm_mxfp6_aiter_launch",
    "gemm_mxfp6_hybrid_flydsl_kernel",
    "gemm_mxfp6_kblk_hybrid_flydsl_kernel",
    "gemm_mxfp6_kblk_launch",
    "gemm_mxfp6_check_shape",
    "kblk_planes",
    "preshuffle_mxfp6_scales",
]


def _tile_order(M, N, K):
    """(group_m, group_n, num_xcds) of the tile order for an M x N x K GEMM: wide N (>= 96 tiles) in
    bands of N/8 tiles; big K bands on top (K >= 28672: bands of 2 over 16 XCD slots; K >= 11008: bands of 4); else
    groups of 4 tile rows. MXFP6's own table (it started as the MXFP4 GEMM's), so a change of the MXFP4 defaults
    does not move it."""
    nb = N // BN
    num_xcds = 8
    if nb >= 96:
        group_n = nb // 8
    elif K >= 28672:
        group_n = 2
        num_xcds = 16
    elif K >= 11008:
        group_n = 4
    else:
        group_n = 0
    return 4, group_n, num_xcds


# One workgroup per tile, one wave per SIMD.
_ATTRS = {
    "rocdl.flat_work_group_size": "256,256",
    "rocdl.waves_per_eu": 1,
}


# ── kernel factory ───────────────────────────────────────────────────────────


def _build_mxfp6_hybrid_kernel(*, K, mn, group_m=4, num_xcds=8, group_n=0, bias=False, layout="aiter"):
    """FlyDSL launch for (M, N, K), one tile per workgroup. ``K`` is the K the operands
    carry (aiter: the 128-padded K). The aiter layout takes any M (the store is bounds-checked
    by the C buffer resource); kblk needs M % 256 == 0."""
    NB = K // 128
    K128 = K // 128
    K2_0, K2_1 = K // 2, K // 4
    M, N = mn
    aiter_l = layout == "aiter"
    if not (K % 128 == 0 and N % BN == 0 and (aiter_l or M % BM == 0)):
        raise ValueError(
            f"the hybrid MXFP6 kernel needs K % 128 == 0, N % {BN} == 0 and (kblk) M % {BM} == 0: {(M, N, K)}"
        )
    n_pids = (ceildiv(M, BM), N // BN)
    grid = n_pids[0] * n_pids[1]
    ldc_b = N * 2
    blk = mxfp6_hybrid_asm(NB, K2_0, K2_1, ldc_b, bias, layout)
    asm, cons, st = blk.text, blk.constraints, blk.result_type
    NKP = NB + AITER_PADK  # aiter: K128 steps per tile row

    def _rsrc(addr, nbytes):
        return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)

    _anns = {
        "A0": fx.Array[fx.Float8E4M3FN, NSTAGE * A0_STAGE, 16],
        "A1": fx.Array[fx.Float8E4M3FN, NSTAGE * A1_STAGE, 16],
        "B0": fx.Array[fx.Float8E4M3FN, NSTAGE * B0_STAGE, 16],
        "B1": fx.Array[fx.Float8E4M3FN, NSTAGE * B1_STAGE, 16],
    }
    SharedStorageFp6P = fx.struct(type("SharedStorageFp6P_4w", (), {"__annotations__": _anns}))

    def _hybrid_body(A0, A1, B0, B1, C, A_scale, B_scale, c_m, c_n, Bias):
        lds = fx.SharedAllocator().allocate(SharedStorageFp6P).peek()
        lane_id = umod(fx.thread_idx.x, 64)
        wave_id = udiv(fx.thread_idx.x, 64)
        wave_m = udiv(wave_id, 2)
        wave_n = umod(wave_id, 2)
        lane16 = umod(lane_id, 16)
        g = udiv(lane_id, 16)

        def _lds(arr):
            return fx.Int32(fx.ptrtoint(arr.ptr))

        mb = [
            rocdl.readfirstlane(T.i32, _lds(a) + wave_id * fx.Int32(1024))
            for a in (lds.A0, lds.A1, lds.B0, lds.B1)
        ]
        if const_expr(aiter_l):
            # AITER units are already in MFMA lane order (16-row group: C0 1 KiB at 16 l, C1 512 B at
            # 8 l), and the DMA keeps them as they are: unswizzled, conflict-free linear reads.
            rd = [
                _lds(lds.A0) + wave_m * fx.Int32(8 * 1024) + lane_id * fx.Int32(16),
                _lds(lds.A1) + wave_m * fx.Int32(8 * 512) + lane_id * fx.Int32(8),
                _lds(lds.B0) + wave_n * fx.Int32(4 * 1024) + lane_id * fx.Int32(16),
                _lds(lds.B1) + wave_n * fx.Int32(4 * 512) + lane_id * fx.Int32(8),
            ]
            _v = wave_id * fx.Int32(1024) + lane_id * fx.Int32(16)  # step st adds st * 4096
            vo = [fx.Int32(_v + fx.Int32(s_ * 4096)) for s_ in range(NS_A0)]
            vo += [fx.Int32(_v + fx.Int32(s_ * 4096)) for s_ in range(NS_A1)]
            vo += [fx.Int32(_v + fx.Int32(s_ * 4096)) for s_ in range(NS_B0)]
            vo += [fx.Int32(_v + fx.Int32(s_ * 4096)) for s_ in range(NS_B1)]
            _ab = n_pids[0] * NKP * AITER_UNIT
            _bb = n_pids[1] * NKP * AITER_UNIT
            rs = [_rsrc(A0, _ab), _rsrc(A0, _ab), _rsrc(B0, _bb), _rsrc(B0, _bb)]
            sa_rsrc = _rsrc(A_scale, n_pids[0] * NKP * AITER_SC_UNIT)
            sb_rsrc = _rsrc(B_scale, n_pids[1] * NKP * AITER_SC_UNIT)
            scv = lane_id * fx.Int32(8)
            wA = rocdl.readfirstlane(T.i32, wave_m * fx.Int32(512))
            wB = rocdl.readfirstlane(T.i32, wave_n * fx.Int32(4))
        else:
            ra = wave_m * fx.Int32(NTA * 16) + lane16
            rb = wave_n * fx.Int32(NTB * 16) + lane16
            rd = [
                _lds(lds.A0) + c0_read_off(ra, g),
                _lds(lds.A1) + c1_read_off(ra, g),
                _lds(lds.B0) + c0_read_off(rb, g),
                _lds(lds.B1) + c1_read_off(rb, g),
            ]
            vo = (
                [fx.Int32(c0_g2s_src(lane_id, wave_id, s_, K2_0)) for s_ in range(NS_A0)]
                + [fx.Int32(c1_g2s_src(lane_id, wave_id, s_, K2_1)) for s_ in range(NS_A1)]
                + [fx.Int32(c0_g2s_src(lane_id, wave_id, s_, K2_0)) for s_ in range(NS_B0)]
                + [fx.Int32(c1_g2s_src(lane_id, wave_id, s_, K2_1)) for s_ in range(NS_B1)]
            )
            rs = [
                _rsrc(A0, M * K2_0),
                _rsrc(A1, M * K2_1),
                _rsrc(B0, N * K2_0),
                _rsrc(B1, N * K2_1),
            ]
            # the MXFP4 kernel's packed scale layout (``ScaleS2RPacked`` at 4 tiles per region)
            sa_rsrc = _rsrc(A_scale, n_pids[0] * 4 * K128 * 64 * 4)
            sb_rsrc = _rsrc(B_scale, n_pids[1] * 4 * K128 * 64 * 4)
            scv = lane_id * fx.Int32(16)
            wA = rocdl.readfirstlane(T.i32, wave_m * fx.Int32(K128 * 512))
            wB = rocdl.readfirstlane(T.i32, wave_n * fx.Int32(K128 * 512))
        srC = _rsrc(C, M * N * 2)  # bounds the store: rows >= M of a partial tile are dropped
        rg = udiv(lane_id, 16)  # lane column offset after the permlane swap: rg 0/1/2/3 -> 0/16/8/24
        col0 = wave_n * fx.Int32(NTB * 16) + umod(rg, 2) * fx.Int32(16) + udiv(rg, 2) * fx.Int32(8)
        vc = [
            (wave_m * fx.Int32(NTA * 16) + fx.Int32(ii * 16) + lane16) * fx.Int32(ldc_b) + col0 * fx.Int32(2)
            for ii in range(NTA)
        ]
        bm, bn = grouped_xcd_pid(
            fx.block_idx.x, c_m, c_n, BM, BN, group_m=group_m, num_xcds=num_xcds, group_n=group_n,
            n_pids=n_pids,
        )  # fmt: skip
        slots = [rocdl.readfirstlane(T.i32, bm + bn * fx.Int32(65536))]
        ins = rd + mb + vo + rs + [sa_rsrc, sb_rsrc, scv, wA, wB, srC] + vc + slots
        if const_expr(bias):
            ins = ins + [
                _rsrc(Bias, N * 2),
                (wave_n * fx.Int32(NTB * 16) + udiv(lane_id, 16) * fx.Int32(4)) * fx.Int32(2),
            ]
        _llvm.inline_asm(ir.Type.parse(st), [ir_value(x) for x in ins], asm, cons, has_side_effects=True)

    # Operands as device addresses, each followed by the zero block of the tensor argument it replaces
    # (``address_kernel``): AITER's blobs, the scale slabs and the bias are 1-D, kblk's planes and C 2-D.
    plane = 1 if aiter_l else 2
    operands = [("A0", plane), ("A1", plane), ("B0", plane), ("B1", plane), ("C", 2), ("A_scale", 1),
                ("B_scale", 1), ("c_m", 0), ("c_n", 0)]  # fmt: skip
    name = f"gemm_mxfp6_{layout}_hybrid"  # one symbol per variant
    kernel_gemm_mxfp6_hybrid = address_kernel(name, operands, lambda *v: _hybrid_body(*v, None))
    kernel_gemm_mxfp6_hybrid_bias = address_kernel(f"{name}_bias", operands + [("Bias", 1)], _hybrid_body)

    attrs = dict(_ATTRS)

    if bias:

        @flyc.jit
        def launch_mxfp6_hybrid_bias(
            A0: fx.Int64,
            A1: fx.Int64,
            B0: fx.Int64,
            B1: fx.Int64,
            C: fx.Int64,
            A_scale: fx.Int64,
            B_scale: fx.Int64,
            c_m: fx.Int32,
            c_n: fx.Int32,
            Bias: fx.Int64,
            stream: fx.Stream,
        ):
            kernel_gemm_mxfp6_hybrid_bias(
                A0, A1, B0, B1, C, A_scale, B_scale, c_m, c_n, Bias, value_attrs=attrs
            ).launch(grid=(grid, 1, 1), block=(256, 1, 1), stream=stream)

        return launch_mxfp6_hybrid_bias

    @flyc.jit
    def launch_mxfp6_hybrid(
        A0: fx.Int64,
        A1: fx.Int64,
        B0: fx.Int64,
        B1: fx.Int64,
        C: fx.Int64,
        A_scale: fx.Int64,
        B_scale: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_gemm_mxfp6_hybrid(A0, A1, B0, B1, C, A_scale, B_scale, c_m, c_n, value_attrs=attrs).launch(
            grid=(grid, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch_mxfp6_hybrid


# ── host side ────────────────────────────────────────────────────────────────

_LAUNCH_CACHE: dict = {}
_COMPILED: dict = {}
_MAX_BYTES = 1 << 31  # 32-bit buffer-resource ranges and SGPR byte offsets


def gemm_mxfp6_check_shape(m, n, k, *, layout="aiter"):
    """None if the kernel supports C[m, n] = A[m, k] @ B[n, k]^T, else the reason it does not.
    ``k`` is the logical K (aiter pads it to 128 in the blobs)."""
    if not all(isinstance(v, int) and v > 0 for v in (m, n, k)):
        return f"m, n, k must be positive ints, got {(m, n, k)}"
    if layout not in ("aiter", "kblk"):
        return f"layout must be 'aiter' or 'kblk', got {layout!r}"
    if n % BN:
        return f"N must be a multiple of {BN}, got {n}"
    if layout == "kblk":
        if m % BM:
            return f"layout='kblk' needs M a multiple of {BM}, got {m}"
        if k % 128:
            return f"layout='kblk' needs K a multiple of 128, got {k}"
    kp = ceildiv(k, 128) * 128
    NB = kp // 128
    if not k_supported(NB):
        return f"K padded to 128 must be a multiple of 256, got {kp} (K={k})"
    if m * n * 2 >= _MAX_BYTES:
        return f"the output (M*N*2 = {m * n * 2} bytes) must stay below 2 GiB"
    rows_bytes = max(ceildiv(m, BM), n // BN) * (NB + AITER_PADK) * AITER_UNIT
    if rows_bytes >= _MAX_BYTES:
        return f"an operand ({rows_bytes} bytes) must stay below 2 GiB"
    return None


# gemm_mxfp6_check_shape, cached for the per-call checks (a pure function of its arguments).
_check_shape = functools.lru_cache(maxsize=4096)(gemm_mxfp6_check_shape)


def _check_device(x, name, device, align=16):
    """Type, device, contiguity and the base alignment the kernel's loads and stores need:
    16 bytes for the operands, scales and output (dwordx4 LDS-DMA loads and stores), 4 for
    the bias. A contiguous view can still start at any byte, e.g. ``big[:, 1:]`` or a sliced
    byte blob."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    # (the integer compare first: a torch.device per tensor costs more than the rest of the checks)
    if not (x.is_cuda and x.get_device() == device.index) and x.device != device:
        raise ValueError(f"{name} is on {x.device}, expected {device}")
    if not x.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if x.data_ptr() % align:
        raise ValueError(f"{name} must start at a {align}-byte aligned address, got 0x{x.data_ptr():x}")


_ARCH: dict = {}  # device -> gcnArchName without features


def _require_gfx950(device):
    arch = _ARCH.get(device)
    if arch is None:
        arch = _ARCH[device] = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch != "gfx950":
        raise RuntimeError(f"the FlyDSL MXFP6 GEMM needs gfx950 (MI350/MI355), got {arch}")


def _check_bias_out(bias, out, m, n, device):
    if bias is not None:
        _check_device(bias, "bias", device, align=4)
        if bias.dtype != torch.bfloat16 or bias.numel() != n:
            raise ValueError(f"bias must be bf16 with N={n} elements, got {bias.dtype} {tuple(bias.shape)}")
    if out is not None:
        _check_device(out, "out", device)
        if out.dtype != torch.bfloat16 or tuple(out.shape) != (m, n):
            raise ValueError(f"out must be bf16 [{m}, {n}], got {out.dtype} {tuple(out.shape)}")


# (device index, layout, M, N, K, bias) -> compiled launch, for a launch whose shape was checked
_HOT: dict = {}


def _launch(layout, M, N, K, ptrs, bias_ptr, out_ptr, device) -> None:
    """``C = A @ B^T (+ bias)`` on device addresses: ``ptrs`` = (A0, A1, B0, B1, A_scale, B_scale) -- AITER's blobs
    (A0 = A1, B0 = B1) or kblk's planes --, the bias (or None) and C, all on ``device`` and checked by the caller.
    Launched on ``device``'s current stream; the first call per (M, N, K, layout, bias, device)
    checks the shape, builds and compiles the kernel (compiling runs it once), later calls only launch it."""
    has_bias = bias_ptr is not None
    args = (
        (*ptrs[:4], out_ptr, ptrs[4], ptrs[5], M, N)
        + ((bias_ptr,) if has_bias else ())
        + (current_stream(device),)
    )
    hot = (device.index, layout, M, N, K, has_bias)
    comp = _HOT.get(hot)
    if comp is not None and torch.cuda.current_device() == device.index:
        comp(*args)
        return
    why = _check_shape(M, N, K, layout=layout)
    if why is not None:
        raise ValueError(f"gemm_mxfp6 ({layout}) does not support M={M} N={N} K={K}: {why}")
    Kp = ceildiv(K, 128) * 128
    gm, gn, xcd = _tile_order(M, N, Kp)
    # The device too: an artefact is compiled and loaded under one device's context.
    key = (device.index, layout, M, N, Kp, gm, gn, xcd, has_bias)
    with torch.cuda.device(device):
        comp = _COMPILED.get(key)
        if comp is not None:
            comp(*args)
        else:
            launch = _LAUNCH_CACHE.get(key)
            if launch is None:
                launch = _build_mxfp6_hybrid_kernel(
                    K=Kp,
                    mn=(M, N),
                    group_m=gm,
                    num_xcds=xcd,
                    group_n=gn,
                    bias=has_bias,
                    layout=layout,
                )
                _LAUNCH_CACHE[key] = launch
            # beta = 0: the run compiling does is the launch
            comp = _COMPILED[key] = flyc.compile(launch, *args)
    if comp is not None:
        _HOT[hot] = comp


def gemm_mxfp6_aiter_launch(
    a: int, a_scale: int, b: int, b_scale: int, out: int, M: int, N: int, K: int, bias: "int | None",
    device: torch.device,
) -> None:  # fmt: skip
    """``gemm_mxfp6_hybrid_flydsl_kernel`` on device addresses, one tile per workgroup: AITER's blobs and scale blobs, C
    [M, N] and the bias (or None), on ``device``. The caller has checked them as that entry does."""
    _launch("aiter", M, N, K, (a, a, b, b, a_scale, b_scale), bias, out, device)


def gemm_mxfp6_kblk_launch(
    a_c0: int, a_c1: int, a_scale: int, b_c0: int, b_c1: int, b_scale: int, out: int, M: int, N: int, K: int,
    bias: "int | None", device: torch.device,
) -> None:  # fmt: skip
    """``gemm_mxfp6_kblk_hybrid_flydsl_kernel`` on device addresses, one tile per workgroup: the planes, the packed scale
    slabs, C [M, N] and the bias (or None), on ``device``. The caller has checked them as that entry does."""
    _launch("kblk", M, N, K, (a_c0, a_c1, b_c0, b_c1, a_scale, b_scale), bias, out, device)


def gemm_mxfp6_hybrid_flydsl_kernel(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    m: int,
    n: int,
    k: int,
    bias: "torch.Tensor | None" = None,
    out: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """C[m, n] (bf16) = A @ B^T (+ bias) for MXFP6 (E2M3, E8M0 per 32) operands in AITER's
    ``mxfp6_c0c1_256_padk2`` layout: ``a`` / ``a_scale`` and ``b`` / ``b_scale`` are the operand
    and scale blobs ``aiter.quant_mxfp6_gemm`` returns for the [m, k] and [n, k] inputs (any
    shape, uint8, contiguous, sizes as ``aiter.mxfp6_gemm_pack_size``). Same contract and
    bit-identical result as ``aiter.gemm_a6w6(a, b, a_scale, b_scale, m, n, k)`` (and its
    ``bias=`` where that aiter has one).

    ``bias``: optional bf16 [n], added as fp32(acc) + fp32(bias) with one rounding to bf16.
    ``out``: optional bf16 [m, n] contiguous output. Raises ValueError for shapes the kernel does not support (see
    ``gemm_mxfp6_check_shape``) and RuntimeError off gfx950."""
    tensors = dict(a=a, a_scale=a_scale, b=b, b_scale=b_scale)
    device = a.device if isinstance(a, torch.Tensor) else None
    for name, x in tensors.items():
        _check_device(x, name, device)
        if x.dtype not in (torch.uint8, torch.int8):
            raise ValueError(f"{name} must be a uint8 blob, got {x.dtype}")
    if device.type != "cuda":
        raise ValueError(f"operands must be on a GPU, got {device}")
    why = _check_shape(m, n, k, layout="aiter")
    if why is not None:
        raise ValueError(f"gemm_mxfp6_hybrid_flydsl_kernel does not support M={m} N={n} K={k}: {why}")
    nkp = ceildiv(k, 128) + AITER_PADK
    for name, x, rows in (("a", a, m), ("b", b, n)):
        sc = tensors[name + "_scale"]
        want = ceildiv(rows, BM) * nkp
        if x.numel() != want * AITER_UNIT or sc.numel() != want * AITER_SC_UNIT:
            raise ValueError(
                f"{name} / {name}_scale hold {x.numel()} / {sc.numel()} bytes; the [{rows}, {k}] "
                f"mxfp6_c0c1_256_padk2 blobs are {want * AITER_UNIT} / {want * AITER_SC_UNIT}"
            )
    _check_bias_out(bias, out, m, n, device)
    _require_gfx950(device)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    pa, pb = a.data_ptr(), b.data_ptr()
    bias_ptr = None if bias is None else bias.data_ptr()
    sc = (a_scale.data_ptr(), b_scale.data_ptr())
    _launch("aiter", m, n, k, (pa, pa, pb, pb, *sc), bias_ptr, out.data_ptr(), device)
    return out


def kblk_planes(c0, c1):
    """Row-major planes (C0 ``[rows, K/2]``, C1 ``[rows, K/4]`` uint8: bytes 0-15 / 16-23 of
    each 32-value group of a row) -> the K128-blocked planes ``layout="kblk"`` reads (C0
    ``[rows/16, K/128, 16, 64]``, C1 ``[rows/32, K/128, 32, 32]``, returned with the input shapes)."""
    R, K2 = c0.shape
    nb = K2 // 64
    b0 = c0.view(R // 16, 16, nb, 64).permute(0, 2, 1, 3).contiguous().view(R, K2)
    b1 = c1.view(R // 32, 32, nb, 32).permute(0, 2, 1, 3).contiguous().view(R, K2 // 2)
    return b0, b1


def preshuffle_mxfp6_scales(a_scale, b_scale, M, N, K):
    """E8M0 scales ``[M, K/32]`` / ``[N, K/32]`` -> the packed layout ``layout="kblk"`` reads:
    the MXFP4 kernel's preshuffle at the 256 tile with the B interleave off."""
    assert K % 256 == 0 and a_scale.shape[1] * 32 == K and b_scale.shape[1] * 32 == K
    return preshuffle_mxfp4_scales_for_tile(a_scale, b_scale, M, N, K, block_m=BM, block_n=BN, b_ilv=0)


def gemm_mxfp6_kblk_hybrid_flydsl_kernel(
    a_c0: torch.Tensor,
    a_c1: torch.Tensor,
    a_scale: torch.Tensor,
    b_c0: torch.Tensor,
    b_c1: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    bias: "torch.Tensor | None" = None,
    out: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """The same GEMM on ``layout="kblk"`` operands: K128-blocked planes from ``kblk_planes``
    (``a_c0`` [M, K/2], ``a_c1`` [M, K/4], same for B) and scales packed by
    ``preshuffle_mxfp6_scales``. M, N and K come from the planes."""
    planes = dict(a_c0=a_c0, a_c1=a_c1, b_c0=b_c0, b_c1=b_c1, a_scale=a_scale, b_scale=b_scale)
    device = a_c0.device if isinstance(a_c0, torch.Tensor) else None
    for name, x in planes.items():
        _check_device(x, name, device)
    for name in ("a_c0", "a_c1", "b_c0", "b_c1"):
        x = planes[name]
        if x.dtype not in (torch.uint8, torch.int8) or x.dim() != 2:
            raise ValueError(f"{name} must be a 2D uint8 plane, got {x.dtype} {tuple(x.shape)}")
    if device.type != "cuda":
        raise ValueError(f"operands must be on a GPU, got {device}")
    M, N, K = a_c0.shape[0], b_c0.shape[0], a_c0.shape[1] * 2
    for name, x, want in (
        ("a_c1", a_c1, (M, K // 4)),
        ("b_c0", b_c0, (N, K // 2)),
        ("b_c1", b_c1, (N, K // 4)),
    ):
        if tuple(x.shape) != want:
            raise ValueError(f"{name} must be {want} for A [{M}, {K}] and B [{N}, {K}], got {tuple(x.shape)}")
    why = _check_shape(M, N, K, layout="kblk")
    if why is not None:
        raise ValueError(f"gemm_mxfp6_kblk_hybrid_flydsl_kernel does not support M={M} N={N} K={K}: {why}")
    for name, x, rows in (("a_scale", a_scale, M), ("b_scale", b_scale, N)):
        if x.dtype != torch.int32 or x.numel() != rows * (K // 128):
            raise ValueError(
                f"{name} must be the int32 preshuffle_mxfp6_scales output ({rows * (K // 128)} "
                f"elements), got {x.dtype} with {x.numel()}"
            )
    _check_bias_out(bias, out, M, N, device)
    _require_gfx950(device)
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
    ptrs = tuple(x.data_ptr() for x in (a_c0, a_c1, b_c0, b_c1, a_scale, b_scale))
    bias_ptr = None if bias is None else bias.data_ptr()
    _launch("kblk", M, N, K, ptrs, bias_ptr, out.data_ptr(), device)
    return out
