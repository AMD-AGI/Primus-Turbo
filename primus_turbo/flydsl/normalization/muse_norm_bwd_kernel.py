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

"""FlyDSL backward of Muse Spark's compiled norm regions on gfx950 and gfx1250, with the norm weights' and residual
gates' gradients added into their ``main_grad`` (Primus ``muse_spark_norm_wgrad_accum``): the math and roundings of
Primus's ``compiled_norms.centered_norm_bwd_accum_math`` / ``gated_residual_bwd_accum_math``.

One workgroup (``waves`` waves; 32 lanes each on gfx1250, 64 on gfx950) owns ``rows`` consecutive rows; a lane holds
8-element vectors of a row. The two row reductions (the norm's statistics, then its gradient) are a wave shuffle tree
plus an LDS exchange across the waves, double-buffered by row parity. The row loop is unrolled and every row's loads
are issued one row ahead, under the previous row's reductions. Each workgroup writes its weight-gradient column sums
as fp32 partial rows; a second launch (Triton) reduces them, finishes the gate's gradient and adds the gradients,
rounded to the parameter's dtype, into ``main_grad``. The column sums run in a fixed order: deterministic, last bits
differ from Inductor's.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fmath
import torch
import triton
import triton.language as tl
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import const_expr
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue

from primus_turbo.flydsl.deep_ep.launch_cache import run_launcher
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
)
from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250

VEC = 8
CENTERED_ROWS, GATED_ROWS = 8, 16
# lanes per wave -> (centered, gated) waves per workgroup every supported width can fill
_WAVES = {32: (8, 16), 64: (4, 8)}
_GFX950_CUS = 256


def _lanes() -> int:
    """Lanes of a wave on the current GPU: 32 on gfx1250, 64 on gfx950."""
    return 32 if is_gfx1250() else 64


def _launch_shape(gated: bool, n_rows: int, h: int):
    """(rows, waves) per workgroup. gfx950 (measured at 2048 - 16384 rows): 16 rows while that leaves a workgroup per
    CU, else 8; the gated residual on 1024 threads where the width fills them."""
    lanes = _lanes()
    waves = _WAVES[lanes][gated]
    if lanes == 32:
        return (GATED_ROWS if gated else CENTERED_ROWS), waves
    if gated and h % (lanes * 16 * VEC) == 0:
        waves = 16
    return (16 if n_rows >= 16 * _GFX950_CUS else 8), waves


def muse_norm_bwd_supported(x: torch.Tensor) -> bool:
    """Whether both backward kernels take rows of ``x``: bf16 on CUDA, a width that whole 8-element vectors of every
    lane cover, a row count both workgroup sizes divide."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() >= 1 and (is_gfx950() or is_gfx1250())):
        return False
    lanes = _lanes()
    h = x.shape[-1]
    rows = x.numel() // max(h, 1)
    return (
        h % (lanes * max(_WAVES[lanes]) * VEC) == 0
        and rows % CENTERED_ROWS == 0
        and rows % GATED_ROWS == 0
    )


def _wave_sum(vs, lanes):
    s = ArithValue(_vector.reduction(fx.T.f32, _vector.CombiningKind.ADD, vs[0]))
    for v in vs[1:]:
        s = s.addf(ArithValue(_vector.reduction(fx.T.f32, _vector.CombiningKind.ADD, v)))
    o = 1
    while o < lanes:
        s = s.addf(ArithValue(s.shuffle_xor(o, lanes)))
        o *= 2
    return s


def _block_sum(red, slot, wave, val, waves):
    """The workgroup's sum of every wave's ``val`` (each wave's lanes hold the same value): one barrier.
    ``slot`` alternates so the next row's exchange cannot overwrite values still being read."""
    p = fx.add_offset(red.ptr, fx.make_int_tuple(fx.Int32(slot * waves) + wave))
    fx.make_view(p, fx.make_layout(1, 1)).store(Vec.from_elements([val], fx.Float32))
    fx.barrier()
    q = fx.add_offset(red.ptr, fx.make_int_tuple(fx.Int32(slot * waves)))
    v = Vec(fx.make_view(q, fx.make_layout(waves, 1)).load())
    s = v[0]
    for w in range(1, waves):
        s = s + v[w]
    return s.ir_value() if hasattr(s, "ir_value") else s


def _make_centered_bwd(h, eps, rows, waves, lanes):
    threads = lanes * waves
    nv = h // (threads * VEC)

    @flyc.kernel(name="muse_centered_norm_bwd", known_block_size=[threads, 1, 1])
    def kern(X: fx.Tensor, G: fx.Tensor, GAIN: fx.Tensor, DX: fx.Tensor, PART: fx.Tensor):
        @fx.struct
        class Smem:
            red: fx.Array[fx.Float32, 4 * waves, 16]

        red = fx.SharedAllocator().allocate(Smem).peek().red
        f32v, f32v4, bf16v = fx.T.vec(VEC, fx.T.f32), fx.T.vec(4, fx.T.f32), fx.T.vec(VEC, fx.T.bf16)
        bf16, f32 = fx.T.bf16, fx.T.f32
        t = fx.thread_idx.x
        bx, _, _ = fx.block_idx
        lane, wave = t % fx.Int32(lanes), t // fx.Int32(lanes)
        x_r, g_r, gain_r, dx_r, part_r = (
            create_buffer_resource(a, max_size=True) for a in (X, G, GAIN, DX, PART)
        )
        cols = [
            ((wave * fx.Int32(nv) + fx.Int32(k)) * fx.Int32(lanes) + lane) * fx.Int32(VEC) for k in range(nv)
        ]
        gain = [
            _vector.shuffle(
                buffer_load(gain_r, c, vec_width=4, dtype=f32),
                buffer_load(gain_r, c + fx.Int32(4), vec_width=4, dtype=f32),
                list(range(8)),
            )
            for c in cols
        ]
        zero = fx.arith.constant_vector(0.0, f32v)
        inv_h = fx.arith.constant(1.0 / h, type=f32)
        eps_s = fx.arith.constant(eps, type=f32)
        row0 = bx * fx.Int32(rows)
        acc = [zero for _ in range(nv)]

        def load(i):
            base = (row0 + fx.Int32(i)) * fx.Int32(h)
            return (
                [buffer_load(x_r, base + c, vec_width=VEC, dtype=bf16) for c in cols],
                [buffer_load(g_r, base + c, vec_width=VEC, dtype=bf16) for c in cols],
            )

        nxt = load(0)
        for i in range(rows):
            xs, gs = nxt
            if i + 1 < rows:
                nxt = load(i + 1)
            base = (row0 + fx.Int32(i)) * fx.Int32(h)
            xf = [fx.arith.extf(f32v, x) for x in xs]
            gf = [fx.arith.extf(f32v, g) for g in gs]
            ss = _block_sum(
                red, (i % 2) * 2, wave, waves=waves, val=_wave_sum([fx.arith.mulf(x, x) for x in xf], lanes)
            )
            r_s = fmath.rsqrt(fx.arith.addf(fx.arith.mulf(ss, inv_h), eps_s))
            r = _vector.broadcast(f32v, r_s)
            n = [fx.arith.mulf(x, r) for x in xf]
            acc = [fx.arith.addf(a, fx.arith.mulf(g, nn)) for a, g, nn in zip(acc, gf, n)]
            gn = [fx.arith.mulf(g, w) for g, w in zip(gf, gain)]
            s2 = _block_sum(
                red,
                (i % 2) * 2 + 1,
                wave,
                waves=waves,
                val=_wave_sum([fx.arith.mulf(a, b) for a, b in zip(gn, n)], lanes),
            )
            m = _vector.broadcast(f32v, fx.arith.mulf(s2, inv_h))
            for k, c in enumerate(cols):
                dx = fx.arith.mulf(r, fx.arith.subf(gn[k], fx.arith.mulf(n[k], m)))
                buffer_store(fx.arith.trunc_f(bf16v, dx), dx_r, base + c)
        pbase = bx * fx.Int32(h)
        for k, c in enumerate(cols):
            for half in (0, 1):
                buffer_store(
                    _vector.extract_strided_slice(f32v4, acc[k], [half * 4], [4], [1]),
                    part_r,
                    pbase + c + fx.Int32(half * 4),
                )

    return kern


@flyc.jit
def _launch_centered_bwd(
    X,
    G,
    GAIN,
    DX,
    PART,
    h: fx.Constexpr[int],
    n_rows: fx.Constexpr[int],
    rows: fx.Constexpr[int],
    eps: fx.Constexpr[float],
    waves: fx.Constexpr[int],
    lanes: fx.Constexpr[int],
    stream: fx.Stream,
):
    _make_centered_bwd(h, eps, rows, waves, lanes)(X, G, GAIN, DX, PART).launch(
        grid=(n_rows // rows, 1, 1), block=(lanes * waves, 1, 1), stream=stream
    )


@triton.jit
def _finish_kernel(PART, MAIN, n_parts, H, PARAM_DTYPE: tl.constexpr, BC: tl.constexpr, RB: tl.constexpr):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    cmask = cols < H
    acc = tl.zeros([RB, BC], dtype=tl.float32)
    for p0 in range(0, n_parts, RB):
        prow = p0 + tl.arange(0, RB)
        acc += tl.load(
            PART + prow[:, None].to(tl.int64) * H + cols[None, :],
            mask=(prow < n_parts)[:, None] & cmask[None, :],
            other=0.0,
        )
    dw = tl.sum(acc, axis=0)
    main = tl.load(MAIN + cols, mask=cmask, other=0.0).to(tl.float32)
    tl.store(MAIN + cols, (main + dw.to(PARAM_DTYPE).to(tl.float32)).to(MAIN.dtype.element_ty), mask=cmask)


_TL = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}


def _finish(part, main, param_dtype, bc=64, rb=64, warps=16):
    """``main += round(part.sum(0))`` (round: to the parameter's dtype) in one launch."""
    n_parts, h = part.shape
    _finish_kernel[(triton.cdiv(h, bc),)](
        part, main, n_parts, h, PARAM_DTYPE=_TL[param_dtype], BC=bc, RB=rb, num_warps=warps
    )


def muse_centered_norm_bwd_accum(
    x,
    gain,
    g,
    eps,
    main,
    param_dtype,
    rows_per_wg=None,
    finish_cfg=(64, 64, 16),
    waves=None,
):
    """``centered_norm_bwd_accum_math``: returns dx and adds round(dw) into ``main`` (``gain`` = the centered gain,
    fp32; ``param_dtype`` = the weight's dtype). The caller checks :func:`muse_norm_bwd_supported`."""
    h, lanes = x.shape[-1], _lanes()
    x2, g2 = x.reshape(-1, h).contiguous(), g.reshape(-1, h).contiguous()
    n_rows = x2.shape[0]
    rows, wv = _launch_shape(False, n_rows, h)
    rows_per_wg, waves = rows_per_wg or rows, waves or wv
    dx = torch.empty_like(x2)
    part = torch.empty(n_rows // rows_per_wg, h, dtype=torch.float32, device=x.device)
    run_launcher(
        _launch_centered_bwd,
        x2,
        g2,
        gain.float().contiguous(),
        dx,
        part,
        h,
        n_rows,
        rows_per_wg,
        float(eps),
        waves,
        lanes,
        torch.cuda.current_stream(x.device),
    )
    _finish(part, main, param_dtype, *finish_cfg)
    return dx.view(x.shape)


def _round_bf16(v, f32v, bf16v):
    return fx.arith.extf(f32v, fx.arith.trunc_f(bf16v, v))


def _make_gated_bwd(h, eps, inv_temp, rows, has_post, waves, lanes):
    threads = lanes * waves
    nv = h // (threads * VEC)

    @flyc.kernel(name="muse_gated_residual_bwd", known_block_size=[threads, 1, 1])
    def kern(
        B: fx.Tensor,
        RES: fx.Tensor,
        G: fx.Tensor,
        GATE: fx.Tensor,
        PGAIN: fx.Tensor,
        DB: fx.Tensor,
        DRES: fx.Tensor,
        PART: fx.Tensor,
    ):
        @fx.struct
        class Smem:
            red: fx.Array[fx.Float32, 4 * waves, 16]

        red = fx.SharedAllocator().allocate(Smem).peek().red
        f32v, f32v4, bf16v = fx.T.vec(VEC, fx.T.f32), fx.T.vec(4, fx.T.f32), fx.T.vec(VEC, fx.T.bf16)
        bf16, f32 = fx.T.bf16, fx.T.f32
        t = fx.thread_idx.x
        bx, _, _ = fx.block_idx
        lane, wave = t % fx.Int32(lanes), t // fx.Int32(lanes)
        b_r, res_r, g_r, gate_r, pg_r, db_r, dres_r, part_r = (
            create_buffer_resource(a, max_size=True) for a in (B, RES, G, GATE, PGAIN, DB, DRES, PART)
        )
        cols = [
            ((wave * fx.Int32(nv) + fx.Int32(k)) * fx.Int32(lanes) + lane) * fx.Int32(VEC) for k in range(nv)
        ]
        one = fx.arith.constant_vector(1.0, f32v)
        zero = fx.arith.constant_vector(0.0, f32v)
        floor = fx.arith.constant_vector(1e-3, f32v)
        itv = fx.arith.constant_vector(inv_temp, f32v)
        beta, alpha, pgain = [], [], []
        for c in cols:
            gate = _vector.shuffle(
                buffer_load(gate_r, c, vec_width=4, dtype=f32),
                buffer_load(gate_r, c + fx.Int32(4), vec_width=4, dtype=f32),
                list(range(8)),
            )
            w = fx.arith.mulf(gate, itv)
            # sigmoid(w) and sigmoid(-w), each from its own exp as the eager formula has them
            bt = fx.arith.divf(one, fx.arith.addf(one, fmath.exp(fx.arith.negf(w))))
            sm = fx.arith.divf(one, fx.arith.addf(one, fmath.exp(w)))
            beta.append(bt)
            alpha.append(fmath.sqrt(fx.arith.maximumf(fx.arith.mulf(sm, fx.arith.addf(one, bt)), floor)))
            if const_expr(has_post):
                pgain.append(
                    _vector.shuffle(
                        buffer_load(pg_r, c, vec_width=4, dtype=f32),
                        buffer_load(pg_r, c + fx.Int32(4), vec_width=4, dtype=f32),
                        list(range(8)),
                    )
                )
        inv_h = fx.arith.constant(1.0 / h, type=f32)
        eps_s = fx.arith.constant(eps, type=f32)
        row0 = bx * fx.Int32(rows)
        acc_a, acc_b, acc_p = ([zero] * nv for _ in range(3))

        def load(i):
            base = (row0 + fx.Int32(i)) * fx.Int32(h)
            return tuple(
                [buffer_load(r_, base + c, vec_width=VEC, dtype=bf16) for c in cols]
                for r_ in (b_r, res_r, g_r)
            )

        nxt = load(0)
        for i in range(rows):
            bs, rs, gs = nxt
            if i + 1 < rows:
                nxt = load(i + 1)
            base = (row0 + fx.Int32(i)) * fx.Int32(h)
            bf = [fx.arith.extf(f32v, v) for v in bs]
            rf = [fx.arith.extf(f32v, v) for v in rs]
            gf = [fx.arith.extf(f32v, v) for v in gs]
            if const_expr(has_post):
                u = [_round_bf16(fx.arith.mulf(b, p), f32v, bf16v) for b, p in zip(bf, pgain)]
            else:
                u = bf
            ss = _block_sum(
                red, (i % 2) * 2, wave, waves=waves, val=_wave_sum([fx.arith.mulf(x, x) for x in u], lanes)
            )
            r = _vector.broadcast(f32v, fmath.rsqrt(fx.arith.addf(fx.arith.mulf(ss, inv_h), eps_s)))
            n = [fx.arith.mulf(x, r) for x in u]
            post = [_round_bf16(x, f32v, bf16v) for x in n]
            for k, c in enumerate(cols):
                buffer_store(fx.arith.trunc_f(bf16v, fx.arith.mulf(alpha[k], gf[k])), dres_r, base + c)
            acc_a = [fx.arith.addf(a, fx.arith.mulf(g, x)) for a, g, x in zip(acc_a, gf, rf)]
            acc_b = [fx.arith.addf(a, fx.arith.mulf(g, x)) for a, g, x in zip(acc_b, gf, post)]
            d_post = [_round_bf16(fx.arith.mulf(bt, g), f32v, bf16v) for bt, g in zip(beta, gf)]
            s2 = _block_sum(
                red,
                (i % 2) * 2 + 1,
                wave,
                waves=waves,
                val=_wave_sum([fx.arith.mulf(a, b) for a, b in zip(d_post, n)], lanes),
            )
            m = _vector.broadcast(f32v, fx.arith.mulf(s2, inv_h))
            for k, c in enumerate(cols):
                d_u = fx.arith.mulf(r, fx.arith.subf(d_post[k], fx.arith.mulf(n[k], m)))
                if const_expr(has_post):
                    d_u = _round_bf16(d_u, f32v, bf16v)
                    acc_p[k] = fx.arith.addf(acc_p[k], fx.arith.mulf(d_u, bf[k]))
                    buffer_store(fx.arith.trunc_f(bf16v, fx.arith.mulf(d_u, pgain[k])), db_r, base + c)
                else:
                    buffer_store(fx.arith.trunc_f(bf16v, d_u), db_r, base + c)
        pbase = bx * fx.Int32(3 * h)
        sums = (acc_a, acc_b, acc_p) if has_post else (acc_a, acc_b)
        for j, acc in enumerate(sums):
            for k, c in enumerate(cols):
                for half in (0, 1):
                    buffer_store(
                        _vector.extract_strided_slice(f32v4, acc[k], [half * 4], [4], [1]),
                        part_r,
                        pbase + fx.Int32(j * h) + c + fx.Int32(half * 4),
                    )

    return kern


@flyc.jit
def _launch_gated_bwd(
    B,
    RES,
    G,
    GATE,
    PGAIN,
    DB,
    DRES,
    PART,
    h: fx.Constexpr[int],
    n_rows: fx.Constexpr[int],
    rows: fx.Constexpr[int],
    eps: fx.Constexpr[float],
    inv_temp: fx.Constexpr[float],
    has_post: fx.Constexpr[bool],
    waves: fx.Constexpr[int],
    lanes: fx.Constexpr[int],
    stream: fx.Stream,
):
    _make_gated_bwd(h, eps, inv_temp, rows, has_post, waves, lanes)(
        B, RES, G, GATE, PGAIN, DB, DRES, PART
    ).launch(grid=(n_rows // rows, 1, 1), block=(lanes * waves, 1, 1), stream=stream)


@triton.jit
def _gated_finish_kernel(
    PART,
    GATE,
    GATE_MAIN,
    POST_MAIN,
    n_parts,
    H,
    inv_temp,
    HAS_POST: tl.constexpr,
    GATE_DTYPE: tl.constexpr,
    POST_DTYPE: tl.constexpr,
    BC: tl.constexpr,
    RB: tl.constexpr,
):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    cmask = cols < H
    a = tl.zeros([RB, BC], dtype=tl.float32)
    b = tl.zeros([RB, BC], dtype=tl.float32)
    p = tl.zeros([RB, BC], dtype=tl.float32)
    for p0 in range(0, n_parts, RB):
        prow = p0 + tl.arange(0, RB)
        m = (prow < n_parts)[:, None] & cmask[None, :]
        base = PART + prow[:, None].to(tl.int64) * 3 * H + cols[None, :]
        a += tl.load(base, mask=m, other=0.0)
        b += tl.load(base + H, mask=m, other=0.0)
        if HAS_POST:
            p += tl.load(base + 2 * H, mask=m, other=0.0)
    d_alpha, d_beta = tl.sum(a, axis=0), tl.sum(b, axis=0)
    w = tl.load(GATE + cols, mask=cmask, other=0.0).to(tl.float32) * inv_temp
    beta = tl.sigmoid(w)
    sm = tl.sigmoid(-w)
    q = sm * (1.0 + beta)
    alpha = tl.sqrt(tl.maximum(q, 1e-3))
    d_q = tl.where(q >= 1e-3, d_alpha * 0.5 / alpha, 0.0)
    d_w = (d_beta + d_q * sm) * beta * (1.0 - beta) - d_q * (1.0 + beta) * sm * (1.0 - sm)
    gm = tl.load(GATE_MAIN + cols, mask=cmask, other=0.0).to(tl.float32)
    tl.store(
        GATE_MAIN + cols,
        (gm + (d_w * inv_temp).to(GATE_DTYPE).to(tl.float32)).to(GATE_MAIN.dtype.element_ty),
        mask=cmask,
    )
    if HAS_POST:
        pm = tl.load(POST_MAIN + cols, mask=cmask, other=0.0).to(tl.float32)
        dpw = tl.sum(p, axis=0)
        tl.store(
            POST_MAIN + cols,
            (pm + dpw.to(POST_DTYPE).to(tl.float32)).to(POST_MAIN.dtype.element_ty),
            mask=cmask,
        )


def muse_gated_residual_bwd_accum(
    branch,
    residual,
    gate,
    post_gain,
    g,
    temperature,
    eps,
    gate_main,
    post_main,
    post_dtype=None,
    rows_per_wg=None,
    finish_cfg=(64, 64, 16),
    waves=None,
):
    """``gated_residual_bwd_accum_math``: returns (d branch, d residual) and adds the gate's and the post-norm weight's
    rounded gradients into their ``main_grad`` (``post_gain`` None: a weightless post norm). The caller checks
    :func:`muse_norm_bwd_supported`."""
    h, lanes = branch.shape[-1], _lanes()
    b2, r2, g2 = (t.reshape(-1, h).contiguous() for t in (branch, residual, g))
    n_rows = b2.shape[0]
    rows, wv = _launch_shape(True, n_rows, h)
    rows_per_wg, waves = rows_per_wg or rows, waves or wv
    d_branch, d_res = torch.empty_like(b2), torch.empty_like(r2)
    part = torch.empty(n_rows // rows_per_wg, 3, h, dtype=torch.float32, device=branch.device)
    has_post = post_gain is not None
    # the gate as fp32 (Muse Spark keeps it fp32 in a bf16 model); its gradient is rounded to its own dtype
    gate_c = gate.float().contiguous()
    pgain = post_gain.float().contiguous() if has_post else gate_c
    run_launcher(
        _launch_gated_bwd,
        b2,
        r2,
        g2,
        gate_c,
        pgain,
        d_branch,
        d_res,
        part,
        h,
        n_rows,
        rows_per_wg,
        float(eps),
        1.0 / float(temperature),
        has_post,
        waves,
        lanes,
        torch.cuda.current_stream(branch.device),
    )
    bc, rb, w = finish_cfg
    _gated_finish_kernel[(triton.cdiv(h, bc),)](
        part,
        gate_c,
        gate_main,
        post_main if has_post else gate_main,
        part.shape[0],
        h,
        1.0 / float(temperature),
        HAS_POST=has_post,
        GATE_DTYPE=_TL[gate.dtype],
        POST_DTYPE=_TL[post_dtype or gate.dtype],
        BC=bc,
        RB=rb,
        num_warps=w,
    )
    return d_branch.view(branch.shape), d_res.view(residual.shape)


__all__ = ["muse_norm_bwd_supported", "muse_centered_norm_bwd_accum", "muse_gated_residual_bwd_accum"]
