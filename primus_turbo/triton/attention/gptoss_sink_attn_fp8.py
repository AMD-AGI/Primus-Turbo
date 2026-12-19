###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS sink attention in FP8 (e4m3fn) with per-tensor scaling: forward and backward (Triton, gfx1250).

Same semantics as gptoss_sink_attn (head dim 64, GQA, causal, optional left window, learned sink). Every GEMM of the
forward (Q K^T, P V) and of the backward (K Q^T, P^T dO, V dO^T, dS^T Q, Q K^T, dO V^T, dS K) runs on FP8 e4m3
operands with fp32 accumulation.

Scaling (per tensor; no block scales). Every scale but dO's (current by default, see dO) is delayed per attention
layer (Fp8AttnState: the amaxes this step's kernels record as per-program partials, reduced by one _fin_kernel launch
per pass into the next step's scales; a layer's first step takes current-scaling amax passes):
  * Q: the forward kernel reads the bf16 Q, casts it and writes the FP8 copy the backward reads.
  * K, V: one quantize pass (_kv_quant_kernel; GPTOSS_FP8_ATTN_KV_DELAYED=0: current scaling, amax + quant passes).
  * dO: the backward preprocess (with delta = rowsum(O dO) from the bf16 O / dO, and the sink gradient).
    dS's delta = rowsum(O deq(dO8)) of the dequantized dO8 (default; A4_DELTA_DO8=0: of the bf16 dO, as before), the
    dO the dP = dO8 V8^T products take, so dS = P (dP - delta) cancels consistently when one key dominates a row (with
    the bf16 dO, the dO cast error is left in dP - delta, and dQ / dK of near one-hot rows become cast noise). The sink
    gradient (-sum exp(sink - lse) delta: no dP term to cancel) keeps the bf16 delta.
    dO takes a current scale (this call's amax, one more pass over dO; default; A4_DO_CURRENT=0: the delayed one, as
    before). In a gradient burst (dO amax several x the previous call's) the delayed scale clamps the largest dO
    entries at 448: few entries, but most of dO's energy when the burst is heavy-tailed; dV = P^T dO8 loses it, and so
    do dQ / dK (with the bf16 delta, also inconsistently).
  * P: in [0, 1]; computed pre-multiplied by 2^8 (folded into the exp2 offset: free) and cast to e4m3; 2^-8 is folded
    back in the fp32 epilogue.
  * dS: 2x headroom (GPTOSS_FP8_ATTN_DS_MARGIN), amax recorded by the dQ kernel. The first step uses the bound
    |dS| <= 2 D amax(dO) amax(V). On top of it (GPTOSS_FP8_ATTN_DS_ROW=1, the default) the dQ kernel scales dS per
    query row and the dK / dV kernel dS^T per key row by an online power of two (fp8_attn_signs: per-row dS scale).
  Every e4m3 cast saturates (gfx1250's v_cvt_scalef32_pk8_fp8_f32 clamps to +-448: no min / max in the loops).
  O, dQ, dK, dV are written in bf16; the backward saves the FP8 Q / K / V (half the bf16 bytes).
Per score element the loops spend one fma before the exp2 (raw dot, folded scale, -m or NL = 8 - log2(e) lse from
the preprocess) and dS = P fma(dP, scale, ND) (ND = -ds_mul delta); the forward's row sums of P (full-causal layers,
A4_LSUM_FULL) are the exact vector-unit sum of the e4m3 P8 the PV product takes (p8, default); dot = one more WMMA
(P8 x ones, the original kernels'), p = the sum of the fp32 p.

Sign schemes (fp8_attn_signs, A4_SCHEME = plain / s1 / s4; default: the GEMMs' NUMBUG_SCHEME): the Scheme 1 / Scheme 4
launches are the _s4 kernels below (plain runs them at SCH 0, the same code as the original kernels). Per product:
  forward   Q K^T: sigma only (single WMMA, K = 64; A4_QK=0: plain); P V and the row sum P8 x ones (dot): P8 of key
            step j carries tau_j = sigma (-1)^j, C-negate through the online-softmax alpha multiply.
  dK / dV   K Q^T: as Q K^T; P^T dO (dV) and dS^T Q (dK): P^T8 / dS^T8 carry sigma_n (-1)^t, C-negate on the WMMA;
            V dO^T (dP): the V rows XOR'd once with their Scheme 4 sigma (single WMMA).
  dQ        Q K^T: as above; dO V^T (dP): the dO8 rows XOR'd once with sigma_i, which dS keeps; dS K (dQ): dS8 of step
            t carries tau_t = (-1)^t, C-negate on the WMMA.
The output of every chained product is multiplied by its last step sign (and sigma); the result is exact.
"""

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from .fp8_attn_signs import (
    DS_ROW, DS_ROW_FLOOR, PSIGN, PSIGN_CODES, QK_SIG, SALT_DKV, SALT_DPB, SALT_DQ, SALT_PV, SALT_QKB, SALT_QKF,
    SALT_QKQ, SCH, SGRAN, TUNED_DEFAULTS, CallSeed, _col, _cvt8, _ds_row_init, _ds_row_pow2, _ds_row_step,
    _ds_row_unscale, _pseed,
    _pseedw, _pst, _sb, _sig1, _sigk, _tile_word, _xsign8, register_kernels, S4_HASH, S4_TILE, check_tile_operands,
    content_word, tile_key_base,
)
from .gptoss_sink_attn import _empty_like_layout, _win
from .gptoss_sink_attn import supported as _bf16_supported

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
DS_MARGIN = float(os.environ.get("GPTOSS_FP8_ATTN_DS_MARGIN", "2.0"))


def _cfg(name, default):
    v = os.environ.get(name)
    return tuple(int(x) for x in v.split(",")) if v else default


# (BLOCK_M, BLOCK_N, num_warps, num_stages); fwd_win_packed: (BR, BLOCK_N, num_warps, num_stages)
CFG = {
    "fwd_full": _cfg("GPTOSS_FP8_ATTN_FWD_FULL", (128, 64, 4, 2)),
    "fwd_win": _cfg("GPTOSS_FP8_ATTN_FWD_WIN", (64, 32, 2, 2)),
    "fwd_win_packed": _cfg("GPTOSS_FP8_ATTN_FWD_WIN_PACKED", (16, 32, 4, 2)),
    "fwd_full_packed": _cfg("GPTOSS_FP8_ATTN_FWD_FULL_PACKED", (0, 64, 4, 2)),  # BR = 0: the per-head kernel
    "dkdv_full": _cfg("GPTOSS_FP8_ATTN_DKDV_FULL", (32, 128, 4, 3)),
    "dkdv_win": _cfg("GPTOSS_FP8_ATTN_DKDV_WIN", (16, 64, 2, 2)),
    # GQA-packed dK / dV: (BR, BLOCK_N, num_warps, num_stages), BR = 0: off (the per-head kernel above)
    "dkdv_packed_full": _cfg("GPTOSS_FP8_ATTN_DKDV_PACKED_FULL", (8, 64, 2, 2)),
    "dkdv_packed_win": _cfg("GPTOSS_FP8_ATTN_DKDV_PACKED_WIN", (8, 64, 2, 2)),
    # GQA-packed dQ: (BR, BLOCK_N, num_warps, num_stages), BR = 0: off
    "dq_packed_full": _cfg("GPTOSS_FP8_ATTN_DQ_PACKED_FULL", (16, 64, 4, 2)),
    "dq_packed_win": _cfg("GPTOSS_FP8_ATTN_DQ_PACKED_WIN", (16, 32, 4, 2)),
    "dq_full": _cfg("GPTOSS_FP8_ATTN_DQ_FULL", (64, 64, 4, 2)),
    "dq_win": _cfg("GPTOSS_FP8_ATTN_DQ_WIN", (64, 64, 4, 2)),
}
SWA_PACKED_FWD = os.environ.get("GPTOSS_FP8_ATTN_SWA_PACKED_FWD", "1") == "1"
# waves_per_eu per kernel kind (0: the compiler's choice): GPTOSS_FP8_ATTN_WPE_{FWD,DKDV,DQ}
# (full-causal launches only; MI455X: fwd 4, dq 3 measured best)
WPE = {k: int(os.environ.get("GPTOSS_FP8_ATTN_WPE_" + k.upper(), d)) for k, d in (("fwd", "4"), ("dkdv", "0"), ("dq", "3"))}


def _wpe(kind, win):
    return {"waves_per_eu": WPE[kind]} if WPE[kind] > 0 and win < 0 else {}


# S = Q K^T (forward, and its recomputation in the backward) from the bf16 Q / K, full-causal layers: the e4m3
# rounding of Q / K dominates the error of a peaked softmax; every other product stays e4m3. Saves the bf16 Q / K.
QK_BF16 = os.environ.get("GPTOSS_FP8_ATTN_QK_BF16", "0") == "1"
SUM_DOT = os.environ.get("GPTOSS_FP8_ATTN_SUM_DOT", "1") == "1"
KV_DELAYED = os.environ.get("GPTOSS_FP8_ATTN_KV_DELAYED", "1") == "1"
# dS's delta of the dequantized dO8 (the dP products' dO), default; A4_DELTA_DO8=0: of the bf16 dO (module doc: dO)
DELTA_DO8 = os.environ.get("A4_DELTA_DO8", "1") != "0"
# dO's scale from this call's amax (one amax pass), default; A4_DO_CURRENT=0: the previous call's (module doc: dO)
DO_CURRENT = os.environ.get("A4_DO_CURRENT", "1") != "0"
ONE_LOAD_DKDV = os.environ.get("GPTOSS_FP8_ATTN_ONE_LOAD_DKDV", "0") == "1"
ONE_LOAD_DQ = os.environ.get("GPTOSS_FP8_ATTN_ONE_LOAD_DQ", "0") == "1"
PRE_BM = int(os.environ.get("GPTOSS_FP8_ATTN_PRE_BM", "128"))
PRE_WARPS = int(os.environ.get("GPTOSS_FP8_ATTN_PRE_WARPS", "4"))

# Scheme 1 / 4 launch configuration (every option gives the same bits; the defaults are the measured best):
# waves_per_eu of the Scheme 1 / 4 window forward (0: the compiler's choice, as plain)
WIN_WPE = int(os.environ.get("A4_WIN_WPE", "0"))
# how dQ's dS8 takes tau_t (see _s4_dq_packed_steps)
DQ_SIGN = int(os.environ.get("A4_DQS", "1" if TUNED_DEFAULTS else "0"))
# per-kernel P8 sign mode (None: A4_PSIGN for all; codes as fp8_attn_signs.PSIGN_CODES) of the full forward, the
# window (packed) forward and dK / dV
PX_FWD, PX_WIN, PX_DKV = (PSIGN_CODES[os.environ[k]] if k in os.environ else (d if TUNED_DEFAULTS else None)
                          for k, d in (("A4_PSIGN_FWD", 1), ("A4_PSIGN_WIN", 1), ("A4_PSIGN_DKV", 0)))
# PSIGN neg, full forward: 1 = one pair loop + sigma < 0 peel / tail steps with static signs; 0 = sigma-versioned loops
NPEEL = int(os.environ.get("A4_NPEEL", "1"))
# where the forward hashes its seed word: 0 = ahead of the Q tile; 1 = after it, behind a scheduling barrier; 2 = in
# the block of the Q loads, the first program's scale / seed stores after the Q tile; 3 = as 2, those stores ahead
SEED_LATE = int(os.environ.get("A4_SEED_LATE", "0"))
# XBR mode per kernel (fp8_attn_signs._xbr): A4_XBR for all, or A4_XBR_{FWD,WIN,DQ,DKV}; default dQ only
XBR = int(os.environ.get("A4_XBR", "0"))
_XBR_KERNEL = {"A4_XBR_FWD": ("_s4_fwd_kernel", None), "A4_XBR_WIN": ("_s4_swa_fwd_packed_kernel", None),
               "A4_XBR_DQ": ("_s4_bwd_dq_packed_kernel", 1), "A4_XBR_DKV": ("_s4_bwd_dkdv_packed_kernel", None)}
XBR_MODES = {kn: (int(os.environ[e]) if e in os.environ else (d if TUNED_DEFAULTS and d is not None else XBR))
             for e, (kn, d) in _XBR_KERNEL.items()}
# forward row sum l: p8 = VALU sum of the e4m3 P8 (exact; the normalizer of exactly the P the PV product takes;
# full-causal default), dot = P8 x ones WMMA (the original kernels'; under Scheme 4 a one-signed residual remains),
# p = VALU sum of the fp32 p (window default; full-causal with GPTOSS_FP8_ATTN_SUM_DOT=0)
LSUM_FULL = {"p": 0, "dot": 1, "p8": 2}[os.environ.get("A4_LSUM_FULL", "p8" if SUM_DOT else "p")]
LSUM_WIN = {"p": 0, "p8": 2}[os.environ.get("A4_LSUM_WIN", "p")]
# the 1ce5c8e4-era plain kernels for every launch (plain only; the default runs plain through the _s4 kernels at SCH 0,
# which compile to the same code)
LEGACY = os.environ.get("GPTOSS_FP8_ATTN_LEGACY", "0") == "1"

CAP = None   # test hook (dict): fp8_attn_fwd / _bwd store their FP8 operands, scales and lse into it
DBG = None   # test hook (dict): raw (sign-corrected, unscaled) fp32 accumulators of the _s4 kernels: fwd [acc | l],
             # dkdv [dk | dv], dq [dq]; DBG_FS 1 / 2 forces every sigma to +1 / -1; DBG_NODPS: dK / dV's dP unsigned
DBG_FS = 0
DBG_NODPS = 0
DBG_OPS = 0   # also the bwd operands P^T8 / dS^T8 (dkdv) and dS8 (dq), unsigned by tau, [B H, S, S] fp32
# DBG_OPS = 2 (DBGM 3, the in-situ bias probe fp8_attn_probe): every product's operands for any SCH, as the accumulated
# product sees them: fwd also P8 [B H S, S] and alpha [B H S, key steps] (after [acc | l]); dS / dS^T with the per-row
# dS multiplier divided out; operand blocks zero-filled first (steps a program skips read as 0).


def _pxk(px):
    return PSIGN if px is None else px


def _wpe_s4win(win):
    return {"waves_per_eu": WIN_WPE} if WIN_WPE > 0 and win >= 0 and SCH > 0 else _wpe('fwd', win)


S4_KERNELS = ("_s4_fwd_kernel", "_s4_swa_fwd_packed_kernel", "_s4_bwd_dkdv_packed_kernel", "_s4_bwd_dq_packed_kernel")


def install_hooks():
    """the compile hooks of the Scheme 1 / 4 kernels (C-negate fold, P8 sign XOR / NEG, XBR); same bits without them,
    slower. Installed at import when a Scheme 1 / 4 run selects them (A4_CNEG_FOLD=0: off)."""
    register_kernels(fold=("_s4_bwd_dkdv_packed_kernel", "_s4_bwd_dq_packed_kernel"), p8=S4_KERNELS, xbr=XBR_MODES)


if SCH > 0 and os.environ.get("A4_CNEG_FOLD", "1") == "1":
    install_hooks()


# ----------------------------------------------------------------------------------------------
# amax / quantization / scale bookkeeping (per-program amax partials, reduced by _scale_kernel: no atomics)
# ----------------------------------------------------------------------------------------------


@triton.jit
def _amax_part_kernel(X, PART, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK * ITERS
    m = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs, mask=offs < N, other=0.0).to(tl.float32)
        m = tl.maximum(m, tl.abs(x))
    tl.store(PART + pid, tl.max(m, 0))


@triton.jit
def _scale_kernel(PART, N, DST, MODE: tl.constexpr, margin, BLOCK: tl.constexpr):
    """a = max(PART[:N]) (per-program amax partials: no atomics). MODE 0: DST = a / 448 (dequant scale), 1: DST =
    448 / (margin a) (quant multiplier), 2: DST = a; modes 0 / 1 keep DST when a == 0."""
    m = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, N, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        m = tl.maximum(m, tl.load(PART + offs, mask=offs < N, other=0.0))
    a = tl.max(m, 0)
    if MODE == 2:
        tl.store(DST, a)
    elif a > 0:
        if MODE == 0:
            tl.store(DST, a / 448.0)
        else:
            tl.store(DST, 448.0 / (margin * a))


@triton.jit
def _quant_kernel(X, Y, AMAX, SCALE, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """y = sat(x 448 / amax); SCALE (pid 0 writes it) = amax / 448, the dequant scale."""
    pid = tl.program_id(0)
    amax = tl.maximum(tl.load(AMAX), 1e-12)
    mul = 448.0 / amax
    if pid == 0:
        tl.store(SCALE, amax / 448.0)
    base = pid.to(tl.int64) * BLOCK * ITERS
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        msk = offs < N
        x = tl.load(X + offs, mask=msk, other=0.0).to(tl.float32) * mul
        x = tl.minimum(tl.maximum(x, -448.0), 448.0)
        tl.store(Y + offs, x.to(Y.dtype.element_ty), mask=msk)


@triton.jit
def _kv_quant_kernel(K, V, K8, V8, DEQ, SC, PART, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """K / V (same numel, dense) -> e4m3 with the delayed scales DEQ[4] / DEQ[5] (saturating; SC[1], SC[2] <- them,
    the scales of this step's copies) and this step's amax partials: PART[pid] (K), PART[nprog + pid] (V)."""
    pid = tl.program_id(0)
    kd = tl.load(DEQ + 4)
    vd = tl.load(DEQ + 5)
    if pid == 0:
        tl.store(SC + 1, kd)
        tl.store(SC + 2, vd)
    km = 1.0 / kd
    vm = 1.0 / vd
    base = pid.to(tl.int64) * BLOCK * ITERS
    ka = tl.zeros([BLOCK], dtype=tl.float32)
    va = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        msk = offs < N
        x = tl.load(K + offs, mask=msk, other=0.0).to(tl.float32)
        ka = tl.maximum(ka, tl.abs(x))
        tl.store(K8 + offs, (x * km).to(K8.dtype.element_ty), mask=msk)
        y = tl.load(V + offs, mask=msk, other=0.0).to(tl.float32)
        va = tl.maximum(va, tl.abs(y))
        tl.store(V8 + offs, (y * vm).to(V8.dtype.element_ty), mask=msk)
    tl.store(PART + pid, tl.max(ka, 0))
    tl.store(PART + tl.num_programs(0) + pid, tl.max(va, 0))


@triton.jit
def _fin_kernel(P0, N0, P1, N1, P2, N2, DEQ, I0: tl.constexpr, I1: tl.constexpr, I2: tl.constexpr,
                M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr, margin, BLOCK: tl.constexpr):
    """Program i: a = max(P_i[:N_i]) (amax partials) -> DEQ[I_i] = a / 448 (mode 0) or 448 / (margin a) (mode 1),
    kept when a == 0: every delayed-scale update of a step in one launch."""
    pid = tl.program_id(0)
    if pid == 0:
        P, N = P0, N0
    elif pid == 1:
        P, N = P1, N1
    else:
        P, N = P2, N2
    m = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, N, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        m = tl.maximum(m, tl.load(P + offs, mask=offs < N, other=0.0))
    a = tl.max(m, 0)
    if pid == 0:
        idx = I0
        mode = M0
    elif pid == 1:
        idx = I1
        mode = M1
    else:
        idx = I2
        mode = M2
    if a > 0:
        if mode == 0:
            tl.store(DEQ + idx, a / 448.0)
        else:
            tl.store(DEQ + idx, 448.0 / (margin * a))


@triton.jit
def _init_ds_kernel(DEQ, SC, D: tl.constexpr):
    """First step: dS multiplier from |2^8 dS| <= 2^8 2 D amax(dO) amax(V) (amax = 448 deq)."""
    bound = 256.0 * 2.0 * D * (tl.load(DEQ + 1) * 448.0) * (tl.load(SC + 2) * 448.0)
    tl.store(DEQ + 2, 448.0 / tl.maximum(bound, 1e-30))


def _dense(t):
    """t's storage is a dense permutation (so it can be processed flat)."""
    exp = 1
    for s, n in sorted(zip(t.stride(), t.shape)):
        if n == 1:
            continue
        if s != exp:
            return False
        exp *= n
    return True


_QB, _QI = 4096, 4


def _part(n, device):
    return torch.empty((n,), dtype=torch.float32, device=device)


def _scale(part, dst, mode, margin=1.0):
    _scale_kernel[(1,)](part, part.numel(), dst, MODE=mode, margin=margin, BLOCK=1024, num_warps=4)


def _amax_into(x, dst, mode):
    """dst <- f(amax(x)) (_scale_kernel's mode)."""
    N = x.numel()
    g = triton.cdiv(N, _QB * _QI)
    part = _part(g, x.device)
    _amax_part_kernel[(g,)](x, part, N, BLOCK=_QB, ITERS=_QI, num_warps=8)
    _scale(part, dst, mode)


def quant_fp8_current(xs, scale):
    """Per-tensor current scaling of each (dense) tensor of xs; scale[i] <- its dequant scale. FP8 copies with the
    input's strides."""
    amax = torch.empty((len(xs),), dtype=torch.float32, device=xs[0].device)
    for i, x in enumerate(xs):
        _amax_into(x, amax[i:], 2)
    outs = []
    for i, x in enumerate(xs):
        N = x.numel()
        y = torch.empty_strided(x.shape, x.stride(), dtype=FP8, device=x.device)
        _quant_kernel[(triton.cdiv(N, _QB * _QI),)](x, y, amax[i:], scale[i:], N, BLOCK=_QB, ITERS=_QI, num_warps=8)
        outs.append(y)
    return outs


class Fp8AttnState:
    """Per attention layer: deq = [Q dequant scale, dO dequant scale, dS quant multiplier, -, K dequant scale,
    V dequant scale, -, -] (fp32): the delayed scales, from the amaxes the previous step's kernels recorded (dO's is
    replaced by this call's amax in the backward, A4_DO_CURRENT, default); and the Scheme 4 call seed
    (fp8_attn_signs.CallSeed; layer: the index in its key, default creation order)."""

    def __init__(self, layer=None):
        self.deq = None
        self.seed = CallSeed(layer)
        self.q_init = self.do_init = self.kv_init = False
        self.nbp = None   # numbug probe: the inputs of the next call (gptoss_sink_attn_fp8 -> the Function's backward)

    def ensure(self, device):
        if self.deq is None:
            self.deq = torch.ones((8,), dtype=torch.float32, device=device)
        self.seed.ensure(device)


# ----------------------------------------------------------------------------------------------
# forward
# ----------------------------------------------------------------------------------------------


@triton.jit
def _fp8_fwd_kernel(
    Q, Q8, K, V, O, LSE, SINK, SC, DEQ, AMAX, K16,
    sqb, sqs, sqh, s8b, s8s, s8h, skb, sks, skh, svb, svs, svh, sob, sos, soh,
    S, H, G, sm_scale,
    WIN: tl.constexpr, HAS_SINK: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, SUM_DOT: tl.constexpr, QKB: tl.constexpr,
):
    """SUM_DOT: the row sums of P as one more (WMMA) product, P8 [BLOCK_M, BLOCK_N] x ones [BLOCK_N, 16] (every
    column the sum of the e4m3 P the PV product takes), instead of a VALU sum tree per tile."""
    nmb = tl.cdiv(S, BLOCK_M)
    pid = tl.program_id(0)
    nhb = tl.num_programs(0) // (nmb * H)
    pid_m = nmb - 1 - pid // (H * nhb)
    h = pid % H
    b = ((pid // H) % nhb).to(tl.int64)
    hk = h // G
    q_lo = pid_m * BLOCK_M
    offs_m = q_lo + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q_deq = tl.load(DEQ)
    if pid == 0:
        tl.store(SC, q_deq)
    if QKB:  # S = Q K^T from the bf16 Q / K (K16: K's strides)
        qk_scale = sm_scale * 1.4426950408889634
    else:
        qk_scale = sm_scale * 1.4426950408889634 * q_deq * tl.load(SC + 1)
    v_scale = tl.load(SC + 2)

    # Q: bf16 -> delayed-scaled e4m3 (saturating), its amax for the next step, the FP8 copy for the backward
    qb = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :])
    qf = qb.to(tl.float32)
    tl.store(AMAX + pid, tl.max(tl.max(tl.abs(qf), 1), 0))
    q = (qf * (1.0 / q_deq)).to(Q8.dtype.element_ty)
    tl.store(Q8 + b * s8b + h * s8h + offs_m[:, None] * s8s + offs_d[None, :], q)
    if QKB:
        q = qb
        k_base = K16 + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks
    else:
        k_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks
    v_base = V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :]

    # m_i carries the 2^8 P pre-scale: p = exp2(s - m) = 2^8 exp2(s - m_true); l and acc are both scaled
    if HAS_SINK:
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) + tl.load(SINK + h).to(tl.float32) * 1.4426950408889634 - 8.0
        l_i = tl.full([BLOCK_M], 256.0, dtype=tl.float32)
    else:
        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    if SUM_DOT:
        ones = tl.full([BLOCK_N, 16], 1.0, dtype=tl.float32).to(V.dtype.element_ty)
        lacc = tl.zeros([BLOCK_M, 16], dtype=tl.float32) + l_i[:, None]

    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        for start_n in range(lo, q_lo + BLOCK_M, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt)
            cols = start_n + offs_n
            ok = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] >= offs_m[:, None] - WIN)
            s = tl.where(ok, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
            v = tl.load(v_base + start_n * svs)
            p8 = p.to(v.dtype)
            if SUM_DOT:
                lacc = lacc * alpha[:, None] + tl.dot(p8, ones)
            else:
                l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p8, v)
            m_i = m_new
    else:
        for start_n in range(0, q_lo, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt)
            m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
            v = tl.load(v_base + start_n * svs)
            p8 = p.to(v.dtype)
            if SUM_DOT:
                lacc = lacc * alpha[:, None] + tl.dot(p8, ones)
            else:
                l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p8, v)
            m_i = m_new
        for start_n in range(q_lo, q_lo + BLOCK_M, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt)
            cols = start_n + offs_n
            s = tl.where(cols[None, :] <= offs_m[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
            v = tl.load(v_base + start_n * svs)
            p8 = p.to(v.dtype)
            if SUM_DOT:
                lacc = lacc * alpha[:, None] + tl.dot(p8, ones)
            else:
                l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p8, v)
            m_i = m_new

    if SUM_DOT:
        l_i = tl.max(lacc, 1)
    acc = acc * (v_scale / l_i)[:, None]
    tl.store(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :], acc.to(O.dtype.element_ty))
    tl.store(LSE + (b * H + h) * S + offs_m, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


@triton.jit
def _fwd_packed_steps(m_i, l_i, acc, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale, lo, hi,
                      WIN: tl.constexpr, MASK: tl.constexpr, BLOCK_N: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        kt = tl.load(k_base + start_n * sks)
        s = tl.dot(q, kt)
        if MASK:
            cols = start_n + offs_n
            if WIN >= 0:
                ok = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= rows[:, None] - WIN)
            else:
                ok = cols[None, :] <= rows[:, None]
            s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + start_n * svs)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    return m_i, l_i, acc


@triton.jit
def _fp8_swa_fwd_packed_kernel(
    Q, Q8, K, V, O, LSE, SINK, SC, DEQ, AMAX,
    sqb, sqs, sqh, s8b, s8s, s8h, skb, sks, skh, svb, svs, svh, sob, sos, soh,
    S, H, sm_scale,
    WIN: tl.constexpr, HAS_SINK: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    """Sliding-window forward, GQA-packed (as gptoss_swa_packed): BR query rows of the G q heads of one kv head."""
    pid_m = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    q_lo = pid_m * BR
    offs = tl.arange(0, G * BR)
    rows = q_lo + offs // G
    h = hk * G + offs % G
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q_deq = tl.load(DEQ)
    if (pid_m == 0) & (hk == 0) & (b == 0):
        tl.store(SC, q_deq)
    qk_scale = sm_scale * 1.4426950408889634 * q_deq * tl.load(SC + 1)
    v_scale = tl.load(SC + 2)
    qf = tl.load(Q + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :]).to(tl.float32)
    tl.store(AMAX + (b * tl.num_programs(1) + hk) * tl.num_programs(0) + pid_m, tl.max(tl.max(tl.abs(qf), 1), 0))
    q = tl.minimum(tl.maximum(qf * (1.0 / q_deq), -448.0), 448.0).to(Q8.dtype.element_ty)
    tl.store(Q8 + b * s8b + rows[:, None] * s8s + h[:, None] * s8h + offs_d[None, :], q)
    k_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks
    v_base = V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :]
    if HAS_SINK:
        m_i = tl.load(SINK + h).to(tl.float32) * 1.4426950408889634 - 8.0
        l_i = tl.full([G * BR], 256.0, dtype=tl.float32)
    else:
        m_i = tl.full([G * BR], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([G * BR], dtype=tl.float32)
    acc = tl.zeros([G * BR, D], dtype=tl.float32)
    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        m_i, l_i, acc = _fwd_packed_steps(m_i, l_i, acc, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                          lo, q_lo + BR, WIN, 1, BLOCK_N)
    else:
        diag_lo = (q_lo // BLOCK_N) * BLOCK_N
        m_i, l_i, acc = _fwd_packed_steps(m_i, l_i, acc, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                          0, diag_lo, WIN, 0, BLOCK_N)
        m_i, l_i, acc = _fwd_packed_steps(m_i, l_i, acc, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                          diag_lo, q_lo + BR, WIN, 1, BLOCK_N)
    acc = acc * (v_scale / l_i)[:, None]
    tl.store(O + b * sob + rows[:, None] * sos + h[:, None] * soh + offs_d[None, :], acc.to(O.dtype.element_ty))
    tl.store(LSE + (b * H + h) * S + rows, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


# ----------------------------------------------------------------------------------------------
# backward
# ----------------------------------------------------------------------------------------------


@triton.jit
def _fp8_bwd_pre_kernel(
    O, DO, DO8, LSE, DELTA, NL, SINK, DSP, SC, DEQ, AMAX,
    sob, sos, soh, sdb, sds, sdh, s8b, s8s, s8h,
    S, H,
    HAS_SINK: tl.constexpr, BLOCK_M: tl.constexpr, D: tl.constexpr, DQ8: tl.constexpr = 0,
):
    """delta = rowsum(O dO) (bf16 inputs, fp32; DQ8, A4_DELTA_DO8: dS's delta of the dequantized dO8 instead, the sink
    gradient's still of the bf16 dO), the dsink partials, dO quantized with the scale DEQ[1] (this call's amax,
    A4_DO_CURRENT, default; the delayed one with A4_DO_CURRENT=0; saturating; SC[3] <- it) and dO's amax for the next
    step."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    o = tl.load(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :]).to(tl.float32)
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :]).to(tl.float32)
    delta = tl.sum(o * do, 1)
    if DQ8:   # dS's delta: of the dO8 this kernel stores below (same cast), dequantized; the sink keeps the bf16 one
        dq8 = tl.minimum(tl.maximum(do * (1.0 / tl.load(DEQ + 1)), -448.0), 448.0).to(DO8.dtype.element_ty)
        delta_ds = tl.sum(o * (dq8.to(tl.float32) * tl.load(DEQ + 1)), 1)
    else:
        delta_ds = delta
    row = (b * H + h) * S + offs_m
    # what the dK / dV / dQ kernels add in their fmas: ND = -ds_mul delta, NL = 8 - log2(e) lse (2^8 P)
    tl.store(DELTA + row, -tl.load(DEQ + 2) * delta_ds)
    lse = tl.load(LSE + row)
    tl.store(NL + row, 8.0 - lse * 1.4426950408889634)
    do_deq = tl.load(DEQ + 1)
    if (pid_m == 0) & (h == 0) & (b == 0):
        tl.store(SC + 3, do_deq)
    tl.store(AMAX + (b * H + h) * tl.num_programs(0) + pid_m, tl.max(tl.max(tl.abs(do), 1), 0))
    d8 = tl.minimum(tl.maximum(do * (1.0 / do_deq), -448.0), 448.0)
    tl.store(DO8 + b * s8b + h * s8h + offs_m[:, None] * s8s + offs_d[None, :], d8.to(DO8.dtype.element_ty))
    if HAS_SINK:
        p = tl.exp(tl.load(SINK + h).to(tl.float32) - lse)
        nmb = tl.cdiv(S, BLOCK_M)
        tl.store(DSP + (b * H + h) * nmb + pid_m, -tl.sum(p * delta, 0))


@triton.jit
def _dkdv_steps(dk, dv, k, v, q_base, qn_base, do_base, dot_base, LSE, DELTA, row_base, offs_m, offs_n,
                sqs, sds, qk_scale, dp_scale, ds_mul, lo, hi, WIN: tl.constexpr, MASK: tl.constexpr,
                BLOCK_M: tl.constexpr):
    for start_m in range(lo, hi, BLOCK_M):
        qt = tl.load(q_base + start_m * sqs)
        rows = start_m + offs_m
        nl = tl.load(LSE + row_base + rows)  # 8 - log2(e) lse
        pt = tl.math.exp2(tl.fma(tl.dot(k, qt), qk_scale, nl[None, :]))  # 2^8 P^T
        if MASK:
            if WIN >= 0:
                ok = (offs_n[:, None] <= rows[None, :]) & (offs_n[:, None] >= rows[None, :] - WIN)
            else:
                ok = offs_n[:, None] <= rows[None, :]
            pt = tl.where(ok, pt, 0.0)
        do = tl.load(do_base + start_m * sds)
        dv += tl.dot(pt.to(do.dtype), do)
        nd = tl.load(DELTA + row_base + rows)  # -ds_mul delta
        # 2^8 ds_mul dS^T; the e4m3 cast saturates (gfx1250 v_cvt_scalef32_pk8_fp8_f32)
        d8 = pt * tl.fma(tl.dot(v, tl.load(dot_base + start_m * sds)), dp_scale, nd[None, :])
        dk += tl.dot(d8.to(do.dtype), tl.load(qn_base + start_m * sqs))
    return dk, dv


@triton.jit
def _fp8_bwd_dkdv_kernel(
    Q, K, V, DO, LSE, DELTA, DK, DV, SC, DEQ,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh,
    sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
    S, H, G, sm_scale,
    WIN: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    pid = tl.program_id(0)
    HK = H // G
    nnb = tl.cdiv(S, BLOCK_N)
    nhb = tl.num_programs(0) // (nnb * HK)
    pid_n = pid // (HK * nhb)
    hk = pid % HK
    b = ((pid // HK) % nhb).to(tl.int64)
    n_lo = pid_n * BLOCK_N
    offs_n = n_lo + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)  # dS quant multiplier (delayed)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul  # dS is formed directly in its quantized units

    k = tl.load(K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    v = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :])
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)

    m_start = (n_lo // BLOCK_M) * BLOCK_M
    m_diag_end = tl.minimum(((n_lo + BLOCK_N + BLOCK_M - 1) // BLOCK_M) * BLOCK_M, S)  # whole kv block visible after
    if WIN >= 0:
        m_end = tl.minimum(n_lo + BLOCK_N + WIN, S)
        m_end = ((m_end + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    else:
        m_end = S

    for g in range(0, G):
        h = hk * G + g
        q_base = Q + b * sqb + h * sqh + offs_d[:, None] + offs_m[None, :] * sqs  # Q^T [D, BM]
        qn_base = Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :]  # Q [BM, D]
        do_base = DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :]  # dO [BM, D]
        dot_base = DO + b * sdb + h * sdh + offs_d[:, None] + offs_m[None, :] * sds  # dO^T [D, BM]
        row_base = (b * H + h) * S
        if WIN >= 0:
            dk, dv = _dkdv_steps(dk, dv, k, v, q_base, qn_base, do_base, dot_base, LSE, DELTA, row_base, offs_m, offs_n,
                                 sqs, sds, qk_scale, dp_scale, ds_mul, m_start, m_end, WIN, 1, BLOCK_M)
        else:
            # the q blocks crossing the diagonal (masked), then the rest (no mask)
            dk, dv = _dkdv_steps(dk, dv, k, v, q_base, qn_base, do_base, dot_base, LSE, DELTA, row_base, offs_m, offs_n,
                                 sqs, sds, qk_scale, dp_scale, ds_mul, m_start, m_diag_end, WIN, 1, BLOCK_M)
            dk, dv = _dkdv_steps(dk, dv, k, v, q_base, qn_base, do_base, dot_base, LSE, DELTA, row_base, offs_m, offs_n,
                                 sqs, sds, qk_scale, dp_scale, ds_mul, m_diag_end, m_end, WIN, 0, BLOCK_M)

    dk = dk * (sm_scale * s_q / (ds_mul * 256.0))
    dv = dv * (s_do / 256.0)
    tl.store(DK + b * sdkb + hk * sdkh + offs_n[:, None] * sdks + offs_d[None, :], dk.to(DK.dtype.element_ty))
    tl.store(DV + b * sdvb + hk * sdvh + offs_n[:, None] * sdvs + offs_d[None, :], dv.to(DV.dtype.element_ty))


@triton.jit
def _dkdv_packed_steps(dk, dv, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs, offs_n, offs_d,
                       qk_scale, dp_scale, ds_mul, lo, hi, WIN: tl.constexpr, MASK: tl.constexpr, G: tl.constexpr,
                       BR: tl.constexpr, ONE_LOAD: tl.constexpr, Q16, QKB: tl.constexpr):
    hm = hk * G + offs % G
    for start_m in range(lo, hi, BR):
        rows = start_m + offs // G
        qrow = Q + b * sqb + rows * sqs + hm * sqh
        dorow = DO + b * sdb + rows * sds + hm * sdh
        r = (b * H + hm) * S + rows
        if QKB:  # S^T from the bf16 K / Q (k: bf16 here)
            qt = tl.load((Q16 + b * sqb + rows * sqs + hm * sqh)[None, :] + offs_d[:, None])
        elif ONE_LOAD:  # each Q / dO tile read once, its transpose from the same registers / LDS
            qm = tl.load(qrow[:, None] + offs_d[None, :])  # Q [M, D]
            qt = tl.trans(qm)
        else:
            qt = tl.load(qrow[None, :] + offs_d[:, None])  # Q^T [D, M]
        nl = tl.load(LSE + r)  # 8 - log2(e) lse
        pt = tl.math.exp2(tl.fma(tl.dot(k, qt), qk_scale, nl[None, :]))  # 2^8 P^T [BN, M]
        if MASK:
            if WIN >= 0:
                ok = (offs_n[:, None] <= rows[None, :]) & (offs_n[:, None] >= rows[None, :] - WIN)
            else:
                ok = offs_n[:, None] <= rows[None, :]
            pt = tl.where(ok, pt, 0.0)
        do = tl.load(dorow[:, None] + offs_d[None, :])  # [M, D]
        dv += tl.dot(pt.to(do.dtype), do)
        nd = tl.load(DELTA + r)  # -ds_mul delta
        # V dO^T [BN, M]; 2^8 ds_mul dS^T, the e4m3 cast saturates
        if ONE_LOAD and not QKB:
            dot_ = tl.trans(do)
        else:
            dot_ = tl.load(dorow[None, :] + offs_d[:, None])
            qm = tl.load(qrow[:, None] + offs_d[None, :])
        d8 = pt * tl.fma(tl.dot(v, dot_), dp_scale, nd[None, :])
        dk += tl.dot(d8.to(do.dtype), qm)
    return dk, dv


@triton.jit
def _fp8_bwd_dkdv_packed_kernel(
    Q, K, V, DO, LSE, DELTA, DK, DV, SC, DEQ, Q16, K16,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh,
    sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
    S, H, sm_scale,
    WIN: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    ONE_LOAD: tl.constexpr, QKB: tl.constexpr,
):
    """dK / dV of BLOCK_N keys of one kv head, GQA-packed: each step takes BR query rows of all G q heads (M = G BR
    rows, row m: query start + m // G, head hk G + m % G), so the P^T dO and dS^T Q dots reduce over M (>= 64, the
    FP8 WMMA K) and K / V are read once per kv block."""
    # kv-block major, largest work first (kv block 0 sees every query)
    pid = tl.program_id(0)
    HK = H // G
    nnb = tl.cdiv(S, BLOCK_N)
    nhb = tl.num_programs(0) // (nnb * HK)
    pid_n = pid // (HK * nhb)
    hk = pid % HK
    b = ((pid // HK) % nhb).to(tl.int64)
    n_lo = pid_n * BLOCK_N
    offs_n = n_lo + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    offs = tl.arange(0, G * BR)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul
    if QKB:
        qk_scale = sm_scale * 1.4426950408889634
        k = tl.load(K16 + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    else:
        k = tl.load(K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    v = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :])
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    lo = (n_lo // BR) * BR
    diag_end = tl.minimum(((n_lo + BLOCK_N + BR - 1) // BR) * BR, S)
    if WIN >= 0:
        hi = tl.minimum(((n_lo + BLOCK_N + WIN + BR - 1) // BR) * BR, S)
        dk, dv = _dkdv_packed_steps(dk, dv, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs,
                                    offs_n, offs_d, qk_scale, dp_scale, ds_mul, lo, hi, WIN, 1, G, BR, ONE_LOAD, Q16, QKB)
    else:
        dk, dv = _dkdv_packed_steps(dk, dv, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs,
                                    offs_n, offs_d, qk_scale, dp_scale, ds_mul, lo, diag_end, WIN, 1, G, BR, ONE_LOAD, Q16, QKB)
        dk, dv = _dkdv_packed_steps(dk, dv, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs,
                                    offs_n, offs_d, qk_scale, dp_scale, ds_mul, diag_end, S, WIN, 0, G, BR, ONE_LOAD, Q16, QKB)
    dk = dk * (sm_scale * s_q / (ds_mul * 256.0))
    dv = dv * (s_do / 256.0)
    tl.store(DK + b * sdkb + hk * sdkh + offs_n[:, None] * sdks + offs_d[None, :], dk.to(DK.dtype.element_ty))
    tl.store(DV + b * sdvb + hk * sdvh + offs_n[:, None] * sdvs + offs_d[None, :], dv.to(DV.dtype.element_ty))


@triton.jit
def _fp8_bwd_dq_kernel(
    Q, K, V, DO, LSE, DELTA, DQ, SC, DEQ, AMAX,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
    S, H, G, sm_scale,
    WIN: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    nmb = tl.cdiv(S, BLOCK_M)
    pid = tl.program_id(0)
    nhb = tl.num_programs(0) // (nmb * H)
    pid_m = nmb - 1 - pid // (H * nhb)
    h = pid % H
    b = ((pid // H) % nhb).to(tl.int64)
    hk = h // G
    q_lo = pid_m * BLOCK_M
    offs_m = q_lo + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul

    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :])
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :])
    row = (b * H + h) * S + offs_m
    nl = tl.load(LSE + row)
    nd = tl.load(DELTA + row)
    kt_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN]
    vt_base = V + b * svb + hk * svh + offs_d[:, None] + offs_n[None, :] * svs  # V^T [D, BN]
    kn_base = K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :]  # K [BN, D]
    dq = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    dsmax = tl.zeros([BLOCK_M], dtype=tl.float32)

    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
    else:
        # off-diagonal kv blocks: no mask
        for start_n in range(0, q_lo, BLOCK_N):
            kt = tl.load(kt_base + start_n * sks)
            vt = tl.load(vt_base + start_n * svs)
            p = tl.math.exp2(tl.fma(tl.dot(q, kt), qk_scale, nl[:, None]))
            ds = p * tl.fma(tl.dot(do, vt), dp_scale, nd[:, None])
            dsmax = tl.maximum(dsmax, tl.max(tl.abs(ds), 1))
            dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))
        lo = q_lo
    for start_n in range(lo, q_lo + BLOCK_M, BLOCK_N):
        kt = tl.load(kt_base + start_n * sks)
        vt = tl.load(vt_base + start_n * svs)
        p = tl.math.exp2(tl.fma(tl.dot(q, kt), qk_scale, nl[:, None]))
        cols = start_n + offs_n
        if WIN >= 0:
            ok = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] >= offs_m[:, None] - WIN)
        else:
            ok = cols[None, :] <= offs_m[:, None]
        p = tl.where(ok, p, 0.0)
        ds = p * tl.fma(tl.dot(do, vt), dp_scale, nd[:, None])
        dsmax = tl.maximum(dsmax, tl.max(tl.abs(ds), 1))
        dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))

    # amax of 2^8 dS (unscaled by ds_mul) for the next step's multiplier
    tl.store(AMAX + pid, tl.max(dsmax, 0) / ds_mul)
    dq = dq * (sm_scale * s_k / (ds_mul * 256.0))
    tl.store(DQ + b * sdqb + h * sdqh + offs_m[:, None] * sdqs + offs_d[None, :], dq.to(DQ.dtype.element_ty))


@triton.jit
def _dq_packed_steps(dq, dsmax, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nd, qk_scale,
                     dp_scale, lo, hi, WIN: tl.constexpr, MASK: tl.constexpr, BLOCK_N: tl.constexpr,
                     ONE_LOAD: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        if ONE_LOAD:
            kn = tl.load(kn_base + start_n * sks)
            kt = tl.trans(kn)
        else:
            kt = tl.load(kt_base + start_n * sks)
        vt = tl.load(vt_base + start_n * svs)
        p = tl.math.exp2(tl.fma(tl.dot(q, kt), qk_scale, nl[:, None]))
        if MASK:
            cols = start_n + offs_n
            if WIN >= 0:
                ok = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= rows[:, None] - WIN)
            else:
                ok = cols[None, :] <= rows[:, None]
            p = tl.where(ok, p, 0.0)
        ds = p * tl.fma(tl.dot(do, vt), dp_scale, nd[:, None])
        dsmax = tl.maximum(dsmax, tl.max(tl.abs(ds), 1))
        if not ONE_LOAD:
            kn = tl.load(kn_base + start_n * sks)
        dq += tl.dot(ds.to(kn.dtype), kn)
    return dq, dsmax


@triton.jit
def _fp8_bwd_dq_packed_kernel(
    Q, K, V, DO, LSE, DELTA, DQ, SC, DEQ, AMAX, Q16, K16,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
    S, H, sm_scale,
    WIN: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    ONE_LOAD: tl.constexpr, QKB: tl.constexpr,
):
    """dQ of BR query rows of the G q heads of one kv head (M = G BR rows, row m: query q_lo + m // G, head
    hk G + m % G): each K / V tile is read once for the G heads."""
    nmb = tl.cdiv(S, BR)
    HK = H // G
    pid = tl.program_id(0)
    nhb = tl.num_programs(0) // (nmb * HK)
    pid_m = nmb - 1 - pid // (HK * nhb)  # heaviest q blocks first
    hk = pid % HK
    b = ((pid // HK) % nhb).to(tl.int64)
    q_lo = pid_m * BR
    offs = tl.arange(0, G * BR)
    rows = q_lo + offs // G
    h = hk * G + offs % G
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul
    if QKB:  # S from the bf16 Q / K
        qk_scale = sm_scale * 1.4426950408889634
        q = tl.load(Q16 + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :])
    else:
        q = tl.load(Q + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :])
    do = tl.load(DO + b * sdb + rows[:, None] * sds + h[:, None] * sdh + offs_d[None, :])
    r = (b * H + h) * S + rows
    nl = tl.load(LSE + r)  # 8 - log2(e) lse
    nd = tl.load(DELTA + r)  # -ds_mul delta
    if QKB:
        kt_base = K16 + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN] (bf16)
    else:
        kt_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN]
    vt_base = V + b * svb + hk * svh + offs_d[:, None] + offs_n[None, :] * svs  # V^T [D, BN]
    kn_base = K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :]  # K [BN, D]
    dq = tl.zeros([G * BR, D], dtype=tl.float32)
    dsmax = tl.zeros([G * BR], dtype=tl.float32)
    diag_lo = (q_lo // BLOCK_N) * BLOCK_N  # kv tiles from here on cross the diagonal
    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        dq, dsmax = _dq_packed_steps(dq, dsmax, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nd,
                                     qk_scale, dp_scale, lo, q_lo + BR, WIN, 1, BLOCK_N, ONE_LOAD)
    else:
        dq, dsmax = _dq_packed_steps(dq, dsmax, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nd,
                                     qk_scale, dp_scale, 0, diag_lo, WIN, 0, BLOCK_N, ONE_LOAD)
        dq, dsmax = _dq_packed_steps(dq, dsmax, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nd,
                                     qk_scale, dp_scale, diag_lo, q_lo + BR, WIN, 1, BLOCK_N, ONE_LOAD)
    tl.store(AMAX + pid, tl.max(dsmax, 0) / ds_mul)
    dq = dq * (sm_scale * s_k / (ds_mul * 256.0))
    tl.store(DQ + b * sdqb + rows[:, None] * sdqs + h[:, None] * sdqh + offs_d[None, :], dq.to(DQ.dtype.element_ty))


# ----------------------------------------------------------------------------------------------
# the production launches (per-head full-causal forward, GQA-packed window forward, GQA-packed dK / dV and dQ) with
# SCH (0 plain = the original kernels bit for bit, 1 Scheme 1, 4 Scheme 4)
# ----------------------------------------------------------------------------------------------


@triton.jit
def _dbg_store(DBG, x, l, row, offs_d, NROW, D: tl.constexpr):
    """test dump: x [R, D] fp32 at DBG[row, :], l [R] (optional) at DBG[NROW * D + row]."""
    tl.store(DBG + row[:, None] * D + offs_d[None, :], x)
    if l is not None:
        tl.store(DBG + NROW * D + row, l)


@triton.jit
def _dbg_p8(DBG, DPO, DAO, drow, cols, pu, alpha, SD, NST, step):
    """probe dump (DBGM 3): pu [R, BN] (the unsigned e4m3 P8 of one key step, fp32) at DBG[DPO + drow * SD + cols],
    the step's softmax rescale alpha [R] at DBG[DAO + drow * NST + step]."""
    tl.store(DBG + DPO + drow[:, None] * SD + cols[None, :], pu)
    tl.store(DBG + DAO + drow * NST + step, alpha)


@triton.jit
def _dbg_ds(DBG, OFF, o2, du, rmu, DSR: tl.constexpr):
    """probe dump (DBGM 3): du = an unsigned e4m3 dS tile [R, C] (fp32) whose rows carry the per-row multiplier
    2^(rmu - 127) (DSR), stored at DBG[OFF + o2] with the multiplier divided out (exact: a power of two)."""
    if DSR:
        du = du * _ds_row_pow2(254 - rmu)[:, None]
    tl.store(DBG + OFF + o2, du)


@triton.jit
def _dbg_ops(DBG, OFF, OFF2, o2, pu, du, cmu, DSR: tl.constexpr):
    """probe dump (DBGM 3) of a dK / dV step: P^T8 at DBG[OFF + o2], dS^T8 (multiplier divided out) at DBG[OFF2 + o2]."""
    tl.store(DBG + OFF + o2, pu)
    _dbg_ds(DBG, OFF2, o2, du, cmu, DSR)


@triton.jit
def _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, start_n, sks, svs, offs_m, offs_n, qk_scale, qks,
                 WIN: tl.constexpr, MASK: tl.constexpr, LSUM: tl.constexpr, SCH: tl.constexpr, QKS: tl.constexpr,
                 PX: tl.constexpr, SGT: tl.constexpr = 0, NEG: tl.constexpr = -1, DBG=None, DPO=0, DAO=0, drow=None,
                 SD=0, NST=0, BNS=1, DBGM: tl.constexpr = 0):
    """one BLOCK_N key step of the forward. MASK 0: none, 1: causal (+ window if WIN >= 0). sg [BLOCK_M]: this step's
    operand sign (Scheme 1 / 4); returns the next step's sign (-sg). NEG 0 / 1: the step's sign is static (+ / -;
    PSIGN neg: folded into the P8 conversion), sg is passed through unchanged. DBGM 3 (probe dump, test only): the
    step's P8 unsigned by its tau [rows drow, keys] at DBG + DPO and alpha [rows, key step] at DBG + DAO."""
    kt = tl.load(k_base + start_n * sks)
    s = tl.dot(q, kt)
    if QKS:   # q carries the row sign: unsign in the score scale (qks = sigma_q qk_scale), before the mask
        if SGT == 0:
            s = s * qks[:, None]
    if MASK:
        cols = start_n + offs_n
        if WIN >= 0:
            ok = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] >= offs_m[:, None] - WIN)
        else:
            ok = cols[None, :] <= offs_m[:, None]
        if QKS:
            if SGT:   # s = sigma_q (q k): the masked score must map to -inf through the scale qks (< 0 when sigma_q < 0)
                s = tl.where(ok, s, qks * float("-inf"))
            else:
                s = tl.where(ok, s, float("-inf"))
        else:
            s = tl.where(ok, s, float("-inf"))
    if QKS:
        if SGT:   # tile sigma_q: a scalar qks on the original fma path; sigma_q < 0: the row max is the row min of s
            if qks > 0:
                ms = tl.max(s, 1)
            else:
                ms = tl.min(s, 1)
            m_new = tl.maximum(m_i, ms * qks - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(tl.fma(s, qks, -m_new[:, None]))
        else:
            m_new = tl.maximum(m_i, tl.max(s, 1) - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
    else:
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
    v = tl.load(v_base + start_n * svs)
    if SCH == 0:
        p8 = p.to(v.dtype)
        if LSUM == 1:
            lacc = lacc * alpha[:, None] + tl.dot(p8, ones)
        elif LSUM == 2:
            l_i = l_i * alpha + tl.sum(p8.to(tl.float32), 1)
        else:
            l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p8, v)
        if DBGM == 3:
            _dbg_p8(DBG, DPO, DAO, drow, start_n + offs_n, p8.to(tl.float32), alpha, SD, NST, start_n // BNS)
    else:
        if NEG >= 0:
            p8 = _cvt8(p, v.dtype, NEG)
        elif PX:
            p8 = _xsign8(p.to(v.dtype), _col(sg, SGT))
        else:
            p8 = (p * _col(sg, SGT)).to(v.dtype)
        nal = -alpha   # C-negate folded into the rescale: C = -(alpha acc), exact
        if LSUM == 1:
            lacc = tl.dot(p8, ones, lacc * nal[:, None])
        elif LSUM == 2:   # the e4m3 values the PV product takes, summed exactly (|sum| < 2^15 on a 2^-9 grid)
            if NEG >= 0:
                l_i = l_i * alpha + tl.sum(p8.to(tl.float32), 1) * (1.0 - 2.0 * NEG)
            else:
                l_i = l_i * alpha + tl.sum(p8.to(tl.float32), 1) * sg
        else:
            l_i = l_i * alpha + tl.sum(p, 1)
        acc = tl.dot(p8, v, acc * nal[:, None])
        if DBGM == 3:
            if NEG >= 0:
                _dbg_p8(DBG, DPO, DAO, drow, start_n + offs_n, p8.to(tl.float32) * (1.0 - 2.0 * NEG), alpha, SD, NST,
                        start_n // BNS)
            else:
                _dbg_p8(DBG, DPO, DAO, drow, start_n + offs_n, p8.to(tl.float32) * _col(sg, SGT), alpha, SD, NST,
                        start_n // BNS)
        if NEG < 0:
            sg = -sg
    return m_new, l_i, lacc, acc, sg


@triton.jit
def _s4_fwd_pairs(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, lo, hi, sks, svs, offs_m, offs_n, qk_scale, qks,
                  WIN: tl.constexpr, MASK: tl.constexpr, LSUM: tl.constexpr, SCH: tl.constexpr, QKS: tl.constexpr,
                  PX: tl.constexpr, SGT: tl.constexpr, PH: tl.constexpr, BLOCK_N: tl.constexpr):
    """PSIGN neg: key steps [lo, hi) ((hi - lo) % 2 BLOCK_N == 0) unrolled by 2 with static signs: step 2i NEG = PH,
    step 2i + 1 NEG = 1 - PH (PH = 1: the tile sigma is -1)."""
    for start_n in range(lo, hi, 2 * BLOCK_N):
        m_i, l_i, lacc, acc, sg = _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, start_n, sks, svs,
                                               offs_m, offs_n, qk_scale, qks, WIN, MASK, LSUM, SCH, QKS, PX, SGT, PH)
        _sb(start_n)
        m_i, l_i, lacc, acc, sg = _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, start_n + BLOCK_N,
                                               sks, svs, offs_m, offs_n, qk_scale, qks, WIN, MASK, LSUM, SCH, QKS, PX,
                                               SGT, 1 - PH)
    return m_i, l_i, lacc, acc


@triton.jit
def _s4_fwd_kernel(
    Q, Q8, K, V, O, LSE, SINK, SC, DEQ, AMAX, SEED, SDS, DBG,
    sqb, sqs, sqh, s8b, s8s, s8h, skb, sks, skh, svb, svs, svh, sob, sos, soh,
    S, H, G, sm_scale,
    WIN: tl.constexpr, HAS_SINK: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, LSUM: tl.constexpr,
    SCH: tl.constexpr, QKS: tl.constexpr, PX: tl.constexpr, DBGM: tl.constexpr = 0, FS: tl.constexpr = 0,
    SGRAN: tl.constexpr = 0, NP: tl.constexpr = 0, SLATE: tl.constexpr = 0, TW: tl.constexpr = 0,
):
    """per-head forward (as _fp8_fwd_kernel, QKB off). SCH > 0: P8 of key step j carries tau_j = sigma_m (-1)^j
    (sigma = 1 for Scheme 1); PV and P x ones negate their accumulator on every step through the alpha multiply; O and
    l are multiplied by the last tau. TW: Scheme 4 per-tile content word (SEED = the base key)."""
    nmb = tl.cdiv(S, BLOCK_M)
    pid = tl.program_id(0)
    nhb = tl.num_programs(0) // (nmb * H)
    pid_m = nmb - 1 - pid // (H * nhb)
    h = pid % H
    b = ((pid // H) % nhb).to(tl.int64)
    hk = h // G
    q_lo = pid_m * BLOCK_M
    offs_m = q_lo + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q_deq = tl.load(DEQ)
    if SLATE != 2:
        if pid == 0:
            tl.store(SC, q_deq)
            if SCH > 0:
                tl.store(SDS, tl.load(SEED))   # this call's seed word, for the backward
    qk_scale = sm_scale * 1.4426950408889634 * q_deq * tl.load(SC + 1)
    v_scale = tl.load(SC + 2)
    rkey = (b * H + h) * S + offs_m
    tkey = (b * H + h) * nmb + pid_m
    tw = 0
    if TW:   # rows q_lo of Q (head h; the bf16 Q this kernel quantizes), K8, V8 (kv head hk)
        tl.static_assert(SLATE == 0)
        tw = _tile_word(SEED, Q + b * sqb + h * sqh + q_lo * sqs, D * Q.dtype.element_ty.primitive_bitwidth // 8,
                        K + b * skb + hk * skh + q_lo * sks, D, V + b * svb + hk * svh + q_lo * svs, D, Q, 0, 3)
    if SLATE == 0:
        if SCH == 4:
            if SGRAN:
                sg = _sig1(_pst(SEED, tw, SALT_PV, TW), tkey, FS)
            else:
                sg = _sigk(_pst(SEED, tw, SALT_PV, TW), rkey, tkey, SGRAN, FS)
        else:
            sg = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    else:
        wseed = tl.load(SEED)

    qb = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :])
    if SLATE >= 2:   # one block with the Q loads: the readfirstlane's wait no longer sits ahead of them
        if SCH == 4:
            if SGRAN:
                sg = _sig1(_pseedw(wseed, SALT_PV), tkey, FS)
            else:
                sg = _sigk(_pseedw(wseed, SALT_PV), rkey, tkey, SGRAN, FS)
        else:
            sg = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    qf = qb.to(tl.float32)
    tl.store(AMAX + pid, tl.max(tl.max(tl.abs(qf), 1), 0))
    q = (qf * (1.0 / q_deq)).to(Q8.dtype.element_ty)
    tl.store(Q8 + b * s8b + h * s8h + offs_m[:, None] * s8s + offs_d[None, :], q)
    if SLATE == 1:   # the seed word's readfirstlane / hash after the Q tile (its load issued ahead of the Q loads)
        _sb(pid_m)
        if SCH == 4:
            if SGRAN:
                sg = _sig1(_pseedw(wseed, SALT_PV), tkey, FS)
            else:
                sg = _sigk(_pseedw(wseed, SALT_PV), rkey, tkey, SGRAN, FS)
        else:
            sg = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    if SLATE == 2:   # the first program's scale / seed stores, after the Q tile (no branch ahead of the Q loads)
        if pid == 0:
            tl.store(SC, q_deq)
            if SCH > 0:
                tl.store(SDS, wseed)
    if QKS:
        if SGRAN:   # one scalar sigma_q per tile
            sq = _sig1(_pst(SEED, tw, SALT_QKF, TW), tkey, FS)
            q = (qf * (sq / q_deq)).to(Q8.dtype.element_ty)
        else:
            sq = _sigk(_pst(SEED, tw, SALT_QKF, TW), rkey, tkey, SGRAN, FS)
            q = (qf * (sq / q_deq)[:, None]).to(Q8.dtype.element_ty)
        qks = sq * qk_scale
    else:
        qks = sg
    k_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks
    v_base = V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :]

    if HAS_SINK:
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) + tl.load(SINK + h).to(tl.float32) * 1.4426950408889634 - 8.0
        l_i = tl.full([BLOCK_M], 256.0, dtype=tl.float32)
    else:
        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    ones = tl.full([BLOCK_N, 16], 1.0, dtype=tl.float32).to(V.dtype.element_ty)
    if LSUM == 1:
        if SCH == 0:
            lacc = tl.zeros([BLOCK_M, 16], dtype=tl.float32) + l_i[:, None]
        else:   # lacc_0 = -tau_0 l_0: the first step's C-negate turns it into +tau_0 l_0
            lacc = tl.zeros([BLOCK_M, 16], dtype=tl.float32) + (l_i * -sg)[:, None]
    else:
        lacc = acc

    if PX == 3 and SCH > 0 and WIN < 0 and NP == 1:
        # PSIGN neg, one loop copy: the unmasked steps t < nu = q_lo / BLOCK_N (even) carry sigma (-1)^t. sigma > 0:
        # pairs (+, -) over [0, nu); sigma < 0 (nu > 0): a peeled first step (t = 0, -), pairs (+, -) over [1, nu - 1),
        # a tail step (t = nu - 1, +); all static signs (the conversion's NEG modifier). The masked diagonal steps
        # (t = nu, nu + 1: sigma, -sigma) take the dynamic sign (x32 XOR), sg toggled twice: tlast = -sg below.
        tl.static_assert(BLOCK_M % (2 * BLOCK_N) == 0)
        tl.static_assert(SGRAN == 1 or SCH == 1)
        lo = 0
        hi = q_lo
        if SCH == 4:
            if (sg < 0) & (q_lo > 0):
                m_i, l_i, lacc, acc, sg = _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, 0, sks, svs,
                                                       offs_m, offs_n, qk_scale, qks, WIN, 0, LSUM, SCH, QKS, PX,
                                                       SGRAN, 1)
                lo = BLOCK_N
                hi = q_lo - BLOCK_N
        m_i, l_i, lacc, acc = _s4_fwd_pairs(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, lo, hi, sks, svs,
                                            offs_m, offs_n, qk_scale, qks, WIN, 0, LSUM, SCH, QKS, PX, SGRAN, 0,
                                            BLOCK_N)
        if SCH == 4:
            if (sg < 0) & (q_lo > 0):
                m_i, l_i, lacc, acc, sg = _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones,
                                                       q_lo - BLOCK_N, sks, svs, offs_m, offs_n, qk_scale, qks, WIN,
                                                       0, LSUM, SCH, QKS, PX, SGRAN, 0)
        for start_n in range(q_lo, q_lo + BLOCK_M, BLOCK_N):
            m_i, l_i, lacc, acc, sg = _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, start_n, sks, svs,
                                                   offs_m, offs_n, qk_scale, qks, WIN, 1, LSUM, SCH, QKS, 1, SGRAN)
    elif PX == 3 and SCH > 0 and WIN < 0:   # PSIGN neg: sigma-versioned, unrolled by 2, static signs (tile sigma)
        tl.static_assert(BLOCK_M % (2 * BLOCK_N) == 0)
        tl.static_assert(SGRAN == 1 or SCH == 1)
        if SCH == 1:
            m_i, l_i, lacc, acc = _s4_fwd_pairs(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, 0, q_lo, sks, svs,
                                                offs_m, offs_n, qk_scale, qks, WIN, 0, LSUM, SCH, QKS, PX, SGRAN, 0,
                                                BLOCK_N)
            m_i, l_i, lacc, acc = _s4_fwd_pairs(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, q_lo,
                                                q_lo + BLOCK_M, sks, svs, offs_m, offs_n, qk_scale, qks, WIN, 1, LSUM,
                                                SCH, QKS, PX, SGRAN, 0, BLOCK_N)
        elif sg > 0:
            m_i, l_i, lacc, acc = _s4_fwd_pairs(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, 0, q_lo, sks, svs,
                                                offs_m, offs_n, qk_scale, qks, WIN, 0, LSUM, SCH, QKS, PX, SGRAN, 0,
                                                BLOCK_N)
            m_i, l_i, lacc, acc = _s4_fwd_pairs(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, q_lo,
                                                q_lo + BLOCK_M, sks, svs, offs_m, offs_n, qk_scale, qks, WIN, 1, LSUM,
                                                SCH, QKS, PX, SGRAN, 0, BLOCK_N)
        else:
            m_i, l_i, lacc, acc = _s4_fwd_pairs(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, 0, q_lo, sks, svs,
                                                offs_m, offs_n, qk_scale, qks, WIN, 0, LSUM, SCH, QKS, PX, SGRAN, 1,
                                                BLOCK_N)
            m_i, l_i, lacc, acc = _s4_fwd_pairs(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, q_lo,
                                                q_lo + BLOCK_M, sks, svs, offs_m, offs_n, qk_scale, qks, WIN, 1, LSUM,
                                                SCH, QKS, PX, SGRAN, 1, BLOCK_N)
        # an even number of steps: the last one carried -sigma (tlast = -sg below, as the dynamic path's toggled sg)
    else:
        # DBGM 3 (probe dump): P8 [B H S, S] and alpha [B H S, key steps] after the [acc | l] block of _dbg_store
        dpo = 0
        dao = 0
        nst = 0
        if DBGM == 3:
            dpo = tl.num_programs(0) // nmb * S * (D + 1)
            dao = dpo + tl.num_programs(0) // nmb * S * S
            nst = tl.cdiv(S, BLOCK_N)
        if WIN >= 0:
            lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
            for start_n in range(lo, q_lo + BLOCK_M, BLOCK_N):
                m_i, l_i, lacc, acc, sg = _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, start_n, sks,
                                                       svs, offs_m, offs_n, qk_scale, qks, WIN, 1, LSUM, SCH, QKS, PX,
                                                       SGRAN, -1, DBG, dpo, dao, rkey, S, nst, BLOCK_N, DBGM)
        else:
            for start_n in range(0, q_lo, BLOCK_N):
                m_i, l_i, lacc, acc, sg = _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, start_n, sks,
                                                       svs, offs_m, offs_n, qk_scale, qks, WIN, 0, LSUM, SCH, QKS, PX,
                                                       SGRAN, -1, DBG, dpo, dao, rkey, S, nst, BLOCK_N, DBGM)
            for start_n in range(q_lo, q_lo + BLOCK_M, BLOCK_N):
                m_i, l_i, lacc, acc, sg = _s4_fwd_step(m_i, l_i, lacc, acc, sg, q, k_base, v_base, ones, start_n, sks,
                                                       svs, offs_m, offs_n, qk_scale, qks, WIN, 1, LSUM, SCH, QKS, PX,
                                                       SGRAN, -1, DBG, dpo, dao, rkey, S, nst, BLOCK_N, DBGM)

    if SCH == 0:
        if LSUM == 1:
            l_i = tl.max(lacc, 1)
        if DBGM:
            _dbg_store(DBG, acc, l_i, (b * H + h) * S + offs_m, offs_d, tl.num_programs(0) // nmb * S, D)
        acc = acc * (v_scale / l_i)[:, None]
    else:
        tlast = -sg   # the sign the last executed step applied
        if LSUM == 1:
            l_i = tl.max(lacc * _col(tlast, SGRAN), 1)
        if DBGM:
            _dbg_store(DBG, acc * _col(tlast, SGRAN), l_i, (b * H + h) * S + offs_m, offs_d, tl.num_programs(0) // nmb * S, D)
        acc = acc * (v_scale / l_i * tlast)[:, None]
    tl.store(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :], acc.to(O.dtype.element_ty))
    tl.store(LSE + (b * H + h) * S + offs_m, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


@triton.jit
def _s4_fwd_packed_step(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale, qks, start_n,
                        WIN: tl.constexpr, MASK: tl.constexpr, SCH: tl.constexpr, QKS: tl.constexpr,
                        PX: tl.constexpr, LSUM: tl.constexpr, SGT: tl.constexpr = 0, NEG: tl.constexpr = -1,
                        DBG=None, DPO=0, DAO=0, drow=None, SD=0, NST=0, BNS=1, DBGM: tl.constexpr = 0):
    """one key step of the GQA-packed forward (NEG 0 / 1: static sign, sg passed through; -1: sg, toggled). DBGM 3:
    probe dump of the unsigned P8 and alpha (as _s4_fwd_step)."""
    kt = tl.load(k_base + start_n * sks)
    s = tl.dot(q, kt)
    if QKS:
        if SGT == 0:
            s = s * qks[:, None]
    if MASK:
        cols = start_n + offs_n
        if WIN >= 0:
            ok = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= rows[:, None] - WIN)
        else:
            ok = cols[None, :] <= rows[:, None]
        if QKS:
            if SGT:
                s = tl.where(ok, s, qks * float("-inf"))
            else:
                s = tl.where(ok, s, float("-inf"))
        else:
            s = tl.where(ok, s, float("-inf"))
    if QKS:
        if SGT:   # as _s4_fwd_step
            if qks > 0:
                ms = tl.max(s, 1)
            else:
                ms = tl.min(s, 1)
            m_new = tl.maximum(m_i, ms * qks - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(tl.fma(s, qks, -m_new[:, None]))
        else:
            m_new = tl.maximum(m_i, tl.max(s, 1) - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
    else:
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
    if LSUM != 2:
        l_i = l_i * alpha + tl.sum(p, 1)
    v = tl.load(v_base + start_n * svs)
    if SCH == 0:
        p8 = p.to(v.dtype)
        if LSUM == 2:
            l_i = l_i * alpha + tl.sum(p8.to(tl.float32), 1)
        acc = acc * alpha[:, None] + tl.dot(p8, v)
        if DBGM == 3:
            _dbg_p8(DBG, DPO, DAO, drow, start_n + offs_n, p8.to(tl.float32), alpha, SD, NST, start_n // BNS)
    else:
        if NEG >= 0:
            p8 = _cvt8(p, v.dtype, NEG)
        elif PX:
            p8 = _xsign8(p.to(v.dtype), _col(sg, SGT))
        else:
            p8 = (p * _col(sg, SGT)).to(v.dtype)
        if LSUM == 2:
            if NEG >= 0:
                l_i = l_i * alpha + tl.sum(p8.to(tl.float32), 1) * (1.0 - 2.0 * NEG)
            else:
                l_i = l_i * alpha + tl.sum(p8.to(tl.float32), 1) * sg
        acc = tl.dot(p8, v, acc * (-alpha)[:, None])
        if DBGM == 3:
            if NEG >= 0:
                _dbg_p8(DBG, DPO, DAO, drow, start_n + offs_n, p8.to(tl.float32) * (1.0 - 2.0 * NEG), alpha, SD, NST,
                        start_n // BNS)
            else:
                _dbg_p8(DBG, DPO, DAO, drow, start_n + offs_n, p8.to(tl.float32) * _col(sg, SGT), alpha, SD, NST,
                        start_n // BNS)
        if NEG < 0:
            sg = -sg
    return m_new, l_i, acc, sg


@triton.jit
def _s4_fwd_packed_steps(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale, qks, lo, hi,
                         WIN: tl.constexpr, MASK: tl.constexpr, BLOCK_N: tl.constexpr, SCH: tl.constexpr,
                         QKS: tl.constexpr, PX: tl.constexpr, LSUM: tl.constexpr, SGT: tl.constexpr = 0,
                         DBG=None, DPO=0, DAO=0, drow=None, SD=0, NST=0, DBGM: tl.constexpr = 0):
    for start_n in range(lo, hi, BLOCK_N):
        m_i, l_i, acc, sg = _s4_fwd_packed_step(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                                qks, start_n, WIN, MASK, SCH, QKS, PX, LSUM, SGT, -1, DBG, DPO, DAO,
                                                drow, SD, NST, BLOCK_N, DBGM)
    return m_i, l_i, acc, sg


@triton.jit
def _s4_fwd_packed_neg(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale, qks, lo, nst,
                       WIN: tl.constexpr, MASK: tl.constexpr, BLOCK_N: tl.constexpr, SCH: tl.constexpr,
                       QKS: tl.constexpr, PX: tl.constexpr, LSUM: tl.constexpr, SGT: tl.constexpr, PH: tl.constexpr):
    """PSIGN neg: nst key steps from lo, unrolled by 2 with static signs (step t: NEG = PH ^ (t & 1)); an odd last
    step (t = nst - 1 even) takes NEG = PH."""
    hi2 = lo + (nst // 2) * (2 * BLOCK_N)
    for start_n in range(lo, hi2, 2 * BLOCK_N):
        m_i, l_i, acc, sg = _s4_fwd_packed_step(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                                qks, start_n, WIN, MASK, SCH, QKS, PX, LSUM, SGT, PH)
        _sb(start_n)
        m_i, l_i, acc, sg = _s4_fwd_packed_step(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                                qks, start_n + BLOCK_N, WIN, MASK, SCH, QKS, PX, LSUM, SGT, 1 - PH)
    if nst % 2 == 1:
        m_i, l_i, acc, sg = _s4_fwd_packed_step(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                                qks, hi2, WIN, MASK, SCH, QKS, PX, LSUM, SGT, PH)
    return m_i, l_i, acc


@triton.jit
def _s4_swa_fwd_packed_kernel(
    Q, Q8, K, V, O, LSE, SINK, SC, DEQ, AMAX, SEED, SDS, DBG,
    sqb, sqs, sqh, s8b, s8s, s8h, skb, sks, skh, svb, svs, svh, sob, sos, soh,
    S, H, sm_scale,
    WIN: tl.constexpr, HAS_SINK: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr,
    D: tl.constexpr, SCH: tl.constexpr, QKS: tl.constexpr, PX: tl.constexpr, LSUM: tl.constexpr,
    DBGM: tl.constexpr = 0, FS: tl.constexpr = 0, SGRAN: tl.constexpr = 0, SLATE: tl.constexpr = 0,
    TW: tl.constexpr = 0,
):
    """GQA-packed forward (as _fp8_swa_fwd_packed_kernel): row sum on the vector unit (no P x ones product); LSUM 0:
    of the fp32 p (the original), 2: of the e4m3 P8 the PV product takes (exact). TW: Scheme 4 per-tile content word
    (SEED = the base key)."""
    pid_m = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    q_lo = pid_m * BR
    offs = tl.arange(0, G * BR)
    rows = q_lo + offs // G
    h = hk * G + offs % G
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q_deq = tl.load(DEQ)
    if SLATE != 2:
        if (pid_m == 0) & (hk == 0) & (b == 0):
            tl.store(SC, q_deq)
            if SCH > 0:
                tl.store(SDS, tl.load(SEED))
    qk_scale = sm_scale * 1.4426950408889634 * q_deq * tl.load(SC + 1)
    v_scale = tl.load(SC + 2)
    rkey = (b * H + h) * S + rows
    tkey = (b * tl.num_programs(1) + hk) * tl.num_programs(0) + pid_m
    tw = 0
    if TW:   # rows q_lo of Q (first head of the group, hk G; the bf16 Q this kernel quantizes), K8, V8 (kv head hk)
        tl.static_assert(SLATE == 0)
        tw = _tile_word(SEED, Q + b * sqb + (hk * G) * sqh + q_lo * sqs, D * Q.dtype.element_ty.primitive_bitwidth // 8,
                        K + b * skb + hk * skh + q_lo * sks, D, V + b * svb + hk * svh + q_lo * svs, D, Q, 0, 3)
    if SLATE == 0:
        if SCH == 4:
            if SGRAN:
                sg = _sig1(_pst(SEED, tw, SALT_PV, TW), tkey, FS)
            else:
                sg = _sigk(_pst(SEED, tw, SALT_PV, TW), rkey, tkey, SGRAN, FS)
        else:
            sg = tl.full([G * BR], 1.0, dtype=tl.float32)
    else:
        wseed = tl.load(SEED)
    qf = tl.load(Q + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :]).to(tl.float32)
    if SLATE >= 2:   # one block with the Q loads: the readfirstlane's wait no longer sits ahead of them
        if SCH == 4:
            if SGRAN:
                sg = _sig1(_pseedw(wseed, SALT_PV), tkey, FS)
            else:
                sg = _sigk(_pseedw(wseed, SALT_PV), rkey, tkey, SGRAN, FS)
        else:
            sg = tl.full([G * BR], 1.0, dtype=tl.float32)
    tl.store(AMAX + (b * tl.num_programs(1) + hk) * tl.num_programs(0) + pid_m, tl.max(tl.max(tl.abs(qf), 1), 0))
    q = tl.minimum(tl.maximum(qf * (1.0 / q_deq), -448.0), 448.0).to(Q8.dtype.element_ty)
    tl.store(Q8 + b * s8b + rows[:, None] * s8s + h[:, None] * s8h + offs_d[None, :], q)
    if SLATE == 1:   # the seed word's readfirstlane / hash after the Q tile (its load issued ahead of the Q loads)
        _sb(pid_m)
        if SCH == 4:
            if SGRAN:
                sg = _sig1(_pseedw(wseed, SALT_PV), tkey, FS)
            else:
                sg = _sigk(_pseedw(wseed, SALT_PV), rkey, tkey, SGRAN, FS)
        else:
            sg = tl.full([G * BR], 1.0, dtype=tl.float32)
    if SLATE == 2:   # the first program's scale / seed stores, after the Q tile (no branch ahead of the Q loads)
        if (pid_m == 0) & (hk == 0) & (b == 0):
            tl.store(SC, q_deq)
            if SCH > 0:
                tl.store(SDS, wseed)
    if QKS:
        if SGRAN:
            sq = _sig1(_pst(SEED, tw, SALT_QKF, TW), tkey, FS)
            q = tl.minimum(tl.maximum(qf * (sq / q_deq), -448.0), 448.0).to(Q8.dtype.element_ty)
        else:
            sq = _sigk(_pst(SEED, tw, SALT_QKF, TW), rkey, tkey, SGRAN, FS)
            q = tl.minimum(tl.maximum(qf * (sq / q_deq)[:, None], -448.0), 448.0).to(Q8.dtype.element_ty)
        qks = sq * qk_scale
    else:
        qks = sg
    k_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks
    v_base = V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :]
    if HAS_SINK:
        m_i = tl.load(SINK + h).to(tl.float32) * 1.4426950408889634 - 8.0
        l_i = tl.full([G * BR], 256.0, dtype=tl.float32)
    else:
        m_i = tl.full([G * BR], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([G * BR], dtype=tl.float32)
    acc = tl.zeros([G * BR, D], dtype=tl.float32)
    if PX == 3 and SCH > 0 and WIN >= 0:   # PSIGN neg: sigma-versioned, unrolled by 2, static signs
        tl.static_assert(SGRAN == 1 or SCH == 1)
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        nst = (q_lo + BR - lo + BLOCK_N - 1) // BLOCK_N
        if SCH == 1:
            m_i, l_i, acc = _s4_fwd_packed_neg(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                               qks, lo, nst, WIN, 1, BLOCK_N, SCH, QKS, PX, LSUM, SGRAN, 0)
        elif sg > 0:
            m_i, l_i, acc = _s4_fwd_packed_neg(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                               qks, lo, nst, WIN, 1, BLOCK_N, SCH, QKS, PX, LSUM, SGRAN, 0)
        else:
            m_i, l_i, acc = _s4_fwd_packed_neg(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                               qks, lo, nst, WIN, 1, BLOCK_N, SCH, QKS, PX, LSUM, SGRAN, 1)
        sg = sg * (1.0 - 2.0 * (nst % 2).to(tl.float32))   # = sigma (-1)^nst, as the dynamic path's toggled sg
    else:
        # DBGM 3 (probe dump): P8 [B H S, S] and alpha [B H S, key steps] after the [acc | l] block of _dbg_store
        dpo = 0
        dao = 0
        nsd = 0
        if DBGM == 3:
            dpo = tl.num_programs(2) * H * S * (D + 1)
            dao = dpo + tl.num_programs(2) * H * S * S
            nsd = tl.cdiv(S, BLOCK_N)
        if WIN >= 0:
            lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
            m_i, l_i, acc, sg = _s4_fwd_packed_steps(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n,
                                                     qk_scale, qks, lo, q_lo + BR, WIN, 1, BLOCK_N, SCH, QKS, PX, LSUM,
                                                     SGRAN, DBG, dpo, dao, rkey, S, nsd, DBGM)
        else:
            diag_lo = (q_lo // BLOCK_N) * BLOCK_N
            m_i, l_i, acc, sg = _s4_fwd_packed_steps(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n,
                                                     qk_scale, qks, 0, diag_lo, WIN, 0, BLOCK_N, SCH, QKS, PX, LSUM,
                                                     SGRAN, DBG, dpo, dao, rkey, S, nsd, DBGM)
            m_i, l_i, acc, sg = _s4_fwd_packed_steps(m_i, l_i, acc, sg, q, k_base, v_base, sks, svs, rows, offs_n,
                                                     qk_scale, qks, diag_lo, q_lo + BR, WIN, 1, BLOCK_N, SCH, QKS, PX,
                                                     LSUM, SGRAN, DBG, dpo, dao, rkey, S, nsd, DBGM)
    if DBGM:
        if SCH == 0:
            _dbg_store(DBG, acc, l_i, rkey, offs_d, tl.num_programs(2) * H * S, D)
        else:
            _dbg_store(DBG, acc * _col(-sg, SGRAN), l_i, rkey, offs_d, tl.num_programs(2) * H * S, D)
    if SCH == 0:
        acc = acc * (v_scale / l_i)[:, None]
    else:
        acc = acc * (v_scale / l_i * -sg)[:, None]
    tl.store(O + b * sob + rows[:, None] * sos + h[:, None] * soh + offs_d[None, :], acc.to(O.dtype.element_ty))
    tl.store(LSE + (b * H + h) * S + rows, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


@triton.jit
def _s4_dkdv_packed_step(dk, dv, sg, ts, k, v, Q, DO, LSE, DELTA, b, hm, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs,
                         offs_n, offs_d, qk_scale, qkr, dpr, start_m, WIN: tl.constexpr, MASK: tl.constexpr,
                         G: tl.constexpr, SCH: tl.constexpr, QKS: tl.constexpr, PX: tl.constexpr, DBG=None, DOFF=0,
                         DBGM: tl.constexpr = 0, NEG: tl.constexpr = -1, cmx=None, cmu=None, DSR: tl.constexpr = 0,
                         DOFF2=0):
    """one dK / dV step (BR query rows x G heads). SCH > 0: P^T8 and dS^T8 carry tau_t = sigma_n (-1)^t:
    PX 0: pt * sg before both casts (dS inherits it); 1: byte XOR of both casts; 2 (x32s): XOR of P^T8 with the
    scalar ts, dS^T through fma(dP, ts dpr, ts nd) (exact); NEG 0 / 1 (PSIGN neg): static sign folded into both casts.
    Dynamic modes return the toggled sg / ts. DSR: dS^T8 rows scaled by cmu (cmx: their running amax).
    DBGM 3 (probe dump, test only, any SCH): P^T8 at DBG + DOFF and dS^T8 at DBG + DOFF2, [q rows r, keys], unsigned
    by tau and divided by the per-row dS multiplier (exact): the operands as the accumulated product sees them."""
    rows = start_m + offs // G
    qrow = Q + b * sqb + rows * sqs + hm * sqh
    dorow = DO + b * sdb + rows * sds + hm * sdh
    r = (b * H + hm) * S + rows
    qt = tl.load(qrow[None, :] + offs_d[:, None])  # Q^T [D, M]
    nl = tl.load(LSE + r)  # 8 - log2(e) lse
    if QKS:
        pt = tl.math.exp2(tl.fma(tl.dot(k, qt), qkr[:, None], nl[None, :]))
    else:
        pt = tl.math.exp2(tl.fma(tl.dot(k, qt), qk_scale, nl[None, :]))  # 2^8 P^T [BN, M]
    if MASK:
        if WIN >= 0:
            ok = (offs_n[:, None] <= rows[None, :]) & (offs_n[:, None] >= rows[None, :] - WIN)
        else:
            ok = offs_n[:, None] <= rows[None, :]
        pt = tl.where(ok, pt, 0.0)
    do = tl.load(dorow[:, None] + offs_d[None, :])  # [M, D]
    if SCH == 0:   # the original order
        dv += tl.dot(pt.to(do.dtype), do)
        nd = tl.load(DELTA + r)  # -ds_mul delta
        dot_ = tl.load(dorow[None, :] + offs_d[:, None])
        qm = tl.load(qrow[:, None] + offs_d[None, :])
        d8 = pt * tl.fma(tl.dot(v, dot_), dpr, nd[None, :])
        if DSR:   # per key row dS^T scale (online; dk rescaled by the power-of-two ratio)
            dk, cmx, cmu, d8 = _ds_row_step(dk, cmx, cmu, d8)
        dk += tl.dot(d8.to(do.dtype), qm)
        if DBGM == 3:
            _dbg_ops(DBG, DOFF, DOFF2, r[None, :] * S + offs_n[:, None], pt.to(do.dtype).to(tl.float32),
                     d8.to(do.dtype).to(tl.float32), cmu, DSR)
    else:
        nd = tl.load(DELTA + r)
        dot_ = tl.load(dorow[None, :] + offs_d[:, None])
        qm = tl.load(qrow[:, None] + offs_d[None, :])
        if NEG >= 0:
            pt8 = _cvt8(pt, do.dtype, NEG)
            dv = tl.dot(pt8, do, -dv)
            d8 = pt * tl.fma(tl.dot(v, dot_), dpr[:, None], nd[None, :])
            if DSR:   # per key row dS^T scale (online; dk rescaled by the power-of-two ratio)
                dk, cmx, cmu, d8 = _ds_row_step(dk, cmx, cmu, d8)
            ds8 = _cvt8(d8, do.dtype, NEG)
            dk = tl.dot(ds8, qm, -dk)
        elif PX == 2:
            pt8 = _xsign8(pt.to(do.dtype), ts)
            dv = tl.dot(pt8, do, -dv)
            d8 = pt * tl.fma(tl.dot(v, dot_), (dpr * ts)[:, None], (nd * ts)[None, :])
            if DSR:   # per key row dS^T scale (online; dk rescaled by the power-of-two ratio)
                dk, cmx, cmu, d8 = _ds_row_step(dk, cmx, cmu, d8)
            ds8 = d8.to(do.dtype)
            dk = tl.dot(ds8, qm, -dk)
        elif PX:
            pt8 = _xsign8(pt.to(do.dtype), sg[:, None])
            dv = tl.dot(pt8, do, -dv)
            d8 = pt * tl.fma(tl.dot(v, dot_), dpr[:, None], nd[None, :])
            if DSR:   # per key row dS^T scale (online; dk rescaled by the power-of-two ratio)
                dk, cmx, cmu, d8 = _ds_row_step(dk, cmx, cmu, d8)
            ds8 = _xsign8(d8.to(do.dtype), sg[:, None])
            dk = tl.dot(ds8, qm, -dk)
        else:
            pt = pt * sg[:, None]
            pt8 = pt.to(do.dtype)
            dv = tl.dot(pt8, do, -dv)
            d8 = pt * tl.fma(tl.dot(v, dot_), dpr[:, None], nd[None, :])
            if DSR:   # per key row dS^T scale (online; dk rescaled by the power-of-two ratio)
                dk, cmx, cmu, d8 = _ds_row_step(dk, cmx, cmu, d8)
            ds8 = d8.to(do.dtype)
            dk = tl.dot(ds8, qm, -dk)
        if DBGM == 2:   # test: the operands [q (packed rows r), key] of this step, unsigned by tau
            o2 = r[None, :] * S + offs_n[:, None]
            if NEG >= 0:
                tl.store(DBG + DOFF + o2, pt8.to(tl.float32) * (1.0 - 2.0 * NEG))
                tl.store(DBG + DOFF + H * S * S + o2, ds8.to(tl.float32) * (1.0 - 2.0 * NEG))
            elif PX == 2:
                tl.store(DBG + DOFF + o2, pt8.to(tl.float32) * ts)
                tl.store(DBG + DOFF + H * S * S + o2, ds8.to(tl.float32) * ts)
            else:
                tl.store(DBG + DOFF + o2, pt8.to(tl.float32) * sg[:, None])
                tl.store(DBG + DOFF + H * S * S + o2, ds8.to(tl.float32) * sg[:, None])
        if DBGM == 3:   # probe: as DBGM 2, plus the dS multiplier divided out
            o3 = r[None, :] * S + offs_n[:, None]
            if NEG >= 0:
                _dbg_ops(DBG, DOFF, DOFF2, o3, pt8.to(tl.float32) * (1.0 - 2.0 * NEG),
                         ds8.to(tl.float32) * (1.0 - 2.0 * NEG), cmu, DSR)
            elif PX == 2:
                _dbg_ops(DBG, DOFF, DOFF2, o3, pt8.to(tl.float32) * ts, ds8.to(tl.float32) * ts, cmu, DSR)
            else:
                _dbg_ops(DBG, DOFF, DOFF2, o3, pt8.to(tl.float32) * sg[:, None], ds8.to(tl.float32) * sg[:, None], cmu,
                         DSR)
        if NEG < 0:
            sg = -sg
            ts = -ts
    return dk, dv, sg, ts, cmx, cmu


@triton.jit
def _s4_dkdv_packed_steps(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs, offs_n,
                          offs_d, qk_scale, qkr, dpr, lo, hi, WIN: tl.constexpr, MASK: tl.constexpr, G: tl.constexpr,
                          BR: tl.constexpr, SCH: tl.constexpr, QKS: tl.constexpr, PX: tl.constexpr,
                          DBG=None, DOFF=0, DBGM: tl.constexpr = 0, ts=1.0, cmx=None, cmu=None,
                          DSR: tl.constexpr = 0, DOFF2=0):
    """dK / dV steps [lo, hi) (dynamic sign modes); both products negate their accumulator on every step (C-negate,
    LLIR fold). qkr / dpr: per-key-row score / dP scales that unsign the row signs of K / V (QK / dP products)."""
    hm = hk * G + offs % G
    for start_m in range(lo, hi, BR):
        dk, dv, sg, ts, cmx, cmu = _s4_dkdv_packed_step(dk, dv, sg, ts, k, v, Q, DO, LSE, DELTA, b, hm, H, S, sqb,
                                                        sqs, sqh, sdb, sds, sdh, offs, offs_n, offs_d, qk_scale, qkr,
                                                        dpr, start_m, WIN, MASK, G, SCH, QKS, PX, DBG, DOFF, DBGM,
                                                        cmx=cmx, cmu=cmu, DSR=DSR, DOFF2=DOFF2)
    return dk, dv, sg, ts, cmx, cmu


@triton.jit
def _s4_dkdv_packed_neg(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs, offs_n,
                        offs_d, qk_scale, qkr, dpr, lo, nst, WIN: tl.constexpr, MASK: tl.constexpr, G: tl.constexpr,
                        BR: tl.constexpr, SCH: tl.constexpr, QKS: tl.constexpr, PX: tl.constexpr, PH: tl.constexpr,
                        DBG=None, DOFF=0, DBGM: tl.constexpr = 0, cmx=None, cmu=None, DSR: tl.constexpr = 0):
    """PSIGN neg: nst steps from lo, unrolled by 2 with static signs (step t: NEG = PH ^ (t & 1)); an odd last step
    (t even) takes NEG = PH."""
    hm = hk * G + offs % G
    hi2 = lo + (nst // 2) * (2 * BR)
    for start_m in range(lo, hi2, 2 * BR):
        dk, dv, sg, _, cmx, cmu = _s4_dkdv_packed_step(dk, dv, sg, 1.0, k, v, Q, DO, LSE, DELTA, b, hm, H, S, sqb, sqs,
                                                       sqh, sdb, sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr,
                                                       start_m, WIN, MASK, G, SCH, QKS, PX, DBG, DOFF, DBGM, PH,
                                                       cmx=cmx, cmu=cmu, DSR=DSR)
        _sb(start_m)
        dk, dv, sg, _, cmx, cmu = _s4_dkdv_packed_step(dk, dv, sg, 1.0, k, v, Q, DO, LSE, DELTA, b, hm, H, S, sqb, sqs,
                                                       sqh, sdb, sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr,
                                                       start_m + BR, WIN, MASK, G, SCH, QKS, PX, DBG, DOFF, DBGM,
                                                       1 - PH, cmx=cmx, cmu=cmu, DSR=DSR)
    if nst % 2 == 1:
        dk, dv, sg, _, cmx, cmu = _s4_dkdv_packed_step(dk, dv, sg, 1.0, k, v, Q, DO, LSE, DELTA, b, hm, H, S, sqb, sqs,
                                                       sqh, sdb, sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr,
                                                       hi2, WIN, MASK, G, SCH, QKS, PX, DBG, DOFF, DBGM, PH,
                                                       cmx=cmx, cmu=cmu, DSR=DSR)
    return dk, dv, cmx, cmu


@triton.jit
def _s4_dkdv_neg_all(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs, offs_n,
                     offs_d, qk_scale, qkr, dpr, lo, diag_end, hi, WIN: tl.constexpr, G: tl.constexpr,
                     BR: tl.constexpr, BLOCK_N: tl.constexpr, SCH: tl.constexpr, QKS: tl.constexpr,
                     PX: tl.constexpr, PH: tl.constexpr, DBG=None, DOFF=0, DBGM: tl.constexpr = 0, cmx=None,
                     cmu=None, DSR: tl.constexpr = 0):
    """all dK / dV steps of a program at phase PH (window: [lo, hi) masked; full: [lo, diag_end) masked
    (BLOCK_N // BR steps), then [diag_end, S) unmasked at phase PH ^ (BLOCK_N // BR) % 2)."""
    if WIN >= 0:
        dk, dv, cmx, cmu = _s4_dkdv_packed_neg(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb,
                                               sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr, lo, (hi - lo) // BR,
                                               WIN, 1, G, BR, SCH, QKS, PX, PH, DBG, DOFF, DBGM, cmx, cmu, DSR)
    else:
        dk, dv, cmx, cmu = _s4_dkdv_packed_neg(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb,
                                               sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr, lo,
                                               (diag_end - lo) // BR, WIN, 1, G, BR, SCH, QKS, PX, PH, DBG, DOFF, DBGM,
                                               cmx, cmu, DSR)
        dk, dv, cmx, cmu = _s4_dkdv_packed_neg(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb,
                                               sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr, diag_end,
                                               (S - diag_end) // BR, WIN, 0, G, BR, SCH, QKS, PX,
                                               PH ^ ((BLOCK_N // BR) % 2), DBG, DOFF, DBGM, cmx, cmu, DSR)
    return dk, dv, cmx, cmu


@triton.jit
def _s4_bwd_dkdv_packed_kernel(
    Q, K, V, DO, LSE, DELTA, DK, DV, SC, DEQ, SDS, DBG,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh,
    sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
    S, H, sm_scale,
    WIN: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    SCH: tl.constexpr, QKS: tl.constexpr, PX: tl.constexpr, DBGM: tl.constexpr = 0, FS: tl.constexpr = 0,
    NODPS: tl.constexpr = 0, SGRAN: tl.constexpr = 0, DSR: tl.constexpr = 0, TW: tl.constexpr = 0,
):
    """as _fp8_bwd_dkdv_packed_kernel (ONE_LOAD off, QKB off). Scheme 4 row signs (key row n): K (QK^T, if QKS) and
    V (V dO^T) XOR'd once per program, unsigned in the per-row scales; P^T / dS^T carry sigma_n (-1)^t. TW: Scheme 4
    per-tile content word (SDS = the base key)."""
    pid = tl.program_id(0)
    HK = H // G
    nnb = tl.cdiv(S, BLOCK_N)
    nhb = tl.num_programs(0) // (nnb * HK)
    pid_n = pid // (HK * nhb)
    hk = pid % HK
    b = ((pid // HK) % nhb).to(tl.int64)
    n_lo = pid_n * BLOCK_N
    offs_n = n_lo + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    offs = tl.arange(0, G * BR)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul
    k = tl.load(K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    v = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :])
    nkey = (b * HK + hk) * S + offs_n
    tkey = (b * HK + hk) * nnb + pid_n
    tw = 0
    if TW:   # rows n_lo of Q8, dO8 (first head of the group, hk G), K8, V8 (kv head hk)
        tw = _tile_word(SDS, Q + b * sqb + (hk * G) * sqh + n_lo * sqs, D, K + b * skb + hk * skh + n_lo * sks, D,
                        V + b * svb + hk * svh + n_lo * svs, D, DO + b * sdb + (hk * G) * sdh + n_lo * sds, D, 4)
    if SCH == 4:
        sg = _sigk(_pst(SDS, tw, SALT_DKV, TW), nkey, tkey, SGRAN, FS)
        if NODPS:   # test: the dP product without its row sign
            sv = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
        else:
            sv = _sigk(_pst(SDS, tw, SALT_DPB, TW), nkey, tkey, SGRAN, FS)
        v = _xsign8(v, sv[:, None])
        dpr = sv * dp_scale
    else:
        sg = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
        if SCH == 0:
            dpr = dp_scale
        else:
            dpr = sg * dp_scale
    if QKS:
        sk = _sigk(_pst(SDS, tw, SALT_QKB, TW), nkey, tkey, SGRAN, FS)
        k = _xsign8(k, sk[:, None])
        qkr = sk * qk_scale
    else:
        qkr = sg
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    cmx, cmu = _ds_row_init(tl.zeros([BLOCK_N], dtype=tl.float32))   # DSR: running key-row amax of dS^T, exponent
    lo = (n_lo // BR) * BR
    diag_end = tl.minimum(((n_lo + BLOCK_N + BR - 1) // BR) * BR, S)
    if WIN >= 0:
        hi = tl.minimum(((n_lo + BLOCK_N + WIN + BR - 1) // BR) * BR, S)
    else:
        hi = S
    DOFF = 2 * tl.num_programs(0) // nnb * S * D
    doff2 = 0
    if DBGM == 3:   # probe dump: the dS^T8 block after the P^T8 block ([B H S, S] each)
        doff2 = DOFF + tl.num_programs(0) // nnb * G * S * S
    if PX >= 2 and SCH > 0:   # x32s / neg: one scalar tile sign (the same hash as the tile splat above)
        tl.static_assert(SGRAN == 1 or SCH == 1)
        if SCH == 4:
            ts = _sig1(_pst(SDS, tw, SALT_DKV, TW), tkey, FS)
        else:
            ts = dp_scale * 0.0 + 1.0
    else:
        ts = 1.0
    if PX == 3 and SCH > 0:   # PSIGN neg: sigma-versioned, unrolled by 2, static signs
        tl.static_assert(BLOCK_N % BR == 0)
        if SCH == 1:
            dk, dv, cmx, cmu = _s4_dkdv_neg_all(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb,
                                                sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr, lo, diag_end, hi,
                                                WIN, G, BR, BLOCK_N, SCH, QKS, PX, 0, DBG, DOFF, DBGM, cmx, cmu, DSR)
        elif ts > 0:
            dk, dv, cmx, cmu = _s4_dkdv_neg_all(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb,
                                                sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr, lo, diag_end, hi,
                                                WIN, G, BR, BLOCK_N, SCH, QKS, PX, 0, DBG, DOFF, DBGM, cmx, cmu, DSR)
        else:
            dk, dv, cmx, cmu = _s4_dkdv_neg_all(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb,
                                                sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr, lo, diag_end, hi,
                                                WIN, G, BR, BLOCK_N, SCH, QKS, PX, 1, DBG, DOFF, DBGM, cmx, cmu, DSR)
        sg = sg * (1.0 - 2.0 * (((hi - lo) // BR) % 2).to(tl.float32))   # = sigma (-1)^nsteps (the toggled sg)
    elif WIN >= 0:
        dk, dv, sg, ts, cmx, cmu = _s4_dkdv_packed_steps(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs,
                                                         sqh, sdb, sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr,
                                                         lo, hi, WIN, 1, G, BR, SCH, QKS, PX, DBG, DOFF, DBGM, ts,
                                                         cmx, cmu, DSR, doff2)
    else:
        dk, dv, sg, ts, cmx, cmu = _s4_dkdv_packed_steps(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs,
                                                         sqh, sdb, sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr,
                                                         lo, diag_end, WIN, 1, G, BR, SCH, QKS, PX, DBG, DOFF, DBGM,
                                                         ts, cmx, cmu, DSR, doff2)
        dk, dv, sg, ts, cmx, cmu = _s4_dkdv_packed_steps(dk, dv, sg, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs,
                                                         sqh, sdb, sds, sdh, offs, offs_n, offs_d, qk_scale, qkr, dpr,
                                                         diag_end, S, WIN, 0, G, BR, SCH, QKS, PX, DBG, DOFF, DBGM,
                                                         ts, cmx, cmu, DSR, doff2)
    if DSR:   # the dS^T row multipliers out of dk (exact: powers of two)
        dk = _ds_row_unscale(dk, cmu)
    if DBGM:
        dst = (b * HK + hk) * S + offs_n
        if SCH == 0:
            _dbg_store(DBG, dk, None, dst, offs_d, 0, D)
            _dbg_store(DBG + tl.num_programs(0) // nnb * S * D, dv, None, dst, offs_d, 0, D)
        else:
            _dbg_store(DBG, dk * (-sg)[:, None], None, dst, offs_d, 0, D)
            _dbg_store(DBG + tl.num_programs(0) // nnb * S * D, dv * (-sg)[:, None], None, dst, offs_d, 0, D)
    if SCH == 0:
        dk = dk * (sm_scale * s_q / (ds_mul * 256.0))
        dv = dv * (s_do / 256.0)
    else:
        tlast = -sg
        dk = dk * ((sm_scale * s_q / (ds_mul * 256.0)) * tlast)[:, None]
        dv = dv * ((s_do / 256.0) * tlast)[:, None]
    tl.store(DK + b * sdkb + hk * sdkh + offs_n[:, None] * sdks + offs_d[None, :], dk.to(DK.dtype.element_ty))
    tl.store(DV + b * sdvb + hk * sdvh + offs_n[:, None] * sdvs + offs_d[None, :], dv.to(DV.dtype.element_ty))


@triton.jit
def _s4_dq_packed_steps(dq, dsmax, tsg, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nds, qkr,
                        dp_scale, lo, hi, WIN: tl.constexpr, MASK: tl.constexpr, BLOCK_N: tl.constexpr,
                        SCH: tl.constexpr, DBG=None, DOFF=0, rr=None, S=0, DBGM: tl.constexpr = 0,
                        DQS: tl.constexpr = 0, ndn=None, rmu=None, DSR: tl.constexpr = 0, sdr=None):
    """dQ steps. SCH > 0: dS8 of step t carries sigma_i tau_t (sigma_i from dO8's row XOR, so the dP product's own
    row sign, kept in dS; tau_t = (-1)^t); C-negate on every step (LLIR fold). qkr: score scale, scalar or per row
    (QK row sign). tau_t (all bit-identical): DQS 0 through the scalar dP scale and (nds tau_t)[:, None] (the
    per-step product of the loop-invariant row vector is converted to the dot layout through LDS every
    step: ds_store + ds_load + a CTA barrier), 1: the plain fma and an i32 XOR of the dS8 cast (x32 hook),
    2: tl.where(tau_t > 0, nds, -nds) of two loop-invariant [M, 1] columns (ndn = -nds[:, None]), 3: the column
    broadcast to [M, BLOCK_N] before the tau_t multiply (the product lands in the dot layout; per-row CSE), 4: as 3
    with a select of the broadcast +-nds, 5: tau_t multiplies p (the fma is the plain one: no per-step conversion).
    DSR: dS8 rows scaled by rmu (power of two from the running row amax dsmax; dq rescaled when it changes).
    DBGM 3 (probe dump, test only, any SCH): dS8 [q rows rr, keys] at DBG + DOFF, unsigned by tau_t and by the dP
    row sign sdr, divided by the row multiplier (exact): the operand as the accumulated product sees it."""
    for start_n in range(lo, hi, BLOCK_N):
        kt = tl.load(kt_base + start_n * sks)
        vt = tl.load(vt_base + start_n * svs)
        p = tl.math.exp2(tl.fma(tl.dot(q, kt), qkr, nl[:, None]))
        if MASK:
            cols = start_n + offs_n
            if WIN >= 0:
                ok = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= rows[:, None] - WIN)
            else:
                ok = cols[None, :] <= rows[:, None]
            p = tl.where(ok, p, 0.0)
        if SCH == 0:   # the original order
            ds = p * tl.fma(tl.dot(do, vt), dp_scale, nds[:, None])
            if DSR:
                dq, dsmax, rmu, ds = _ds_row_step(dq, dsmax, rmu, ds)
            else:
                dsmax = tl.maximum(dsmax, tl.max(tl.abs(ds), 1))
            kn = tl.load(kn_base + start_n * sks)
            dq += tl.dot(ds.to(kn.dtype), kn)
            if DBGM == 3:
                _dbg_ds(DBG, DOFF, rr[:, None] * S + start_n + offs_n[None, :], ds.to(kn.dtype).to(tl.float32), rmu,
                        DSR)
        else:
            if DQS == 1:
                ds = p * tl.fma(tl.dot(do, vt), dp_scale, nds[:, None])
            elif DQS == 2:
                ds = p * tl.fma(tl.dot(do, vt), dp_scale * tsg, tl.where(tsg > 0, nds[:, None], ndn))
            elif DQS == 3:
                ds = p * tl.fma(tl.dot(do, vt), dp_scale * tsg, tl.broadcast_to(nds[:, None], (nds.shape[0], BLOCK_N)) * tsg)
            elif DQS == 4:
                ndb = tl.broadcast_to(nds[:, None], (nds.shape[0], BLOCK_N))
                ds = p * tl.fma(tl.dot(do, vt), dp_scale * tsg, tl.where(tsg > 0, ndb, -ndb))
            elif DQS == 5:   # tau_t on p (exact; (-p) f = -(p f)): the plain fma keeps its hoisted column
                ds = (p * tsg) * tl.fma(tl.dot(do, vt), dp_scale, nds[:, None])
            else:
                ds = p * tl.fma(tl.dot(do, vt), dp_scale * tsg, (nds * tsg)[:, None])
            if DSR:
                dq, dsmax, rmu, ds = _ds_row_step(dq, dsmax, rmu, ds)
            else:
                dsmax = tl.maximum(dsmax, tl.max(tl.abs(ds), 1))
            kn = tl.load(kn_base + start_n * sks)
            if DQS == 1:
                ds8 = _xsign8(ds.to(kn.dtype), tsg)
            else:
                ds8 = ds.to(kn.dtype)
            dq = tl.dot(ds8, kn, -dq)
            if DBGM == 2:
                tl.store(DBG + DOFF + rr[:, None] * S + start_n + offs_n[None, :], ds8.to(tl.float32) * tsg)
            if DBGM == 3:
                _dbg_ds(DBG, DOFF, rr[:, None] * S + start_n + offs_n[None, :], ds8.to(tl.float32) * (tsg * sdr)[:, None],
                        rmu, DSR)
            tsg = -tsg
    return dq, dsmax, tsg, rmu


@triton.jit
def _s4_bwd_dq_packed_kernel(
    Q, K, V, DO, LSE, DELTA, DQ, SC, DEQ, AMAX, SDS, DBG,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
    S, H, sm_scale,
    WIN: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    SCH: tl.constexpr, QKS: tl.constexpr, DBGM: tl.constexpr = 0, FS: tl.constexpr = 0, SGRAN: tl.constexpr = 0,
    DQS: tl.constexpr = 0, DSR: tl.constexpr = 0, TW: tl.constexpr = 0,
):
    """as _fp8_bwd_dq_packed_kernel (ONE_LOAD off, QKB off). Scheme 4: dO8 rows XOR'd once with sigma_i (the dP
    product's row sign, which dS keeps for the dQ product); -ds_mul delta multiplied by sigma_i once. TW: Scheme 4
    per-tile content word (SDS = the base key)."""
    nmb = tl.cdiv(S, BR)
    HK = H // G
    pid = tl.program_id(0)
    nhb = tl.num_programs(0) // (nmb * HK)
    pid_m = nmb - 1 - pid // (HK * nhb)
    hk = pid % HK
    b = ((pid // HK) % nhb).to(tl.int64)
    q_lo = pid_m * BR
    offs = tl.arange(0, G * BR)
    rows = q_lo + offs // G
    h = hk * G + offs % G
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul
    q = tl.load(Q + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :])
    do = tl.load(DO + b * sdb + rows[:, None] * sds + h[:, None] * sdh + offs_d[None, :])
    r = (b * H + h) * S + rows
    nl = tl.load(LSE + r)  # 8 - log2(e) lse
    nd = tl.load(DELTA + r)  # -ds_mul delta
    tw = 0
    if TW:   # rows q_lo of Q8, dO8 (first head of the group, hk G), K8, V8 (kv head hk)
        tw = _tile_word(SDS, Q + b * sqb + (hk * G) * sqh + q_lo * sqs, D, K + b * skb + hk * skh + q_lo * sks, D,
                        V + b * svb + hk * svh + q_lo * svs, D, DO + b * sdb + (hk * G) * sdh + q_lo * sds, D, 4)
    if SCH == 4:
        sd = _sigk(_pst(SDS, tw, SALT_DQ, TW), r, (b * HK + hk) * nmb + pid_m, SGRAN, FS)
        do = _xsign8(do, sd[:, None])
        nd = nd * sd
    else:
        sd = tl.full([G * BR], 1.0, dtype=tl.float32)
    if QKS:
        sq = _sigk(_pst(SDS, tw, SALT_QKQ, TW), r, (b * HK + hk) * nmb + pid_m, SGRAN, FS)
        q = _xsign8(q, sq[:, None])
        qkr = (sq * qk_scale)[:, None]
    else:
        qkr = qk_scale
    kt_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN]
    vt_base = V + b * svb + hk * svh + offs_d[:, None] + offs_n[None, :] * svs  # V^T [D, BN]
    kn_base = K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :]  # K [BN, D]
    dq = tl.zeros([G * BR, D], dtype=tl.float32)
    dsmax = tl.zeros([G * BR], dtype=tl.float32)
    if DSR:   # running query-row amax of dS (from DS_ROW_FLOOR) and the exponent of its multiplier
        dsmax, rmu = _ds_row_init(dsmax)
    else:
        rmu = tl.zeros([G * BR], dtype=tl.int32)
    tsg = dp_scale * 0.0 + 1.0
    ndn = -nd[:, None]
    diag_lo = (q_lo // BLOCK_N) * BLOCK_N
    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        dq, dsmax, tsg, rmu = _s4_dq_packed_steps(dq, dsmax, tsg, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n,
                                             nl, nd, qkr, dp_scale, lo, q_lo + BR, WIN, 1, BLOCK_N, SCH, DBG, tl.num_programs(0) // nmb * G * BR * S * D // BR, r, S, DBGM,
                                             DQS, ndn, rmu, DSR, sd)
    else:
        dq, dsmax, tsg, rmu = _s4_dq_packed_steps(dq, dsmax, tsg, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n,
                                             nl, nd, qkr, dp_scale, 0, diag_lo, WIN, 0, BLOCK_N, SCH, DBG, tl.num_programs(0) // nmb * G * BR * S * D // BR, r, S, DBGM,
                                             DQS, ndn, rmu, DSR, sd)
        dq, dsmax, tsg, rmu = _s4_dq_packed_steps(dq, dsmax, tsg, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n,
                                             nl, nd, qkr, dp_scale, diag_lo, q_lo + BR, WIN, 1, BLOCK_N, SCH, DBG, tl.num_programs(0) // nmb * G * BR * S * D // BR, r, S, DBGM,
                                             DQS, ndn, rmu, DSR, sd)
    if DSR:   # the dS row multipliers out of dq (exact: powers of two); the floor is not an amax
        amx = tl.max(dsmax, 0)
        tl.store(AMAX + pid, tl.where(amx > DS_ROW_FLOOR, amx, 0.0) / ds_mul)
        dq = _ds_row_unscale(dq, rmu)
    else:
        tl.store(AMAX + pid, tl.max(dsmax, 0) / ds_mul)
    if DBGM:
        if SCH == 0:
            _dbg_store(DBG, dq, None, r, offs_d, 0, D)
        else:
            _dbg_store(DBG, dq * (-tsg * sd)[:, None], None, r, offs_d, 0, D)
    if SCH == 0:
        dq = dq * (sm_scale * s_k / (ds_mul * 256.0))
    else:
        dq = dq * ((sm_scale * s_k / (ds_mul * 256.0)) * -tsg * sd)[:, None]
    tl.store(DQ + b * sdqb + rows[:, None] * sdqs + h[:, None] * sdqh + offs_d[None, :], dq.to(DQ.dtype.element_ty))


# ----------------------------------------------------------------------------------------------
# host
# ----------------------------------------------------------------------------------------------


def _packed_ok(cfg, s, g):
    return cfg[0] > 0 and g & (g - 1) == 0 and s % cfg[0] == 0 and s % cfg[1] == 0


def _s4_unsupported(s, g, win):
    """why the Scheme 1 / 4 kernels cannot run this call (None: they can). Every launch of a Scheme 1 / 4 call is an
    _s4 kernel: the plain-only variants (QK_BF16, ONE_LOAD_*, the per-head backward kernels) are refused."""
    if LEGACY:
        return "GPTOSS_FP8_ATTN_LEGACY=1 (plain kernels only)"
    if QK_BF16 or ONE_LOAD_DKDV or ONE_LOAD_DQ:
        return "GPTOSS_FP8_ATTN_QK_BF16 / ONE_LOAD_* (plain kernels only)"
    bm = CFG["fwd_win" if win >= 0 else "fwd_full"][0]
    br = CFG["fwd_win_packed" if win >= 0 else "fwd_full_packed"]
    if not ((win < 0 or SWA_PACKED_FWD) and _packed_ok(br, s, g)) and s % bm:
        return f"forward: sequence {s} not a multiple of the forward tile"
    for kind in ("dkdv_packed", "dq_packed"):
        cfg = CFG[f"{kind}_{'win' if win >= 0 else 'full'}"]
        if not _packed_ok(cfg, s, g):
            return f"{kind}: needs a power-of-two GQA group and the sequence a multiple of {cfg[0]} and {cfg[1]}"
    return None


def supported(q, k, v, causal, window_size, dropout_p=0.0) -> Optional[str]:
    r = _bf16_supported(q, k, v, causal, window_size, dropout_p)
    if r is not None:
        return r
    if q.dtype != torch.bfloat16:
        return "dtype"
    if SCH > 0:
        r = _s4_unsupported(q.shape[1], q.shape[2] // k.shape[2], _win(window_size))
        if r is not None:
            return f"Scheme {SCH} FP8 attention: {r}"
    return None


_WARNED = set()


def _legacy_bwd(what):
    """a plain-only backward launch (the original kernels): no per-row dS scale there."""
    _plain_only(what)
    if DS_ROW and what not in _WARNED:
        import warnings

        _WARNED.add(what)
        warnings.warn(f"FP8 attention: {what} runs the original kernel, with the per-tensor dS scale only "
                      "(GPTOSS_FP8_ATTN_DS_ROW applies to the GQA-packed backward kernels)", stacklevel=3)


def _plain_only(what):
    """the plain kernels: refused under Scheme 1 / 4 (strict: no product of a Scheme 1 / 4 call runs unsigned)."""
    if SCH > 0:
        raise RuntimeError(f"FP8 attention Scheme {SCH}: {what} has no Scheme {SCH} kernel (see supported())")


def _empty_bf16_like(t, dtype):
    b, s, h, d = t.shape
    if t.stride(0) < t.stride(1):
        return torch.empty((s, b, h, d), dtype=dtype, device=t.device).permute(1, 0, 2, 3)
    return torch.empty((b, s, h, d), dtype=dtype, device=t.device)


def _dbg_buf(kind, n, dev):
    if DBG is None:
        return None
    DBG[kind] = torch.full((n,), float("nan"), dtype=torch.float32, device=dev)
    return DBG[kind]


def _sgk():
    kw = {"SGRAN": 1} if SGRAN and SCH == 4 else {}
    if DBG_FS and SCH == 4:   # test: forced sigma (no seed load / hash) also without the debug buffer (perf probe)
        kw["FS"] = DBG_FS
    return kw


def _dbg_ops_buf(kind, n_out, n_ops, dev, n_alpha=0):
    """debug buffer: n_out NaN-filled output values, then (DBG_OPS 2) n_ops zeros (operand blocks) and n_alpha ones
    (forward alphas: a step a row never visits rescales by 1)."""
    if DBG is None:
        return None
    if DBG_OPS != 2:
        return _dbg_buf(kind, n_out + (n_ops if DBG_OPS else 0), dev)
    buf = torch.full((n_out + n_ops + n_alpha,), float("nan"), dtype=torch.float32, device=dev)
    buf[n_out:n_out + n_ops].zero_()
    buf[n_out + n_ops:].fill_(1.0)
    DBG[kind] = buf
    return buf


def _dbg_kw(buf, nodps=False):
    if buf is None:
        return _sgk()
    kw = dict(_sgk(), DBGM=3 if DBG_OPS == 2 else (2 if DBG_OPS else 1), FS=DBG_FS)
    if nodps:
        kw["NODPS"] = DBG_NODPS
    return kw


def fp8_attn_fwd(q, k, v, sink, sm_scale, window_size, st, out_sbhd=False):
    """Returns o (bf16), lse, q8 / k8 / v8 and sc = [Q, K, V, dO] dequant scales (dO's filled by the backward)."""
    b, s, h, d = q.shape
    hk = k.shape[2]
    win = _win(window_size)
    dev = q.device
    st.ensure(dev)
    if not _dense(q):
        q = q.contiguous()
    if not st.q_init:  # first step: current scaling for Q
        _amax_into(q, st.deq[0:], 0)
        st.q_init = True
    sc = torch.empty((8,), dtype=torch.float32, device=dev)   # [Q, K, V, dO scales, seed word (int32 bits), -]
    sds = sc.view(torch.int32)[4:5]
    k = k if _dense(k) else k.contiguous()
    v = v if _dense(v) else v.contiguous()
    kvpart = None
    if KV_DELAYED and k.stride() == v.stride():
        if not st.kv_init:  # first step: current scaling for K / V
            _amax_into(k, st.deq[4:], 0)
            _amax_into(v, st.deq[5:], 0)
            st.kv_init = True
        k8 = torch.empty_strided(k.shape, k.stride(), dtype=FP8, device=dev)
        v8 = torch.empty_strided(v.shape, v.stride(), dtype=FP8, device=dev)
        nkv = k.numel()
        gkv = triton.cdiv(nkv, _QB * _QI)
        kvpart = _part(2 * gkv, dev)
        _kv_quant_kernel[(gkv,)](k, v, k8, v8, st.deq, sc, kvpart, nkv, BLOCK=_QB, ITERS=_QI, num_warps=8)
    else:
        k8, v8 = quant_fp8_current([k, v], sc[1:])
    q8 = torch.empty_strided(q.shape, q.stride(), dtype=FP8, device=dev)
    o = _empty_like_layout(q)
    if out_sbhd and o.is_contiguous() and b > 1:
        o = torch.empty((s, b, h, d), dtype=q.dtype, device=dev).permute(1, 0, 2, 3)
    lse = torch.empty((b, h, s), dtype=torch.float32, device=dev)
    sink_t = sink if sink is not None else lse
    g = h // hk
    qkb = False
    br, bn_p, nw_p, ns_p = CFG["fwd_win_packed" if win >= 0 else "fwd_full_packed"]
    tw = int(SCH == 4 and S4_TILE)
    if tw:  # PRIMUS_TURBO_S4_SIGN=hash, per-tile key: every program hashes its own rows (word = the base key)
        check_tile_operands(q, k8, v8)
        word = tile_key_base(dev)
    elif SCH == 4 and S4_HASH:  # hash, per-call key: the word from the call's inputs (no counter, no step seed)
        word = content_word(q, k, v)
    else:
        word = st.seed.next(dev) if SCH == 4 else st.seed.word   # the call's seed word (stored to sds for the backward)
    if not LEGACY and (win < 0 or SWA_PACKED_FWD) and br > 0 and g & (g - 1) == 0 and s % br == 0 and s % bn_p == 0:
        part = _part(s // br * hk * b, dev)
        dbg = _dbg_ops_buf("fwd", b * h * s * (d + 1), b * h * s * s if DBG_OPS == 2 else 0, dev,
                           b * h * s * triton.cdiv(s, bn_p) if DBG_OPS == 2 else 0)
        kn = ["_s4_swa_fwd_packed_kernel"]
        lsum = LSUM_WIN if win >= 0 else (2 if LSUM_FULL == 2 else 0)
        geo = (br, bn_p)
        _s4_swa_fwd_packed_kernel[(s // br, hk, b)](
            q, q8, k8, v8, o, lse, sink_t, sc, st.deq, part, word, sds, dbg if dbg is not None else sc,
            q.stride(0), q.stride(1), q.stride(2), q8.stride(0), q8.stride(1), q8.stride(2),
            k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            s, h, sm_scale,
            WIN=win, HAS_SINK=sink is not None, G=g, BR=br, BLOCK_N=bn_p, D=d, SCH=SCH, QKS=QK_SIG and SCH == 4,
            PX=_pxk(PX_WIN), LSUM=LSUM_WIN if win >= 0 else (2 if LSUM_FULL == 2 else 0), SLATE=0 if tw else SEED_LATE,
            TW=tw, num_warps=nw_p, num_stages=ns_p, **_wpe_s4win(win), **_dbg_kw(dbg),
        )
    elif not LEGACY and not QK_BF16:
        bm, bn, nw, ns = CFG["fwd_win" if win >= 0 else "fwd_full"]
        part = _part(s // bm * h * b, dev)
        dbg = _dbg_ops_buf("fwd", b * h * s * (d + 1), b * h * s * s if DBG_OPS == 2 else 0, dev,
                           b * h * s * triton.cdiv(s, bn) if DBG_OPS == 2 else 0)
        kn = ["_s4_fwd_kernel"]
        lsum = LSUM_FULL if win < 0 else (2 if LSUM_WIN == 2 else int(SUM_DOT))
        geo = (bm, bn)
        _s4_fwd_kernel[(s // bm * h * b,)](
            q, q8, k8, v8, o, lse, sink_t, sc, st.deq, part, word, sds, dbg if dbg is not None else sc,
            q.stride(0), q.stride(1), q.stride(2), q8.stride(0), q8.stride(1), q8.stride(2),
            k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            s, h, h // hk, sm_scale,
            WIN=win, HAS_SINK=sink is not None, BLOCK_M=bm, BLOCK_N=bn, D=d, SCH=SCH,
            LSUM=LSUM_FULL if win < 0 else (2 if LSUM_WIN == 2 else int(SUM_DOT)), QKS=QK_SIG and SCH == 4, PX=_pxk(PX_FWD), NP=NPEEL, SLATE=0 if tw else SEED_LATE, TW=tw, num_warps=nw, num_stages=ns, **_wpe('fwd', win),
            **_dbg_kw(dbg),
        )
    elif (win < 0 or SWA_PACKED_FWD) and br > 0 and g & (g - 1) == 0 and s % br == 0 and s % bn_p == 0:
        _plain_only("the window forward")
        kn = ["_fp8_swa_fwd_packed_kernel"]
        lsum = 0
        geo = (br, bn_p)
        part = _part(s // br * hk * b, dev)
        _fp8_swa_fwd_packed_kernel[(s // br, hk, b)](
            q, q8, k8, v8, o, lse, sink_t, sc, st.deq, part,
            q.stride(0), q.stride(1), q.stride(2), q8.stride(0), q8.stride(1), q8.stride(2),
            k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            s, h, sm_scale,
            WIN=win, HAS_SINK=sink is not None, G=g, BR=br, BLOCK_N=bn_p, D=d, num_warps=nw_p, num_stages=ns_p, **_wpe('fwd', win),
        )
    else:
        _plain_only("the forward")
        kn = ["_fp8_fwd_kernel"]
        lsum = int(SUM_DOT)
        bm, bn, nw, ns = CFG["fwd_win" if win >= 0 else "fwd_full"]
        geo = (bm, bn)
        qkb = QK_BF16 and win < 0 and kvpart is not None and q.stride() == q8.stride()
        part = _part(s // bm * h * b, dev)
        _fp8_fwd_kernel[(s // bm * h * b,)](
            q, q8, k8, v8, o, lse, sink_t, sc, st.deq, part, k,
            q.stride(0), q.stride(1), q.stride(2), q8.stride(0), q8.stride(1), q8.stride(2),
            k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            s, h, h // hk, sm_scale,
            WIN=win, HAS_SINK=sink is not None, BLOCK_M=bm, BLOCK_N=bn, D=d, SUM_DOT=SUM_DOT, QKB=qkb, num_warps=nw, num_stages=ns, **_wpe('fwd', win),
        )
    if kvpart is not None:  # the next step's Q, K, V scales
        _fin_kernel[(3,)](part, part.numel(), kvpart, gkv, kvpart[gkv:], gkv, st.deq, I0=0, I1=4, I2=5,
                          M0=0, M1=0, M2=0, margin=1.0, BLOCK=1024, num_warps=4)
    else:
        _scale(part, st.deq[0:], 0)  # the next step's Q scale
    if CAP is not None:   # test hook: this call's FP8 operands, scales, lse
        CAP.update(q8=q8, k8=k8, v8=v8, sc=sc, lse=lse)
    LAST["fwd"] = dict(kernel=kn[0], rows=geo[0], bn=geo[1], lsum=lsum, win=win)
    _census("fwd", st, kn, (b, s, h, hk, d), win, sc, psum=lsum == 1, tw=tw)
    return o, lse, q8, k8, v8, sc, (q, k) if qkb else None


def fp8_attn_bwd(do, q8, k8, v8, o, lse, sc, sink, sm_scale, window_size, st, qk16=None):
    b, s, h, d = q8.shape
    hk = k8.shape[2]
    win = _win(window_size)
    dev = q8.device
    if do.stride(-1) != 1 or not _dense(do):
        do = do.contiguous()
    if not st.do_init:  # first step: current scaling for dO, the bound for dS
        _amax_into(do, st.deq[1:], 0)
        _init_ds_kernel[(1,)](st.deq, sc, D=d)
        st.do_init = True
    elif DO_CURRENT:  # this call's dO amax (_fin_kernel's delayed DEQ[1] for the next call is overwritten again)
        _amax_into(do, st.deq[1:], 0)
    do8 = torch.empty_strided(do.shape, do.stride(), dtype=FP8, device=dev)
    delta = torch.empty_like(lse)  # ND
    nl = torch.empty_like(lse)
    has_sink = sink is not None
    nmb = s // PRE_BM
    dsp = torch.empty((b, h, nmb), dtype=torch.float32, device=dev) if has_sink else delta
    dopart = _part(nmb * h * b, dev)
    _fp8_bwd_pre_kernel[(nmb, h, b)](
        o, do, do8, lse, delta, nl, sink if has_sink else lse, dsp, sc, st.deq, dopart,
        o.stride(0), o.stride(1), o.stride(2), do.stride(0), do.stride(1), do.stride(2),
        do8.stride(0), do8.stride(1), do8.stride(2),
        s, h, HAS_SINK=has_sink, BLOCK_M=PRE_BM, D=d, DQ8=int(DELTA_DO8), num_warps=PRE_WARPS,
    )
    dq = _empty_bf16_like(q8, o.dtype)
    dk = _empty_bf16_like(k8, o.dtype)
    dv = _empty_bf16_like(v8, o.dtype)
    g = h // hk
    q16, k16 = qk16 if qk16 is not None else (q8, k8)
    qkb = qk16 is not None
    pk = CFG["dkdv_packed_win" if win >= 0 else "dkdv_packed_full"]
    sds = sc.view(torch.int32)[4:5]   # the forward's call word (per-tile key: the base key)
    tw = int(SCH == 4 and S4_TILE)
    if tw:
        check_tile_operands(q8, k8, v8, do8)
    packed_kv = _packed_ok(pk, s, g)
    if not LEGACY and packed_kv and not qkb and not ONE_LOAD_DKDV:
        br, bn, nw, ns = pk
        dbg = _dbg_ops_buf("dkdv", 2 * b * hk * s * d, 2 * b * h * s * s, dev)
        kn = ["_s4_bwd_dkdv_packed_kernel"]
        geo = [(br, bn)]
        _s4_bwd_dkdv_packed_kernel[(s // bn * hk * b,)](
            q8, k8, v8, do8, nl, delta, dk, dv, sc, st.deq, sds, dbg if dbg is not None else sc,
            q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
            v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
            s, h, sm_scale,
            WIN=win, G=g, BR=br, BLOCK_N=bn, D=d, SCH=SCH, QKS=QK_SIG and SCH == 4, PX=_pxk(PX_DKV), DSR=int(DS_ROW),
            TW=tw, num_warps=nw, num_stages=ns, **_wpe('dkdv', win), **_dbg_kw(dbg, nodps=True),
        )
    elif packed_kv:
        _legacy_bwd("dK / dV with GPTOSS_FP8_ATTN_QK_BF16 / ONE_LOAD_DKDV")
        kn = ["_fp8_bwd_dkdv_packed_kernel"]
        br, bn, nw, ns = pk
        geo = [(br, bn)]
        _fp8_bwd_dkdv_packed_kernel[(s // bn * hk * b,)](
            q8, k8, v8, do8, nl, delta, dk, dv, sc, st.deq, q16, k16,
            q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
            v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
            s, h, sm_scale,
            WIN=win, G=g, BR=br, BLOCK_N=bn, D=d, ONE_LOAD=ONE_LOAD_DKDV, QKB=qkb, num_warps=nw, num_stages=ns, **_wpe('dkdv', win),
        )
    else:
      _legacy_bwd("the per-head dK / dV kernel")
      kn = ["_fp8_bwd_dkdv_kernel"]
      assert not qkb, "GPTOSS_FP8_ATTN_QK_BF16 needs the packed dK / dV kernel"
      bm, bn, nw, ns = CFG["dkdv_win" if win >= 0 else "dkdv_full"]
      geo = [(bm, bn)]
      _fp8_bwd_dkdv_kernel[(s // bn * hk * b,)](
        q8, k8, v8, do8, nl, delta, dk, dv, sc, st.deq,
        q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
        v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
        s, h, h // hk, sm_scale,
        WIN=win, BLOCK_M=bm, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
    pq = CFG["dq_packed_win" if win >= 0 else "dq_packed_full"]
    packed_q = _packed_ok(pq, s, g)
    if not LEGACY and packed_q and not qkb and not ONE_LOAD_DQ:
        br, bn, nw, ns = pq
        dspart = _part(s // br * hk * b, dev)
        dbg = _dbg_ops_buf("dq", b * h * s * d, b * h * s * s, dev)
        kn.append("_s4_bwd_dq_packed_kernel")
        geo.append((br, bn))
        _s4_bwd_dq_packed_kernel[(s // br * hk * b,)](
            q8, k8, v8, do8, nl, delta, dq, sc, st.deq, dspart, sds, dbg if dbg is not None else sc,
            q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
            v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2),
            s, h, sm_scale,
            WIN=win, G=g, BR=br, BLOCK_N=bn, D=d, SCH=SCH, QKS=QK_SIG and SCH == 4, DQS=DQ_SIGN if SCH > 0 else 0,
            DSR=int(DS_ROW), TW=tw, num_warps=nw, num_stages=ns, **_wpe('dq', win), **_dbg_kw(dbg),
        )
    elif packed_q:
        _legacy_bwd("dQ with GPTOSS_FP8_ATTN_QK_BF16 / ONE_LOAD_DQ")
        kn.append("_fp8_bwd_dq_packed_kernel")
        br, bn, nw, ns = pq
        geo.append((br, bn))
        dspart = _part(s // br * hk * b, dev)
        _fp8_bwd_dq_packed_kernel[(s // br * hk * b,)](
            q8, k8, v8, do8, nl, delta, dq, sc, st.deq, dspart, q16, k16,
            q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
            v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2),
            s, h, sm_scale,
            WIN=win, G=g, BR=br, BLOCK_N=bn, D=d, ONE_LOAD=ONE_LOAD_DQ, QKB=qkb, num_warps=nw, num_stages=ns, **_wpe('dq', win),
        )
    else:
      _legacy_bwd("the per-head dQ kernel")
      kn.append("_fp8_bwd_dq_kernel")
      assert not qkb, "GPTOSS_FP8_ATTN_QK_BF16 needs the packed dQ kernel"
      bm, bn, nw, ns = CFG["dq_win" if win >= 0 else "dq_full"]
      geo.append((bm, bn))
      dspart = _part(s // bm * h * b, dev)
      _fp8_bwd_dq_kernel[(s // bm * h * b,)](
        q8, k8, v8, do8, nl, delta, dq, sc, st.deq, dspart,
        q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
        v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        s, h, h // hk, sm_scale,
        WIN=win, BLOCK_M=bm, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
    if CAP is not None:
        CAP.update(do8=do8)
    # the next step's dO scale and dS multiplier
    _fin_kernel[(2,)](dopart, dopart.numel(), dspart, dspart.numel(), dspart, 0, st.deq, I0=1, I1=2, I2=7,
                      M0=0, M1=1, M2=0, margin=DS_MARGIN, BLOCK=1024, num_warps=4)
    dsink = dsp.sum(dim=(0, 2)).to(sink.dtype) if has_sink else None
    LAST["bwd"] = dict(kernels=kn, dkdv=geo[0], dq=geo[1], win=win)
    _census("bwd", st, kn, (b, s, h, hk, d), win, sc, tw=tw)
    return dq, dk, dv, dsink


# ----------------------------------------------------------------------------------------------
# numerics validation (numbug): per-call census and the in-situ bias probe (fp8_attn_probe); read-only on the
# training math (host-side records; the probe replays a call on cloned state, see fp8_attn_probe)
# ----------------------------------------------------------------------------------------------
NB_QUIET = [0]   # > 0 inside the probe's replays: no census record, no nested probe
LAST = {}        # launch geometry of the last forward / backward call (kernel names, (rows, BLOCK_N), row-sum mode)


def products(pas, sch, qk_sig, psum):
    """{product: scheme it runs} of one forward / backward call. Single-WMMA products (K = head dim): Scheme 4 sigma
    ("sigma") or plain; chained products: plain / s1 / s4. Psum: the P x ones row-sum WMMA (forward LSUM 1 only)."""
    ch = {0: "plain", 1: "s1", 4: "s4"}[sch]
    qk = "sigma" if sch == 4 and qk_sig else "plain"
    dp = "sigma" if sch == 4 else "plain"
    if pas == "fwd":
        r = {"QK": qk, "PV": ch}
        if psum:
            r["Psum"] = ch
        return r
    return {"QK_dkdv": qk, "dP_dkdv": dp, "dV": ch, "dK": ch, "QK_dq": qk, "dP_dq": dp, "dQ": ch}


def _census(pas, st, kernels, shape, win, sc, psum=False, tw=0):
    """one census record per forward / backward call (scheme2.record_attn; counts in COUNT mode, the full record
    only on call-log steps; tw: per-tile content words, the call's word is the base key)."""
    if NB_QUIET[0]:
        return
    from primus_turbo.pytorch.ops import scheme2

    if not (scheme2.COUNT or scheme2.LOG["on"]):
        return
    qks = bool(QK_SIG and SCH == 4)
    scheme2.record_attn(model="gptoss", pas=pas, layer=st.seed.layer if st.seed is not None else -1, sch=SCH,
                        qk_sig=qks, kernels=kernels, shape=shape, window=win,
                        products=products(pas, SCH, qks, psum),
                        word_t=sc.view(torch.int32)[4] if SCH == 4 else None, key="tile" if tw else "call")


_DEBUG = os.environ.get("GPTOSS_FP8_ATTN_DEBUG", "0") == "1"
_SEEN = set()


def _dbg(tag, **ts):
    if not _DEBUG or tag in _SEEN:
        return
    _SEEN.add(tag)
    print(f"[gptoss_fp8_attn] {tag}: " + " ".join(f"{n}{tuple(t.shape)}/{t.stride()}/dense={_dense(t)}" for n, t in ts.items()),
          flush=True)


class GptOssSinkAttnFp8Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, sm_scale, window_size, out_sbhd, st):
        _dbg(f"fwd{window_size[0]}", q=q, k=k, v=v)
        nbp, st.nbp = getattr(st, "nbp", None), None   # numbug probe inputs (gptoss_sink_attn_fp8, probe steps only)
        o, lse, q8, k8, v8, sc, qk16 = fp8_attn_fwd(q, k, v, sink, sm_scale, window_size, st, out_sbhd)
        ctx.nbp = nbp
        ctx.qkb = qk16 is not None
        ctx.save_for_backward(q8, k8, v8, o, lse, sc, sink, *(qk16 or ()))
        ctx.sm_scale = sm_scale
        ctx.window_size = window_size
        ctx.st = st
        return o

    @staticmethod
    def backward(ctx, do):
        q8, k8, v8, o, lse, sc, sink, *qk16 = ctx.saved_tensors
        _dbg(f"bwd{ctx.window_size[0]}", do=do, o=o)
        dq, dk, dv, dsink = fp8_attn_bwd(do, q8, k8, v8, o, lse, sc, sink, ctx.sm_scale, ctx.window_size, ctx.st,
                                         tuple(qk16) if ctx.qkb else None)
        if getattr(ctx, "nbp", None) is not None:   # after the training backward: replay + per-product statistics
            from . import fp8_attn_probe

            nbp, ctx.nbp = ctx.nbp, None
            fp8_attn_probe.run(nbp, do, q8, k8, v8, o, lse, sc, dq, dk, dv)
        return dq, dk, dv, dsink, None, None, None, None


def gptoss_sink_attn_fp8(q, k, v, sink=None, softmax_scale=None, window_size=(-1, 0), out_sbhd=False, state=None):
    """FP8 (e4m3, per-tensor scales) GPT-OSS sink attention. state: an Fp8AttnState per attention layer (the
    delayed Q / dS scales, and dO's with A4_DO_CURRENT=0); a fresh one (current scaling for this call) if None."""
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    st = state if state is not None else Fp8AttnState()
    ws = tuple(int(x) for x in window_size)
    if not NB_QUIET[0] and torch.is_grad_enabled() and q.requires_grad:
        # numbug in-situ probe (probe steps only): this call's inputs and pre-call state, taken here because grad mode
        # is off inside the Function's forward (and a no-grad forward, e.g. before an activation recompute, has no
        # backward); the forward hands them to its backward
        from . import fp8_attn_probe

        st.nbp = fp8_attn_probe.begin(q, k, v, sink, float(softmax_scale), ws, st)
    return GptOssSinkAttnFp8Func.apply(q, k, v, sink, float(softmax_scale), ws, bool(out_sbhd), st)
