###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""fused_mega_moe_fp8blk for hidden / expert-ffn sizes that are not multiples of 256 (GPT-OSS: H = I = 2880).

The FP8-block MegaMoE kernels need H, I multiples of 256 (and the grouped GEMMs whole-K scale planes); this wraps
them with zero padding to Hp, Ip (multiples of 512, e.g. 3072):
  * the weight caches hold zero-padded 128x128-block FP8 copies (one masked Triton quant kernel, no padded bf16
    copy); w1's gate and up halves are padded separately (rows [0, I) -> [0, I), [I, 2I) -> [Ip, Ip + I)), so
    l1 is [P, 2Ip] with the SwiGLU halves where the activation kernels expect them; the padded columns of l1,
    act, l2, dact and grad_l1 are exactly zero;
  * x / dy are padded to Hp columns (one small copy), the combine reads the first H of the Hp pool columns;
  * the fc1 dgrad (K = 2Ip, whose whole-K scale planes do not fit LDS) runs as two K = Ip GEMMs on the gate / up
    halves, summed in fp32 inside the combine;
  * the wgrads run on the padded operands into a padded bf16 buffer, then the real block is written into
    main_grad (copy on the step's first write, add otherwise).
"""

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk as _B
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_fp8blk_mxgp_kernel import mxgp_fp8blk_nt
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_fp8blk_nt_kernel import flygg_fp8blk_nt
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, main_grad_first_write
from primus_turbo.triton.quantization.quantization_fp8blk_moe_kernel import (
    MX,
    _ue8m0_exp,
    build_routing_blk,
    expert_order_lpt_fused,
    pow2_neg_fly,
    quant_dual_blk,
    route_dw,
    swiglu_bwd_dual_blk,
    swiglu_fwd_dual_blk,
)

__all__ = ["PaddedFP8BlockWeightCache", "fused_mega_moe_fp8blk_padded", "pad_dim"]

_FP8 = torch.float8_e4m3fn


# PRIMUS_OSS_MOE_TW=1: tensorwise FP8 -- one power-of-two scale per activation / gradient tensor and per expert
# weight, broadcast into the same E8M0 planes (the GEMMs are unchanged). Activations are block-quantized by the fused
# kernels, then re-scaled to the tensor's largest block exponent (_tw_requant).
_TW = __import__("os").environ.get("PRIMUS_OSS_MOE_TW", "0") == "1"
# PRIMUS_OSS_MOE_MX=1: MXFP8 -- activations / gradients with one E8M0 per 32 elements along the GEMM K (1x32 row
# scales for the fwd / dgrad A operands, 32x1 token-direction scales for the wgrads), weights with one per 16 x 32
# (the finest weight block the grouped GEMMs take: one B scale row per 16-row fragment); wgrads on vk (x4 planes).
_MX = __import__("os").environ.get("PRIMUS_OSS_MOE_MX", "0") == "1"
assert not (_TW and _MX), "PRIMUS_OSS_MOE_TW and PRIMUS_OSS_MOE_MX are exclusive"
# PRIMUS_OSS_MOE_MX4=1: MXFP4 experts on gfx1250 (fused_mega_moe_mxfp4_pad); the caches hold MXFP4 copies instead.
_MX4 = __import__("os").environ.get("PRIMUS_OSS_MOE_MX4", "0") == "1"
# PRIMUS_MOE_FP8_NO_QT=1: the caches keep only q / s; the transposed copy for the dgrads is built per backward into a
# transient buffer (TW / block: byte transpose of q plus the block scale words; MX: the 16x32 w^T quant of the weight,
# since MX w^T has its own blocks) and freed after use. Saves ~1 GB per layer of static memory for GPT-OSS 20B.
_NO_QT = __import__("os").environ.get("PRIMUS_MOE_FP8_NO_QT", "0") == "1"
# PRIMUS_OSS_MOE_WG_DIRECT=1 (TW / MX, vk wgrad): the expert wgrads are stored by the vk epilogue straight into the
# unpadded bf16 main_grad (clipped to the real rows / columns; beta = 0 on the step's first write, else the old value
# is added in fp32 before the one bf16 rounding), instead of a padded bf16 buffer + the _unpad copy / add. First
# write: bit-identical to the padded path.
_WG_DIRECT = __import__("os").environ.get("PRIMUS_OSS_MOE_WG_DIRECT", "0") == "1"
# PRIMUS_OSS_MOE_FUSE_TW=1 (TW): the tensorwise exponents come from one Triton launch (exact float-bit math) instead of
# ~7 torch elementwise launches, and the current-scaling amax of x / dy from two launches instead of abs (a bf16 copy)
# + amax + the exponent ops.
# PRIMUS_OSS_MOE_VK_KWIN_EVEN=1: shapes registered by note_even_routing() (Primus' forced-even router: every expert
# gets exactly ceil(T K / E) tokens) size the vk wgrad's kwin_max from that window instead of from the T-token bound,
# so windows <= 4096 run the 4096-window kernel, whose smaller scale planes leave LDS room for PRIMUS_OSS_MOE_VK_NB
# buffers (and PRIMUS_OSS_MOE_VK_GM group_m). Static (CUDA-graph safe, no host sync), guarded by a device assert.
_VK_KWIN_EVEN = __import__("os").environ.get("PRIMUS_OSS_MOE_VK_KWIN_EVEN", "0") == "1"
_VK_NB4096 = int(__import__("os").environ.get("PRIMUS_OSS_MOE_VK_NB", "3"))
_VK_GM4096 = int(__import__("os").environ.get("PRIMUS_OSS_MOE_VK_GM", "0"))
_EVEN_SHAPES = set()
# PRIMUS_OSS_MOE_MX8_WG=1 (MX + WG_DIRECT + VK_KWIN_EVEN, forced-even windows of a multiple of 512 tokens): the expert
# wgrads run as the Gluon grouped MXFP8 GEMM (gluon/gemm/grouped_gemm_mxfp8_wgrad: dsv4up main loop with plain-layout
# scale loads, 2x2 CTA clusters) instead of the FlyDSL vk kernel; same main_grad semantics, bit-identical C.
_MX8_WG = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_WG", "0") == "1"


# PRIMUS_OSS_MOE_MX8_GG=1 (MX, forced-even routing, windows a multiple of 512 rows): the expert forward / dgrad grouped
# GEMMs (fc1, fc2, dact, dx gate / up) run as the Gluon grouped MXFP8 GEMM (gluon/gemm/grouped_gemm_mxfp8_fwd: dsv4up
# main loop, 2x2 CTA clusters, packed scales) instead of the FlyDSL mxgp kernel; bit-identical C on the live rows.
# PRIMUS_OSS_MOE_MX8_GG_CHECK=N: the first N such calls also run mxgp and assert torch.equal (debug).
_MX8_GG = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_GG", "0") == "1"
_MX8_GG_CHECK = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MX8_GG_CHECK", "0"))
_MX8_GG_CHECKED = {}
_MX8_GG_PK = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_GG_PK", "1") == "1"
# PRIMUS_OSS_MOE_MX8_GG_WPK (default 1): the MX8 weight refresh (MX8_WREF=2) writes the weight scale planes (s, sT)
# packed; other consumers (the mxgp fallback) get them unpacked.
_MX8_GG_WPK = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_GG_WPK", "1") == "1"
# PRIMUS_OSS_MOE_MX8_GG_DXCAT=1: the fc1 dgrad runs as ONE grouped GEMM over K = 2 IP (grad of gate || up times
# w1^T with the halves side by side: the refresh writes w1's qT / sT as [E, HP, 2 IP]) instead of two K = IP GEMMs
# summed in the combine: one fp32 accumulation and one bf16 rounding instead of two roundings + a bf16 add (not
# bit-identical, more accurate), one [P, HP] output less to write and read.
_MX8_GG_DXCAT = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_GG_DXCAT", "0") == "1"
# PRIMUS_OSS_MOE_MX8_GG_SKIP=1: the GEMM skips the last 128 k when they are zero padding of both operands (K = HP / IP
# padded from H / I <= K - 128); exact (the skipped WMMAs add zeros). Filled per K by the forward.
_MX8_GG_SKIP = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_GG_SKIP", "0") == "1"
_MX8_GG_KREAL = {}


def note_even_routing(T: int, K: int, E: int) -> None:
    """Called by a router whose per-expert token counts are exactly balanced for (T tokens, top-K, E experts)."""
    _EVEN_SHAPES.add((T, K, E))


_FUSE_TW = __import__("os").environ.get("PRIMUS_OSS_MOE_FUSE_TW", "0") == "1"
# PRIMUS_OSS_MOE_FAST_ROUTE=1: the pool-table build runs on chunks of up to 1024 routes (<= 256 chunks), so its
# one-program offset scan is over [<=256, E] instead of [R / 128, E] (~0.1 ms per call at R = 131072). Same tables.
_FAST_ROUTE = __import__("os").environ.get("PRIMUS_OSS_MOE_FAST_ROUTE", "0") == "1"
# PRIMUS_OSS_MOE_MX8_WREF (MX, default 0): the expert-weight quant runs as the persistent Gluon TDM kernel
# (gluon/quantization/mx8_moe_gluon.mx8_w_refresh, same bytes). "1": the per-backward transposed copy (NO_QT) only;
# "2": one pass at refresh writes both copies (the transposed one kept in the cache, ~0.9 GB per layer even with
# PRIMUS_MOE_FP8_NO_QT); "3": both copies by the new kernel, two passes (no extra memory).
_MX8_WREF = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_WREF", "0")


# PRIMUS_OSS_MOE_ASSERT_LITE=1 (atsmall): the forced-even window check "poffs[e] == e * even for e in [0, E]" runs as
# one Triton kernel + one _assert_async (2 launches instead of sub / eq / all / eq / and / assert = 6), and the
# backward's wgrad skips re-checking the same saved poffs against the same window (2 x 6 launches per layer).
# Same condition, same failure (device-side assert); ~400 fewer launches per step at 24 layers.
_ASSERT_LITE = __import__("os").environ.get("PRIMUS_OSS_MOE_ASSERT_LITE", "0") == "1"
# PRIMUS_OSS_MOE_MX8_WG_SUMSQ=1 (atsmall): the MXFP8 expert wgrad (beta 0, EPI 4) also writes per-CTA sums of squares
# of the main_grad values it stores (w._primus_main_grad_sumsq, flagged fresh), so the grad-norm / NaN-check pass skips
# re-reading the expert grads (Primus PRIMUS_GRAD_CHECK_FOLD=1 / the NaN-check-off path fold them in)
_MX8_WG_SUMSQ = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_WG_SUMSQ", "0") == "1"


@triton.jit
def _even_ok_kernel(POFFS, OUT, E, EVEN, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    m = i <= E
    p = tl.load(POFFS + i, mask=m, other=0).to(tl.int64)
    bad = tl.sum((m & (p != i.to(tl.int64) * EVEN)).to(tl.int32), axis=0)
    tl.store(OUT, bad == 0)


def assert_even_windows(poffs, even):
    """device-side assert that poffs == arange(E + 1) * even (no host sync)."""
    E = poffs.numel() - 1
    ok = torch.empty((1,), dtype=torch.bool, device=poffs.device)
    _even_ok_kernel[(1,)](poffs, ok, E, int(even), BLOCK=triton.next_power_of_2(E + 1), num_warps=1)
    torch._assert_async(ok)


# PRIMUS_OSS_MOE_WQ_WARPS (default 8): warps of the TW / block weight-cache kernels (_wpad_kernel, _qt_from_q_kernel)
_WQ_WARPS = int(__import__("os").environ.get("PRIMUS_OSS_MOE_WQ_WARPS", "8"))


def _route_block(R):
    if not _FAST_ROUTE:
        return 128
    b = 128
    while b < 1024 and -(-R // b) > 256:
        b *= 2
    return b
# the fp8blk Adam quant (PRIMUS_FP8BLK_ADAM_QUANT) writes cache.qT in the optimizer step
assert not (_NO_QT and __import__("os").environ.get("PRIMUS_FP8BLK_ADAM_QUANT", "0") == "1"), (
    "PRIMUS_MOE_FP8_NO_QT=1 is incompatible with PRIMUS_FP8BLK_ADAM_QUANT=1"
)


def _tw_exp(amax):
    """smallest e with amax <= 448 * 2^e (int32 per entry; 0 for amax == 0)."""
    if _FUSE_TW:
        from primus_turbo.triton.quantization.oss_moe_fuse import tw_exp

        return tw_exp(amax.float())
    e = torch.ceil(torch.log2(amax / 448.0)).nan_to_num(0.0, 0.0, 0.0)
    e = torch.where(amax > 448.0 * torch.exp2(e), e + 1, e)
    e = torch.where(amax > 0, e, torch.zeros_like(e))
    return e.to(torch.int32).contiguous()


@triton.jit
def _tw_pass_kernel(Q, S, R, C, SROW, PREAL, EG, SDIV: tl.constexpr, LIVE_ROWS: tl.constexpr,
                    WRITE: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    """WRITE 0: EG = max scale byte over the nonzero live elements of Q [R, C]; WRITE 1: Q *= 2^(s - EG)."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    pr = tl.load(PREAL)
    if LIVE_ROWS:
        live = (r < pr)[:, None] & (c < C)[None, :]
    else:
        live = (r < R)[:, None] & (c < pr)[None, :]
    live = live & (r < R)[:, None]
    off = r.to(tl.int64)[:, None] * C + c[None, :]
    q = tl.load(Q + off, mask=live, other=0.0).to(tl.float32)
    sb = tl.load(S + r.to(tl.int64)[:, None] * SROW + (c // SDIV)[None, :], mask=live, other=0).to(tl.int32)
    if WRITE:
        eg = tl.load(EG)
        qn = q * tl.math.exp2((sb - eg).to(tl.float32))
        tl.store(Q + off, qn.to(Q.dtype.element_ty), mask=live)
    else:
        e = tl.where(q != 0.0, sb, 0)
        tl.atomic_max(EG, tl.max(tl.max(e, axis=1), axis=0))


def _tw_current(x):
    """(exponent, amax sink) of x for the TW quant kernels, current scaling (None unless PRIMUS_OSS_MOE_TW)."""
    if not _TW:
        return None
    if _FUSE_TW and x.is_contiguous():
        from primus_turbo.triton.quantization.oss_moe_fuse import tw_amax_exp

        return tw_amax_exp(x)[0], torch.empty(1, dtype=torch.float32, device=x.device)
    return _tw_exp(x.abs().amax().float().reshape(1)), torch.zeros(1, dtype=torch.float32, device=x.device)


def _tw_delayed(owner, key, run):
    """Run a TW quant kernel whose bf16 input is never materialized (SwiGLU fwd / bwd) with delayed scaling: the
    exponent comes from the amax this tensor had on the previous call (per layer), the kernel records this call's.
    The first call runs the kernel twice (the first pass only records the amax). Not PRIMUS_OSS_MOE_TW: run(None)."""
    if not _TW:
        return run(None)
    hist = owner.__dict__.setdefault("_tw_amax", {})
    dev = owner.q.device
    prev = hist.get(key)
    if prev is None:
        prev = torch.zeros(1, dtype=torch.float32, device=dev)
        run((torch.zeros(1, dtype=torch.int32, device=dev), prev))
    cur = (torch.empty if _FUSE_TW else torch.zeros)(1, dtype=torch.float32, device=dev)
    out = run((_tw_exp(prev), cur))
    hist[key] = cur
    return out


def _tw_requant(q, s, qT, sT, preal):
    """Block-quantized (q [P, C], s x4 [P, C/32]) and (qT [C, P], sT compact [C, P/128]) of one tensor -> tensorwise:
    every block re-scaled to the tensor's largest exponent (exact power-of-two shifts), all scale bytes = it."""
    P, C = q.shape
    eg = torch.zeros(1, dtype=torch.int32, device=q.device)
    BR, BC = 32, 128
    g1 = (triton.cdiv(P, BR), triton.cdiv(C, BC))
    _tw_pass_kernel[g1](q, s, P, C, s.stride(0), preal, eg, SDIV=32, LIVE_ROWS=1, WRITE=0, BR=BR, BC=BC)
    _tw_pass_kernel[g1](q, s, P, C, s.stride(0), preal, eg, SDIV=32, LIVE_ROWS=1, WRITE=1, BR=BR, BC=BC)
    g2 = (triton.cdiv(C, BR), triton.cdiv(P, BC))
    _tw_pass_kernel[g2](qT, sT, C, P, sT.stride(0), preal, eg, SDIV=128, LIVE_ROWS=0, WRITE=1, BR=BR, BC=BC)
    b = eg.to(torch.uint8)
    s.copy_(b.expand_as(s))
    sT.copy_(b.expand_as(sT))
    return q, s, qT, sT


def pad_dim(n: int, align: int = 512) -> int:
    return -(-n // align) * align


@triton.jit
def _wpad_kernel(W, Q, S, QT, ST, N, K, NP, KP, HALF, HALFP, EW, AMP, FP8_MAX: tl.constexpr, SPLIT: tl.constexpr,
                 TW: tl.constexpr = 0, DO_QT: tl.constexpr = 1):
    """grid (NP // 128, KP // 128, G): one 128x128 block of the zero-padded expert weight g.
    W [G, N, K] bf16 -> Q [G, NP, KP], S [G, NP, KP/32]; QT [SPLIT, G, KP, NP/SPLIT], ST [SPLIT, G, KP, NP/SPLIT/32].
    SPLIT = 2: W's rows are two halves of HALF rows, padded to HALFP each; QT / ST hold the halves separately."""
    nb = tl.program_id(0)
    kb = tl.program_id(1)
    g = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, 128)
    rp = nb * 128 + r
    if SPLIT == 2:
        h = rp // HALFP
        j = rp - h * HALFP
        rv = j < HALF
        rs = h * HALF + j
    else:
        rv = rp < N
        rs = rp
    cp = kb * 128 + r
    cv = cp < K
    w = tl.load(
        W + g * N * K + rs[:, None].to(tl.int64) * K + cp[None, :], mask=rv[:, None] & cv[None, :], other=0.0
    ).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(w), axis=1), axis=0)
    if TW:  # tensorwise (per expert): the expert's exponent (from the last refresh's amax) for every block
        e = tl.load(EW + g)
        # this refresh's amax, one slot per block, for the next refresh
        tl.store(AMP + (g * tl.num_programs(0) + nb) * tl.num_programs(1) + kb, amax)
        q = tl.minimum(tl.maximum(w * pow2_neg_fly(e), -FP8_MAX), FP8_MAX).to(Q.dtype.element_ty)
    else:
        e = _ue8m0_exp(amax, FP8_MAX)
        q = (w * pow2_neg_fly(e)).to(Q.dtype.element_ty)
    tl.store(Q + g * NP * KP + rp[:, None].to(tl.int64) * KP + cp[None, :], q)
    word = ((e + 127) & 0xFF) * 0x01010101
    sv = tl.zeros((128,), dtype=tl.int32) + word
    tl.store(S.to(tl.pointer_type(tl.int32)) + g * NP * (KP // 128) + rp.to(tl.int64) * (KP // 128) + kb, sv)
    if DO_QT:
        _store_qt_block(q, sv, QT, ST, g, nb, cp, r, NP, KP, SPLIT)


@triton.jit
def _store_qt_block(q, sv, QT, ST, g, nb, cp, r, NP, KP, SPLIT: tl.constexpr):
    # transposed copy, per half
    NH = NP // SPLIT
    hb = (nb * 128) // NH
    cn0 = nb * 128 - hb * NH
    cn = cn0 + r
    G = tl.num_programs(2)
    tbase = (hb * G + g) * KP * NH
    tl.store(QT + tbase + cp[:, None].to(tl.int64) * NH + cn[None, :], tl.trans(q))
    tl.store(
        ST.to(tl.pointer_type(tl.int32)) + (hb * G + g) * KP * (NH // 128) + cp.to(tl.int64) * (NH // 128)
        + cn0 // 128,
        sv,
    )


@triton.jit
def _qt_from_q_kernel(Q, S, QT, ST, NP, KP, SPLIT: tl.constexpr):
    """grid (NP // 128, KP // 128, G): QT / ST of one 128x128 block from the cached Q / S (TW / block: one exponent
    per 128x128 block, so the transposed copy is the byte transpose with the same scale word)."""
    nb = tl.program_id(0)
    kb = tl.program_id(1)
    g = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, 128)
    rp = nb * 128 + r
    cp = kb * 128 + r
    q = tl.load(Q + g * NP * KP + rp[:, None].to(tl.int64) * KP + cp[None, :])
    word = tl.load(S.to(tl.pointer_type(tl.int32)) + g * NP * (KP // 128) + (nb * 128).to(tl.int64) * (KP // 128) + kb)
    sv = tl.zeros((128,), dtype=tl.int32) + word
    _store_qt_block(q, sv, QT, ST, g, nb, cp, r, NP, KP, SPLIT)


class PaddedFP8BlockWeightCache(_B.FP8BlockWeightCache):
    """Zero-padded FP8 copies of one expert weight w [E, N, K]: q [E, NP, KP] (+ s), and the transposed copy
    split into ``split`` halves along N: qT [split, E, KP, NP/split] (+ sT). ``split=2`` is for w1 (gate||up)."""

    def __init__(self, w: torch.Tensor, NP: int, KP: int, split: int = 1):
        E, N, K = w.shape
        assert NP % (128 * split) == 0 and KP % 128 == 0 and NP >= N and KP >= K
        dev = w.device
        self.weight = w
        self.split = split
        self.N, self.K, self.NP, self.KP = N, K, NP, KP
        if _MX4:
            self.E = E
            self.q = self.s = self.qT = self.sT = self.m4 = None
            self.valid = False
            self.adam_managed = False
            _B._CACHES.add(self)
            return
        self.q = torch.empty((E, NP, KP), device=dev, dtype=_FP8)
        self.s = torch.empty((E, NP, KP // MX), device=dev, dtype=torch.uint8)
        self.E = E
        if _NO_QT:
            self.qT = self.sT = None
        else:
            self.qT = torch.empty((split, E, KP, NP // split), device=dev, dtype=_FP8)
            self.sT = torch.empty((split, E, KP, NP // split // MX), device=dev, dtype=torch.uint8)
        self.valid = False
        self.adam_managed = False
        _B._CACHES.add(self)

    @torch.no_grad()
    def refresh(self):
        if _MX4:
            from primus_turbo.pytorch.ops.moe.fused_mega_moe_mxfp4_pad import mx4_refresh

            mx4_refresh(self)
            return
        _B._materialize(self.weight)
        w = self.weight.detach()
        assert w.is_contiguous()
        E = w.shape[0]
        half = self.N // 2 if self.split == 2 else self.N
        halfp = self.NP // 2 if self.split == 2 else self.NP
        if _MX:
            from primus_turbo.triton.quantization.quantization_mx_moe_kernel import mx_w

            if _MX8_WREF in ("2", "3"):
                from primus_turbo.gluon.quantization.mx8_moe_gluon import mx8_w_refresh

                if _MX8_WREF == "2" and self.qT is None:
                    split, NP, KP = self.split, self.NP, self.KP
                    self.qT = torch.empty((split, E, KP, NP // split), device=w.device, dtype=_FP8)
                    self.sT = torch.empty((split, E, KP, NP // split // MX), device=w.device, dtype=torch.uint8)
                wpk = _MX8_GG and _MX8_GG_WPK and self.qT is not None  # transposed() returns the cached sT
                cat = wpk and _MX8_GG_DXCAT and self.split == 2
                mx8_w_refresh(w, self.q, self.s, self.qT, self.sT, self.N, self.K, self.NP, self.KP, self.split,
                              pk=wpk, cat=cat)
                self._mx8_wpk = wpk
                self._mx8_cat = cat
            else:
                mx_w(w, self.q, self.s, self.qT, self.sT, self.N, self.K, self.NP, self.KP, self.split)  # qT None: q only
            self.__dict__.pop("_mx8_pk", None)
            self.valid = True
            return
        amp = w
        if _TW:
            # delayed per-expert amax: the exponent comes from the amax the previous refresh recorded (the
            # weights move little per step; values above it saturate at 448); the first refresh measures it
            prev = getattr(self, "_tw_wamax", None)
            if prev is None:
                prev = w.view(E, -1).abs().amax(dim=1).float()
            ew = _tw_exp(prev)
            amp = torch.empty((E, self.NP // 128, self.KP // 128), device=w.device, dtype=torch.float32)
        else:
            ew = w
        _wpad_kernel[(self.NP // 128, self.KP // 128, E)](
            w, self.q, self.s, self.q if _NO_QT else self.qT, self.s if _NO_QT else self.sT, self.N, self.K,
            self.NP, self.KP, half, halfp, ew, amp,
            FP8_MAX=torch.finfo(_FP8).max, SPLIT=self.split, TW=int(_TW), DO_QT=int(not _NO_QT), num_warps=_WQ_WARPS,
        )
        if _TW:
            self._tw_wamax = amp.view(E, -1).amax(dim=1)
        self.valid = True

    def transposed(self):
        """(qT, sT) for the dgrads: the cached copy, or (PRIMUS_MOE_FP8_NO_QT) a transient one built now."""
        if self.qT is not None:
            return self.qT, self.sT
        E, split, NP, KP = self.E, self.split, self.NP, self.KP
        dev = self.q.device
        qT = torch.empty((split, E, KP, NP // split), device=dev, dtype=_FP8)
        sT = torch.empty((split, E, KP, NP // split // MX), device=dev, dtype=torch.uint8)
        if _MX:
            from primus_turbo.triton.quantization.quantization_mx_moe_kernel import mx_w

            _B._materialize(self.weight)
            if _MX8_WREF in ("1", "3"):
                from primus_turbo.gluon.quantization.mx8_moe_gluon import mx8_w_refresh

                mx8_w_refresh(self.weight.detach(), None, None, qT, sT, self.N, self.K, NP, KP, split)
            else:
                mx_w(self.weight.detach(), None, None, qT, sT, self.N, self.K, NP, KP, split)
        else:
            _qt_from_q_kernel[(NP // 128, KP // 128, E)](self.q, self.s, qT, sT, NP, KP, SPLIT=split,
                                                          num_warps=_WQ_WARPS)
        return qT, sT


def _even_rows(T, K, E):
    """Forced-even routing: every expert window is exactly this many (aligned) pool rows; None otherwise."""
    if (T, K, E) in _EVEN_SHAPES:
        return -(-(-(-T * K // E)) // _B._ALIGN) * _B._ALIGN
    return None


def _gg8_ok(a, w, even):
    if not (_MX8_GG and _MX and even is not None and not isinstance(a, tuple)):
        return False
    from primus_turbo.gluon.gemm.grouped_gemm_mxfp8_fwd import supported

    return supported(a, w, even)


def _gg8_pk(even, *ks):
    """PRIMUS_OSS_MOE_MX8_GG_PK (default 1): the quant kernels write the activation row scales straight in the
    dsv4up-packed layout the Gluon grouped GEMM reads (no repack launch); only when every consumer of them is that
    GEMM (forced-even windows the GEMM takes, K / N multiples of 512)."""
    from primus_turbo.gluon.gemm.grouped_gemm_mxfp8_fwd import _CLUSTER

    return (_MX8_GG and _MX8_GG_PK and _MX and even is not None and even % (256 * _CLUSTER) == 0
            and all(k % 512 == 0 and k >= 1024 for k in ks))


def _unpack_s(pk, R, S):
    """plain [R, S] E8M0 plane of a dsv4up-packed [R/128, >= S*128] one (debug / checks)."""
    d = pk[: R // 128].contiguous().view(torch.int32)[:, : S * 32].reshape(R // 128, S // 4, 32, 4)
    return d.permute(0, 3, 2, 1).reshape(R, S // 4).contiguous().view(torch.uint8).view(R, S)


def _pk_view(s, P, C):
    """[P/128, C*4] view of an activation scale plane the quant kernel wrote packed (s._mx8_pk), else None."""
    if not getattr(s, "_mx8_pk", False):
        return None
    return s.view(-1).view(P // 128, C * 4)


def _gg(a, a_s, w, ws, poffs, even=None, cache=None, ckey=None, pa=None):
    """Grouped NT GEMM a [P, K] (or (rows, rowmap)) x w [E, N, K] -> [P, N] bf16; mxgp when it takes K.
    even (forced-even window rows) + PRIMUS_OSS_MOE_MX8_GG: the Gluon grouped MXFP8 GEMM (the packed weight scales are
    cached on ``cache`` under ``ckey`` until its next refresh). pa: the activation scales already packed
    ([P/128, K*4] view; then a_s is not read)."""
    if _gg8_ok(a, w, even):
        from primus_turbo.gluon.gemm.grouped_gemm_mxfp8_fwd import mx8_gg, pack_one

        pk = None
        G, N, K = w.shape
        if cache is not None and getattr(cache, "_mx8_wpk", False):
            pk = ws.reshape(-1).view(G * N // 128, K * 4)  # written packed by the refresh
        elif cache is not None and not cache.adam_managed:
            d = cache.__dict__.setdefault("_mx8_pk", {})
            pk = d.get(ckey)
            if pk is None:
                pk = d[ckey] = pack_one(ws.view(-1, ws.shape[-1]))
        if pk is None:
            pk = pack_one(ws.view(-1, ws.shape[-1]))
        if pa is None:
            pa = pack_one(a_s, rows0=G * even)
        out = mx8_gg(a, w, None, None, poffs, even, packed=(pa, pk), kreal=_MX8_GG_KREAL.get(K))
        ck = (tuple(a.shape), a.stride(0), tuple(w.shape), ckey)
        if _MX8_GG_CHECK and K <= 4096 and _MX8_GG_CHECKED.get(ck, 0) < _MX8_GG_CHECK:  # first N of every kind
            _MX8_GG_CHECKED[ck] = _MX8_GG_CHECKED.get(ck, 0) + 1
            sa = _unpack_s(pa, G * even, K // 32)
            lm = a.stride(0) // K  # mxgp: the scale rows follow A's row stride
            if lm > 1:
                sa = torch.cat([sa] + [torch.zeros_like(sa)] * (lm - 1), dim=1)[:, : K // 32]
            wsr = _unpack_s(pk, G * N, K // 32).view(G, N, K // 32)
            ref = mxgp_fp8blk_nt(a[: G * even], w, sa, wsr, poffs)
            assert torch.equal(out[: G * even], ref), "MX8_GG != mxgp"
            print(f"[MX8_GG_CHECK] equal {ck}", flush=True)
        return out
    assert pa is None, "packed activation scales need the Gluon grouped GEMM"
    if cache is not None and getattr(cache, "_mx8_wpk", False):  # weight scales written packed: unpack
        G, N, Kw = w.shape
        ws = _unpack_s(ws.reshape(-1).view(G * N // 128, Kw * 4), G * N, Kw // 32).view(G, N, Kw // 32)
    rowmap = None
    if isinstance(a, tuple):
        a, rowmap = a
    P = a.shape[0] if rowmap is None else rowmap.shape[0]
    K = a.shape[1]
    if _B._GG_MODE == "mxp" and K % 512 == 0 and K <= 4096 and w.shape[1] % 256 == 0 and P % 256 == 0:
        return mxgp_fp8blk_nt(a, w, a_s, ws, poffs, rowmap=rowmap)
    a, a_s = a.contiguous(), a_s.contiguous()
    if rowmap is not None:
        ok = (rowmap >= 0).view(P, 1)
        a = torch.where(ok, a[rowmap.clamp(min=0).long()].view(torch.uint8), 0).view(a.dtype)
    return flygg_fp8blk_nt(a, w, a_s, ws, poffs, **(_B._K256 if _B._GG_MODE != "tile" and K % 256 == 0 else _B._TILE))


@triton.jit
def _combine_pad_kernel(Y1, Y2, INV, OUT, H, HP, K: tl.constexpr, BH: tl.constexpr, TWO: tl.constexpr):
    """out[t, :H] = sum_k (Y1 [+ Y2])[INV[t*K + k], :H], fp32 sum, pool rows of HP columns. grid (T, cdiv(H, BH))."""
    t = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    m = h < H
    acc = tl.zeros((BH,), dtype=tl.float32)
    for k in tl.static_range(K):
        r = tl.load(INV + t * K + k).to(tl.int64)
        acc += tl.load(Y1 + r * HP + h, mask=m, other=0.0).to(tl.float32)
        if TWO:
            acc += tl.load(Y2 + r * HP + h, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + t.to(tl.int64) * H + h, acc.to(OUT.dtype.element_ty), mask=m)


def _combine_pad(y1, inv, T, K, H, y2=None):
    HP = y1.shape[1]
    out = torch.empty((T, H), device=y1.device, dtype=y1.dtype)
    BH = 1024
    _combine_pad_kernel[(T, triton.cdiv(H, BH))](
        y1, y2 if y2 is not None else y1, inv, out, H, HP, K=K, BH=BH, TWO=int(y2 is not None), num_warps=4
    )
    return out


def _pad_cols(x, cp):
    c = x.shape[1]
    return x.contiguous() if c == cp else F.pad(x, (0, cp - c))


def _x4(s):
    C, n = s.shape
    return s.unsqueeze(-1).expand(C, n, 4).reshape(C, n * 4)


@triton.jit
def _unpad_kernel(G, OUT, R, N, K, NP, KP, HALF, HALFP, ADD: tl.constexpr, SPLIT: tl.constexpr,
                  BR: tl.constexpr, BK: tl.constexpr):
    """OUT [E, N, K] (+)= G [E, NP, KP] at the real rows / cols. grid (cdiv(E*N, BR), cdiv(K, BK))."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BK + tl.arange(0, BK)
    rm = r < R
    e = r // N
    n = r - e * N
    if SPLIT == 2:
        h = n // HALF
        npad = h * HALFP + (n - h * HALF)
    else:
        npad = n
    m = rm[:, None] & (c < K)[None, :]
    src = (e.to(tl.int64) * NP + npad)[:, None] * KP + c[None, :]
    v = tl.load(G + src, mask=m, other=0.0)
    dst = r.to(tl.int64)[:, None] * K + c[None, :]
    if ADD:
        v = (v.to(tl.float32) + tl.load(OUT + dst, mask=m, other=0.0).to(tl.float32))
    tl.store(OUT + dst, v.to(OUT.dtype.element_ty), mask=m)


def _unpad(g, out, split, add):
    E, N, K = out.shape
    NP, KP = g.shape[1], g.shape[2]
    BR, BK = 8, 512
    half, halfp = (N // 2, NP // 2) if split == 2 else (N, NP)
    _unpad_kernel[(triton.cdiv(E * N, BR), triton.cdiv(K, BK))](
        g, out, E * N, N, K, NP, KP, half, halfp, ADD=int(add), SPLIT=split, BR=BR, BK=BK, num_warps=4
    )


def _write_wgrad(w, g, accumulate, split):
    """g: padded [E, NP, KP] bf16 wgrad -> the real [E, N, K] block (rows per half when split == 2)."""
    E, N, K = w.shape
    if split == 2:
        src = g.view(E, 2, g.shape[1] // 2, g.shape[2])[:, :, : N // 2, :K]
        shape = (E, 2, N // 2, K)
    else:
        src = g[:, :N, :K]
        shape = (E, N, K)
    mg = _B._setup_accum(w, accumulate)
    if mg is not None:
        _unpad(g, mg, split, add=not main_grad_first_write(w))
        w._primus_main_grad_sumsq_fresh = False
        w.grad_added_to_main_grad = True
        return _get_dummy_wgrad(w.shape, w.dtype)
    return src.reshape(E, N, K).to(w.dtype)


def _wgrad_direct(w, lhs, rhs, lhs_s, rhs_s, poffs, n, k, accumulate, split, window, even=None, checked=None):
    """PRIMUS_OSS_MOE_WG_DIRECT: vk wgrad of the padded operands ([n, P] x [k, P] per expert) stored straight into
    w.main_grad [E, N, K]; returns the dummy wgrad, or None when this case is not covered (caller falls back)."""
    if not (_WG_DIRECT and (_MX or _TW)):
        return None
    mg = _B._setup_accum(w, accumulate)
    if mg is None:
        return None
    E, N, K = w.shape
    halfp, half = (n // 2, N // 2) if split == 2 else (n, N)
    if _MX8_WG and _MX and even is not None and even % 512 == 0 and even >= 1024 and K <= k and half <= halfp:
        from primus_turbo.gluon.gemm.grouped_gemm_mxfp8_wgrad import mx8_wgrad_auto

        # expert g's window is exactly [g even, (g+1) even) (the kernel's window is static)
        if not (_ASSERT_LITE and checked is not None and checked == even):  # the forward checked this poffs
            torch._assert_async(((poffs[1:] - poffs[:-1]) == even).all() & (poffs[0] == 0))
        beta = 0.0 if main_grad_first_write(w) else 1.0
        sq = None
        if _MX8_WG_SUMSQ:
            from primus_turbo.gluon.gemm.grouped_gemm_mxfp8_wgrad import mx8_wgrad_sq_numel, mx8_wgrad_sq_ok

            if mx8_wgrad_sq_ok(beta):
                n_sq = mx8_wgrad_sq_numel(lhs.shape[0], rhs.shape[0], poffs.numel() - 1)
                sq = getattr(w, "_primus_main_grad_sumsq", None)
                if sq is None or sq.numel() != n_sq or sq.device != mg.device:
                    sq = torch.empty(n_sq, dtype=torch.float32, device=mg.device)
                    w._primus_main_grad_sumsq = sq
        mx8_wgrad_auto(lhs, rhs, lhs_s, rhs_s, poffs, even, mg, beta, halfp, half, K, sq=sq)
        w._primus_main_grad_sumsq_fresh = sq is not None
        w.grad_added_to_main_grad = True
        return _get_dummy_wgrad(w.shape, w.dtype)
    tm, tn = 256, 256
    # every padded tile must hold real rows / columns (the clipped TDM box must not be empty)
    if halfp % tm or half <= halfp - tm or K <= k - tn or K > k:
        return None
    from primus_turbo.flydsl.grouped_gemm.grouped_gemm_fp8blk_vk_kernel import flyvkblk_fp8

    vk = _B._VK
    if even is not None and even <= 4096:  # forced-even routing: every window is exactly `even` (padded) rows
        kwin = 4096
        vk = dict(_B._VK, num_buffers=_VK_NB4096)
        if _VK_GM4096:
            vk["group_m"] = _VK_GM4096
        torch._assert_async((poffs[1:] - poffs[:-1]).max() <= kwin)
    else:
        bound = _B._vkp_kwin(window)
        kwin = _B._vk_kwin(bound)
        if bound > kwin:
            torch._assert_async((poffs[1:] - poffs[:-1]).max() <= kwin)
    beta = 0.0 if main_grad_first_write(w) else 1.0
    flyvkblk_fp8(lhs, rhs, lhs_s, rhs_s, poffs, n, k, mg, beta=beta, kwin_max=kwin, direct=(K, N, halfp, half, K),
                 **vk)
    w._primus_main_grad_sumsq_fresh = False
    w.grad_added_to_main_grad = True
    return _get_dummy_wgrad(w.shape, w.dtype)


class _FP8BlockMoEPadded(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, topk_idx, topk_w, w1, w2, c1, c2, activation, accumulate):
        T, H = x.shape
        K = topk_idx.shape[1]
        E, I2, _ = w1.shape
        I = I2 // 2
        HP, IP = c2.NP, c2.KP
        P = T * K + E * _B._ALIGN
        if not (c1.valid and c2.valid):
            c1.refresh()
            c2.refresh()
        rowmap, route_w, inv, poffs, preal = build_routing_blk(
            topk_idx, topk_w.float(), E, P, align=_B._ALIGN, block=_route_block(topk_idx.numel())
        )
        wk = "vk" if (_MX or _TW) else _B._wgrad_kernel(T)
        even = _even_rows(T, K, E) if _MX8_GG else None
        pk = _gg8_pk(even, HP, IP, 2 * IP) and _MX and not _TW
        if even is not None and _MX8_GG_SKIP:
            for kp_, kr_ in ((HP, H), (IP, I), (2 * IP, IP + I)):
                if kr_ <= kp_ - 128:
                    _MX8_GG_KREAL[kp_] = max(_MX8_GG_KREAL.get(kp_, 0), kr_)
        ct = True  # compact col scales: the Gluon SwiGLU kernels need them; expanded to x4 for the vk wgrad
        if _MX or _TW:
            from primus_turbo.triton.quantization import quantization_mx_moe_kernel as _mxq

            xq, xs, xT, xTs = _mxq.mx_quant_dual(x, P, rowmap, preal, tw=_tw_current(x), cpad=HP, pk=pk)
        else:
            xq, xs, xT, xTs = quant_dual_blk(_pad_cols(x, HP), P, rowmap, preal=preal, compact_t=ct)
        if even is not None:
            if _ASSERT_LITE:
                assert_even_windows(poffs, even)
            else:
                torch._assert_async(((poffs[1:] - poffs[:-1]) == even).all() & (poffs[0] == 0))
        ctx.even_checked = even
        l1 = _gg(xq, xs, c1.q, c1.s, poffs, even, c1, "q", pa=_pk_view(xs, P, HP))  # [P, 2IP]
        if _MX or _TW:
            aq, as_, aT, aTs = _tw_delayed(
                c2, "act", lambda tw: _mxq.mx_swiglu_fwd_dual(l1, route_w, activation, preal, tw=tw,
                                                              pk=pk and tw is None)
            )
        else:
            aq, as_, aT, aTs = swiglu_fwd_dual_blk(l1, route_w, activation, preal=preal, compact_t=ct)
        l2 = _gg(aq, as_, c2.q, c2.s, poffs, even, c2, "q", pa=_pk_view(as_, P, IP))  # [P, HP]
        y = _combine_pad(l2, inv, T, K, H)
        ctx.save_for_backward(xT, xTs, aT, aTs, l1, route_w, rowmap, inv, poffs, preal)
        ctx.c1, ctx.c2, ctx.w1, ctx.w2 = c1, c2, w1, w2
        ctx.activation, ctx.accumulate, ctx.dims = activation, accumulate, (T, H, K, E, I, P, HP, IP)
        ctx.wk = wk
        ctx.pk = pk
        ctx.topk_dtype = topk_w.dtype
        return y

    @staticmethod
    def backward(ctx, dy):
        xT, xTs, aT, aTs, l1, route_w, rowmap, inv, poffs, preal = ctx.saved_tensors
        T, H, K, E, I, P, HP, IP = ctx.dims
        c1, c2, w1, w2 = ctx.c1, ctx.c2, ctx.w1, ctx.w2
        vkq = ctx.wk == "vkq"
        if _MX or _TW:
            from primus_turbo.triton.quantization import quantization_mx_moe_kernel as _mxq

            dyb = dy.to(torch.bfloat16).contiguous()
            dq, ds, dT, dTs = _mxq.mx_quant_dual(dyb, P, rowmap, preal, tw=_tw_current(dyb), cpad=HP, pk=ctx.pk)
        else:
            dq, ds, dT, dTs = quant_dual_blk(
                _pad_cols(dy.to(torch.bfloat16), HP), P, rowmap, preal=preal, compact_t=True
            )
        c2T, c2sT = c2.transposed()
        even_gg = _even_rows(T, K, E) if _MX8_GG else None  # windows asserted in the forward
        dact = _gg(dq, ds, c2T[0], c2sT[0], poffs, even_gg, c2, "T0", pa=_pk_view(ds, P, HP))  # [P, IP]
        del c2T, c2sT
        if _MX or _TW:
            gq, gs, gT, gTs, dwr = _tw_delayed(
                c2, "grad_l1", lambda tw: _mxq.mx_swiglu_bwd_dual(dact, l1, route_w, ctx.activation, preal, tw=tw,
                                                         pk=ctx.pk and tw is None)
            )
        else:
            gq, gs, gT, gTs, dwr = swiglu_bwd_dual_blk(
                dact, l1, route_w, ctx.activation, preal=preal, compact_t=True, raw_dw=True
            )
        if not vkq and not (_MX or _TW):  # vk reads x4 col scales: each 128-token exponent byte repeated 4x
            dTs, aTs, gTs, xTs = (_x4(t) for t in (dTs, aTs, gTs, xTs))
        dtw = route_dw(inv, dwr, ctx.topk_dtype).view(T, K)
        perm = expert_order_lpt_fused(poffs) if vkq else None
        even = None
        if _VK_KWIN_EVEN and (T, K, E) in _EVEN_SHAPES:
            even = -(-(-(-T * K // E)) // _B._ALIGN) * _B._ALIGN  # ceil(T K / E), padded to the window alignment
        chk = ctx.even_checked
        dW2 = _wgrad_direct(w2, dT, aT, dTs, aTs, poffs, HP, IP, ctx.accumulate, 1, T, even, chk) if ctx.wk == "vk" else None
        if dW2 is None:
            g2 = torch.empty((E, HP, IP), device=dy.device, dtype=torch.bfloat16)
            _B._run_wgrad(ctx.wk, dT, aT, dTs, aTs, poffs, HP, IP, g2, 0.0, perm, T)
            dW2 = _write_wgrad(w2, g2, ctx.accumulate, 1)
            del g2
        dW1 = _wgrad_direct(w1, gT, xT, gTs, xTs, poffs, 2 * IP, HP, ctx.accumulate, 2, T, even, chk) if ctx.wk == "vk" else None
        if dW1 is None:
            g1 = torch.empty((E, 2 * IP, HP), device=dy.device, dtype=torch.bfloat16)
            _B._run_wgrad(ctx.wk, gT, xT, gTs, xTs, poffs, 2 * IP, HP, g1, 0.0, perm, T)
            dW1 = _write_wgrad(w1, g1, ctx.accumulate, 2)
            del g1
        # fc1 dgrad on the gate / up halves (K = IP each), summed in the combine
        gpk = _pk_view(gs, P, 2 * IP)  # packed [P/128, 2IP*4]: half h = columns [h IP*4, (h+1) IP*4)
        c1T, c1sT = c1.transposed()
        if getattr(c1, "_mx8_cat", False):  # w1^T halves side by side: [E, HP, 2 IP]
            qcat = c1T.reshape(-1).view(E, HP, 2 * IP)
            scat = c1sT.reshape(-1).view(E, HP, 2 * IP // MX)
            if gpk is not None and _gg8_ok(gq, qcat, even_gg):
                dxc = _gg(gq, gs, qcat, scat, poffs, even_gg, c1, "TC", pa=gpk)
                del c1T, c1sT
                return _combine_pad(dxc, inv, T, K, H), None, dtw, dW1, dW2, None, None, None, None
            # fallback: contiguous per-half copies (plain scales)
            spl = _unpack_s(scat.reshape(-1).view(E * HP // 128, 2 * IP * 4), E * HP, 2 * IP // MX).view(E, HP, -1)
            c1T = torch.stack([qcat[:, :, h * IP:(h + 1) * IP].contiguous() for h in range(2)])
            c1sT = torch.stack([spl[:, :, h * IP // MX:(h + 1) * IP // MX].contiguous() for h in range(2)])
            if gpk is not None:
                gs = _unpack_s(gpk, P, 2 * IP // MX)
            gpk = None
        gs = gs.view(P, 2, IP // MX)
        gq = gq.view(P, 2, IP)
        gpa = (None, None) if gpk is None else (gpk[:, : IP * 4], gpk[:, IP * 4:])
        wc = None if getattr(c1, "_mx8_cat", False) else c1
        dx_g = _gg(gq[:, 0], gs[:, 0], c1T[0], c1sT[0], poffs, even_gg, wc, "T0", pa=gpa[0])
        dx_u = _gg(gq[:, 1], gs[:, 1], c1T[1], c1sT[1], poffs, even_gg, wc, "T1", pa=gpa[1])
        del c1T, c1sT
        dx = _combine_pad(dx_g, inv, T, K, H, y2=dx_u)
        return dx, None, dtw, dW1, dW2, None, None, None, None


def fused_mega_moe_fp8blk_padded(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    cache1: PaddedFP8BlockWeightCache,
    cache2: PaddedFP8BlockWeightCache,
    activation=None,
    accumulate_wgrad: bool = False,
) -> torch.Tensor:
    """fused_mega_moe_fp8blk for any H, I (multiples of 64): x [T, H] bf16, w1 [E, 2I, H], w2 [E, H, I].
    cache1 = PaddedFP8BlockWeightCache(w1, 2 * IP, HP, split=2), cache2 = PaddedFP8BlockWeightCache(w2, HP, IP)."""
    assert x.dim() == 2 and x.dtype == torch.bfloat16
    E, I2, H = w1.shape
    assert w2.shape == (E, H, I2 // 2) and x.shape[1] == H
    assert cache1.split == 2 and cache2.split == 1 and cache1.NP == 2 * cache2.KP and cache1.KP == cache2.NP
    if _MX4:
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_mxfp4_pad import mx4_moe_padded

        return mx4_moe_padded(x, topk_idx, topk_weights, w1, w2, cache1, cache2, activation, accumulate_wgrad)
    return _FP8BlockMoEPadded.apply(
        x.contiguous(),
        topk_idx.to(torch.int64).contiguous(),
        topk_weights,
        w1,
        w2,
        cache1,
        cache2,
        activation,
        accumulate_wgrad,
    )
