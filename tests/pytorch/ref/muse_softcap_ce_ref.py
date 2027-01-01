###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Reference of Muse Spark's soft-capped cross entropy: the Triton kernels Primus runs where the gfx1250 FlyDSL
ones do not (``primus/backends/megatron/core/models/muse_spark/softcap_kernels.py``), and the soft-cap tables
they read. The FlyDSL kernels must reproduce them bit for bit."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

STATS_BLOCK = 32768
GRAD_BLOCK = 4096
GRAD_SPLITS = 4


def z_table(m: float, cap: float, device) -> torch.Tensor:
    """z over all 65536 bf16 bit patterns of x, by the eager ops ``cap * tanh(x * m / cap)``."""
    v = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)
    return ((v * m).div_(cap).tanh_() * cap).contiguous()


@triton.jit
def _softcap_z(x, m, cap):
    t1 = (x * m).to(tl.bfloat16).to(tl.float32)
    t2 = tl.math.div_rn(t1, cap).to(tl.bfloat16).to(tl.float32)
    t3 = libdevice.tanh(t2).to(tl.bfloat16).to(tl.float32)
    return t3, (t3 * cap).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _tz_kernel(XI, TZ, m, cap, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t3, z = _softcap_z(tl.load(XI + offs).to(tl.bfloat16, bitcast=True).to(tl.float32), m, cap)
    t3b = t3.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    zb = z.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    tl.store(TZ + offs, (t3b << 16) | (zb & 0xFFFF))


def tz_table(m: float, cap: float, device) -> torch.Tensor:
    """int32 ``t3 << 16 | z`` (bf16 bits) over all 65536 bf16 bit patterns of x, by the kernels' formulas."""
    v = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
    tz = torch.empty(65536, dtype=torch.int32, device=device)
    _tz_kernel[(65536 // 2048,)](v, tz, m, cap, BLOCK=2048)
    return tz


def t3_half(tz: torch.Tensor):
    """t3 of the logits >= +0 (32768 bf16), or None unless t3(-x) = -t3(x) bit for bit."""
    t3 = (tz >> 16) & 0xFFFF
    if not torch.equal(t3[32768:], t3[:32768] ^ 0x8000):
        return None
    return t3[:32768].to(torch.int16).view(torch.bfloat16).contiguous()


@triton.jit
def _stats_kernel(XI, ZT, Y, STATS, LOSS, n_cols, IGNORE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    XI += row * n_cols
    y = tl.load(Y + row)
    mx = float("-inf")
    d = 0.0
    for i in range(0, n_cols, BLOCK):
        offsets = i + tl.arange(0, BLOCK)
        mask = offsets < n_cols
        xb = tl.load(XI + offsets, mask, other=0)
        z = tl.load(ZT + (xb.to(tl.int32) & 0xFFFF)).to(tl.float32)
        z = tl.where(mask, z, float("-inf"))
        m_new = tl.maximum(mx, tl.max(z))
        d = d * tl.exp(mx - m_new) + tl.sum(tl.exp(z - m_new))
        mx = m_new
    tl.store(STATS + row * 2, mx)
    tl.store(STATS + row * 2 + 1, d)
    valid = (y >= 0) & (y < n_cols)
    xyb = tl.load(XI + y, valid, other=0)
    zy = tl.where(valid, tl.load(ZT + (xyb.to(tl.int32) & 0xFFFF)).to(tl.float32), float("-inf"))
    loss = -(zy - mx - tl.log(d))
    tl.store(LOSS + row, tl.where(y == IGNORE, 0.0, loss))


@triton.jit
def _grad_kernel(
    XI,
    TZ,
    Y,
    STATS,
    UPSTREAM,
    n_cols,
    cols_per_prog,
    m,
    cap,
    IGNORE: tl.constexpr,
    ROUND_ONCE: tl.constexpr,
    ZERO_IGNORED: tl.constexpr,
    ROUND_DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    XI += row * n_cols
    y = tl.load(Y + row)
    mx = tl.load(STATS + row * 2)
    d = tl.load(STATS + row * 2 + 1)
    upstream = tl.load(UPSTREAM + row).to(tl.float32)
    if ZERO_IGNORED:
        upstream = tl.where(y == IGNORE, 0.0, upstream)
    c0 = tl.program_id(1) * cols_per_prog
    for i in range(c0, tl.minimum(c0 + cols_per_prog, n_cols), BLOCK):
        offsets = i + tl.arange(0, BLOCK)
        mask = offsets < n_cols
        tz = tl.load(TZ + (tl.load(XI + offsets, mask, other=0).to(tl.int32) & 0xFFFF))
        t3 = (tz >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        z = (tz & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        p = tl.exp(z - mx) / d
        if ROUND_ONCE:
            target_grad = p - 1.0
        else:
            p = p.to(tl.bfloat16).to(tl.float32)
            target_grad = (p - 1.0).to(tl.bfloat16).to(tl.float32)
        unscaled = tl.where(offsets == y, target_grad, p)
        unscaled = tl.where(y == IGNORE, 0.0, unscaled)
        g = (unscaled * upstream).to(tl.bfloat16).to(tl.float32)
        g1 = (g * cap).to(tl.bfloat16).to(tl.float32)
        dt = 1.0 - t3 * t3
        if ROUND_DT:
            dt = dt.to(tl.bfloat16).to(tl.float32)
        g2 = (g1 * dt).to(tl.bfloat16).to(tl.float32)
        g3 = tl.math.div_rn(g2, cap).to(tl.bfloat16).to(tl.float32)
        tl.store(XI + offsets, (g3 * m).to(tl.bfloat16).to(tl.int16, bitcast=True), mask)


def stats_ref(x, zt, target, ignore_index):
    """(stats [rows, 2], loss) of the Triton statistics kernel."""
    vocab = x.shape[-1]
    rows = target.numel()
    stats = torch.empty((rows, 2), dtype=torch.float32, device=x.device)
    loss = torch.empty(target.shape, dtype=torch.float32, device=x.device)
    _stats_kernel[(rows,)](
        x.view(torch.int16), zt, target, stats, loss, vocab, ignore_index,
        min(STATS_BLOCK, triton.next_power_of_2(vocab)), num_warps=16,
    )  # fmt: skip
    return stats, loss


def grad_ref(x, tz, target, stats, upstream, m, cap, ignore_index, round_once, zero_ignored, round_dt):
    """Overwrites x with the Triton gradient kernel's dx."""
    vocab = x.shape[-1]
    block = min(GRAD_BLOCK, triton.next_power_of_2(vocab))
    cols = triton.cdiv(triton.cdiv(vocab, GRAD_SPLITS), block) * block
    _grad_kernel[(target.numel(), triton.cdiv(vocab, cols))](
        x.view(torch.int16), tz, target, stats, upstream, vocab, cols, m, cap, ignore_index, round_once,
        zero_ignored, round_dt, block, num_warps=16,
    )  # fmt: skip
