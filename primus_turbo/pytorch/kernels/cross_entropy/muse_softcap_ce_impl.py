###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Custom ops of Muse Spark's soft-capped cross entropy on gfx1250 (FlyDSL kernels with the soft-cap tables in
LDS, :mod:`primus_turbo.flydsl.cross_entropy.gfx1250.muse_softcap_ce_kernel`), so torch.compile traces through them.

The caller owns the soft-cap tables (z and t3 by the logit's bit pattern) and checks
:func:`muse_softcap_ce_supported` first; the ops raise ``ValueError`` for operands the kernels do not take.
"""

from typing import Tuple

import torch

from primus_turbo.flydsl.cross_entropy.gfx1250.muse_softcap_ce_kernel import (
    MAX_CAP,
    STATS_BLOCK,
    muse_softcap_ce_grad,
    muse_softcap_ce_stats,
    rcap_exact,
)
from primus_turbo.pytorch.core.utils import is_gfx1250

__all__ = ["muse_softcap_ce_supported", "muse_softcap_ce_stats_impl", "muse_softcap_ce_grad_impl"]


@torch.compiler.assume_constant_result
def _rcap_exact(cap: float) -> bool:
    return rcap_exact(cap)


def muse_softcap_ce_supported(x: torch.Tensor, cap: float) -> bool:
    """Whether the gfx1250 kernels take the logits ``x`` ([..., V], contiguous bf16 on a GPU) with the soft cap
    ``cap``: rows of at least 32768 columns and a multiple of 16, 16-byte aligned in their storage (the layout of
    the Triton statistics kernel whose sums they reproduce), ``0 < cap <= 32`` and 1/cap exact as a product
    (checked once per cap). Traceable: it reads no data pointer."""
    v = x.shape[-1] if x.dim() else 0
    return (
        is_gfx1250()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and v >= STATS_BLOCK
        and v % 16 == 0
        and x.storage_offset() % 8 == 0
        and 0 < cap <= MAX_CAP
        and _rcap_exact(float(cap))
    )


def _check(x, table, table_len, target, name):
    if x.dtype != torch.bfloat16 or x.dim() < 1 or not x.is_contiguous():
        raise ValueError(f"{name}: x must be contiguous bf16 [..., V], got {x.dtype} {tuple(x.shape)}")
    v = x.shape[-1]
    if v < STATS_BLOCK or v % 16:
        raise ValueError(f"{name}: rows of >= {STATS_BLOCK} columns, a multiple of 16, got {v}")
    if x.numel() != target.numel() * v or target.dtype != torch.int64:
        raise ValueError(
            f"{name}: target must be int64 with one label per row of x, got {target.dtype} "
            f"{tuple(target.shape)} for x {tuple(x.shape)}"
        )
    if table.dtype != torch.bfloat16 or table.shape != (table_len,) or not table.is_contiguous():
        raise ValueError(
            f"{name}: the table must be {table_len} contiguous bf16, got {table.dtype} {tuple(table.shape)}"
        )


@torch.library.custom_op("primus_turbo::muse_softcap_ce_stats", mutates_args=(), device_types="cuda")
def muse_softcap_ce_stats_impl(
    x: torch.Tensor, z_table: torch.Tensor, target: torch.Tensor, ignore_index: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per row of ``x`` the soft-capped logits' (max, sum of exp(z - max)) as fp32 ``[rows, 2]`` and the cross
    entropy ``-(z[y] - max - log(sum))`` (fp32, ``target.shape``; 0 where ``target == ignore_index``), with z read
    from ``z_table`` (65536 bf16, z by the logit's bit pattern; |z| <= 32)."""
    _check(x, z_table, 65536, target, "muse_softcap_ce_stats")
    rows = target.numel()
    stats = torch.empty((rows, 2), dtype=torch.float32, device=x.device)
    loss = torch.empty(target.shape, dtype=torch.float32, device=x.device)
    muse_softcap_ce_stats(x, z_table, target.contiguous(), stats, loss, ignore_index)
    return stats, loss


@muse_softcap_ce_stats_impl.register_fake
def _(x, z_table, target, ignore_index):
    _check(x, z_table, 65536, target, "muse_softcap_ce_stats")
    return x.new_empty((target.numel(), 2), dtype=torch.float32), x.new_empty(
        target.shape, dtype=torch.float32
    )


@torch.library.custom_op("primus_turbo::muse_softcap_ce_grad", mutates_args=("x",), device_types="cuda")
def muse_softcap_ce_grad_impl(
    x: torch.Tensor,
    t3_half: torch.Tensor,
    target: torch.Tensor,
    stats: torch.Tensor,
    upstream: torch.Tensor,
    m: float,
    cap: float,
    ignore_index: int,
    round_once: bool,
    zero_ignored: bool,
    round_dt: bool,
) -> None:
    """Overwrites ``x`` with the gradient of ``sum(loss * upstream)``: the cross entropy's gradient of z
    (``round_once``: its target column's ``p - 1`` rounded once, else p and p - 1 each; ``zero_ignored``: an
    ignored row's gradient is +0 rather than 0 * upstream) through the soft-cap backward
    ``round(round(round(round(g * cap) * (1 - t3^2)) / cap) * m)`` (``round_dt``: ``1 - t3^2`` rounded first).
    ``t3_half``: 32768 bf16, t3 of the logits >= +0 by bit pattern (t3 odd); ``stats`` from
    ``muse_softcap_ce_stats``; ``upstream``: fp32, one per row."""
    _check(x, t3_half, 32768, target, "muse_softcap_ce_grad")
    muse_softcap_ce_grad(
        x, t3_half, target.contiguous(), stats.contiguous(), upstream.float().contiguous(), m, cap, ignore_index,
        round_once, zero_ignored, round_dt,
    )  # fmt: skip


@muse_softcap_ce_grad_impl.register_fake
def _(x, t3_half, target, stats, upstream, m, cap, ignore_index, round_once, zero_ignored, round_dt):
    _check(x, t3_half, 32768, target, "muse_softcap_ce_grad")
