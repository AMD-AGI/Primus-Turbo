###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch helpers, the ``torch.library`` operator (``primus_turbo::adaln_ln_bwd_bsh_rows``, with a fake implementation so that
torch.compile traces through it) and the input checks of the row-chunked LayerNorm-modulate backward."""

import functools
from typing import Optional, Tuple

import torch
import triton

from primus_turbo.pytorch.kernels.normalization.adaln_ln_modulate_bwd_bsh_impl import (
    H_MAX,
    _rows,
    adaln_check_bsh,
    adaln_check_mod,
)
from primus_turbo.triton.normalization.adaln_ln_modulate_bwd_bsh_rows_kernel import (
    adaln_rows_bwd_kernel,
    adaln_rows_colsum_kernel,
)

# Tuned launch defaults (rows per loop step, warps, load pipeline depth); rows per program: see default_rows.
RB = 2
NUM_WARPS = 8
STAGES = 2
# column block of the partial reduction
COLSUM_BK = 1024
COLSUM_WARPS = 4


# rows per program candidates, largest first; a launch should have about one wave of programs, one per compute unit of the device
ROWS_CHOICES = (64, 32, 16)
# programs of one wave when the device is not a visible CUDA/HIP device (MI355X has 256 compute units)
TARGET_PROGRAMS = 256


@functools.lru_cache(maxsize=None)
def _cu_count(index: int) -> int:
    return int(torch.cuda.get_device_properties(index).multi_processor_count)


@torch.compiler.assume_constant_result
def target_programs(device: Optional[torch.device] = None) -> int:
    """Programs that fill one wave of ``device``: its compute-unit count (``multi_processor_count``), or ``TARGET_PROGRAMS``
    for ``None``, a non-GPU device or a failed query. A device's compute-unit count does not change, so torch.compile reads it
    once while tracing (``assume_constant_result``) and the query, with its cache, never runs inside a traced region. ``rows``
    groups the column sums of dscale / dshift (fp32 summation order; dx does not depend on it), so devices with different
    compute-unit counts can differ in their last bits; pass ``rows`` explicitly for the same bits everywhere. A graph that was
    traced on one GPU model keeps its ``rows`` when it is reused on another."""
    if device is None or torch.device(device).type != "cuda":
        return TARGET_PROGRAMS
    try:
        index = torch.device(device).index
        return _cu_count(torch.cuda.current_device() if index is None else index)
    except (RuntimeError, AssertionError):
        return TARGET_PROGRAMS


def default_rows(B: int, S: int, device: Optional[torch.device] = None) -> int:
    """Rows per program for a [B, S, H] backward on ``device``: the largest of ``ROWS_CHOICES`` that still gives
    ``B * ceil(S / rows)`` programs of at least ``target_programs(device)`` (fewer, longer chunks mean smaller partial buffers
    and a shorter second kernel); the smallest choice when even that does not fill the device. Flux at B = 32 on 256 compute
    units: S = 256 -> 32 rows, S = 512 -> 64 rows."""
    target = target_programs(device)
    for rows in ROWS_CHOICES:
        if B * -(-S // rows) >= target:
            return rows
    return ROWS_CHOICES[-1]


def check_bwd_operands(g, x, r, mean, rstd, rows, g2=None, r2=None, scale_p1=None) -> None:
    """The operand contract of the registered op ``primus_turbo::adaln_ln_bwd_bsh_rows``, which the op body and its fake both
    check (metadata only): ``rows`` is a positive multiple of ``RB`` (the kernel steps ``RB`` rows at a time, so another
    ``rows`` would read the next chunk's rows and count them twice), ``mean`` and ``rstd`` hold the ``B * S`` row
    statistics of ``x`` as contiguous fp32 values, the output gradients and the residual gradient have ``x``'s shape (as the
    two parts ``r`` [B, T, H] and ``r2`` [B, S - T, H], 0 < T < S, when ``r2`` is given), ``scale_p1`` is fp32 with ``B * H``
    values, and every tensor is on ``x``'s device."""
    name = "adaln_ln_bwd_bsh_rows"
    if x.dim() != 3:
        raise ValueError(f"{name}: x must be a [B, S, H] tensor, got shape {tuple(x.shape)}")
    B, S, H = x.shape
    adaln_rows_check_rows(rows, name)
    for label, t in (("mean", mean), ("rstd", rstd)):
        if t.dtype != torch.float32 or t.numel() != B * S or not t.is_contiguous():
            raise ValueError(
                f"{name}: {label} must be a contiguous float32 tensor of the B * S = {B * S} row statistics, got "
                f"{t.dtype} {tuple(t.shape)}{'' if t.is_contiguous() else ' non-contiguous'}"
            )
    for label, t in (("g", g), ("g2", g2)):
        if t is not None and tuple(t.shape) != (B, S, H):
            raise ValueError(f"{name}: {label} must have x's shape {(B, S, H)}, got {tuple(t.shape)}")
    if r2 is None:
        if r is not None and tuple(r.shape) != (B, S, H):
            raise ValueError(f"{name}: r must have x's shape {(B, S, H)}, got {tuple(r.shape)}")
    else:
        if r is None:
            raise ValueError(f"{name}: r2 (the second part of the residual gradient) needs r")
        T = r.shape[1]
        if tuple(r.shape) != (B, T, H) or tuple(r2.shape) != (B, S - T, H) or not 0 < T < S:
            raise ValueError(
                f"{name}: the residual gradient parts must be [B, T, H] and [B, S - T, H] with 0 < T < S "
                f"for x {tuple(x.shape)}, got {tuple(r.shape)} and {tuple(r2.shape)}"
            )
    if scale_p1 is not None and (scale_p1.dtype != torch.float32 or scale_p1.numel() != B * H):
        raise ValueError(
            f"{name}: scale_p1 must be a float32 [B, 1, H] = [{B}, 1, {H}] tensor, got {scale_p1.dtype} {tuple(scale_p1.shape)}"
        )
    for label, t in (
        ("g", g),
        ("g2", g2),
        ("r", r),
        ("r2", r2),
        ("mean", mean),
        ("rstd", rstd),
        ("scale_p1", scale_p1),
    ):
        if t is not None and t.device != x.device:
            raise ValueError(f"{name}: {label} must be on x's device {x.device}, got {t.device}")


def adaln_rows_bwd_launch(
    g: torch.Tensor,
    x: torch.Tensor,
    r: Optional[torch.Tensor],
    mean: torch.Tensor,
    rstd: torch.Tensor,
    scale_p1: torch.Tensor,
    rows: Optional[int] = None,
    rb: int = RB,
    num_warps: int = NUM_WARPS,
    stages: int = STAGES,
    g2: Optional[torch.Tensor] = None,
    r2: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dx, dscale, dshift)`` of ``y = LayerNorm(x) * scale_p1 + shift`` for ``x`` [B, S, H] (bf16) and the modulation
    [B, 1, H] (fp32), from the gradient ``g`` of ``y`` (``g + g2`` when ``g2`` is given: two consumers of ``y``, summed in
    registers), the optional residual gradient ``r`` (added to ``dx``) and the forward's row statistics. ``dscale`` and
    ``dshift`` are fp32 [B, 1, H]. With ``r2`` the residual gradient comes in two parts: ``r`` [B, T, H] for the rows
    [0, T) of the stream and ``r2`` [B, S - T, H] for the rest (each may be a batch-strided view; no copy of the sum is made).
    """
    B, S, H = x.shape
    rows = default_rows(B, S, x.device) if rows is None else rows
    check_bwd_operands(g, x, r, mean, rstd, rows, g2, r2, scale_p1)
    if rb < 1 or rows % rb:
        raise ValueError(
            f"adaln_ln_bwd_bsh_rows: rb (rows per loop step) must be a positive divisor of rows = {rows}, got {rb!r}"
        )
    g = g.contiguous()
    g2 = g2.contiguous() if g2 is not None else None
    x = x.contiguous()
    if r2 is not None:
        T = r.shape[1]
        r = r if (r.stride(1), r.stride(2)) == (H, 1) else r.contiguous()
        r2 = r2 if (r2.stride(1), r2.stride(2)) == (H, 1) else r2.contiguous()
    else:
        T = 0
        r = r.contiguous() if r is not None else None
    nch = triton.cdiv(S, rows)
    dx = torch.empty_like(x)
    part = torch.empty((2, B, nch, H), dtype=torch.float32, device=x.device)
    scale2 = _rows(scale_p1, B, H)
    adaln_rows_bwd_kernel[(B, nch)](
        g,
        g2 if g2 is not None else g,
        x,
        r if r is not None else g,
        r2 if r2 is not None else g,
        scale2,
        mean,
        rstd,
        dx,
        part,
        S,
        H,
        scale2.stride(0),
        B * nch * H,
        T,
        r.stride(0) if r is not None else 0,
        r2.stride(0) if r2 is not None else 0,
        HAS_DY2=g2 is not None,
        HAS_RES=r is not None,
        HAS_RES2=r2 is not None,
        ROWS=rows,
        RB=rb,
        KP=triton.next_power_of_2(H),
        STAGES=stages,
        num_warps=num_warps,
    )
    # allocated in their final shape, so the operator returns no views
    dscale = torch.empty((B, 1, H), dtype=torch.float32, device=x.device)
    dshift = torch.empty_like(dscale)
    adaln_rows_colsum_kernel[(B, triton.cdiv(H, COLSUM_BK))](
        part, dshift, dscale, H, nch, B * nch * H, BK=COLSUM_BK, num_warps=COLSUM_WARPS
    )
    return dx, dscale, dshift


# ------------------------------------------------------------------------------------------- operator
@torch.library.custom_op("primus_turbo::adaln_ln_bwd_bsh_rows", mutates_args=(), device_types="cuda")
def _adaln_ln_bwd_rows_impl(
    g: torch.Tensor,
    x: torch.Tensor,
    r: Optional[torch.Tensor],
    mean: torch.Tensor,
    rstd: torch.Tensor,
    scale_p1: torch.Tensor,
    rows: int,
    g2: Optional[torch.Tensor] = None,
    r2: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return adaln_rows_bwd_launch(g, x, r, mean, rstd, scale_p1, rows, g2=g2, r2=r2)


@_adaln_ln_bwd_rows_impl.register_fake
def _adaln_ln_bwd_rows_fake(g, x, r, mean, rstd, scale_p1, rows, g2=None, r2=None):
    check_bwd_operands(g, x, r, mean, rstd, rows, g2, r2, scale_p1)
    B, S, H = x.shape
    return (
        x.new_empty((B, S, H)),
        x.new_empty((B, 1, H), dtype=torch.float32),
        x.new_empty((B, 1, H), dtype=torch.float32),
    )


# ------------------------------------------------------------------------------------------- input checks
def adaln_rows_check(x, scale_p1, shift, rows, name):
    """The shape and dtype contract of the ``adaln_modulate_bsh_rows_*`` variants (``scale_p1`` and ``shift`` already
    [B, 1, H]); the device check (``adaln_check_cuda``) is the caller's, after its own argument checks."""
    adaln_check_bsh(x, name)
    adaln_check_mod(scale_p1, x, f"{name}.scale_p1")
    adaln_check_mod(shift, x, f"{name}.shift")
    adaln_rows_check_rows(rows, name)


def adaln_rows_check_rows(rows, name):
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1 or rows % RB:
        raise ValueError(
            f"{name}: rows (rows per program in the backward) must be a positive int and a multiple of {RB}, got {rows!r}"
        )


__all__ = [
    "H_MAX",
    "adaln_rows_bwd_launch",
    "adaln_rows_check",
    "adaln_rows_check_rows",
    "check_bwd_operands",
    "default_rows",
    "target_programs",
]
