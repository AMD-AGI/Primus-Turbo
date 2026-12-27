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

"""The entry of grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl: checks, configuration, compilation and launch. See
``contract`` in the manifest."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from primus_turbo.common.operand_format import mx

from .config import (
    SCHED_A1_IN_Q0,
    SCHED_ASYNC_STORES,
    SCHED_CONST_SHAPE,
    SCHED_DRAIN_NO_FENCE,
    SCHED_EPI_DECODE,
    SCHED_FIRST_REV_SETS_C,
    SCHED_FIRST_STEP_SETS_C,
    SCHED_KEEP_STORE_REGS,
    SCHED_ONE_ORDER,
    SCHED_Q1_SIGNAL,
    SCHED_RING_NO_BARRIER,
    SCHED_RING_SEEDS,
    SCHED_RING_SYNC,
    SCHED_SEED_PAIRS,
    SCHED_STAGE_AHEAD,
    SCHED_STATIC_SLOTS,
    SCHED_TDM_COUNT,
    SCHED_TDM_STORES,
    SCHED_VK384,
    SCHED_VK384_LATE,
    SCHED_WG_B0_SETS,
    SCHED_WG_DEFER,
    MXGemmConfig,
    pick_config,
)
from .kernel import WMMA_K, _launch_gemm_mxfp8

CELL = "grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl"
_E8M0 = (torch.uint8, torch.float8_e8m0fnu)
_NAMES = ("a", "b", "a_scale", "b_scale", "out", "group_offs")
MAX_DIM = 1 << 24
MAX_N = 1 << 20
MAX_G = 512
WRITES = ("overwrite", "add")

_COMPILED: dict = {}  # (constexprs, GPU) -> compiled launcher
# Host plans: a call signature -> (launcher, its int arguments, its constexprs with the GPU, the bytes of storage after a and
# b the config relies on), made by the full path; a later call with the same signature only checks alignment, that slack
# and that a is on the current device, and launches. The signature has every other property the full path checks, each
# tensor's device included.
_PLANS: dict = {}
_MAX_PLANS = 4096


@functools.lru_cache(maxsize=None)
def _is_gfx1250(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (12, 5)


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _divisor_cluster(tiles: int, c: int) -> int:
    """The largest power of two <= ``c`` that divides ``tiles``."""
    while tiles % c:
        c //= 2
    return c


def constexprs(
    cfg: MXGemmConfig, M: int, N: int, G: int, k_tail: bool, out_f32: bool, beta1: bool, ldc: int, n_cus: int
) -> tuple:
    """The constexprs of ``_launch_gemm_mxfp8`` for a call on a GPU of ``n_cus`` compute units, all but the GPU, the
    shape's own (SCHED_CONST_SHAPE) as a last tuple. The cluster shrinks to what the tile counts divide (a workgroup
    wholly past M or N must not sit in a multicast group).
    beta = 1 into bf16 fetches the old C early (``c_early``) with kpair 2 and whole N tiles: the last K step leaves one
    A + B slot free, and it holds a C tile. A persistent config runs persistent for a bf16 out (beta = 1: with c_early);
    ``epi_priv`` (into bf16 without beta = 1) also allows 2 to 4 slots of kpair 1, else run non-persistent."""
    ok = ((2, 2), (2, 1), (3, 1), (4, 1)) if cfg.epi_priv else ((2, 2),)
    if cfg.persist and (cfg.num_buffers, cfg.kpair) not in ok:
        raise ValueError(
            f"persist=True needs num_buffers 2 and kpair 2 (epi_priv: or 2 to 4 slots of kpair 1), got {tuple(cfg)}"
        )
    cm = _divisor_cluster(-(-M // cfg.tile_m), cfg.cluster_m)
    cn = _divisor_cluster(-(-N // cfg.tile_n), cfg.cluster_n)
    c_early = bool(beta1 and not out_f32 and N % cfg.tile_n == 0 and cfg.kpair == 2)
    persist = bool(cfg.persist and not out_f32 and (c_early or not beta1))
    # (SCHED_VK384: the persistent 256 x 384 tiles on static slots, write-back by TDM stores)
    vk384 = bool(
        cfg.sched & SCHED_VK384
        and cfg.persist
        and cfg.epi_priv
        and not cfg.refill_next
        and (cfg.tile_m, cfg.tile_n, cfg.num_buffers, cfg.kpair) == (256, 384, 3, 1)
        and cfg.sched & SCHED_STATIC_SLOTS
        and not out_f32
        and not beta1
    )
    ep = bool(cfg.epi_priv and persist and not beta1 and cfg.kpair == 1 and (cfg.tile_n == 256 or vk384))
    if persist and (cfg.kpair == 1 or cfg.num_buffers != 2) and not ep:
        # (else the staging is a slot)
        persist = False
    rn = bool(ep and cfg.refill_next)
    sched = int(cfg.sched)
    if sched & SCHED_ASYNC_STORES and not (ep and M % cfg.tile_m == 0 and N % cfg.tile_n == 0):
        sched &= ~(SCHED_ASYNC_STORES | SCHED_TDM_STORES | SCHED_TDM_COUNT)  # (no row / column mask)
    if not (rn and sched & SCHED_FIRST_STEP_SETS_C):
        sched &= ~SCHED_FIRST_REV_SETS_C
    # (the plain 256-wide K step in one order for every wave and an even count of K steps a revolution)
    wg = SCHED_WG_DEFER | SCHED_WG_B0_SETS
    if not (
        sched & SCHED_ONE_ORDER
        and (cfg.tile_m, cfg.tile_n) == (256, 256)
        and cfg.kpair * cfg.num_buffers % 2 == 0
    ):
        sched &= ~(wg | SCHED_SEED_PAIRS | SCHED_A1_IN_Q0 | SCHED_Q1_SIGNAL)
    if not (vk384 and persist and ep):
        sched &= ~(SCHED_VK384 | SCHED_VK384_LATE)
    cs = ()
    if sched & SCHED_CONST_SHAPE and ep and G <= 32 and ldc >= N:
        cs = (M, N, ldc)
    else:
        sched &= ~SCHED_CONST_SHAPE
    if not (rn and sched & SCHED_RING_NO_BARRIER):
        sched &= ~SCHED_RING_SEEDS
    if sched & SCHED_VK384:  # (its write-back replaces the private blocks and their asynchronous stores)
        sched &= ~(
            SCHED_ASYNC_STORES
            | SCHED_TDM_STORES
            | SCHED_TDM_COUNT
            | SCHED_KEEP_STORE_REGS
            | SCHED_STAGE_AHEAD
            | SCHED_FIRST_STEP_SETS_C
            | SCHED_FIRST_REV_SETS_C
            | SCHED_RING_SYNC
            | SCHED_RING_NO_BARRIER
            | SCHED_DRAIN_NO_FENCE
        )
    if not (rn and sched & SCHED_CONST_SHAPE and sched & SCHED_TDM_STORES):
        sched &= ~SCHED_EPI_DECODE
    return (
        *cfg[:4],
        cm,
        cn,
        bool(k_tail),
        G,
        bool(out_f32),
        bool(beta1),
        c_early,
        persist,
        n_cus if persist else 0,  # one workgroup per CU
        ep,
        rn,
        sched,
        cs,
    )


def _slack(t: torch.Tensor) -> int:
    """Bytes of ``t``'s storage after its last element."""
    end = t.storage_offset() + sum((n - 1) * st for n, st in zip(t.shape, t.stride())) + 1
    return t.untyped_storage().nbytes() - end * t.element_size()


def _a_slack(a) -> int:
    """Bytes of ``a``'s storage after its last 16-row block (its rows past M there included)."""
    return _slack(a) - (-a.shape[0] % 16) * a.shape[1]


def _tail_safe(cfg: MXGemmConfig, K: int, a, b) -> tuple:
    """(config, the bytes of storage it relies on after ``a``'s last block and after ``b``) for a K that may end in a
    half step (kpair 2, K % 256 == 128): the step loads half rows of the scales, but whole block rows of a and b,
    2048 B past their last one. Without that slack: the kpair-1 config (never persistent) and None."""
    if cfg.kpair == 1 or K % (2 * WMMA_K) == 0:
        return cfg, 0
    if min(_a_slack(a), _slack(b)) >= 16 * WMMA_K:
        return cfg, 16 * WMMA_K
    return cfg._replace(kpair=1, num_buffers=min(4, 2 * cfg.num_buffers), persist=False), None


def _sig(t: torch.Tensor) -> tuple:
    return t.shape, t.is_contiguous(), t.dtype, t.get_device()


def launch(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    out: torch.Tensor,
    accumulate: bool = False,
    config: MXGemmConfig | None = None,
) -> None:
    """``run`` with ``accumulate`` for ``write="add"``, also into an ``out`` whose row stride is above n, with a
    ``config`` that overrides the static pick of the shape, which the tests use."""
    dev = a.get_device()
    key = (
        (config, accumulate, dev, a.shape, a.stride(), a.dtype),
        *map(_sig, (b, a_scale, b_scale, group_offs)),
        (out.shape, out.stride(), out.dtype, out.get_device()),
    )
    plan = _PLANS.get(key)
    if plan is not None:
        fn, ints, const, slack = plan
        o, pa, pb = out.data_ptr(), a.data_ptr(), b.data_ptr()
        cur = torch._C._cuda_getDevice()
        # launched if out, a and b are 16-byte aligned, a (so every tensor: the key has their devices) is on the
        # current device, a's storage holds its last 16-row block, and a and b have the storage slack the plan's
        # config relies on (else the full path)
        if (
            not (o | pa | pb) & 15
            and dev == cur
            and _a_slack(a) >= slack
            and not (slack and _slack(b) < slack)
        ):
            offs = group_offs.data_ptr(), o
            stream = torch._C._cuda_getCurrentRawStream(cur)  # (the raw handle: no Stream object per launch)
            fn(o, pa, pb, a_scale.data_ptr(), b_scale.data_ptr(), *offs, *ints, stream, *const)
            return
    tables = (group_offs,)
    G = group_offs.numel() - 1
    if (
        any(
            t.dtype != torch.int64 or t.dim() != 1 or not t.is_contiguous() or t.numel() != G + 1
            for t in tables
        )
        or G < 0
    ):
        raise ValueError("group offsets must be contiguous int64 [g + 1]")
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"a is [m, k] and b [n, k], got {tuple(a.shape)} and {tuple(b.shape)}")
    (M, K), N = a.shape, b.shape[0]
    if out.dtype not in (torch.bfloat16, torch.float32) or tuple(out.shape) != (G, M, N):
        raise ValueError(f"out is bfloat16 or float32 [{G}, {M}, {N}], got {out.dtype} {tuple(out.shape)}")
    fp8 = torch.float8_e4m3fn
    if a.dtype != fp8 or b.dtype != fp8 or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("a and b must be float8_e4m3fn and dense (16x16 blocks)")
    if K % WMMA_K or N % 16:
        raise ValueError(f"k ({K}) must be a multiple of {WMMA_K} and n ({N}) of 16 (b in 16x16 blocks)")
    want = ((-(-a.shape[0] // 32), K // WMMA_K, 32, 4), (-(-N // 32), K // WMMA_K, 32, 4))
    if (tuple(a_scale.shape), tuple(b_scale.shape)) != want or not (
        a_scale.is_contiguous() and b_scale.is_contiguous()
    ):
        raise ValueError(
            f"the scales must be packed and contiguous, {want[0]} and {want[1]}, got "
            f"{tuple(a_scale.shape)} and {tuple(b_scale.shape)}"
        )
    if a_scale.dtype not in _E8M0 or b_scale.dtype not in _E8M0:
        raise ValueError(f"the scales must be E8M0 bytes, got {a_scale.dtype} and {b_scale.dtype}")
    cur = torch.cuda.current_device()
    off = [
        f"{n} is on {t.device}"
        for n, t in zip(_NAMES, (a, b, a_scale, b_scale, out, *tables))
        if t.get_device() != cur
    ]
    if off:
        raise ValueError(f"every tensor must be on the current device cuda:{cur} ({', '.join(off)})")
    if not _is_gfx1250(cur):
        raise RuntimeError(f"{CELL} runs on gfx1250 only")
    if out.numel() == 0:
        return
    if K == 0:
        if not accumulate:
            out.zero_()
        return
    if _a_slack(a) < 0:
        raise ValueError(
            f"a's storage must hold its last 16-row block ({-a.shape[0] % 16} rows past its {a.shape[0]})"
        )
    ldc = out.stride(-2)
    if out.stride(-1) != 1 or ldc % 8 or ldc < N or out.stride(0) != M * ldc:
        raise ValueError(
            f"the row stride of out (>= n) must be a multiple of 8, and an expert's M rows apart from the next, "
            f"got strides {out.stride()}"
        )
    # (the epilogue's buffer resource spans a tile's rows of out in 32-bit bytes)
    if max(a.shape[0], M, K) > MAX_DIM or min(M, 384) * ldc * out.element_size() >= 2**31:
        raise ValueError(
            f"the operands or the rows of out are too long: {tuple(a.shape)}, {tuple(out.shape)}"
        )
    if (a.data_ptr() | b.data_ptr() | out.data_ptr()) % 16:
        raise ValueError("a, b and out must be 16-byte aligned")
    bf16 = out.dtype == torch.bfloat16
    # (any expert may have an odd count of 128 columns)
    cfg, slack = _tail_safe(config or pick_config(M, N, K, bf16, G, accumulate), WMMA_K, a, b)
    *const, cs = constexprs(cfg, M, N, G, True, not bf16, accumulate, ldc, _num_cus(cur))
    const = (*const, cur, *cs)
    ints = (M, N, K, K, K, ldc, K, K)  # (a's and b's rows and the scales' 32-row groups are K bytes apart)
    ptrs = [t.data_ptr() for t in (out, a, b, a_scale, b_scale, *tables, out)]
    fn = _COMPILED.get(const)
    if fn is not None:
        fn(*ptrs, *ints, torch._C._cuda_getCurrentRawStream(cur), *const)
    else:
        typed = [flyc.from_c_void_p(fx.Int8, p, assumed_align=16) for p in ptrs]
        # compiles and runs this call (None: compile only)
        fn = flyc.compile(_launch_gemm_mxfp8, *typed, *ints, torch.cuda.current_stream(), *const)
        if fn is None:
            return
        _COMPILED[const] = fn
    if slack is not None:
        if len(_PLANS) >= _MAX_PLANS:
            _PLANS.clear()
        _PLANS[key] = (fn, ints, const, slack)


def run(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    out: torch.Tensor,
    *,
    operand_format: str,
    write: str = "overwrite",
) -> None:
    """``out[g] = a[:, T_g] @ b[:, T_g]^T`` over expert g's columns ``T_g``, of operands in ``block16``
    (``common/operand_format/mx.py``), into a contiguous bfloat16 or float32 ``out``; ``write="add"``:
    ``out[g] = round(out[g] + fp32 result)``, an empty expert leaving its slice unchanged. See ``contract`` in the
    manifest."""
    if operand_format != mx.BLOCK16 or write not in WRITES:
        raise ValueError(
            f"operand_format must be {mx.BLOCK16!r} and write one of {list(WRITES)}, not {operand_format!r} and {write!r}"
        )
    if out.dtype not in (torch.bfloat16, torch.float32) or not out.is_contiguous():
        raise ValueError(
            f"out must be a contiguous bfloat16 or float32 tensor, not {out.dtype} with strides {out.stride()}"
        )
    if not 0 < group_offs.numel() - 1 <= MAX_G or out.shape[-1] > MAX_N:
        raise ValueError(
            f"1 to {MAX_G} groups and n up to {MAX_N}, got {group_offs.numel() - 1} and out {tuple(out.shape)}"
        )
    launch(a, a_scale, b, b_scale, group_offs, out, write == "add")
