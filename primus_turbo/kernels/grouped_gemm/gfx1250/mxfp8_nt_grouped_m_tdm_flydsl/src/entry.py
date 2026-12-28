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

"""The entry of grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl: checks, configuration, compilation and launch. See
``contract`` in the manifest."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from primus_turbo.common.operand_format import mx

from .config import (
    SCHED_B0_EARLY,
    SCHED_B384_EARLY_SIGNAL,
    SCHED_B_SPANS,
    SCHED_EPI_TDM,
    SCHED_EXPERT_GROUPS,
    SCHED_GRID_SPANS,
    SCHED_HALF_GRID,
    SCHED_HEAD_TIE,
    SCHED_IDLE_DEAD_WAVES,
    SCHED_N_FIRST,
    SCHED_NP_FIRST_SETS_C,
    SCHED_P384,
    SCHED_P384_FIRST_SETS_C,
    SCHED_P384_SNAKE,
    SCHED_SB1_SEED,
    SCHED_SB_GROUPS,
    SCHED_SEAM_DECODE,
    SCHED_SEAM_PIPE,
    SCHED_SLOT3_EARLY,
    MXGemmConfig,
    pick_config,
)
from .kernel import WMMA_K, _launch_gemm_mxfp8

CELL = "grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl"
_E8M0 = (torch.uint8, torch.float8_e8m0fnu)
_NAMES = ("a", "b", "a_scale", "b_scale", "out", "group_offs_out", "group_offs")
MAX_DIM = 1 << 24
MAX_N = 1 << 20
MAX_G = 512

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


def constexprs(cfg: MXGemmConfig, N: int, G: int, k_tail: bool, out_f32: bool, n_cus: int) -> tuple:
    """The constexprs of ``_launch_gemm_mxfp8`` for a call on a GPU of ``n_cus`` compute units, all but the GPU. The
    cluster keeps cluster_m (the kernel multicasts B where the m tiles share an expert; past the last m tile its
    workgroups run the K steps and store nothing) and shrinks along N to what the tile count divides (a workgroup
    wholly past N must not sit in a multicast group). A persistent config runs persistent for a bf16 out;
    ``epi_priv`` also allows 2 to 4 slots of kpair 1, else run non-persistent."""
    ok = ((2, 2), (2, 1), (3, 1), (4, 1)) if cfg.epi_priv else ((2, 2),)
    # (SCHED_P384: persistent 256 x 384 in 3 slots of kpair 1, into bf16, <= 32 experts,
    # clusters along M; the entry point also checks K)
    p384 = bool(
        cfg.persist
        and cfg.sched & SCHED_P384
        and (cfg.tile_m, cfg.tile_n, cfg.num_buffers, cfg.kpair) == (256, 384, 3, 1)
        and not cfg.epi_priv
        and not out_f32
        and not k_tail
        and G <= 32
        and cfg.cluster_m > 1
    )
    if cfg.persist and (cfg.num_buffers, cfg.kpair) not in ok and not p384:
        raise ValueError(
            f"persist=True needs num_buffers 2 and kpair 2 (epi_priv: or 2 to 4 slots of kpair 1), got {tuple(cfg)}"
        )
    cm = cfg.cluster_m
    cn = _divisor_cluster(-(-N // cfg.tile_n), cfg.cluster_n)
    persist = bool(cfg.persist and not out_f32)
    ep = bool(cfg.epi_priv and persist and cfg.kpair == 1 and cfg.tile_n == 256)
    if persist and (cfg.kpair == 1 or cfg.num_buffers != 2) and not ep and not p384:
        # (else the staging is a slot)
        persist = False
    rn = bool(ep and cfg.refill_next)
    sched = int(cfg.sched)
    grid_spans = not persist and sched & SCHED_GRID_SPANS and sched & SCHED_B_SPANS
    if not ((persist or grid_spans) and cm > 1 and cm & (cm - 1) == 0):
        sched &= ~(SCHED_B_SPANS | SCHED_EXPERT_GROUPS)  # (clusters along M only)
    if persist or not sched & SCHED_B_SPANS:
        sched &= ~SCHED_GRID_SPANS
    if not persist:
        sched &= ~SCHED_N_FIRST
    if persist or sched & SCHED_IDLE_DEAD_WAVES:
        sched &= ~SCHED_NP_FIRST_SETS_C  # (the non-persistent plain steady loops only)
    if persist or out_f32 or cfg.tile_n != 384:
        sched &= ~SCHED_EPI_TDM  # (the non-persistent 256 x 384 bf16 staging only)
    if persist or cfg.tile_n != 384:
        sched &= ~SCHED_HALF_GRID  # (the non-persistent 256 x 384 B-split step only)
    if persist and not p384 or cfg.tile_n != 384:
        sched &= ~SCHED_SB_GROUPS  # (the 256 x 384 B-split step: non-persistent or SCHED_P384)
    if not sched & SCHED_SB_GROUPS:
        sched &= ~SCHED_SB1_SEED  # (with SCHED_SB_GROUPS only)
    if not (p384 and persist):
        sched &= ~(
            SCHED_P384
            | SCHED_HEAD_TIE
            | SCHED_SEAM_PIPE
            | SCHED_SEAM_DECODE
            | SCHED_SLOT3_EARLY
            | SCHED_B0_EARLY
            | SCHED_B384_EARLY_SIGNAL
            | SCHED_P384_SNAKE
            | SCHED_P384_FIRST_SETS_C
        )
    return (
        *cfg[:4],
        cm,
        cn,
        bool(k_tail),
        G,
        bool(out_f32),
        persist,
        n_cus if persist else 0,  # one workgroup per CU
        ep,
        rn,
        sched,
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
    group_offs_out: torch.Tensor,
    out: torch.Tensor,
    config: MXGemmConfig | None = None,
) -> None:
    """``run``, also into fp32 and an ``out`` whose row stride is above n, with a ``config`` that overrides the static
    pick of the shape, which the tests use."""
    dev = a.get_device()
    key = (
        (config, dev, a.shape, a.stride(), a.dtype),
        *map(_sig, (b, a_scale, b_scale, group_offs, group_offs_out)),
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
            offs = group_offs_out.data_ptr(), group_offs.data_ptr()
            stream = torch._C._cuda_getCurrentRawStream(cur)  # (the raw handle: no Stream object per launch)
            fn(o, pa, pb, a_scale.data_ptr(), b_scale.data_ptr(), *offs, *ints, stream, *const)
            return
    tables = (group_offs_out, group_offs)
    G = group_offs.numel() - 1
    if (
        any(
            t.dtype != torch.int64 or t.dim() != 1 or not t.is_contiguous() or t.numel() != G + 1
            for t in tables
        )
        or G < 0
    ):
        raise ValueError("group offsets must be contiguous int64 [g + 1]")
    if a.dim() != 2 or b.dim() != 3 or a.shape[1] != b.shape[2] or b.shape[0] != G:
        raise ValueError(f"a is [m_pad, k] and b [{G}, n, k], got {tuple(a.shape)} and {tuple(b.shape)}")
    N, K = b.shape[1:]
    if out.dtype not in (torch.bfloat16, torch.float32) or out.dim() != 2 or out.shape[1] != N:
        raise ValueError(f"out is bfloat16 or float32 [m, {N}], got {out.dtype} {tuple(out.shape)}")
    M = out.shape[0]
    fp8 = torch.float8_e4m3fn
    if a.dtype != fp8 or b.dtype != fp8 or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("a and b must be float8_e4m3fn and dense (16x16 blocks)")
    if K % WMMA_K or N % 32:
        raise ValueError(
            f"k ({K}) must be a multiple of {WMMA_K} and n ({N}) of 32 (b in 16x16 blocks, scales per 32 rows of an expert)"
        )
    want = ((-(-a.shape[0] // 32), K // WMMA_K, 32, 4), (G, -(-N // 32), K // WMMA_K, 32, 4))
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
        out.zero_()
        return
    if _a_slack(a) < 0:
        raise ValueError(
            f"a's storage must hold its last 16-row block ({-a.shape[0] % 16} rows past its {a.shape[0]})"
        )
    ldc = out.stride(-2)
    if out.stride(-1) != 1 or ldc % 8 or ldc < N:
        raise ValueError(f"the row stride of out (>= n) must be a multiple of 8, got strides {out.stride()}")
    # (the epilogue's buffer resource spans a tile's rows of out in 32-bit bytes)
    if max(a.shape[0], M, K) > MAX_DIM or min(M, 384) * ldc * out.element_size() >= 2**31:
        raise ValueError(
            f"the operands or the rows of out are too long: {tuple(a.shape)}, {tuple(out.shape)}"
        )
    if (a.data_ptr() | b.data_ptr() | out.data_ptr()) % 16:
        raise ValueError("a, b and out must be 16-byte aligned")
    bf16 = out.dtype == torch.bfloat16
    cfg, slack = _tail_safe(config or pick_config(N, K, bf16, M, G), K, a, b)
    if cfg.persist and cfg.sched & SCHED_P384 and (K // WMMA_K % 3 or K // WMMA_K < 6):
        # (SCHED_P384's tiles end in slot 2 and start in slot 0: whole revolutions of the 3 slots, two at least)
        cfg = cfg._replace(persist=False, sched=cfg.sched & ~SCHED_P384)
    k_tail = K % (WMMA_K * cfg.kpair) != 0
    const = (*constexprs(cfg, N, G, k_tail, not bf16, _num_cus(cur)), cur)
    ints = (M, N, K, K, K, ldc, K, K)  # (a's and b's rows and the scales' 32-row groups are K bytes apart)
    ptrs = [t.data_ptr() for t in (out, a, b, a_scale, b_scale, *tables)]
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
    group_offs_out: torch.Tensor,
    out: torch.Tensor,
    *,
    operand_format: str,
) -> None:
    """``out[offs_out[g] + i] = a[offs[g] + i] @ b[g]^T`` for every row i of expert g, of operands in ``block16``
    (``common/operand_format/mx.py``), into a contiguous bfloat16 ``out``. See ``contract`` in the manifest."""
    if operand_format != mx.BLOCK16:
        raise ValueError(f"operand_format must be {mx.BLOCK16!r}, not {operand_format!r}")
    if out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError(
            f"out must be a contiguous bfloat16 tensor, not {out.dtype} with strides {out.stride()}"
        )
    if not 0 < group_offs.numel() - 1 <= MAX_G or out.shape[-1] > MAX_N:
        raise ValueError(
            f"1 to {MAX_G} groups and n up to {MAX_N}, got {group_offs.numel() - 1} and out {tuple(out.shape)}"
        )
    launch(a, a_scale, b, b_scale, group_offs, group_offs_out, out)
