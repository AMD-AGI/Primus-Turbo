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

"""``run``, the entry of gemm/gfx1250/mxfp8_nt_tdm_flydsl, and ``launch`` under it: checks, configuration, compilation
and launch. See ``contract`` in the manifest."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from primus_turbo.common.operand_format import mx

from .config import MXGemmConfig, pick_config
from .kernel import WMMA_K, _launch_gemm_mxfp8

_E8M0 = (torch.uint8, torch.float8_e8m0fnu)
_NAMES = ("a", "b", "a_scale", "b_scale", "out")
MAX_DIM = 1 << 24
WRITES = ("overwrite", "add")

_COMPILED: dict = {}  # (constexprs, GPU) -> compiled launcher
# Host plans: a call signature -> (launcher, its int arguments, its constexprs with the GPU, the bytes of storage after b the config
# relies on), made by the full path; a later call with the same signature only checks alignment, that slack and that
# a is on the current device, and launches. The signature has every other property the full path checks, each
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
    cfg: MXGemmConfig, M: int, N: int, k_tail: bool, out_f32: bool, beta1: bool, n_cus: int
) -> tuple:
    """The constexprs of ``_launch_gemm_mxfp8`` for a call on a GPU of ``n_cus`` compute units, all but the GPU. The cluster shrinks to what the tile counts divide (a workgroup wholly past M or N must not sit in a
    multicast group). beta = 1 into bf16 fetches the old C early (``c_early``) with kpair 2 and whole N tiles: the
    last K step leaves one A + B slot free, and it holds a C tile. A persistent config runs persistent for a bf16
    out (beta = 1: with c_early)."""
    if cfg.persist and (cfg.num_buffers, cfg.kpair) != (2, 2):
        raise ValueError(f"persist=True needs num_buffers 2 and kpair 2, got {tuple(cfg)}")
    cm = _divisor_cluster(-(-M // cfg.tile_m), cfg.cluster_m)
    cn = _divisor_cluster(-(-N // cfg.tile_n), cfg.cluster_n)
    c_early = bool(beta1 and not out_f32 and N % cfg.tile_n == 0 and cfg.kpair == 2)
    persist = bool(cfg.persist and not out_f32 and (c_early or not beta1))
    return (
        *cfg[:4],
        cm,
        cn,
        bool(k_tail),
        bool(out_f32),
        bool(beta1),
        c_early,
        persist,
        n_cus if persist else 0,  # one workgroup per CU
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


def run(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    *,
    operand_format: str,
    write: str = "overwrite",
) -> None:
    """``out[m, n] = (a * a_scale) @ (b * b_scale).T`` on torch's current stream, of operands in ``block16``
    (``common/operand_format/mx.py``), into bfloat16 or float32; with ``write="add"`` ``out = round(out + product)``.
    See ``contract`` in the manifest.

    Raises ValueError for a call outside the contract; nothing is written then."""
    if operand_format != mx.BLOCK16 or write not in WRITES:
        raise ValueError(
            f"operand_format must be {mx.BLOCK16!r} and write one of {list(WRITES)}, not {operand_format!r} and {write!r}"
        )
    launch(a, a_scale, b, b_scale, out, write == "add")


def launch(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    accumulate: bool = False,
    config: MXGemmConfig | None = None,
) -> None:
    """``run`` with ``accumulate`` for ``write="add"``, and a ``config`` that overrides the static pick of the shape,
    which the tests use."""
    dev = a.get_device()
    key = (
        (config, accumulate, dev, a.shape, a.stride(), a.dtype),
        (b.shape, b.is_contiguous(), b.dtype, b.get_device()),
        (a_scale.shape, a_scale.is_contiguous(), a_scale.dtype, a_scale.get_device()),
        (b_scale.shape, b_scale.is_contiguous(), b_scale.dtype, b_scale.get_device()),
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
            stream = torch._C._cuda_getCurrentRawStream(cur)  # (the raw handle: no Stream object per launch)
            fn(o, pa, pb, a_scale.data_ptr(), b_scale.data_ptr(), o, o, *ints, stream, *const)
            return
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"a is [m, k] and b [n, k], got {tuple(a.shape)} and {tuple(b.shape)}")
    (M, K), N = a.shape, b.shape[0]
    if out.dtype not in (torch.bfloat16, torch.float32) or tuple(out.shape) != (M, N):
        raise ValueError(f"out is bfloat16 or float32 [{M}, {N}], got {out.dtype} {tuple(out.shape)}")
    fp8 = torch.float8_e4m3fn
    if a.dtype != fp8 or b.dtype != fp8 or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("a and b must be float8_e4m3fn and dense (16x16 blocks)")
    if K % mx.K_STEP or N % mx.BLOCK:
        raise ValueError(
            f"k ({K}) must be a multiple of {mx.K_STEP} and n ({N}) of {mx.BLOCK} (b in 16x16 blocks)"
        )
    want = tuple(mx.scale_shape(rows, K, mx.BLOCK16) for rows in (M, N))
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
        for n, t in zip(_NAMES, (a, b, a_scale, b_scale, out))
        if t.get_device() != cur
    ]
    if off:
        raise ValueError(f"every tensor must be on the current device cuda:{cur} ({', '.join(off)})")
    if not _is_gfx1250(cur):
        raise RuntimeError("gemm/gfx1250/mxfp8_nt_tdm_flydsl runs on gfx1250 only")
    if out.numel() == 0:
        return
    if K == 0:
        if not accumulate:
            out.zero_()
        return
    if _a_slack(a) < 0:
        raise ValueError(f"a's storage must hold its last 16-row block ({-M % 16} rows past its {M})")
    ldc = out.stride(0)
    if out.stride(1) != 1 or ldc % 8 or ldc < N:
        raise ValueError(f"the row stride of out (>= n) must be a multiple of 8, got strides {out.stride()}")
    # (the epilogue's buffer resource spans a tile's rows of out in 32-bit bytes)
    if max(M, K) > MAX_DIM or min(M, 256) * ldc * out.element_size() >= 2**31:
        raise ValueError(f"m, k or the rows of out are too long: m={M}, k={K}, strides of out {out.stride()}")
    if (a.data_ptr() | b.data_ptr() | out.data_ptr()) % 16:
        raise ValueError("a, b and out must be 16-byte aligned")
    bf16 = out.dtype == torch.bfloat16
    cfg, slack = _tail_safe(config or pick_config(M, N, K, accumulate and bf16), K, a, b)
    k_tail = K % (WMMA_K * cfg.kpair) != 0
    const = (*constexprs(cfg, M, N, k_tail, not bf16, accumulate, _num_cus(cur)), cur)
    ints = (M, N, K, K, K, ldc, K, K)  # (a's and b's rows and the scales' 32-row groups are K bytes apart)
    ptrs = [t.data_ptr() for t in (out, a, b, a_scale, b_scale, out, out)]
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
