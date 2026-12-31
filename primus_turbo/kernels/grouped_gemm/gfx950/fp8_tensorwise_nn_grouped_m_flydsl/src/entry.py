###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""``run``, the entry of grouped_gemm/gfx950/fp8_tensorwise_nn_grouped_m_flydsl: checks, configuration and launch. See
``contract`` in the manifest."""

import functools

import torch

from . import config
from .supports import fits, persistent_fits

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_OUT = (torch.bfloat16, torch.float16)
_F32, _I64 = torch.float32, torch.int64
_SCALAR = torch.Size([1])
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None) or (
    lambda index: torch.cuda.current_stream(index)
)
_NAMES = ("a", "a_scale_inv", "b", "b_scale_inv", "group_offs", "out")
MIN_K = 132  # two K steps of 128 (the pipeline's prologue and tail), and rows 4-byte aligned


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def _check(a, a_scale_inv, b, b_scale_inv, group_offs, out, cap_cu=0):
    if a.dim() != 2 or b.dim() != 3 or a.shape[1] != b.shape[1]:
        raise ValueError(f"a is [m, k] and b [g, k, n], got {tuple(a.shape)} and {tuple(b.shape)}")
    (m, k), (g, _, n) = a.shape, b.shape
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are float8_e4m3fn or float8_e5m2, got {a.dtype} and {b.dtype}")
    if a_scale_inv.dtype != torch.float32 or b_scale_inv.dtype != torch.float32:
        raise ValueError(f"the scales are float32, got {a_scale_inv.dtype} and {b_scale_inv.dtype}")
    if a_scale_inv.numel() != 1 or b_scale_inv.numel() != 1:
        raise ValueError(
            f"one scale per tensor, got {tuple(a_scale_inv.shape)} and {tuple(b_scale_inv.shape)}"
        )
    if out.dtype not in _OUT or tuple(out.shape) != (m, n):
        raise ValueError(f"out is bfloat16 or float16 [{m}, {n}], got {out.dtype} {tuple(out.shape)}")
    if group_offs.dtype != torch.int64 or tuple(group_offs.shape) != (g + 1,):
        raise ValueError(f"group_offs is int64 [{g + 1}], got {group_offs.dtype} {tuple(group_offs.shape)}")
    if min(g, n) < 1 or k < MIN_K or not fits(m, n, k):
        raise ValueError(
            f"g is at least 1, n a multiple of 4, k a multiple of 4 from {MIN_K}, and 32-bit offsets reach, got "
            f"{(g, m, n, k)}"
        )
    if cap_cu > 0 and not persistent_fits(n):
        raise ValueError(
            f"with cap_cu, n is a multiple of 8 (rows of out stored 16 bytes at once), got n={n}"
        )
    cur = torch.cuda.current_device()
    for name, t in zip(_NAMES, (a, a_scale_inv, b, b_scale_inv, group_offs, out)):
        if t.get_device() != cur or not t.is_contiguous():
            raise ValueError(f"every tensor is contiguous and on the current device cuda:{cur}, not {name}")
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm/gfx950/fp8_tensorwise_nn_grouped_m_flydsl runs on gfx950 only")


def _accepted(a, a_scale_inv, b, b_scale_inv, group_offs, out, cur, cap_cu) -> bool:
    """``_check`` as one expression, for the calls it lets through: the first refusal stops it."""
    if not (a.dim() == 2 and b.dim() == 3 and a.shape[1] == b.shape[1]):
        return False
    (m, k), (g, _, n) = a.shape, b.shape
    return (
        a.dtype in _FP8
        and b.dtype in _FP8
        and out.dtype in _OUT
        and a_scale_inv.dtype is _F32
        and b_scale_inv.dtype is _F32
        and group_offs.dtype is _I64
        and a_scale_inv.numel() == 1
        and b_scale_inv.numel() == 1
        and out.shape == (m, n)
        and group_offs.shape == (g + 1,)
        and g >= 1
        and n >= 1
        and k >= MIN_K
        and fits(m, n, k)
        and a.get_device() == cur
        and b.get_device() == cur
        and out.get_device() == cur
        and group_offs.get_device() == cur
        and a_scale_inv.get_device() == cur
        and b_scale_inv.get_device() == cur
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
        and group_offs.is_contiguous()
        and (cap_cu <= 0 or persistent_fits(n))
        and _is_gfx950(cur)
    )


def run(a, a_scale_inv, b, b_scale_inv, group_offs, out, *, cap_cu=0) -> None:
    """The harness's call: ``out[rows of i] = (a * a_scale_inv)[rows of i] @ (b[i] * b_scale_inv)``;
    ``cap_cu`` > 0 occupies at most that many CUs."""
    dev = torch.cuda.current_device()
    if not _accepted(a, a_scale_inv, b, b_scale_inv, group_offs, out, dev, cap_cu):
        _check(a, a_scale_inv, b, b_scale_inv, group_offs, out, cap_cu)  # raises with the reason
        raise AssertionError("_accepted and _check disagree")
    (m, k), (g, _, n) = a.shape, b.shape
    if m == 0:
        return
    out_fp16 = out.dtype == torch.float16
    cbsz = 1 if a.dtype == torch.float8_e5m2 else 0
    blgp = 1 if b.dtype == torch.float8_e5m2 else 0
    # Full rank, not flattened: reshape(-1) overflows the int32 shape pack when m * k > 2^31.
    args = (
        a.view(torch.int8),
        b.view(torch.int8),
        out,
        a_scale_inv if a_scale_inv.shape == _SCALAR else a_scale_inv.reshape(1),
        b_scale_inv if b_scale_inv.shape == _SCALAR else b_scale_inv.reshape(1),
        # The kernel reads the low words of the int64 offsets: rows are below 2^31.
        group_offs.view(torch.int32),
        m,
        n,
        _raw_stream(dev),
    )
    static = (n, k, g, out_fp16, cbsz, blgp)
    if cap_cu > 0:
        key = (*static, config.PERSISTENT, int(cap_cu), dev)
        entry = config.FIXED.entry(key, lambda: config.fixed(key, config.PERSISTENT, *static, int(cap_cu)))
        config.FIXED.launch(entry, args)
        return
    if config.small_m(n, g, m, dev):
        key = (*static, config.SMALL_M, dev)
        entry = config.FIXED.entry(key, lambda: config.fixed(key, config.SMALL_M, *static))
        config.FIXED.launch(entry, args)
        return
    key = (*static, dev)
    entry = config.TUNER.entry(key, lambda: config.pick(key, args, *static))
    config.TUNER.launch(entry, args)
