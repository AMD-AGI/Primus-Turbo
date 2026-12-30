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

"""``run``, the entry of grouped_gemm/gfx950/fp8_tensorwise_tn_variable_k_flydsl: checks, workspace, configuration and
launch. See ``contract`` in the manifest."""

import functools

import torch

from . import config
from .kernel import _wgrad_flag_rows, _wgrad_split_geom
from .supports import fits, masked_fits, wide

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_OUT = (torch.bfloat16, torch.float16, torch.float32)
_F32, _I64 = torch.float32, torch.int64
_NAME = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
_SCALAR = torch.Size([1])
_NAMES = ("a", "a_scale_inv", "b", "b_scale_inv", "group_offs", "group_lens", "out")
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None) or (
    lambda index: torch.cuda.current_stream(index)
)

WORKSPACES: dict = {}  # (GPU, dtype, m, n, g, stream) -> the scratch of the deep-K split and its flags


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


@functools.lru_cache(maxsize=None)
def _cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _check(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out):
    if a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[0]:
        raise ValueError(f"a is [k, m] and b [k, n], got {tuple(a.shape)} and {tuple(b.shape)}")
    (k, m), n = a.shape, b.shape[1]
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are float8_e4m3fn or float8_e5m2, got {a.dtype} and {b.dtype}")
    if a_scale_inv.dtype != torch.float32 or b_scale_inv.dtype != torch.float32:
        raise ValueError(f"the scales are float32, got {a_scale_inv.dtype} and {b_scale_inv.dtype}")
    if a_scale_inv.numel() != 1 or b_scale_inv.numel() != 1:
        raise ValueError(
            f"one scale per tensor, got {tuple(a_scale_inv.shape)} and {tuple(b_scale_inv.shape)}"
        )
    g = group_lens.numel()
    if group_lens.dtype != torch.int64 or group_lens.dim() != 1 or g < 1:
        raise ValueError(f"group_lens is int64 [g], got {group_lens.dtype} {tuple(group_lens.shape)}")
    if group_offs.dtype != torch.int64 or tuple(group_offs.shape) != (g + 1,):
        raise ValueError(f"group_offs is int64 [{g + 1}], got {group_offs.dtype} {tuple(group_offs.shape)}")
    if out.dtype not in _OUT or tuple(out.shape) != (g, m, n):
        raise ValueError(
            f"out is bfloat16, float16 or float32 [{g}, {m}, {n}], got {out.dtype} {tuple(out.shape)}"
        )
    if min(m, n) < 1 or not fits(m, n, k, out.element_size()):
        raise ValueError(
            f"m and n are multiples of 4 from 4, and 32-bit offsets reach, got m={m}, n={n}, k={k}"
        )
    cur = torch.cuda.current_device()
    for name, t in zip(_NAMES, (a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out)):
        if t.get_device() != cur or not t.is_contiguous():
            raise ValueError(f"every tensor is contiguous and on the current device cuda:{cur}, not {name}")
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm/gfx950/fp8_tensorwise_tn_variable_k_flydsl runs on gfx950 only")


def _accepted(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, cur) -> bool:
    """``_check`` as one expression, for the calls it lets through: the first refusal stops it."""
    if not (a.dim() == 2 and b.dim() == 2 and group_lens.dim() == 1 and a.shape[0] == b.shape[0]):
        return False
    (k, m), n, g = a.shape, b.shape[1], group_lens.shape[0]
    return (
        a.dtype in _FP8
        and b.dtype in _FP8
        and out.dtype in _OUT
        and a_scale_inv.dtype is _F32
        and b_scale_inv.dtype is _F32
        and group_offs.dtype is _I64
        and group_lens.dtype is _I64
        and a_scale_inv.numel() == 1
        and b_scale_inv.numel() == 1
        and g >= 1
        and group_offs.shape == (g + 1,)
        and out.shape == (g, m, n)
        and m >= 1
        and n >= 1
        and fits(m, n, k, out.element_size())
        and a.get_device() == cur
        and b.get_device() == cur
        and out.get_device() == cur
        and group_offs.get_device() == cur
        and group_lens.get_device() == cur
        and a_scale_inv.get_device() == cur
        and b_scale_inv.get_device() == cur
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
        and group_offs.is_contiguous()
        and group_lens.is_contiguous()
        and _is_gfx950(cur)
    )


def _workspace(m, n, g, out, device, stream, split):
    """Scratch for the partials of the deep-K split, at out's row pitch, with the handoff flags after it, zeroed
    once: the kernels leave them zero. Kept per shape, dtype and stream, so that a captured graph finds it again and
    two streams never share one. One row where nothing is split."""
    key = (device, out.dtype, m, n, g, stream)
    ws = WORKSPACES.get(key)
    if ws is None:
        tiles = -(-m // 256) * -(-n // 256)
        flags = _wgrad_flag_rows(g * tiles, n) if split else 0
        # Sized for the widest geometry any candidate can pick (the XCD-affine one splits deepest).
        bands = _wgrad_split_geom(tiles, g * tiles, _cus(device))[1] if split else 0
        shape = (max(bands, 1) * m + flags, n) if split else (1, n)
        ws = WORKSPACES[key] = torch.empty(shape, device=out.device, dtype=out.dtype)
        ws[shape[0] - flags :].zero_()
    return ws


def run(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, *, write="overwrite") -> None:
    """The harness's call: ``out[i] = (a * a_scale_inv)[rows of i].T @ (b * b_scale_inv)[rows of i]``;
    ``write="add"``: ``out[i] = round(out[i] + product)``."""
    if write != "overwrite" and write != "add":
        raise ValueError(f"write is overwrite or add, not {write!r}")
    dev = torch.cuda.current_device()
    if not _accepted(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, dev):
        _check(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out)  # raises with the reason
        raise AssertionError("_accepted and _check disagree")
    (k, m), n, g = a.shape, b.shape[1], group_lens.shape[0]
    accumulate = write == "add"
    out_fp32 = out.dtype == torch.float32
    i64 = wide(m, n, k)
    name = _NAME[out.dtype]
    if i64 and not masked_fits(n, name, write):
        raise ValueError(
            f"m * k or n * k reach 2^32 bytes: only the masked kernel runs, which takes n a multiple of 8, bf16 or fp16 "
            f"and no add into bf16; got n={n}, out {name}, write={write}"
        )
    if k == 0:
        if not accumulate:
            out.zero_()
        return
    stream = _raw_stream(dev)
    cbsz = 1 if a.dtype == torch.float8_e5m2 else 0
    blgp = 1 if b.dtype == torch.float8_e5m2 else 0
    args = (
        a.view(torch.int8),
        b.view(torch.int8),
        out.view(g * m, n),
        a_scale_inv if a_scale_inv.shape == _SCALAR else a_scale_inv.reshape(1),
        b_scale_inv if b_scale_inv.shape == _SCALAR else b_scale_inv.reshape(1),
        # The kernels read the low words of the int64 offsets and lengths: rows are below 2^31.
        group_offs.view(torch.int32),
        group_lens.view(torch.int32),
        _workspace(m, n, g, out, dev, stream, config.splits(out.dtype == torch.float16, out_fp32, n)),
        k,
        stream,
    )
    static = (m, n, g, out.dtype == torch.float16, cbsz, blgp, i64, out_fp32)
    key = (*static, accumulate, dev)
    entry = config.TUNER.entry(
        key, lambda: config.pick(key, *static[:6], args, i64, out_fp32=out_fp32, beta_is_one=accumulate)
    )
    if entry.config == config.MASKED and not masked_fits(n, name, write):
        # The 4-wave kernel did not build or stay finite for this shape, and the masked one cannot store this call.
        raise ValueError(
            f"the 4-wave kernel does not run {(g, m, n, k)} and the masked one takes n a multiple of 8, bf16 or "
            f"fp16 and no add into bf16; got out {name}, write={write}"
        )
    config.TUNER.launch(entry, args)
