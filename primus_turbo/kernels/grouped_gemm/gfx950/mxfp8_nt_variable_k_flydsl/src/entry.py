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

"""The entries of grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl: checks, workspace, configuration and launch. See
``contract`` in the manifest."""

import functools

import flydsl.expr as fx
import torch

from primus_turbo.common.flydsl.autotune import Refine, staged
from primus_turbo.common.flydsl.autotune.engine import Entry
from primus_turbo.common.flydsl.autotune.policies import Point, RealArgs, Synthetic

from .config import CONFIGS, RACE, TUNER
from .helpers import REPACK_KT
from .kernel import BLOCK_K, build_launch
from .supports import fits

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_E8M0 = (torch.float8_e8m0fnu, torch.uint8)
_OUT = {torch.bfloat16: fx.BFloat16, torch.float16: fx.Float16, torch.float32: fx.Float32}
_NAMES = ("a", "a_scale", "b", "b_scale", "group_offs", "out")

_LAUNCHES: dict = {}  # (config, static shape and formats, accumulate, GPU) -> launcher
WORKSPACES: dict = {}  # (m, n, GPU, stream) -> the repacked scales, for the largest k so far


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def _check(a, a_scale, b, b_scale, group_offs, out):
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"a is [m, k] and b [n, k], got {tuple(a.shape)} and {tuple(b.shape)}")
    (m, k), n = a.shape, b.shape[0]
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are float8_e4m3fn or float8_e5m2, got {a.dtype} and {b.dtype}")
    if a_scale.dtype not in _E8M0 or b_scale.dtype not in _E8M0:
        raise ValueError(f"the scales are E8M0 bytes, got {a_scale.dtype} and {b_scale.dtype}")
    if min(m, n) < 1 or k % BLOCK_K:
        raise ValueError(f"m and n are at least 1 and k is a multiple of 128, got {(m, n, k)}")
    if a_scale.numel() * 32 != m * k or b_scale.numel() * 32 != n * k:
        raise ValueError(
            f"one scale per row and 32 elements, got {tuple(a_scale.shape)} for a {tuple(a.shape)} and "
            f"{tuple(b_scale.shape)} for b {tuple(b.shape)}"
        )
    if group_offs.dtype != torch.int64 or group_offs.dim() != 1 or group_offs.shape[0] < 2:
        raise ValueError(f"group_offs is int64 [g + 1], got {group_offs.dtype} {tuple(group_offs.shape)}")
    g = group_offs.shape[0] - 1
    if out.dtype not in _OUT or tuple(out.shape) != (g, m, n):
        raise ValueError(f"out is bf16, fp16 or fp32 [{g}, {m}, {n}], got {out.dtype} {tuple(out.shape)}")
    tensors = (a, a_scale, b, b_scale, group_offs, out)
    cur = torch.cuda.current_device()
    for name, t in zip(_NAMES, tensors):
        if t.get_device() != cur or not t.is_contiguous():
            raise ValueError(f"every tensor is contiguous and on the current device cuda:{cur}, not {name}")
    if (a.data_ptr() | b.data_ptr()) % 16 or (a_scale.data_ptr() | b_scale.data_ptr()) % 4:
        raise ValueError("a and b are aligned to 16 bytes and the scales to 4")
    if not fits(m, n, k, out.element_size()):
        raise ValueError(f"m, n or k are too large: a {tuple(a.shape)}, b {tuple(b.shape)}")
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl runs on gfx950 only")


def _workspace(m, n, steps, device, stream):
    """The buffers of the repacked scales. They only grow: k is the number of tokens, which may change every call."""
    size_a = -(-m // 64) * steps * 256
    size_b = -(-n // 256) * 4 * steps * 256
    key = (m, n, device, stream)
    found = WORKSPACES.get(key)
    if found is None or found[0].numel() < size_a:
        found = WORKSPACES[key] = tuple(
            torch.empty(size, dtype=torch.int32, device=device) for size in (size_a, size_b)
        )
    return found[0][:size_a], found[1][:size_b]


def grouped_gemm_nt_into(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    out: torch.Tensor,
    accumulate: bool = False,
) -> None:
    """The harness's call; ``accumulate``: ``out = round(out + product)``."""
    _check(a, a_scale, b, b_scale, group_offs, out)
    (m, k), n, g = a.shape, b.shape[0], out.shape[0]
    if k == 0:
        if not accumulate:
            out.zero_()
        return
    dev, stream = torch.cuda.current_device(), torch.cuda.current_stream()
    steps = k // BLOCK_K
    chunks = -(-steps // REPACK_KT)
    slabs_a, slabs_b = -(-m // 64), -(-n // 256) * 4
    a_raw, b_raw = (s.view(torch.int32).reshape(-1) for s in (a_scale, b_scale))
    args = (
        *(a.view(torch.int8), b.view(torch.int8), out, a_raw, b_raw),
        *_workspace(m, n, steps, a.device, stream),
        *(group_offs.view(torch.int32), k, steps, chunks, slabs_a * chunks, (slabs_a + slabs_b) * chunks),
        stream,
    )
    static = (m, n, g)
    formats = (int(a.dtype == torch.float8_e5m2), int(b.dtype == torch.float8_e5m2), _OUT[out.dtype])

    def entry_of(config, accumulates=False, tuned=True):
        name = (config, static, formats[:2], out.dtype, accumulates, dev)
        launch = _LAUNCHES.get(name)
        if launch is None:
            launch = _LAUNCHES[name] = build_launch(*static, *config, *formats, accumulates)
        return Entry(config, launch, tuned=tuned)

    def scratch():
        target = torch.empty_like(out)
        return [Point((*args[:2], target, *args[3:]), target)]

    key = (*static, *formats[:2], out.dtype, dev)

    def make():
        # Both forms run the pick of the overwriting one; the race of an accumulating call must not touch out.
        probe = Synthetic(scratch) if accumulate else RealArgs(Point(args, out))
        build = TUNER.build(entry_of)
        space = staged(Refine(lambda _prev: CONFIGS, RACE), base=CONFIGS[0])
        return build.winner(TUNER.pick(key, space, probe=probe, build=build))

    entry = TUNER.entry(key, make)
    if accumulate:
        entry = TUNER.derived(key, True, entry, lambda e: entry_of(e.config, True, e.tuned))
    TUNER.launch(entry, args)


def grouped_gemm_nt(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """The harness's call: ``out[i] = (a * a_scale)[:, cols of i] @ (b * b_scale)[:, cols of i].T``."""
    grouped_gemm_nt_into(a, a_scale, b, b_scale, group_offs, out)
