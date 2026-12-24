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

"""The entries of grouped_gemm/gfx950/bf16_tn_variable_k_flydsl: checks, compilation and launch. See ``contract`` in the
manifest."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .kernel import build_launch
from .supports import LIMIT, fits

MAX_GROUPS = 64  # the groups are ranked in the lanes of one wave

_NAMES = ("a", "b", "group_offs", "group_lens", "out")
_ELEMENT = {torch.bfloat16: fx.BFloat16, torch.float16: fx.Float16}

_COMPILED: dict = {}  # (static shape, dtype, trans_c, cap_cu, GPU) -> compiled launcher


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def _check(a, b, group_offs, group_lens, out, trans_c):
    if a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[0]:
        raise ValueError(f"a is [k, m] and b [k, n], got {tuple(a.shape)} and {tuple(b.shape)}")
    (k, m), n = a.shape, b.shape[1]
    if a.dtype not in _ELEMENT or b.dtype != a.dtype or out.dtype != a.dtype:
        raise ValueError(f"all bfloat16 or all float16, got {a.dtype}, {b.dtype} and {out.dtype}")
    g = group_lens.numel()
    if group_lens.dtype != torch.int64 or group_lens.dim() != 1 or not 1 <= g <= MAX_GROUPS:
        raise ValueError(
            f"group_lens is int64 [g], g from 1 to {MAX_GROUPS}, got {group_lens.dtype} {tuple(group_lens.shape)}"
        )
    if group_offs.dtype != torch.int64 or tuple(group_offs.shape) != (g + 1,):
        raise ValueError(f"group_offs is int64 [{g + 1}], got {group_offs.dtype} {tuple(group_offs.shape)}")
    if min(m, n) < 1 or not fits(m, n, k):
        raise ValueError(f"m and n are even, and a and b are below 4 GiB, got m={m}, n={n}, k={k}")
    if trans_c and g * m * n * 2 >= LIMIT:
        raise ValueError(f"out is below 4 GiB with trans_c, got g={g}, m={m}, n={n}")
    if 512 * n >= LIMIT // 2:
        raise ValueError(f"256 rows of out are below 2 GiB, got n={n}")
    shape = (g, n, m) if trans_c else (g, m, n)
    if tuple(out.shape) != shape:
        raise ValueError(f"out is {list(shape)}, got {tuple(out.shape)}")
    tensors = (a, b, group_offs, group_lens, out)
    cur = torch.cuda.current_device()
    for name, t in zip(_NAMES, tensors):
        if t.get_device() != cur or not t.is_contiguous():
            raise ValueError(f"every tensor is contiguous and on the current device cuda:{cur}, not {name}")
    if (a.data_ptr() | b.data_ptr()) % 4:
        raise ValueError("a and b are aligned to 4 bytes")
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm/gfx950/bf16_tn_variable_k_flydsl runs on gfx950 only")


def grouped_gemm_tn_into(
    a: torch.Tensor,
    b: torch.Tensor,
    group_offs: torch.Tensor,
    group_lens: torch.Tensor,
    out: torch.Tensor,
    trans_c: bool = False,
    cap_cu: int = 0,
) -> None:
    """The harness's call. ``trans_c``: ``out`` is [g, n, m], each product transposed; ``cap_cu`` > 0 occupies at
    most that many CUs."""
    _check(a, b, group_offs, group_lens, out, trans_c)
    m, n, g = a.shape[1], b.shape[1], group_lens.numel()
    if a.shape[0] == 0:
        out.zero_()
        return
    args = (
        a.view(torch.int32),
        b.view(torch.int32),
        flyc.from_torch_tensor(out),
        group_offs,
        group_lens,
        m,
        n,
        torch.cuda.current_stream(),
    )
    key = (m, n, g, a.dtype, bool(trans_c), cap_cu, torch.cuda.current_device())
    compiled = _COMPILED.get(key)
    if compiled is None:
        launch = build_launch(m, n, g, _ELEMENT[a.dtype], bool(trans_c), cap_cu)
        # compiles and runs this call (None: compile only)
        compiled = flyc.compile(launch, *args)
        if compiled is not None:
            _COMPILED[key] = compiled
        return
    compiled(*args)


def grouped_gemm_tn(
    a: torch.Tensor, b: torch.Tensor, group_offs: torch.Tensor, group_lens: torch.Tensor, out: torch.Tensor
) -> None:
    """The harness's call: ``out[i] = a[rows of i].T @ b[rows of i]``, the rows being ``group_lens[i]`` from
    ``group_offs[i]``."""
    grouped_gemm_tn_into(a, b, group_offs, group_lens, out)
