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

"""``grouped_gemm_nt``, the entry of grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl: checks, configuration, compilation and
launch. See ``contract`` in the manifest."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .config import m_tile_count, pick_config, refusal
from .kernel import _launch_grouped_gemm_bf16_nt
from .tables import m_tile_table

MAX_DIM = 1 << 24
MAX_G = 8192

_COMPILED: dict = {}  # constexprs, the GPU last -> compiled launcher


@functools.lru_cache(maxsize=None)
def _is_gfx1250(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (12, 5)


def _index_ok(t: torch.Tensor, count: int) -> bool:
    return t.dtype == torch.int64 and tuple(t.shape) == (count,) and t.is_contiguous()


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t``, or a copy that starts at a multiple of 16 bytes."""
    return t.clone() if t.data_ptr() % 16 else t


def _as_ptr(t: torch.Tensor):
    return flyc.from_c_void_p(fx.Int8, t.data_ptr(), assumed_align=16)


@functools.lru_cache(maxsize=4096)
def _plan(m: int, n: int, k: int, g: int, fp16: bool, device: int) -> tuple:
    """``(tile_m, the m-tiles that need a record in the table, the constexprs)`` of a shape."""
    cfg = pick_config(n, k, max(1, m // g), g)
    m_tiles = m_tile_count(m, cfg.tile_m, g, cfg.mc_m)
    const = (
        m_tiles,
        g,
        -(-n // cfg.tile_n),
        n * k,
        cfg.tile_m,
        cfg.tile_n,
        cfg.tile_k,
        cfg.num_buffers,
        int(fp16),
        cfg.group_m,
        cfg.num_xcd,
        cfg.tdm_balance,
        k % cfg.tile_k,
        cfg.split_bar,
        cfg.tdm_assign,
        cfg.issue_first,
        cfg.epi_chunk,
        cfg.lds_cosched,
        cfg.persist,
        cfg.mc_m,
        cfg.mc_n,
        cfg.mc_tile_sync,
        cfg.head_pipe,
        cfg.hp_epi,
        cfg.vec_dec,
        cfg.tt_dec,
        cfg.nt_seam,
        cfg.nt_c1,
        cfg.nt_half,
        device,
    )
    return cfg.tile_m, m_tiles if cfg.tt_dec else 0, const


@functools.lru_cache(maxsize=4096)
def _refusal(m: int, n: int, k: int, g: int) -> str | None:
    if not 1 <= g <= MAX_G or not 1 <= m <= MAX_DIM or not 1 <= k <= MAX_DIM:
        return f"1 to {MAX_G} groups, m and k from 1 to {MAX_DIM}, got g={g}, m={m}, k={k}"
    if not 1 <= n < 1 << 22:  # (the epilogue's buffer resource spans 256 rows of out in 32-bit bytes)
        return f"n is 1 to {(1 << 22) - 1}, got {n}"
    return refusal(n, k, max(1, m // g), g)


def takes(m: int, n: int, k: int, g: int) -> bool:
    """Whether the kernel runs this shape."""
    return _refusal(m, n, k, g) is None


def grouped_gemm_nt(a: torch.Tensor, b: torch.Tensor, group_offs: torch.Tensor, out: torch.Tensor) -> None:
    """``out[rows of g] = a[rows of g] @ b[g].T`` in bf16 or fp16 (fp32 accumulation) on torch's current stream."""
    if a.dim() != 2 or b.dim() != 3 or b.shape[2] != a.shape[1]:
        raise ValueError(f"a is [m, k] and b [g, n, k], got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.dtype not in (torch.bfloat16, torch.float16) or b.dtype != a.dtype or out.dtype != a.dtype:
        raise ValueError(f"a, b and out are bfloat16 or float16, got {a.dtype}, {b.dtype} and {out.dtype}")
    (m, k), g, n = a.shape, b.shape[0], b.shape[1]
    if tuple(out.shape) != (m, n) or out.data_ptr() % 16:
        raise ValueError(f"out is a 16-byte aligned [{m}, {n}], got {tuple(out.shape)}")
    if not (a.is_contiguous() and b.is_contiguous() and out.is_contiguous()):
        raise ValueError("a, b and out are contiguous")
    if not _index_ok(group_offs, g + 1):
        raise ValueError(
            f"group_offs is a contiguous int64 [{g + 1}], got {group_offs.dtype} {tuple(group_offs.shape)}"
        )
    why = _refusal(m, n, k, g)
    if why:
        raise ValueError(why)
    if not a.is_cuda or any(t.device != a.device for t in (b, out, group_offs)):
        raise ValueError("a, b, group_offs and out are on one GPU")
    index = a.device.index
    if not _is_gfx1250(index):
        raise RuntimeError("grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl runs on gfx1250 only")
    if torch.cuda.current_device() == index:
        _launch(a, b, group_offs, out, m, n, k, g, index)
    else:  # the launch is on the calling thread's current device
        with torch.cuda.device(index):
            _launch(a, b, group_offs, out, m, n, k, g, index)


def _launch(a, b, group_offs, out, m, n, k, g, index) -> None:
    tile_m, records, const = _plan(m, n, k, g, a.dtype == torch.float16, index)
    a, b = _aligned(a), _aligned(b)
    table = m_tile_table(group_offs, tile_m, records, index)
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        _as_ptr(table),
        torch.cuda.current_stream(),
        *(k, n, k, k, n),  # the sizes and the rows of a, b and out, in elements
        *const,
    )
    fn = _COMPILED.get(const)
    if fn is not None:
        fn(*args)
        return
    fn = flyc.compile(_launch_grouped_gemm_bf16_nt, *args)  # compiles and runs this call (None: compile only)
    if fn is not None:
        _COMPILED[const] = fn
