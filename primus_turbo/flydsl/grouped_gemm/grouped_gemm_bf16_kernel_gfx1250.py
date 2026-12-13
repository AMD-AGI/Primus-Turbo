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

"""FlyDSL bf16/fp16 grouped GEMM for gfx1250: forward, dgrad and wgrad.

The gfx1250 counterpart of ``grouped_gemm_bf16_kernel.py`` (gfx950), with the same public entry points:

* ``grouped_gemm_bf16_nt_flydsl_kernel``: ``out[rows] = a[rows] @ b[g].T`` (forward)
* ``grouped_gemm_bf16_nn_flydsl_kernel``: ``out[rows] = a[rows] @ b[g]`` (dgrad)
* ``grouped_gemm_bf16_variable_k_flydsl_kernel``: ``out[g] = a[rows_g].T @ b[rows_g]`` (wgrad)

Tile bodies are adapted from FlyDSL's dense gfx1250 GEMM (``kernels/gemm/gemm_bf16_gfx1250.py`` and
``kernels/gemm/gemm_common_gfx1250.py``); the grouped control logic comes from
``grouped_gemm_bf16_kernel.py``.

This module is gfx1250 only and every entry point checks that at call time. Do not import it eagerly
on gfx942/gfx950: go through ``grouped_gemm_bf16_dispatch`` or the ``BackendType.FLYDSL`` entries in
``grouped_gemm_impl.py``, which import it lazily after ``is_gfx1250()``. Requires flydsl 0.2.4 to
0.3.4.1.

Limitations: the NN entry reads ``b[G, K, N]`` in place and falls back to a transposed copy, with a
warning, for shapes rejected by ``nn_native_unsupported_reason``; ``cap_cu`` and the variable-K
``trans_c`` raise; ``num_xcd`` defaults to 1 (XCD remap off), which affects performance only.

Known defect: these entry points occasionally return a silently wrong result, about 1 call in
130,000 in steady state for the largest shape and more often early in a process. It is not caused by
any optimisation in this file, and the mechanism has not been located.
"""

from __future__ import annotations

import functools
import warnings
import weakref
from collections.abc import Sequence

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

# The device core -- both @flyc.jit kernels, the shared device helpers (incl. the three trace-time
# predicates), the NT m-tile decoders, the two table kernels and the device-read constants -- lives in the
# flat gfx1250/ subpackage. Flat, because FlyDSL hashes a kernel's same-directory sources into its cache key
# and would not see an edit made one directory down. This module is the public surface: the host integration
# layer (entries, builders, launch wrappers, pickers, nearest-matching, supported, arch gate) plus a
# re-export of everything above, so no caller depends on the layout.
from .gfx1250._consts import *  # noqa: F401,F403,E402
from .gfx1250._decoders import *  # noqa: F401,F403,E402
from .gfx1250._device_helpers import *  # noqa: F401,F403,E402
from .gfx1250._kernel_nt import _launch_grouped_gemm_bf16_nt  # noqa: F401,E402
from .gfx1250._kernel_vk import _launch_grouped_bf16_variable_k  # noqa: F401,E402
from .gfx1250._table_kernels import _launch_expert_table, _launch_m_tile_tables  # noqa: F401,E402


@functools.lru_cache(maxsize=16)
def _gcn_arch(device_index: int) -> str:
    props = torch.cuda.get_device_properties(device_index)
    return str(getattr(props, "gcnArchName", "") or "")


def _require_gfx1250(device: torch.device) -> None:
    if device.type != "cuda":
        raise RuntimeError(
            f"the FlyDSL gfx1250 grouped GEMM needs ROCm device tensors, got device '{device}'"
        )
    index = device.index if device.index is not None else torch.cuda.current_device()
    arch = _gcn_arch(index)
    if "gfx1250" not in arch:
        raise RuntimeError(
            f"grouped_gemm_bf16_kernel_gfx1250 is built for gfx1250 only -- it uses "
            f"wave32, WMMA and the TDM engine, none of which exist elsewhere -- but device "
            f"{index} reports gcnArchName={arch!r}. Use "
            f"primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel (gfx950) or dispatch "
            f"through grouped_gemm_bf16_dispatch / BackendType.FLYDSL, which pick by arch."
        )


def _reject_cap_cu(cap_cu: int) -> None:
    if cap_cu:
        raise NotImplementedError(
            f"cap_cu={cap_cu} is not implemented on gfx1250: the kernel launches one workgroup per "
            f"output tile and has no persistent loop to bound. Pass cap_cu=0 (whole device)."
        )


def _as_ptr(t: torch.Tensor):
    return flyc.from_c_void_p(fx.Int8, t.data_ptr(), assumed_align=16)


def _vk_lds_pad(tile_m: int, tile_n: int, eb: int = 2) -> int:
    pad_m, pad_n = (32 - tile_m * eb) % 64, (32 - tile_n * eb) % 64
    if pad_m != pad_n:
        return 16
    return pad_m if pad_m >= 16 else pad_m + 64


def _vk_wave_grid(m_warp: int, n_warp: int) -> int:
    return 1


# Host-side index tables (carried over from the gfx950 grouped kernel)


def m_tile_upper_bound(total_m: int, block_m: int, groups: int) -> int:
    """Tiles the M axis can need, from the shape alone (any group lengths)."""
    return (total_m + block_m - 1) // block_m + groups


_PROV = "_flydsl_prov"


def _prov_key(group_offs, block_m, G, masked_k=None):
    mk = (0, -1) if masked_k is None else (masked_k.data_ptr(), masked_k._version)
    return (weakref.ref(group_offs), group_offs.data_ptr(), group_offs._version, block_m, G, mk)


def _tag_prov(buf, key):
    try:
        setattr(buf, _PROV, key)
    except AttributeError:
        pass
    return buf


def check_prebuilt(buf, group_offs, block_m, G, want_numel, what, masked_k=None):
    """Reject a prebuilt buffer that does not belong to this call."""
    key = _prov_key(group_offs, block_m, G, masked_k)
    got = getattr(buf, _PROV, None)
    if got is None:
        raise ValueError(
            f"{what} carries no provenance -- build it with the matching builder "
            f"(build_m_tile_map / build_expert_table) rather than constructing it by hand"
        )
    if got[0]() is not group_offs or got[1:] != key[1:]:
        raise ValueError(
            f"{what} was built for a different call: it belongs to "
            f"(offs id={id(got[0]())}, ptr={got[1]}, version={got[2]}, block_m={got[3]}, "
            f"G={got[4]}, masked_k={got[5]}) but this call needs (offs id={id(group_offs)}, "
            f"ptr={key[1]}, version={key[2]}, block_m={block_m}, G={G}, masked_k={key[5]})"
        )
    if (
        buf.dtype != torch.int32
        or buf.numel() != want_numel
        or not buf.is_contiguous()
        or buf.device != group_offs.device
    ):
        raise ValueError(
            f"{what} has the wrong layout: expected {want_numel} contiguous int32 "
            f"on {group_offs.device}, got {buf.numel()} {buf.dtype} on {buf.device}"
        )
    return buf


def build_m_tile_map(group_offs, block_m: int) -> torch.Tensor:
    """``[incl(G) | offs(G+1)]`` as int32 -- everything the kernel needs to place a tile,
    without a per-tile table.
    """
    offs = group_offs if group_offs.dtype == torch.int64 else group_offs.to(torch.int64)
    lens = offs[1:] - offs[:-1]
    incl = torch.cumsum((lens + (block_m - 1)) // block_m, 0)
    out = torch.cat((incl, offs)).to(torch.int32)
    return _tag_prov(out, _prov_key(group_offs, block_m, group_offs.numel() - 1))


def build_m_tile_map_offs_only(group_offs, block_m: int = 0) -> torch.Tensor:
    """``group_offs`` as int32 and nothing else -- **zero host ops** beyond a dtype cast, for
    use with ``_decode_m_tile_scan``.
    """
    return _tag_prov(group_offs.to(torch.int32), _prov_key(group_offs, block_m, group_offs.numel() - 1))


def build_m_tile_table(group_lens, group_offs, block_m: int, upper: int) -> torch.Tensor:
    """(expert, first row, row count) per M tile, one expert per tile.

    Exported but unreachable on this kernel: it carries no ``_flydsl_prov`` tag, so every entry
    point's ``m_tiles=`` rejects it in ``check_prebuilt``, and the in-kernel decoder reads the
    ``[incl(G) | offs(G+1)]`` layout of ``build_m_tile_map`` rather than these triples. Kept
    because it is a published name and the gfx950 kernel ships the same signature; removing it
    is an API change that does not belong in a performance revision.
    """
    lens = group_lens.to(torch.int64)
    offs = group_offs.to(torch.int64)
    blocks = (lens + (block_m - 1)) // block_m
    first = torch.cumsum(blocks, 0) - blocks
    total = first[-1] + blocks[-1]
    idx = torch.arange(upper, device=lens.device, dtype=torch.int64)
    g = (torch.searchsorted(first, idx, right=True) - 1).clamp_(min=0, max=lens.numel() - 1)
    local = idx - first[g]
    live = idx < total
    rows = torch.where(live, (lens[g] - local * block_m).clamp_(min=0, max=block_m), torch.zeros_like(idx))
    start = torch.where(live, offs[g] + local * block_m, torch.zeros_like(idx))
    return torch.stack([g, start, rows], dim=1).to(torch.int32).contiguous()


def build_expert_table(group_offs: torch.Tensor, masked_k: torch.Tensor | None = None) -> torch.Tensor:
    """(m_start, m_len) per expert as int32, read once per workgroup by the wgrad."""
    offs = group_offs.to(torch.int64)
    start = offs[:-1]
    if masked_k is None:
        length = offs[1:] - offs[:-1]
    else:
        length = masked_k.to(torch.int64)
    tab = torch.stack([start, length], dim=1).to(torch.int32).contiguous()
    return _tag_prov(tab, _prov_key(group_offs, 0, group_offs.numel() - 1, masked_k))


def build_m_tile_tt(m_map, group_offs, block_m: int, upper: int) -> torch.Tensor:
    """``m_map`` (``build_m_tile_map``) followed by one 8-word record per m-tile t < ``upper``:
    (expert, first row, row count, first m-tile of the expert, end m-tile of the expert, 0, 0, 0) -- exactly what
    ``_decode_m_tile_span`` computes for t, dead tiles (expert G - 1, no rows) included."""
    G = group_offs.numel() - 1
    offs = group_offs.to(torch.int64)
    lens = offs[1:] - offs[:-1]
    blocks = (lens + (block_m - 1)) // block_m
    incl = torch.cumsum(blocks, 0)
    t = torch.arange(upper, device=offs.device, dtype=torch.int64)
    g = torch.searchsorted(incl, t, right=True).clamp_(max=G - 1)
    end = incl[g]
    first = end - blocks[g]
    local = t - first
    rows = (lens[g] - local * block_m).clamp_(min=0, max=block_m)
    m_row = torch.where(rows > 0, offs[g] + local * block_m, torch.zeros_like(t))
    rec = torch.zeros(upper, 8, dtype=torch.int64, device=offs.device)
    rec[:, 0], rec[:, 1], rec[:, 2], rec[:, 3], rec[:, 4] = g, m_row, rows, first, end
    head = torch.zeros(_tt_off(G), dtype=torch.int32, device=offs.device)
    head[: 2 * G + 1] = m_map[: 2 * G + 1]
    return torch.cat((head, rec.reshape(-1).to(torch.int32)))


def _m_tile_tt_for(m_tiles, group_offs, block_m: int, upper: int) -> torch.Tensor:
    """The ``build_m_tile_tt`` table of a provenance-checked ``m_tiles``, built once and kept on that tensor."""
    want = _tt_off(group_offs.numel() - 1) + 8 * upper
    tt = getattr(m_tiles, "_flydsl_tt", None)
    if tt is None or tt.numel() != want or tt.device != m_tiles.device:
        tt = build_m_tile_tt(m_tiles, group_offs, block_m, upper)
        try:
            m_tiles._flydsl_tt = tt
        except AttributeError:
            pass
    return tt


# Device-side index tables: what the builders above return, written by one kernel launch. A launcher that is passed
# no table builds it here; the PyTorch builders stay the reference, the CPU path and the `m_tiles=` /
# `expert_table=` contract.


_TBL_COMPILED: dict = {}
_ETAB_COMPILED: dict = {}


def _tbl_ok(t: torch.Tensor, G: int) -> bool:
    return 1 <= G <= _TBL_MAX_G and t.dtype in (torch.int32, torch.int64) and t.is_contiguous() and t.is_cuda


def _tbl_ptr(t: torch.Tensor):
    # Index tensors are only element-aligned (a view can start anywhere).
    return flyc.from_c_void_p(fx.Int8, t.data_ptr(), assumed_align=t.element_size())


def _m_tile_tables(group_offs, block_m: int, upper: int) -> torch.Tensor:
    """``build_m_tile_map(group_offs, block_m)`` for ``upper == 0``, else ``build_m_tile_tt`` of it for ``upper``
    m-tiles: the same int32 words, from one launch on the current stream."""
    G = group_offs.numel() - 1
    if not _tbl_ok(group_offs, G):
        m_map = build_m_tile_map(group_offs, block_m)
        return build_m_tile_tt(m_map, group_offs, block_m, upper) if upper else m_map
    out = torch.empty(
        _tt_off(G) + 8 * upper if upper else 2 * G + 1, dtype=torch.int32, device=group_offs.device
    )
    _cached_launch(
        _launch_m_tile_tables,
        _TBL_COMPILED,
        5,
        (
            _as_ptr(out),
            _tbl_ptr(group_offs),
            torch.cuda.current_stream(),
            upper,
            max(1, -(-upper // _TBL_BLOCK)),  # i32_upper, i32_grid
            G,
            block_m,
            group_offs.element_size() // 4,
            1 if upper else 0,
        ),
    )
    return out


def _expert_table(group_offs, masked_k=None) -> torch.Tensor:
    """``build_expert_table(group_offs, masked_k).reshape(-1)``: the same int32 words, from one launch."""
    G = group_offs.numel() - 1
    if not (
        _tbl_ok(group_offs, G)
        and (masked_k is None or (_tbl_ok(masked_k, G) and masked_k.device == group_offs.device))
    ):
        return build_expert_table(group_offs, masked_k).reshape(-1)
    out = torch.empty(2 * G, dtype=torch.int32, device=group_offs.device)
    lens = group_offs if masked_k is None else masked_k
    _cached_launch(
        _launch_expert_table,
        _ETAB_COMPILED,
        5,
        (
            _as_ptr(out),
            _tbl_ptr(group_offs),
            _tbl_ptr(lens),
            torch.cuda.current_stream(),
            -(-G // _TBL_BLOCK),  # i32_grid
            G,
            group_offs.element_size() // 4,
            0 if masked_k is None else masked_k.element_size() // 4,
        ),
    )
    return out


# Addresses must be 16-byte aligned; at a smaller step the instruction degrades into a plain
# 128-bit load per lane with no transpose and no diagnostic.


_VK_COMPILED: dict = {}


def _cached_launch(jit_fn, cache: dict, n_runtime: int, args: tuple):
    """Compile once per Constexpr tuple (everything from ``n_runtime`` on) and call it."""
    key = args[n_runtime:]
    fn = cache.get(key)
    if fn is None:
        # flyc.compile traces through a real call of the launcher, so that call already did this launch's
        # work. Calling `fn` as well would run the kernel twice: harmless for an overwrite, a double count
        # for the variable-K `accum`.
        fn = flyc.compile(jit_fn, *args)
        if fn is not None:  # None under COMPILE_ONLY: nothing was executed, nothing to cache
            cache[key] = fn
        return None
    return fn(*args)


def _vk_launch(args: tuple):
    return _cached_launch(_launch_grouped_bf16_variable_k, _VK_COMPILED, 13, args)


# Shape-keyed pipeline knobs. All are bit-identical to the default path: they move scheduling,
# dealing or store granularity, never an address, an extent or an accumulation order.

_VK_DEEP_RING_KEYS = frozenset({(4096, 7168, 2048), (7168, 2048, 2048)})

_ISSUE_FIRST_KEYS = {
    "nt": frozenset({(4096, 7168, 2048), (7168, 2048, 2048)}),
    "nn": frozenset({(7168, 4096, 2048), (2048, 7168, 2048)}),
}

_EPI_CHUNK_KEYS = {
    "nt": {(7168, 2048, 2048): 4},
    "nn": {},
    "vk": {(4096, 7168, 2048): 4, (7168, 2048, 2048): 4},
}

# What `epi_chunk` becomes where the `_STACK_KEYS` group below fires, overriding the table above
# for that key only. Under `persist` the store is already overlapped with the next tile's k-tile 0
# by `nt_ovl`, so the epilogue runs in one chunk; off the group the chunked epilogue is the faster
# one and the table above still holds.
# Only the NT and variable-K entry points pass `stack` down, so an "nn" entry added here would be
# read as if the group never fired; wire the NN entry point before adding one.
_STACK_EPI_CHUNK = {
    "nt": {(7168, 2048, 2048): 1},
    "nn": {},
    "vk": {},
}

_TDM_NN_KEYS = frozenset({(7168, 4096, 2048), (2048, 7168, 2048)})

_TDM_ASSIGN_NN_KEYS = frozenset({(7168, 4096, 2048)})

_WMMA_B2B_KEYS = {
    "nn": frozenset({(2048, 7168, 2048)}),
    "vk": frozenset({(4096, 7168, 2048), (7168, 2048, 2048)}),
}


def _pick_issue_first(kind: str, N: int, K: int, avg_m: int) -> int:
    return int((N, K, avg_m) in _ISSUE_FIRST_KEYS[kind])


def _pick_epi_chunk(kind: str, N: int, K: int, avg_m: int, stack: bool = False) -> int:
    key = (N, K, avg_m)
    if stack and key in _STACK_EPI_CHUNK[kind]:
        return _STACK_EPI_CHUNK[kind][key]
    return _EPI_CHUNK_KEYS[kind].get(key, 1)


def _pick_tdm_nn(N: int, K: int, avg_m: int) -> int:
    return int((N, K, avg_m) in _TDM_NN_KEYS)


def _pick_tdm_assign_nn(N: int, K: int, avg_m: int) -> int:
    return int((N, K, avg_m) in _TDM_ASSIGN_NN_KEYS)


def _pick_wmma_b2b(kind: str, N: int, K: int, avg_m: int) -> int:
    return int((N, K, avg_m) in _WMMA_B2B_KEYS[kind])


# `lds_cosched` level per (N, K, avg_m); see the NT launcher.
_LDS_COSCHED_KEYS = {
    "nt": {(4096, 7168, 2048): 3, (7168, 2048, 2048): 3},
    "nn": {(7168, 4096, 2048): 3, (2048, 7168, 2048): 3},
    "vk": {(4096, 7168, 2048): 1},
}

# Level 2 is the split-barrier schedule the `_STACK_KEYS` group's variable-K members are written
# against: `head_pipe`, `tdm_deal` bit 1 and `vk_ovl` bit 1 all ride it. None of them is present
# off the group, so there the table above still holds and level 2 would be cost without a rider.
# Same caveat as `_STACK_EPI_CHUNK`: the NN entry point does not pass `stack` down.
_STACK_LDS_COSCHED = {
    "nt": {},
    "nn": {},
    "vk": {(4096, 7168, 2048): 2, (7168, 2048, 2048): 2},
}


def _pick_lds_cosched(kind: str, N: int, K: int, avg_m: int, stack: bool = False) -> int:
    key = (N, K, avg_m)
    if stack and key in _STACK_LDS_COSCHED[kind]:
        return _STACK_LDS_COSCHED[kind][key]
    return _LDS_COSCHED_KEYS[kind].get(key, 0)


def _pick_nt_lds_cosched(kind, N, K, avg_m, cfg, frag_ring, sched_style, issue_first) -> int:
    """The keyed level of an NT or native-NN launch on ``cfg``, lowered to the highest one it can build."""
    wm, wn = cfg[0] // cfg[3] // 16, cfg[1] // cfg[4] // 16
    level = _pick_lds_cosched(kind, N, K, avg_m)
    while level and not _nt_lds_cosched_ok(level, wm, wn, frag_ring, sched_style, issue_first):
        level -= 1
    return level


def _pick_vk_lds_cosched(OUT_M, OUT_N, avg_m, stack, cfg, frag_pipeline) -> int:
    """`_pick_nt_lds_cosched` for the variable-K launcher."""
    wm, wn = cfg[0] // cfg[3] // 16, cfg[1] // cfg[4] // 16
    level = _pick_lds_cosched("vk", OUT_M, OUT_N, avg_m, stack)
    while level and not _vk_lds_cosched_ok(level, wm, wn, frag_pipeline):
        level -= 1
    return level


# The persistent-cluster stack: `persist` and the knobs that exist only under it. Its members are
# interdependent -- `ntp_flags`, `nt_ovl`, `vk_ovl` and `tdm_deal` bit 1 each need another one --
# so the group is resolved in one step: a call that sets ANY of them gets exactly what it passed
# and no lookup at all, and every member it left at -1 falls back to the value below. That is why
# the entry points default these to -1 rather than to the off value: `persist=0` has to mean "off",
# not "unset".
_STACK_OFF = {
    "persist": 0,
    "ntp_flags": 0,
    "mc_m": 1,
    "mc_n": 1,
    "mc_early": 1,
    "mc_sync": 0,
    "mc_tile_sync": 0,
    "mc_epi_sync": 0,
    "head_pipe": 0,
    "hp_burst": 0,
    "hp_opaque": 0,
    "hp_epi": 0,
    "vec_dec": 0,
    "nt_ovl": 0,
    "tt_dec": 0,
    "tdm_deal": 0,
    "vk_ovl": 0,
    "num_xcd": 1,
    "xcd_band": 32,
}

_STACK_NT = (
    "persist",
    "ntp_flags",
    "mc_m",
    "mc_n",
    "mc_early",
    "mc_tile_sync",
    "head_pipe",
    "hp_opaque",
    "hp_epi",
    "vec_dec",
    "nt_ovl",
    "tt_dec",
)

_STACK_VK = (
    "persist",
    "mc_m",
    "mc_n",
    "mc_early",
    "mc_sync",
    "mc_tile_sync",
    "mc_epi_sync",
    "head_pipe",
    "hp_burst",
    "hp_opaque",
    "tdm_deal",
    "vk_ovl",
    "num_xcd",
    "xcd_band",
)

# `cfg` is the tile the stack was measured on, and the lookup only fires on it: every precondition
# the group checks against the tile -- the LDS arena under `persist`, num_buffers, the k-step
# count, the pitches the C staging covers, the matrix ops a `head_pipe` chain has to hide its
# reads behind -- is a function of that tile alone.
_STACK_KEYS = {
    "nt": {
        (4096, 7168, 2048): {  # fwd fc1
            "cfg": (256, 320, 128, 2, 2, 2),
            "persist": 256,
            "ntp_flags": 3,
            "mc_m": 4,
            "head_pipe": 32,
            "hp_epi": 1,
            "vec_dec": 1,
            "nt_ovl": 1,
        },
        (7168, 2048, 2048): {  # fwd fc2
            "cfg": (256, 320, 128, 2, 2, 2),
            "persist": 256,
            "ntp_flags": 3,
            "mc_m": 4,
            "head_pipe": 32,
            "vec_dec": 1,
            "nt_ovl": 1,
        },
    },
    "nn": {
        (7168, 4096, 2048): {  # dgrad fc1
            "cfg": (256, 256, 128, 2, 2, 2),
            "persist": 256,
            "ntp_flags": 3,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "head_pipe": 32,
            "nt_ovl": 1,
            "tt_dec": 1,
        },
        (2048, 7168, 2048): {  # dgrad fc2
            "cfg": (256, 256, 128, 2, 2, 2),
            "persist": 256,
            "ntp_flags": 3,
            "mc_m": 4,
            "mc_n": 4,
            "mc_tile_sync": 1,
            "head_pipe": 32,
            "nt_ovl": 1,
            "tt_dec": 1,
        },
    },
    "vk": {
        (4096, 7168, 2048): {  # wgrad fc1
            "cfg": (256, 256, 64, 2, 2, 4),
            "persist": 256,
            "mc_m": 4,
            "mc_n": 4,
            "mc_early": 0,
            "mc_tile_sync": 1,
            "head_pipe": 16,
            "tdm_deal": 3,
            "vk_ovl": 7,
            "num_xcd": 8,
            "xcd_band": 32,
        },
        (7168, 2048, 2048): {  # wgrad fc2
            "cfg": (256, 256, 64, 2, 2, 4),
            "persist": 256,
            "mc_m": 4,
            "mc_n": 4,
            "mc_early": 0,
            "mc_tile_sync": 1,
            "head_pipe": 8,
            "tdm_deal": 3,
            "vk_ovl": 7,
            "num_xcd": 8,
            "xcd_band": 64,
        },
    },
}


def _pick_stack(kind: str, N: int, K: int, avg_m: int, names: tuple, passed: tuple, cfg: tuple, ok: bool):
    """The keyed stack for this shape and tile, or ``None`` where it does not apply."""
    if not ok or any(v >= 0 for v in passed):
        return None
    keyed = _STACK_KEYS[kind].get((N, K, avg_m))
    if keyed is None or cfg != keyed["cfg"]:
        return None
    return {n: keyed.get(n, _STACK_OFF[n]) for n in names}


def _stack_off(names: tuple, passed: tuple) -> dict:
    """The group with every knob the call left at -1 back at its own default."""
    return {n: (_STACK_OFF[n] if v < 0 else v) for n, v in zip(names, passed)}


def _nt_stack_cluster_ok(s: dict, n_blocks_n: int, group_m: int, num_xcd: int, xcd_band: int) -> bool:
    """Whether the NT tile walk and the band remap cut into whole clusters (`m_upper` is rounded up)."""
    mc = s["mc_m"] * s["mc_n"]
    return not (
        n_blocks_n % s["mc_n"] or group_m % s["mc_m"] or s["persist"] % mc or (num_xcd > 1 and xcd_band % mc)
    )


def _pick_nt_stack(
    kind,
    N,
    K,
    avg_m,
    passed,
    cfg,
    ok,
    group_m,
    num_xcd,
    xcd_band,
    lds_cosched,
    split_bar,
    split_bar_depth,
    k_tail,
    half_n_skip,
):
    """The `_STACK_NT` group for one NT-shaped launch, plus the resolved value of every member.

    Shared by the NT and the native-NN entry point so that the two geometry gates -- whole
    clusters for the tile walk, a schedule that can carry the group's `head_pipe` -- cannot drift
    apart between them. A gate that says no falls the whole group back to `_STACK_OFF`.
    """
    s = _pick_stack(kind, N, K, avg_m, _STACK_NT, passed, cfg, ok)
    if s is not None and not (
        _nt_stack_cluster_ok(s, (N + cfg[1] - 1) // cfg[1], group_m, num_xcd, xcd_band)
        and _head_pipe_ok(s["head_pipe"], cfg, lds_cosched, split_bar, split_bar_depth, k_tail, half_n_skip)
    ):
        s = None
    return s, tuple((s or _stack_off(_STACK_NT, passed))[n] for n in _STACK_NT)


def _vk_stack_cluster_ok(s: dict, n_blocks_n: int, n_blocks_k: int, tiles: int, group_m: int) -> bool:
    """Whether the variable-K tile space cuts into whole clusters and whole persistent rounds."""
    mc = s["mc_m"] * s["mc_n"]
    return not (
        n_blocks_n % s["mc_m"]
        or n_blocks_k % s["mc_n"]
        or group_m % s["mc_m"]
        or s["persist"] % mc
        or (s["num_xcd"] > 1 and s["xcd_band"] % mc)
        or tiles % s["persist"]
        or tiles // s["persist"] < 2
    )


@functools.lru_cache(maxsize=64)
def _pick_variable_k_config(OUT_M: int, OUT_N: int, avg_m: int, stack: bool = False):
    if OUT_M < 256 or OUT_N < 256:
        return (64, 64, 64, 2, 2, 2)
    # At avg_m <= 128 the shipped tile runs exactly one k-tile per expert, so the double buffer
    # never reaches steady state.
    if avg_m <= 128:
        return (256, 256, 64, 2, 2, 2)
    if (OUT_M, OUT_N, avg_m) in _VK_DEEP_RING_KEYS:
        # The fourth slot exists for the `_STACK_KEYS` group: the C staging covers two pitches of
        # this arena and the persistent seam (`vk_ovl`) prefetches the next tile's k-tiles 0 and 1
        # into the two past it. Without the seam there is nothing to prefetch into it.
        return (256, 256, 64, 2, 2, 4 if stack else 3)
    return (256, 256, 128, 2, 2, 2)


def grouped_gemm_bf16_variable_k_supported(OUT_M: int, OUT_N: int, avg_m: int = 0) -> bool:
    """Whether ``grouped_gemm_bf16_variable_k_flydsl_kernel`` can serve this shape."""
    tile_m, tile_n = _pick_variable_k_config(OUT_M, OUT_N, avg_m)[:2]
    return OUT_M >= tile_m and OUT_N >= tile_n


wgrad_tn_ok = grouped_gemm_bf16_variable_k_supported

# `accum_impl` -> the launcher's `accum`.
_VK_ACCUM_IMPLS = {"tdm": 1, "reg": 2}


def _vk_accum_tdm_fits(
    tile_m: int, tile_n: int, tile_k: int, m_warp: int, lds_pad: int, c_eb: int = 4
) -> bool:
    """The launcher's `accum` 1 precondition for a C of `c_eb`-byte elements: two warp rows and half the padded
    tile within one PITCH, or (16-bit C) the whole padded tile within one PITCH."""

    def stage(cols):
        return (tile_k * (cols * 2 + lds_pad) + 15) // 16 * 16

    pitch = (stage(tile_m) + stage(tile_n) + 1023) // 1024 * 1024
    c_row = tile_n * c_eb + lds_pad
    if c_eb < 4 and tile_m * c_row <= pitch:
        return True
    return m_warp == 2 and (tile_m // 2) * c_row <= pitch


def grouped_gemm_bf16_variable_k_accum_supported(
    OUT_M: int, OUT_N: int, avg_m: int = 0, out_dtype: torch.dtype = torch.float32
) -> bool:
    """Whether ``accumulate=1`` can serve this shape into an ``out`` of ``out_dtype``: whole output tiles of the
    tile it picks, into fp32 or a 16-bit float (the operands' dtype)."""
    if out_dtype not in (torch.float32, *_F16):
        return False
    tile_m, tile_n = _pick_variable_k_config(OUT_M, OUT_N, avg_m)[:2]
    return OUT_M >= tile_m and OUT_N >= tile_n and OUT_M % tile_m == 0 and OUT_N % tile_n == 0


def _grouped_gemm_bf16_variable_k_flydsl_kernel_entry(
    a: torch.Tensor,
    b: torch.Tensor,
    group_k_offsets: torch.Tensor,
    masked_k: torch.Tensor = None,
    out_dtype: torch.dtype = torch.bfloat16,
    BLOCK_M: int = 0,
    BLOCK_N: int = 0,
    BLOCK_K: int = 0,
    m_warp: int = 0,
    n_warp: int = 0,
    num_buffers: int = 0,
    group_m: int = 16,
    # XCD band-cyclic remap, off (1, 32) where the stack does not name one; correctness does not
    # depend on the value.
    num_xcd: int = -1,
    xcd_band: int = -1,
    wmma_b2b: int = -1,
    frag_pipeline: int = 1,
    split_bar: int = -1,
    k_tiles_const: int = 0,
    out_ldc: int = 0,
    i_am_running_an_experiment: bool = False,
    # Provenance-checked -- a table from a different call raises rather than silently computing
    # the wrong thing.
    expert_table: torch.Tensor | None = None,
    # Or up to ``MAX_SEGMENTS`` output segments (see ``_segments``), e.g. each weight segment's main_grad.
    out: torch.Tensor | Sequence[torch.Tensor] | None = None,
    trans_c: bool = False,
    cap_cu: int = 0,
    tdm_load_cache: int = 0,
    tdm_store_cache: int = 0,
    lds_pad: int = 0,
    wave_grid: int = -1,
    # Must divide TOTAL_TILES and leave >= 2 tiles per workgroup; both are checked in the
    # launcher, which is where TOTAL_TILES is known. -1 = auto (`_STACK_KEYS`), 0 = off.
    persist: int = -1,
    issue_first: int = 0,
    epi_chunk: int = -1,
    # -1 = auto (`_LDS_COSCHED_KEYS`); see the launcher's `lds_cosched`.
    lds_cosched: int = -1,
    # Workgroup cluster + TDM multicast; see the launcher's `mc_m`. -1 = auto, like every knob of
    # the `_STACK_KEYS` group below: setting one of them by hand turns the lookup off for all.
    mc_m: int = -1,
    mc_n: int = -1,
    mc_early: int = -1,
    mc_sync: int = -1,
    mc_tile_sync: int = -1,
    mc_epi_sync: int = -1,
    # Cross-k-tile sub-step-0 prefetch; see the launcher's `head_pipe`.
    head_pipe: int = -1,
    hp_burst: int = -1,
    hp_opaque: int = -1,
    # Branch-free TDM issue; see the launcher's `tdm_deal`.
    tdm_deal: int = -1,
    # Persistent tile seam; see the launcher's `vk_ovl`.
    vk_ovl: int = -1,
    # Epilogue / tile-decode seam; see the launcher's `vk_seam`. Not a `_STACK_KEYS` member: 0 = off.
    vk_seam: int = 0,
    vk_stagger: int = 0,
    # XCD band when one expert holds more than 1.25x the mean rows; see the launcher's `xcd_band_skew`. 0 = off.
    xcd_band_skew: int = 0,
    # Under skewed routing, deal the walk's expert slots longest first; see the launcher's `skew_lpt`. 0 = off.
    skew_lpt: int = 0,
    # 1 = accumulate: ``out[g] += a[rows_g].T @ b[rows_g]`` into ``out`` (e.g. a weight's main_grad), fp32 or the
    # operands' dtype. The old ``out`` is added to the fp32 accumulators: an fp32 ``out`` with no rounding to the
    # operand dtype, a 16-bit one rounded once. Whole output tiles only
    # (``grouped_gemm_bf16_variable_k_accum_supported``); runs the plain epilogue, a 16-bit out also under
    # ``persist`` (with vk_ovl, vk_seam bits 1 to 3 and vk_stagger).
    accumulate: int = 0,
    # How the old ``out`` reaches the accumulators: "tdm" through LDS (TDM loads and stores), "reg" straight
    # from global memory into registers, "auto" = "tdm" where the launcher's LDS staging of it fits.
    accum_impl: str = "auto",
    # Test hook for ``accumulate`` into an ``out`` of the operands' dtype: round the accumulators to it before
    # adding the old ``out``, which matches a separate ``out.add_(dW)`` bit for bit.
    _round_first: bool = False,
) -> torch.Tensor:
    """Variable-K grouped wgrad: ``out[g] = a[rows_g].T @ b[rows_g]`` (``+=`` with ``accumulate``)."""
    assert a.dim() == 2 and b.dim() == 2, f"a must be [M,OUT_M] and b [M,OUT_N], got {a.dim()}/{b.dim()}"
    assert a.dtype == b.dtype and a.dtype in _F16, f"16-bit float operands only, got {a.dtype}/{b.dtype}"
    assert a.is_contiguous() and b.is_contiguous(), "operands must be contiguous"
    M_total, OUT_M = a.shape
    M2, OUT_N = b.shape
    assert M2 == M_total, f"token counts differ: a M={M_total} vs b M={M2}"
    G = group_k_offsets.numel() - 1
    out_segs = None if out is None or isinstance(out, torch.Tensor) else list(out)
    out_seg_args, out_n_segs = (0, 0, 0, 0, 0, 0), 1
    if out_segs is not None:
        who = "grouped_gemm_bf16_variable_k_flydsl_kernel"
        if out_ldc:
            raise ValueError(f"{who}: out_ldc is not taken with output segments")
        out, out_g, out_seg_args, out_n_segs = _segments(out_segs, who, "output", unit=0)
        if (
            out_g != G
            or tuple(out.shape[1:]) != (OUT_M, OUT_N)
            or not out.is_contiguous()
            or out.stride(0) != OUT_M * OUT_N
        ):
            raise ValueError(
                f"{who}: output segments must hold {G} groups of contiguous [{OUT_M}, {OUT_N}], got "
                f"{[tuple(s.shape) for s in out_segs]}"
            )
    else:
        out_g = None if out is None else out.shape[0]
    _require_gfx1250(a.device)
    if trans_c:
        raise NotImplementedError(
            "trans_c=True is not implemented on gfx1250: the epilogue stores the tile through a "
            "TDM copy whose layout is fixed at [OUT_M, OUT_N]. Transpose the result, or use the "
            "gfx950 kernel."
        )
    _reject_cap_cu(cap_cu)
    if masked_k is not None:
        assert masked_k.numel() == G, f"masked_k len {masked_k.numel()} != G {G}"
    if out_ldc and not i_am_running_an_experiment:
        raise ValueError(
            f"out_ldc={out_ldc} is an EXPERIMENT-ONLY override. Unlike the other knobs "
            f"here it can fault the device rather than return a wrong answer, because "
            f"the store's row stride and its per-expert span have to move together. "
            f"Pass i_am_running_an_experiment=True if that is genuinely what you want."
        )
    if k_tiles_const and not i_am_running_an_experiment:
        raise ValueError(
            f"k_tiles_const={k_tiles_const} is an EXPERIMENT-ONLY override that pins the "
            f"per-expert k-tile count at compile time. It computes WRONG ANSWERS, not slow "
            f"ones, on any input whose per-expert row counts disagree with it. Pass "
            f"i_am_running_an_experiment=True if that is genuinely what you want."
        )
    accum = accum_c16 = 0
    if accumulate:
        if accumulate != 1:
            raise ValueError(f"accumulate must be 0 or 1, got {accumulate}")
        if out is None or out.dtype not in (torch.float32, a.dtype):
            raise ValueError(
                f"accumulate adds into out=, an fp32 or {a.dtype} tensor (e.g. a weight's main_grad), "
                f"got {None if out is None else out.dtype}"
            )
        if out.dtype == a.dtype:
            accum_c16 = 2 if _round_first else 1
        elif _round_first:
            raise ValueError(f"_round_first needs an out of the operands' dtype {a.dtype}, got {out.dtype}")
        if accum_impl != "auto" and accum_impl not in _VK_ACCUM_IMPLS:
            raise ValueError(
                f"accum_impl must be 'auto' or one of {sorted(_VK_ACCUM_IMPLS)}, got {accum_impl!r}"
            )
        # The persistent stack is never looked up for it (an explicit 0 turns the lookup off), and the chunked
        # epilogue is not built for it. A 16-bit out takes the persistent seam's tile walk when the call sets it.
        if persist < 0:
            persist = 0
        if epi_chunk < 0:
            epi_chunk = 1
        if out_ldc or epi_chunk != 1 or issue_first:
            raise ValueError("accumulate needs out_ldc=0, epi_chunk=1 and issue_first=0")
        if (persist or vk_seam or vk_stagger) and not accum_c16:
            raise ValueError(
                "accumulate into an fp32 out needs persist=0, vk_seam=0 and vk_stagger=0; persist is for an out of "
                "the operands' dtype"
            )
    elif _round_first:
        raise ValueError("_round_first needs accumulate=1")
    elif out is not None and out.dtype != a.dtype:
        # The overwrite epilogue stores the operand dtype; anything else would be reinterpreted bits.
        raise ValueError(
            f"out must have the operands' dtype {a.dtype} (got {out.dtype}); fp32 needs accumulate=1"
        )

    # Nearest tuned tier for DeepSeek-V3 (config/knob selection only; the reduction length stays M_total).
    _avg_m = _dsv3_key_avg_m(OUT_M, OUT_N, max(1, M_total // max(G, 1)))
    _keyed = not (BLOCK_M or BLOCK_N)
    # The group as the call left it; anything but -1 in here turns the whole lookup off.
    _passed = (
        persist,
        mc_m,
        mc_n,
        mc_early,
        mc_sync,
        mc_tile_sync,
        mc_epi_sync,
        head_pipe,
        hp_burst,
        hp_opaque,
        tdm_deal,
        vk_ovl,
        num_xcd,
        xcd_band,
    )
    # `lds_cosched` level 2 and the fourth ring slot are members of that group too, but the tile
    # and both gates below are computed from them, so they cannot wait for `_pick_stack`. Every
    # precondition that does not itself need the tile is checked here instead, and the two are
    # handed back below if the tile or the cluster geometry turns the group down anyway.
    _want = (
        _keyed
        and all(v < 0 for v in _passed)
        and (OUT_M, OUT_N, _avg_m) in _STACK_KEYS["vk"]
        and lds_cosched in (-1, 2)
        and num_buffers in (0, 4)
        and split_bar in (-1, 1)
        and frag_pipeline == 1
        and not (issue_first or k_tiles_const)
    )
    cfg = _pick_variable_k_config(OUT_M, OUT_N, _avg_m, _want)
    if epi_chunk < 0:
        epi_chunk = _pick_epi_chunk("vk", OUT_M, OUT_N, _avg_m) if _keyed else 1
    if wmma_b2b < 0:
        wmma_b2b = _pick_wmma_b2b("vk", OUT_M, OUT_N, _avg_m) if _keyed else 0
    _auto_cosched = lds_cosched < 0
    _auto_buffers = not num_buffers
    _auto_sbar = split_bar == -1
    tile_m = BLOCK_M or cfg[0]
    tile_n = BLOCK_N or cfg[1]
    tile_k = BLOCK_K or cfg[2]
    m_warp = m_warp or cfg[3]
    n_warp = n_warp or cfg[4]
    num_buffers = num_buffers or cfg[5]
    _tile = (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers)
    if _auto_cosched:
        lds_cosched = _pick_vk_lds_cosched(OUT_M, OUT_N, _avg_m, _want, _tile, frag_pipeline) if _keyed else 0
    assert OUT_M >= tile_m, f"OUT_M={OUT_M} must be >= tile_m={tile_m} for the descriptor back-off"
    assert OUT_N >= tile_n, f"OUT_N={OUT_N} must be >= tile_n={tile_n} for the descriptor back-off"
    if accumulate:
        if OUT_M % tile_m or OUT_N % tile_n:
            raise ValueError(
                f"accumulate needs whole output tiles: [{OUT_M}, {OUT_N}] is not a multiple of ({tile_m}, {tile_n}); "
                f"see grouped_gemm_bf16_variable_k_accum_supported()"
            )
        if (out_g, *out.shape[1:]) != (G, OUT_M, OUT_N) or not out.is_contiguous():
            raise ValueError(
                f"accumulate needs a contiguous out of shape {(G, OUT_M, OUT_N)}, got {(out_g, *out.shape[1:])} "
                f"contiguous={out.is_contiguous()}"
            )
        # The launch assumes 16-byte-aligned buffers (`_as_ptr`); a main_grad is a view into a gradient bucket.
        if out.data_ptr() % 16:
            raise ValueError(f"accumulate needs a 16-byte-aligned out, got data_ptr {out.data_ptr():#x}")
    lds_pad = lds_pad or _vk_lds_pad(tile_m, tile_n, 2)
    if accumulate:
        tdm_fits = _vk_accum_tdm_fits(tile_m, tile_n, tile_k, m_warp, lds_pad, 2 if accum_c16 else 4)
        if accum_impl == "auto":
            accum_impl = "tdm" if tdm_fits else "reg"
        elif accum_impl == "tdm" and not tdm_fits:
            raise ValueError(
                f"accum_impl='tdm' needs the {out.dtype} old C staged within one ring buffer, which the tile "
                f"({tile_m}, {tile_n}, {tile_k}) does not give; use 'reg' or 'auto'"
            )
        accum = _VK_ACCUM_IMPLS[accum_impl]
    if wave_grid == -1:
        wave_grid = _vk_wave_grid(m_warp, n_warp)
    if wave_grid not in (0, 1):
        raise ValueError(f"wave_grid must be 0 or 1 (or -1 for auto), got {wave_grid}")
    if _auto_sbar:
        split_bar = _vk_auto_split_bar(
            (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers), OUT_M, OUT_N, _avg_m
        )
    _n_blocks_n = (OUT_M + tile_m - 1) // tile_m
    _n_blocks_k = (OUT_N + tile_n - 1) // tile_n
    _stack = _pick_stack(
        "vk",
        OUT_M,
        OUT_N,
        _avg_m,
        _STACK_VK,
        _passed,
        (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers),
        _keyed
        and lds_cosched == 2
        and split_bar == 1
        and frag_pipeline == 1
        and lds_pad == _vk_lds_pad(tile_m, tile_n, 2)
        and not (issue_first or k_tiles_const),
    )
    if _stack is not None and not _vk_stack_cluster_ok(
        _stack, _n_blocks_n, _n_blocks_k, G * _n_blocks_n * _n_blocks_k, group_m
    ):
        _stack = None
    if _stack is None and _want:
        # The group was assumed above so that the tile and the gates could be built from it, and
        # then refused. Put its two advanced knobs back on the ungrouped values: with no
        # `head_pipe` / `tdm_deal` / `vk_ovl` riding them they are cost and nothing else.
        if _auto_cosched:
            lds_cosched = _pick_vk_lds_cosched(OUT_M, OUT_N, _avg_m, False, _tile, frag_pipeline)
        if _auto_buffers:
            num_buffers = _pick_variable_k_config(OUT_M, OUT_N, _avg_m)[5]
            if _auto_sbar:
                split_bar = _vk_auto_split_bar(
                    (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers), OUT_M, OUT_N, _avg_m
                )
    (
        persist,
        mc_m,
        mc_n,
        mc_early,
        mc_sync,
        mc_tile_sync,
        mc_epi_sync,
        head_pipe,
        hp_burst,
        hp_opaque,
        tdm_deal,
        vk_ovl,
        num_xcd,
        xcd_band,
    ) = ((_stack or _stack_off(_STACK_VK, _passed))[n] for n in _STACK_VK)
    # Off (or without its head_pipe placement) where the shape does not meet its preconditions.
    if tdm_deal and ((m_warp * n_warp) % 2 or tile_k % ((m_warp * n_warp) // 2) or tile_m != tile_n):
        tdm_deal = 0
    if (tdm_deal & 2) and (not head_pipe or hp_burst):
        tdm_deal &= 1
    if (vk_seam & (128 | 512)) and (OUT_M % tile_m or OUT_N % tile_n or out_ldc):
        raise ValueError(
            f"vk_seam bits 7 / 9 store whole tiles unclamped through the row stride OUT_N: OUT_M={OUT_M} / "
            f"OUT_N={OUT_N} must be multiples of the tile ({tile_m}, {tile_n}) and out_ldc must be 0"
        )

    # Checked rather than assumed: a mismatch writes out of bounds.
    c_ldc = out_ldc or OUT_N
    if out_ldc:
        if out_ldc < OUT_N:
            raise ValueError(f"out_ldc={out_ldc} must be >= OUT_N={OUT_N}")
        if out is None:
            out = torch.empty(G, OUT_M, out_ldc, device=a.device, dtype=out_dtype)
        if tuple(out.shape) != (G, OUT_M, out_ldc) or not out.is_contiguous():
            raise ValueError(
                f"out_ldc={out_ldc} requires a contiguous out of shape "
                f"{(G, OUT_M, out_ldc)}, got shape {tuple(out.shape)} "
                f"contiguous={out.is_contiguous()}. Refusing: the store would write "
                f"past the allocation."
            )
        assert out.numel() >= G * OUT_M * out_ldc, "out too small for the padded stride"
    elif out is None:
        out = torch.empty(G, OUT_M, OUT_N, device=a.device, dtype=out_dtype)
    if expert_table is not None:
        check_prebuilt(expert_table, group_k_offsets, 0, G, 2 * G, "expert_table", masked_k=masked_k)
        etab = expert_table.reshape(-1)
    else:
        etab = _expert_table(group_k_offsets, masked_k)

    # Each trailing group goes in only when it or a later one is set, so a call without the later knobs keeps the
    # argument tuple (the compile key) it had without them.
    _later = accum or xcd_band_skew or skew_lpt
    # Positional, in `_launch_grouped_bf16_variable_k` order; a trailing comment names the
    # parameter wherever the expression does not.
    _vk_launch(
        (
            _as_ptr(out),
            _as_ptr(a),
            _as_ptr(b),
            _as_ptr(etab),
            torch.cuda.current_stream(),
            OUT_M,
            OUT_N,  # i32_n, i32_k
        )
        + out_seg_args
        + (
            G,
            (OUT_M + tile_m - 1) // tile_m,  # N_BLOCKS_N
            (OUT_N + tile_n - 1) // tile_n,  # N_BLOCKS_K
            OUT_M * c_ldc,  # C_GRP_ELEMS
            tile_m,
            tile_n,
            tile_k,
            m_warp,
            n_warp,
            num_buffers,
            out_n_segs,
            1 if a.dtype == torch.float16 else 0,  # is_f16
            group_m,
            num_xcd,
            xcd_band,
            wmma_b2b,
            frag_pipeline,
            split_bar,
            k_tiles_const,
            out_ldc,
            tdm_load_cache,
            tdm_store_cache,
            lds_pad,
            wave_grid,
            persist,
            issue_first,
            epi_chunk,
            lds_cosched,
        )
        + (
            (mc_m, mc_n, mc_early, mc_sync, mc_tile_sync, mc_epi_sync)
            if (mc_m * mc_n > 1 or head_pipe or tdm_deal or vk_ovl or vk_seam or vk_stagger or _later)
            else ()
        )
        + (
            (head_pipe, hp_burst, hp_opaque)
            if (head_pipe or tdm_deal or vk_ovl or vk_seam or vk_stagger or _later)
            else ()
        )
        + ((tdm_deal,) if (tdm_deal or vk_ovl or vk_seam or vk_stagger or _later) else ())
        + ((vk_ovl,) if (vk_ovl or vk_seam or vk_stagger or _later) else ())
        + ((vk_seam,) if (vk_seam or vk_stagger or _later) else ())
        + ((vk_stagger,) if (vk_stagger or _later) else ())
        + ((accum,) if _later else ())
        + ((accum_c16,) if (accum_c16 or xcd_band_skew or skew_lpt) else ())
        + ((xcd_band_skew,) if (xcd_band_skew or skew_lpt) else ())
        + ((skew_lpt,) if skew_lpt else ())
    )
    if out_segs is not None:
        return out_segs
    return out[:, :, :OUT_N] if out_ldc else out


# NT forward: out[rows] = a[rows] @ b[g].T


_NT_COMPILED: dict = {}


def _nt_launch(args: tuple):
    return _cached_launch(_launch_grouped_gemm_bf16_nt, _NT_COMPILED, 16, args)


def _nt_tail(
    mc_m,
    mc_n,
    mc_early,
    mc_tile_sync,
    head_pipe,
    hp_opaque,
    hp_epi,
    vec_dec,
    nt_ovl,
    tt_dec,
    nt_seam,
    nt_deal,
    nt_c1,
    mv_dec=0,
    nt_half=0,
):
    """The NT launcher's trailing Constexprs, each group passed only when it or a later one is set, so that every
    setting that leaves the later knobs at 0 keeps the argument tuple -- the compile key -- it had without them."""
    later = nt_c1 or mv_dec or nt_half
    return (
        (
            (mc_m, mc_n, mc_early, mc_tile_sync)
            if (mc_m * mc_n > 1 or head_pipe or vec_dec or nt_ovl or tt_dec or nt_seam or nt_deal or later)
            else ()
        )
        + (
            (head_pipe, hp_opaque, hp_epi)
            if (head_pipe or vec_dec or nt_ovl or tt_dec or nt_seam or nt_deal or later)
            else ()
        )
        + ((vec_dec,) if (vec_dec or nt_ovl or tt_dec or nt_seam or nt_deal or later) else ())
        + ((nt_ovl,) if (nt_ovl or tt_dec or nt_seam or nt_deal or later) else ())
        + ((tt_dec,) if (tt_dec or nt_seam or nt_deal or later) else ())
        + ((nt_seam,) if (nt_seam or nt_deal or later) else ())
        + ((nt_deal,) if (nt_deal or later) else ())
        + ((nt_c1,) if later else ())
        + ((mv_dec,) if (mv_dec or nt_half) else ())
        + ((nt_half,) if nt_half else ())
    )


# Tile-shape selection


@functools.lru_cache(maxsize=64)
def _lds_arena_bytes(cfg, b_lds_transpose: int) -> int:
    tile_m, tile_n, tile_k, _m_warp, _n_warp, num_buffers = cfg
    eb = 2
    lds_row = tile_k * eb + 16
    stage_a = ((tile_m * lds_row + 15) // 16) * 16
    if b_lds_transpose:
        lds_b_row, b_rows = tile_n * eb + _nn_b_pad(tile_n, eb), tile_k
    else:
        lds_b_row, b_rows = lds_row, tile_n
    stage_b = ((b_rows * lds_b_row + 15) // 16) * 16
    pitch = ((stage_a + stage_b + 1023) // 1024) * 1024
    c_store = ((tile_m * (tile_n + C_PAD_E) * eb + 127) // 128) * 128
    return max(num_buffers * pitch, c_store)


def stride_bytes_alignment(width_elems: int, eb: int = 2) -> int:
    """The power-of-two byte alignment of a row stride of ``width_elems``."""
    b = width_elems * eb
    return b & -b if b else 0


def padded_ldc(width_elems: int, eb: int = 2) -> int:
    """The smallest row stride >= ``width_elems`` whose byte stride is 256 B-aligned."""
    step = _C_STRIDE_TARGET_BYTES // eb
    return ((width_elems + step - 1) // step) * step


def _resolve_out_ldc(out, rows: int, width: int, out_ldc: int, device, dtype, who: str):
    if not out_ldc:
        return out, 0
    if out_ldc < width:
        raise ValueError(f"{who}: out_ldc={out_ldc} must be >= the output width {width}")
    if out is None:
        out = torch.empty(rows, out_ldc, device=device, dtype=dtype)
    if tuple(out.shape) != (rows, out_ldc) or not out.is_contiguous():
        raise ValueError(
            f"{who}: out_ldc={out_ldc} needs a contiguous out of shape "
            f"{(rows, out_ldc)}, got {tuple(out.shape)} contiguous={out.is_contiguous()}. "
            f"Refusing rather than writing past the allocation."
        )
    return out, out_ldc


def _vk_windows(cfg, avg_m: int) -> int:
    nb = cfg[5]
    return max(-(-avg_m // cfg[2]), nb - 1) - (nb - 1)


def _vk_stride_aligned(out_m: int, out_n: int, eb: int = 2) -> bool:
    return (out_m * eb) % 256 == 0 and (out_n * eb) % 256 == 0


def _vk_auto_split_bar(cfg, out_m: int, out_n: int, avg_m: int) -> int:
    if not _vk_stride_aligned(out_m, out_n):
        return 0
    return 1 if _vk_windows(cfg, avg_m) >= _VK_SPLIT_BAR_MIN_WINDOWS else 0


def _wg_per_cu(cfg, b_lds_transpose: int) -> int:
    return _GFX1250_LDS_BYTES // _lds_arena_bytes(cfg, b_lds_transpose)


def _resolve_padded_operands(a, b, K: int, N: int, G: int, experiment: bool, who: str):
    a_ld, b_ld = K, K
    a_pad = a.dim() == 2 and (a.stride(0) != K or a.stride(1) != 1)
    b_pad = b.dim() == 3 and (b.stride(1) != K or b.stride(2) != 1 or b.stride(0) != N * K)
    if not (a_pad or b_pad):
        return a_ld, b_ld
    if a_pad:
        a_ld = a.stride(0)
        if a.stride(1) != 1 or a_ld < K:
            raise ValueError(
                f"{who}: a must be row-major with stride(0) >= {K} and stride(1) == 1; "
                f"got {tuple(a.stride())} for shape {tuple(a.shape)}."
            )
    if b_pad:
        b_ld = b.stride(1)
        if b.stride(2) != 1 or b_ld < K or b.stride(0) != N * b_ld:
            raise ValueError(
                f"{who}: b must be row-major per expert with stride(2) == 1, "
                f"stride(1) >= {K} and stride(0) == N*stride(1) == {N} * {b_ld}; got "
                f"{tuple(b.stride())} for shape {tuple(b.shape)}."
            )
    return a_ld, b_ld


# The NT / NN weight, and the variable-K output, may come in up to this many segments (the launchers'
# segment arguments): each segment is a [G_s, ...] tensor holding groups [sum(G_0..G_{s-1}),
# sum(G_0..G_s)), e.g. an MoE layer's own experts and its replica slots (or their main_grads). Group g
# is addressed from one segment's pointer plus a 64-bit offset written into the TDM descriptor or the
# store address, so the segments may sit anywhere.
MAX_SEGMENTS = 4


def _segments(x, who: str, what: str, unit: int = 1):
    """``(ref, G, seg_args, n_segs)`` for a 3D tensor or a sequence of segments that agree in every dim
    but the first, in dtype, device and (if they hold groups) strides. ``ref`` is the first segment that
    holds groups, whose address and strides the kernel takes: it reaches group g at ``ref.data_ptr() +
    (g * group size + seg_delta(g)) * unit`` bytes. ``G`` is the total group count and ``seg_args`` the
    launchers' ``seg_first1..3, seg_delta1..3``, the offsets in ``unit`` bytes (0: the element size)."""
    if isinstance(x, torch.Tensor):
        return x, x.shape[0], (0, 0, 0, 0, 0, 0), 1
    segs = list(x)
    if not 1 <= len(segs) <= MAX_SEGMENTS:
        raise ValueError(f"{who}: 1 to {MAX_SEGMENTS} {what} segments, got {len(segs)}")
    # An empty segment is never read, and its strides are whatever the allocator left.
    ref = next((s for s in segs if s.dim() == 3 and s.shape[0] > 0), segs[0])
    for s in segs:
        if s.dim() != 3 or s.shape[1:] != ref.shape[1:] or (s.shape[0] and s.stride() != ref.stride()):
            raise ValueError(
                f"{who}: {what} segments must be 3D and agree in shape and strides but for the "
                f"group count; got {tuple(s.shape)} / {tuple(s.stride())} against "
                f"{tuple(ref.shape)} / {tuple(ref.stride())}"
            )
        if s.dtype != ref.dtype or s.device != ref.device:
            raise ValueError(f"{who}: {what} segments differ in dtype or device")
        if s.shape[0] and s.data_ptr() % 16:
            raise ValueError(f"{who}: every {what} segment must be 16-byte aligned")
    grp_bytes = ref.stride(0) * ref.element_size()
    unit = unit or ref.element_size()
    # The segments before `ref` are empty, so `ref` starts at group 0 and its own offset is 0.
    base = ref.data_ptr()
    firsts, deltas, G = [], [], segs[0].shape[0]
    for s in segs[1:]:
        firsts.append(G)
        # Exact: every address and the group size are multiples of 16 bytes and unit divides 16.
        deltas.append((s.data_ptr() - base - G * grp_bytes) // unit)
        G += s.shape[0]
    # Unused slots are never read (`n_segs` gates them at compile time).
    pad = MAX_SEGMENTS - len(segs)
    return ref, G, tuple(firsts + [0] * pad + deltas + [0] * pad), len(segs)


def _check_sched_style(
    sched_style: int, split_bar: int, b_lds_transpose: int, experiment: bool, hold_ack: bool, who: str
) -> None:
    if not sched_style:
        return
    if not b_lds_transpose and not experiment:
        raise ValueError(
            f"{who}: sched_style=1 is refused on this geometry -- it measures negative "
            f"on part of the forward matrix, while on dgrad (the native NN path) it is "
            f"a win and is opt-in. Refused rather than silently ignored, because a knob "
            f"that is accepted and dropped turns an A/B's experimental arm into the "
            f"control. Pass i_am_running_an_experiment=True to measure it anyway."
        )
    if split_bar and not hold_ack:
        raise ValueError(
            f"{who}: sched_style=1 together with split_bar={split_bar} is under a "
            f"precautionary hold, and split_bar is wired -- it resolved to {split_bar} "
            f"on its own, so asking only for sched_style builds the pair without "
            f"naming it.\n"
            f"  A machine once needed a reboot shortly after a run of this pair. "
            f"Attribution was never established, so this is a hold on an unexplained "
            f"coincidence rather than a verdict -- but gpu_recovery reads 0 here, so "
            f"the cost of being wrong is a machine reboot.\n"
            f"  Pass either split_bar=0 (no pair) or i_have_read_the_hold=True."
        )


def _auto_split_bar(cfg, b_lds_transpose: int) -> int:
    return 1 if _wg_per_cu(cfg, b_lds_transpose) == 1 else 0


def _ragged_k_upgrade(cfg, K: int, b_lds_transpose: int, a_ld: int = 0, b_ld: int = 0):
    if cfg[2] >= _RAGGED_K_TILE or K % _RAGGED_K_TILE == 0:
        return None
    if (K % _RAGGED_K_TILE) % WMMA_K_ENTRY:
        return None
    # NT also requires (1) at least one operand row stride aligned to 256 bytes and (2) no loss
    # of workgroups per CU; neither applies to NN.
    require_wg = not b_lds_transpose
    if require_wg:
        a_ld, b_ld = a_ld or K, b_ld or K
        if max(stride_bytes_alignment(a_ld), stride_bytes_alignment(b_ld)) < _C_STRIDE_TARGET_BYTES:
            return None
    base_wg = _wg_per_cu(cfg, b_lds_transpose)
    for nb in (cfg[5], 2):
        cand = (cfg[0], cfg[1], _RAGGED_K_TILE, cfg[3], cfg[4], nb)
        arena = _lds_arena_bytes(cand, b_lds_transpose)
        if arena > _GFX1250_LDS_BYTES:
            continue
        if require_wg and _GFX1250_LDS_BYTES // arena < base_wg:
            continue
        if K // _RAGGED_K_TILE < nb - 1:
            continue
        return cand
    return None


def _k_depth_reason(K: int, tile_k: int, num_buffers: int) -> str | None:
    full = K // tile_k
    if full < num_buffers - 1:
        return (
            f"K={K} gives only {full} full tile_k={tile_k} tiles, and a {num_buffers}-buffer "
            f"pipeline needs at least {num_buffers - 1} of them: the prologue issues that "
            f"many k-tiles before the steady loop starts, and a backed-off tail tile is "
            f"prefetched from the last steady iteration"
        )
    return None


def _clamp_num_buffers(cfg, K: int):
    nb_max = K // cfg[2] + 1
    if cfg[5] <= nb_max:
        return cfg
    return (*cfg[:5], max(_MIN_NUM_BUFFERS, nb_max))


def _nt_unsupported_reason(K: int, cfg, allow_ragged_k: bool = True) -> str | None:
    tile_k, num_buffers = cfg[2], cfg[5]
    k_tail = K % tile_k
    if k_tail and not allow_ragged_k:
        return (
            f"K={K} must be a multiple of tile_k={tile_k}. A backed-off tail tile can "
            f"handle the remainder -- pass allow_ragged_k=1 to use it. It needs "
            f"K % {WMMA_K_ENTRY} == 0 so the tail lands on a whole number of WMMA sub-steps."
        )
    if k_tail % WMMA_K_ENTRY:
        return (
            f"K={K} leaves a tail of {k_tail} against tile_k={tile_k}, which is not a "
            f"multiple of {WMMA_K_ENTRY}; the tail must be a whole number of sub-steps."
        )
    return _k_depth_reason(K, tile_k, num_buffers)


def _pick_config(
    N: int,
    K: int,
    avg_m: int,
    n_groups: int = 0,
    allow_ragged_k: bool = True,
    b_lds_transpose: int = 0,
    a_ld: int = 0,
    b_ld: int = 0,
):
    """(tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers) for the NT/NN path.

    Two constraints a new entry has to respect: the warp grid stays 2x2 and square --
    4x4 spills at 256x256 and a two-wave grid runs into the 1024-VGPR-per-lane cap --
    and ``tile_k = 128`` forces ``num_buffers = 2``, because three 128-deep stages of a
    256x256 tile do not fit in the LDS budget.
    """
    cfg = _pick_config_shape(N, K, avg_m, n_groups, b_lds_transpose)
    if allow_ragged_k:
        wide = _wide_over_narrow_192(cfg, N, K, b_lds_transpose, a_ld, b_ld)
        if wide is not None:
            cfg = wide
        else:
            cfg = _ragged_k_upgrade(cfg, K, b_lds_transpose, a_ld, b_ld) or cfg
    return _clamp_num_buffers(cfg, K)


_N_QUANT_WASTE_MAX = 0.05


def _wide_over_narrow_192(cfg, N: int, K: int, b_lds_transpose: int, a_ld: int = 0, b_ld: int = 0):
    if b_lds_transpose or cfg != (128, 192, 64, 2, 2, 3):
        return None
    if -(-N // 256) * 256 > N * (1.0 + _N_QUANT_WASTE_MAX):
        return None
    return _ragged_k_upgrade((256, 256, 64, 2, 2, 3), K, b_lds_transpose, a_ld, b_ld)


_FWD_WIDE_N_KEYS = frozenset({(4096, 7168), (7168, 2048)})

_TILE_ORDER_NT = {(4096, 7168, 2048): (8, 8, 32), (7168, 2048, 2048): (8, 8, 32)}
_TILE_ORDER_NN = {(7168, 4096, 2048): (8, 8, 32), (2048, 7168, 2048): (8, 8, 32)}

_FWD_TDM_DEAL_KEYS = frozenset({(4096, 7168)})


# ---------------------------------------------------------------------------------------------
# DeepSeek-V3 (G = 32) routed-expert GEMM: serve avg_m 1024 and 4096 as well as the original 2048.
# ---------------------------------------------------------------------------------------------
# fc1 = gate+up (N, K) = (4096, 7168); fc2 = down (7168, 2048); dgrad is NN on (7168, 4096) /
# (2048, 7168); wgrad is variable-K over (OUT_M, OUT_N) = (4096, 7168) / (7168, 2048).  The
# avg_m = 2048 sets above reach 85-92 % WMMA busy per operator on gfx1250.  Every knob in them --
# the persistent-cluster stack, the tile, the k-loop schedule, the TDM dealing and the cluster
# geometry -- is a function
# of the TILE and the per-call (N, mc) geometry, never of avg_m: at G = 32 the per-expert row
# count only sets how many whole 256-row tiles the persistent grid walks, and every gate the stack
# must pass (`_head_pipe_ok`, `_nt_stack_cluster_ok`, `_vk_stack_cluster_ok`) is computed from the
# tile and mc alone, so it gives the same answer at every avg_m here.  The one exception is the
# super-block size GROUP_M in `_TILE_ORDER_NT/NN`: one super-block is one expert =
# rows-per-expert / 256 m-tiles, i.e. 4 at 1024 and 16 at 4096 (8 at 2048, unchanged).  So each
# avg_m = 2048 DeepSeek-V3 key is mirrored value-for-value at 1024 and 4096, GROUP_M alone
# following avg_m.  The mirror ADDS keys only (2048 is left byte-for-byte unchanged) and is guarded
# to the DeepSeek-V3 (N, K) pairs, so MiniMax / Kimi / Muse and every other shape are untouched;
# the output stays bit-identical to the default path.
_DSV3_NK = frozenset({(4096, 7168), (7168, 2048), (7168, 4096), (2048, 7168)})
_DSV3_MORE_AVG_M = (1024, 4096)
# The tuned tiers a DeepSeek-V3 launch may key its config/knobs on; a nearby avg_m snaps to the
# closest of these (see `_dsv3_key_avg_m`). 2048 is the original tuned point, 1024 and 4096 the mirror.
_DSV3_TUNED_AVG_M = (1024, 2048, 4096)


def _dsv3_is_seed(n: int, k: int, m: int) -> bool:
    """Whether ``(n, k, m)`` is a DeepSeek-V3 avg_m = 2048 key to mirror onto 1024 and 4096."""
    return m == 2048 and (n, k) in _DSV3_NK


def _dsv3_mirror_set(keys: frozenset) -> frozenset:
    return keys | frozenset(
        (n, k, am) for (n, k, m) in keys if _dsv3_is_seed(n, k, m) for am in _DSV3_MORE_AVG_M
    )


def _dsv3_mirror_map(table: dict) -> None:
    for (n, k, m), v in list(table.items()):
        if _dsv3_is_seed(n, k, m):
            for am in _DSV3_MORE_AVG_M:
                table.setdefault((n, k, am), v)


def _dsv3_key_avg_m(a: int, b: int, avg_m: int) -> int:
    """The avg_m a DeepSeek-V3 (N, K) / (OUT_M, OUT_N) launch keys its config and knob lookups on:
    ``avg_m`` snapped to the nearest tuned tier (1024 / 2048 / 4096), so a row count between or near the
    tuned points borrows that point's set instead of the untuned default. Returns ``avg_m`` unchanged off
    the DeepSeek-V3 pairs, on an exact tier, or out of reach (< ~256 or > ~16384 rows). Shares the
    `_nearest_avg_m` helper (log-ratio distance, tie -> smaller, reach `_AVG_M_REACH` = 4) with
    `_kwargs_key`, so one rule serves both. Only the config / knob SELECTION reads this; the grid, the
    m-tile map and the reduction length stay on the real row count, so every address, extent and
    accumulation order is exactly what the real avg_m would give -- the nearest tier only changes which
    measured schedule is borrowed."""
    if (a, b) not in _DSV3_NK:
        return avg_m
    near = _nearest_avg_m(avg_m, _DSV3_TUNED_AVG_M)
    return near if near is not None else avg_m


_VK_DEEP_RING_KEYS = _dsv3_mirror_set(_VK_DEEP_RING_KEYS)
_TDM_NN_KEYS = _dsv3_mirror_set(_TDM_NN_KEYS)
_TDM_ASSIGN_NN_KEYS = _dsv3_mirror_set(_TDM_ASSIGN_NN_KEYS)
for _kind in _ISSUE_FIRST_KEYS:
    _ISSUE_FIRST_KEYS[_kind] = _dsv3_mirror_set(_ISSUE_FIRST_KEYS[_kind])
for _kind in _WMMA_B2B_KEYS:
    _WMMA_B2B_KEYS[_kind] = _dsv3_mirror_set(_WMMA_B2B_KEYS[_kind])
for _kind in _EPI_CHUNK_KEYS:
    _dsv3_mirror_map(_EPI_CHUNK_KEYS[_kind])
for _kind in _STACK_EPI_CHUNK:
    _dsv3_mirror_map(_STACK_EPI_CHUNK[_kind])
for _kind in _LDS_COSCHED_KEYS:
    _dsv3_mirror_map(_LDS_COSCHED_KEYS[_kind])
for _kind in _STACK_LDS_COSCHED:
    _dsv3_mirror_map(_STACK_LDS_COSCHED[_kind])
for _kind in _STACK_KEYS:
    for (_n, _k, _m), _set in list(_STACK_KEYS[_kind].items()):
        if _dsv3_is_seed(_n, _k, _m):
            for _am in _DSV3_MORE_AVG_M:
                _STACK_KEYS[_kind].setdefault((_n, _k, _am), dict(_set))
# GROUP_M is the super-block (consecutive m-tiles sharing an XCD band) and is tuned together with
# xcd_band = 32 at GROUP_M = 8. At and above avg_m 2048 one super-block is one expert (avg_m // 256
# m-tiles): 8 at 2048, 16 at 4096. Below 2048, keeping GROUP_M = 8 rather than the one-expert
# avg_m // 256 = 4 preserves that band pairing and measured ~+0.6 pp (fwd_fc2 / dgrad_fc1) to
# +3.1 pp (dgrad_fc2) WMMA busy at avg_m 1024 (ATT, 2 SIMD). So GROUP_M = max(avg_m, 2048) // 256.
for _order in (_TILE_ORDER_NT, _TILE_ORDER_NN):
    for (_n, _k, _m), (_gm, _xcd, _band) in list(_order.items()):
        if _dsv3_is_seed(_n, _k, _m):
            for _am in _DSV3_MORE_AVG_M:
                _order.setdefault((_n, _k, _am), (max(_am, 2048) // 256, _xcd, _band))


def _pick_config_shape(N: int, K: int, avg_m: int, n_groups: int = 0, b_lds_transpose: int = 0):
    # Exact key only. 448 divides this N, so both dispatch rounds are full and the ragged-N
    # read-back path is never taken. On an N it does not divide, the NT read path would address
    # past the allocation, and on NN `pad_interval = tile_n * 2` would be unencodable. Served from
    # nearby, the 128-row tiles here and in `_pick_config_nn` measured -13% to -20% at 160 rows.
    if not b_lds_transpose:
        if (N, K, avg_m) == (7168, 2048, 128):
            return (128, 448, 64, 2, 2, 3)
    if avg_m <= 64:
        return (64, 128, 64, 2, 2, 3)
    if avg_m <= 128 or (n_groups and n_groups * ((avg_m + 255) // 256) <= 8):
        nb_narrow = 3 if b_lds_transpose else 4
        if K % 128 == 0:
            if avg_m <= 128:
                # Scope is `avg_m <= 128` only, never the fitted `n_groups` half.
                if N % 512 == 0 and K % 64 == 0 and N >= 4096:
                    return (128, 512, 64, 2, 2, 3)
                return (128, 256, 128, 2, 2, 3)
            return (128, 128, 128, 2, 2, 2)
        return (128, 128, 64, 2, 2, nb_narrow)
    if K % 128 == 0:
        # Output is bit-identical: N is ragged against 320 on both keys and the last block is
        # clamped by B's dim-0 extent on the load and C's dim-1 extent on the store. NT ONLY --
        # the transposed B stage of NN needs a power-of-two `pad_interval` (`tile_n * 2`), which
        # 320 is not.
        if not b_lds_transpose and avg_m in (1024, 2048, 4096) and (N, K) in _FWD_WIDE_N_KEYS:
            return (256, 320, 128, 2, 2, 2)
        return (256, 256, 128, 2, 2, 2)
    if avg_m >= 1536 and N % 192 == 0:
        return (128, 192, 64, 2, 2, 3)
    return (256, 256, 64, 2, 2, 3)


def _head_pipe_ok(head_pipe, cfg, lds_cosched, split_bar, split_bar_depth, k_tail, half_n_skip) -> bool:
    # Performance-only knob: where the resolved schedule cannot carry it (e.g. off the exact keys,
    # where lds_cosched stays 0), it is dropped rather than raised, like the keyed knobs.
    tile_m, tile_n, _tile_k, m_warp, n_warp, num_buffers = cfg
    wm, wn = tile_m // m_warp // 16, tile_n // n_warp // 16
    return bool(
        head_pipe
        and lds_cosched >= 2
        and split_bar == 1
        and split_bar_depth == 1
        and num_buffers == 2
        and not k_tail
        and not half_n_skip
        and _head_pipe_fits(head_pipe, wm, wn)
    )


def grouped_gemm_bf16_nt_supported(N: int, K: int, avg_m: int = 0, n_groups: int = 0) -> bool:
    """Whether ``grouped_gemm_bf16_nt_flydsl_kernel`` can serve this shape."""
    cfg = _pick_config(N, K, max(1, avg_m), n_groups)
    return _nt_unsupported_reason(K, cfg) is None


def _grouped_gemm_bf16_nt_flydsl_kernel_entry(
    a: torch.Tensor,
    b: torch.Tensor | Sequence[torch.Tensor],
    group_offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    BLOCK_M: int = 0,
    BLOCK_N: int = 0,
    BLOCK_K: int = 0,
    m_warp: int = 0,
    n_warp: int = 0,
    num_buffers: int = 0,
    GROUP_M: int = 16,
    # XCD band-cyclic remap, off by default; correctness does not depend on the value.
    num_xcd: int = 1,
    xcd_band: int = 32,
    tdm_balance: int = 0,
    wmma_b2b: int = 0,
    epi_fence: int = 2,
    # Off: B is fetched by TDM with n_valid as the dim-0 extent, so the dead columns were never
    # fetched.  -1 = auto (only shapes with a wave-wide dead span).
    half_n_skip: int = 0,
    inkernel_scan: int = 0,
    m_tiles: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    cap_cu: int = 0,
    frag_ring: int = 2,
    # Opt-in, never defaulted, and REFUSED on this entry point unless
    # `i_am_running_an_experiment`: supported only on the native NN path.
    sched_style: int = 0,
    lock_simd: int = 0,
    split_bar: int = -1,
    split_bar_depth: int = 1,
    i_am_running_an_experiment: bool = False,
    i_have_read_the_hold: bool = False,
    # The pad columns are never read, so this needs no zero fill and cannot change the answer;
    # `padded_ldc(N)` gives the value.
    out_ldc: int = 0,
    # Ragged K tail: -1 = only where the picker raises tile_k at no occupancy cost (an explicit
    # BLOCK_K that leaves a tail raises); 0 = never; 1 = always, including an explicit BLOCK_K.
    allow_ragged_k: int = -1,
    k_tail_peel: int = 1,
    tdm_load_cache: int = 0,
    tdm_store_cache: int = 0,
    wave_grid: int = -1,
    seg_split: int = 0,
    # A dead tile never stores, so the output is identical in all three.
    dead_tile_skip: int = 2,
    # Must stay 0: enabling it intermittently triggers a no-retry vector-read page fault.
    dead_tile_exit: int = 0,
    tdm_assign: int = 0,
    issue_first: int = -1,
    epi_chunk: int = -1,
    # -1 = auto (`_LDS_COSCHED_KEYS`); see the launcher's `lds_cosched`.
    lds_cosched: int = -1,
    # Persistent workgroups with a cross-tile prefetch; see the launcher's `persist`. -1 = auto
    # (`_STACK_KEYS`), 0 = off, like every knob of the group below: setting one of them by hand
    # turns the lookup off for all of them.
    persist: int = -1,
    ntp_flags: int = -1,
    # Workgroup cluster + TDM multicast; see the launcher's `mc_m`.
    mc_m: int = -1,
    mc_n: int = -1,
    mc_early: int = -1,
    mc_tile_sync: int = -1,
    # Cross-k-tile read of sub-step 0; see the launcher's `head_pipe` and `hp_opaque`.
    head_pipe: int = -1,
    hp_opaque: int = -1,
    hp_epi: int = -1,
    # Branch-free m-tile decode; see the launcher's `vec_dec`.
    vec_dec: int = -1,
    # Store / k-tile 0 overlap at the persistent tile seam; see the launcher's `nt_ovl`.
    nt_ovl: int = -1,
    # Per-tile decode table; see the launcher's `tt_dec`.
    tt_dec: int = -1,
    # Persistent tile seam; see the launcher's `nt_seam`. Not a `_STACK_KEYS` member: 0 = off.
    nt_seam: int = 0,
    # Branch-free k-tile issue; see the launcher's `nt_deal`. 0 = off.
    nt_deal: int = 0,
    # C staging in the k-tile 1 job regions; see the launcher's `nt_c1`. 0 = off.
    nt_c1: int = 0,
    # Multi-slot ballot m-tile decode for any expert count; see the launcher's `mv_dec`. 0 = off.
    mv_dec: int = 0,
    # Half-height wave grid on tiles of at most tile_m / 2 rows; see the launcher's `nt_half`. 0 = off.
    nt_half: int = 0,
) -> torch.Tensor:
    """Grouped NT forward: ``out[rows] = a[rows] @ b[g].T`` for the expert owning each run. ``b`` may
    be a sequence of up to ``MAX_SEGMENTS`` weight segments (see ``_segments``)."""
    b, G, seg_args, n_segs = _segments(b, "grouped_gemm_bf16_nt_flydsl_kernel", "weight")
    assert a.dim() == 2 and b.dim() == 3, f"a must be 2-D and b 3-D, got {a.dim()}/{b.dim()}"
    assert a.dtype == b.dtype and a.dtype in _F16, f"16-bit float operands only, got {a.dtype}/{b.dtype}"
    TOTAL_M, K = a.shape
    _, N, Kb = b.shape
    a_ld, b_ld = _resolve_padded_operands(
        a, b, K, N, G, i_am_running_an_experiment, "grouped_gemm_bf16_nt_flydsl_kernel"
    )
    assert Kb == K, f"b K={Kb} != a K={K}"
    assert group_offs.numel() == G + 1, f"group_offs len {group_offs.numel()} != G+1 {G + 1}"
    _require_gfx1250(a.device)
    _reject_cap_cu(cap_cu)

    # Nearest tuned tier for DeepSeek-V3 (config/knob selection only; the grid and m-tile map below
    # use the real TOTAL_M, so the result is unchanged). avg_m is unchanged for every other shape.
    avg_m = _dsv3_key_avg_m(N, K, max(1, TOTAL_M // max(G, 1)))
    cfg = _pick_config(N, K, avg_m, G, allow_ragged_k=allow_ragged_k != 0, a_ld=a_ld, b_ld=b_ld)
    _keyed = not (BLOCK_M or BLOCK_N)
    if (GROUP_M, num_xcd, xcd_band) == (16, 1, 32):
        GROUP_M, num_xcd, xcd_band = _TILE_ORDER_NT.get((N, K, avg_m), (GROUP_M, num_xcd, xcd_band))
    if (
        _keyed
        and tdm_balance == 0
        and tdm_assign == 0
        and (N, K) in _FWD_TDM_DEAL_KEYS
        and avg_m in (1024, 2048, 4096)
    ):
        tdm_balance, tdm_assign = 1, 1
    if issue_first < 0:
        issue_first = _pick_issue_first("nt", N, K, avg_m) if _keyed else 0
    tile_m = BLOCK_M or cfg[0]
    tile_n = BLOCK_N or cfg[1]
    tile_k = BLOCK_K or cfg[2]
    m_warp = m_warp or cfg[3]
    n_warp = n_warp or cfg[4]
    num_buffers = num_buffers or cfg[5]
    _tile = (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers)
    if lds_cosched < 0:
        lds_cosched = (
            _pick_nt_lds_cosched("nt", N, K, avg_m, _tile, frag_ring, sched_style, issue_first)
            if _keyed
            else 0
        )
    k_tail = K % tile_k
    ragged_ok = allow_ragged_k == 1 or (allow_ragged_k < 0 and not BLOCK_K)
    why = _nt_unsupported_reason(
        K, (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers), allow_ragged_k=ragged_ok
    )
    if why is not None:
        raise AssertionError(f"grouped_gemm_bf16_nt_flydsl_kernel: {why}")
    if half_n_skip < 0:
        tail = N % tile_n
        half_n_skip = 1 if (tail and tail <= tile_n - tile_n // n_warp) else 0
    if split_bar < 0:
        split_bar = _auto_split_bar((tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers), 0)
    _check_sched_style(
        sched_style,
        split_bar,
        0,
        i_am_running_an_experiment,
        i_have_read_the_hold,
        "grouped_gemm_bf16_nt_flydsl_kernel",
    )
    if split_bar_depth not in (1, 2):
        # The body caps at min(K_WS, frag_ring), so with the shipped ring nothing above 2 can do
        # more -- and silently clamping a cache-keyed knob would let two keys serve one
        # artifact.
        raise ValueError(
            f"split_bar_depth must be 1 or 2, got {split_bar_depth}. It is a no-op "
            f"unless split_bar resolves on (one workgroup per CU)."
        )

    # `persist` forbids the knobs below, and a cluster of more than a pair needs the span decode.
    _passed = (
        persist,
        ntp_flags,
        mc_m,
        mc_n,
        mc_early,
        mc_tile_sync,
        head_pipe,
        hp_opaque,
        hp_epi,
        vec_dec,
        nt_ovl,
        tt_dec,
    )
    (
        _stack,
        (
            persist,
            ntp_flags,
            mc_m,
            mc_n,
            mc_early,
            mc_tile_sync,
            head_pipe,
            hp_opaque,
            hp_epi,
            vec_dec,
            nt_ovl,
            tt_dec,
        ),
    ) = _pick_nt_stack(
        "nt",
        N,
        K,
        avg_m,
        _passed,
        _tile,
        _keyed and not (seg_split or inkernel_scan or dead_tile_exit or half_n_skip) and epi_fence >= 2,
        GROUP_M,
        num_xcd,
        xcd_band,
        lds_cosched,
        split_bar,
        split_bar_depth,
        k_tail,
        half_n_skip,
    )
    # Resolved only here: the store granularity is a member of the group above, and nothing
    # between the entry and this point reads it, so it can wait for the gates to have their say.
    if epi_chunk < 0:
        epi_chunk = _pick_epi_chunk("nt", N, K, avg_m, _stack is not None) if _keyed else 1

    if not _head_pipe_ok(
        head_pipe,
        (tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers),
        lds_cosched,
        split_bar,
        split_bar_depth,
        k_tail,
        half_n_skip,
    ):
        head_pipe = hp_opaque = hp_epi = 0
    if G > 32 or inkernel_scan:
        vec_dec = 0
    out, _ldc = _resolve_out_ldc(
        out, TOTAL_M, N, out_ldc, a.device, out_dtype, "grouped_gemm_bf16_nt_flydsl_kernel"
    )
    if out is None:
        out = torch.empty(TOTAL_M, N, device=a.device, dtype=out_dtype)
    m_upper = m_tile_upper_bound(TOTAL_M, tile_m, G)
    # A cluster spans whole M tiles; the padding tiles decode as dead (m_rows = 0).
    m_upper += -m_upper % mc_m
    if wave_grid < 0:
        wave_grid = 0
    if inkernel_scan:
        tt_dec = 0
    if m_tiles is not None:
        check_prebuilt(m_tiles, group_offs, tile_m, G, G + 1 if inkernel_scan else 2 * G + 1, "m_tiles")
        if tt_dec:
            m_tiles = _m_tile_tt_for(m_tiles, group_offs, tile_m, m_upper)
    elif inkernel_scan:
        m_tiles = build_m_tile_map_offs_only(group_offs, tile_m)
    else:
        m_tiles = _m_tile_tables(group_offs, tile_m, m_upper if tt_dec else 0)

    # Positional, in `_launch_grouped_gemm_bf16_nt` order; a trailing comment names the parameter
    # wherever the expression does not.
    _nt_launch(
        (
            _as_ptr(out),
            _as_ptr(a),
            _as_ptr(b),
            _as_ptr(m_tiles),
            torch.cuda.current_stream(),
            K,
            N,
            a_ld,
            b_ld,
            out_ldc or N,  # K, i32_n, i32_lda, i32_ldb, i32_ldc
        )
        + seg_args
        + (
            m_upper,
            G,
            (N + tile_n - 1) // tile_n,
            N * b_ld,  # M_TILES, N_GROUPS, N_BLOCKS_N, B_GRP_ELEMS
            tile_m,
            tile_n,
            tile_k,
            m_warp,
            n_warp,
            num_buffers,
            n_segs,
            1 if a.dtype == torch.float16 else 0,  # is_f16
            GROUP_M,
            num_xcd,
            xcd_band,
            tdm_balance,
            wmma_b2b,
            epi_fence,
            inkernel_scan,
            half_n_skip,
            0,
            0,
            0,  # b_lds_transpose, b_pad, b_imm_walk -- NT reads B in its native layout
            k_tail,
            k_tail_peel,
            frag_ring,
            sched_style,
            lock_simd,
            split_bar,
            split_bar_depth,
            tdm_load_cache,
            tdm_store_cache,
            wave_grid,
            seg_split,
            dead_tile_skip,
            dead_tile_exit,
            tdm_assign,
            issue_first,
            epi_chunk,
            0,  # tdm_nn (NN-only dealing)
            lds_cosched,
            persist,
            ntp_flags,
        )
        + _nt_tail(
            mc_m,
            mc_n,
            mc_early,
            mc_tile_sync,
            head_pipe,
            hp_opaque,
            hp_epi,
            vec_dec,
            nt_ovl,
            tt_dec,
            nt_seam,
            nt_deal,
            nt_c1,
            mv_dec,
            nt_half,
        )
    )
    return out[:, :N] if out_ldc else out


# NN orientation hazards (both also handled in the variable-K kernel):
# * a TDM extent is measured from the copy's `imm_offset`, not the descriptor base, so B's
#   descriptor is rebuilt per k-tile with the row offset folded into the base;
# * a dim-1 extent bounds a load's data but not its address, and N is B's dim 1 here, so the
#   read window backs off to [N - tile_n, N) and the fragments shift by `n_back`.


def make_nn_weight_nt(b: torch.Tensor) -> torch.Tensor:
    """``b[G, K, N]`` -> the NT-layout copy ``[G, N, K]`` that the gfx1250 NN path needs."""
    assert b.dim() == 3, f"expected [G,K,N], got {tuple(b.shape)}"
    return b.transpose(1, 2).contiguous()


_NN_TRANSPOSE_WARNED = False
_NN_FALLBACK_WARNED: set = set()


@functools.lru_cache(maxsize=64)
def _pick_config_nn(N: int, K: int, avg_m: int, n_groups: int = 0, allow_ragged_k: bool = True):
    if allow_ragged_k:
        # Exact keys only, like the 128-row NT tile in `_pick_config_shape`.
        if (N, K, avg_m) == (7168, 4096, 128):
            return _clamp_num_buffers((128, 512, 64, 2, 2, 3), K)
        if (N, K, avg_m) == (2048, 7168, 128):
            return _clamp_num_buffers((128, 256, 64, 2, 2, 4), K)

    cfg = _pick_config(N, K, avg_m, n_groups, allow_ragged_k=False, b_lds_transpose=1)
    cfg = _pick_config_nn_shape(cfg, K, avg_m)
    if allow_ragged_k:
        cfg = _ragged_k_upgrade(cfg, K, 1) or cfg
    # Re-clamped here rather than relying on `_pick_config`'s own: both adjustments above can
    # raise tile_k, and a larger tile_k means fewer k-tiles to fill the ring from.
    return _clamp_num_buffers(cfg, K)


def _pick_config_nn_shape(cfg, K: int, avg_m: int):
    tile_n = cfg[1]
    if tile_n & (tile_n - 1):
        return (256, 256, 64, 2, 2, 3) if K % 128 else (256, 256, 128, 2, 2, 2)
    if tile_n == 128 and cfg[2] == 64 and avg_m > 128:
        return (cfg[0], 256, 64, cfg[3], cfg[4], cfg[5])
    return cfg


def nn_native_unsupported_reason(
    N: int, K: int, tile_n: int, tile_k: int, num_buffers: int = _MIN_NUM_BUFFERS, allow_ragged_k: bool = True
) -> str | None:
    """``None`` if the native NN pipeline can run this shape, else why it cannot."""
    if K % tile_k and not allow_ragged_k:
        return (
            f"reduction K={K} is not a multiple of tile_k={tile_k} (a backed-off tail "
            f"tile can serve it -- pass allow_ragged_k=True)"
        )
    if (K % tile_k) % 32:
        return (
            f"reduction K={K} leaves a tail of {K % tile_k} against tile_k={tile_k}, "
            f"which is not a whole number of 32-deep sub-steps"
        )
    depth = _k_depth_reason(K, tile_k, num_buffers)
    if depth is not None:
        return f"reduction {depth}"
    if tile_n & (tile_n - 1):
        # The B stage's row width tile_n*EB is the TDM atom's pad_interval, which the hardware
        # requires to be a power of two.
        return f"tile_n={tile_n} is not a power of two, so the TDM pad_interval tile_n*2 is illegal"
    if N % 8:
        # `ds_load_tr16_b128` requires 16-byte-aligned addresses and silently degrades to a
        # plain non-transposing 128-bit load when they are not, which would be a
        # wrong-but-plausible answer rather than a fault.
        return (
            f"N={N} is not a multiple of 8, so a transpose-read column base would be "
            f"misaligned and the instruction would silently stop transposing"
        )
    if N < tile_n:
        return f"N={N} < tile_n={tile_n}: no whole tile to back the ragged read window off into"
    return None


def grouped_gemm_bf16_nn_supported(N: int, K: int, avg_m: int = 0, n_groups: int = 0) -> bool:
    """Whether ``grouped_gemm_bf16_nn_flydsl_kernel`` runs this shape *natively*."""
    cfg = _pick_config_nn(N, K, max(1, avg_m), n_groups)
    return nn_native_unsupported_reason(N, K, cfg[1], cfg[2], cfg[5]) is None


def _nn_native_launch(
    a,
    b,
    group_offs,
    out,
    cfg,
    GROUP_M,
    num_xcd,
    xcd_band,
    wmma_b2b,
    epi_fence,
    m_tiles,
    b_pad=0,
    b_imm_walk=0,
    frag_ring=2,
    sched_style=0,
    lock_simd=0,
    split_bar=-1,
    out_ldc=0,
    k_tail_peel=1,
    i_have_read_the_hold=False,
    tdm_load_cache=0,
    tdm_store_cache=0,
    wave_grid=-1,
    dead_tile_skip=0,
    issue_first=0,
    epi_chunk=1,
    tdm_nn=0,
    tdm_assign=0,
    lds_cosched=0,
    persist=0,
    inkernel_scan=0,
    ntp_flags=0,
    mc_m=1,
    mc_n=1,
    mc_early=1,
    mc_tile_sync=0,
    head_pipe=0,
    hp_opaque=0,
    hp_epi=0,
    vec_dec=0,
    nt_ovl=0,
    tt_dec=0,
    nt_seam=0,
    nt_deal=0,
    nt_c1=0,
    mv_dec=0,
    nt_half=0,
    G=None,
    seg_args=(0, 0, 0, 0, 0, 0),
    n_segs=1,
):
    tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers = cfg
    if wave_grid < 0:
        wave_grid = 1 if num_buffers >= 3 else 0
    if split_bar < 0:
        split_bar = _auto_split_bar(cfg, 1)
    _check_sched_style(
        sched_style, split_bar, 1, False, i_have_read_the_hold, "grouped_gemm_bf16_nn_flydsl_kernel"
    )
    TOTAL_M = a.shape[0]
    _, Kred, Nout = b.shape
    G = b.shape[0] if G is None else G
    _depth = _k_depth_reason(Kred, tile_k, num_buffers)
    assert _depth is None, f"grouped_gemm_bf16_nn_flydsl_kernel: {_depth}"
    if not _head_pipe_ok(head_pipe, cfg, lds_cosched, split_bar, 1, Kred % tile_k, 0):
        head_pipe = hp_opaque = hp_epi = 0
    if G > 32 or inkernel_scan:
        vec_dec = 0
    m_upper = m_tile_upper_bound(TOTAL_M, tile_m, G)
    m_upper += -m_upper % mc_m
    if inkernel_scan:
        tt_dec = 0
    if m_tiles is None:
        m_tiles = (
            build_m_tile_map_offs_only(group_offs, tile_m)
            if inkernel_scan
            else _m_tile_tables(group_offs, tile_m, m_upper if tt_dec else 0)
        )
    else:
        check_prebuilt(m_tiles, group_offs, tile_m, G, G + 1 if inkernel_scan else 2 * G + 1, "m_tiles")
        if tt_dec:
            m_tiles = _m_tile_tt_for(m_tiles, group_offs, tile_m, m_upper)
    # Positional, in `_launch_grouped_gemm_bf16_nt` order; a trailing comment names the parameter
    # wherever the expression does not. The native NN path pins the knobs it does not support.
    _nt_launch(
        (
            _as_ptr(out),
            _as_ptr(a),
            _as_ptr(b),
            _as_ptr(m_tiles),
            torch.cuda.current_stream(),
            Kred,
            Nout,
            Kred,
            Nout,
            out_ldc or Nout,  # K, i32_n, i32_lda, i32_ldb, i32_ldc
        )
        + seg_args
        + (
            m_upper,
            G,
            (Nout + tile_n - 1) // tile_n,
            Kred * Nout,  # M_TILES, N_GROUPS, N_BLOCKS_N, B_GRP_ELEMS
            tile_m,
            tile_n,
            tile_k,
            m_warp,
            n_warp,
            num_buffers,
            n_segs,
            1 if a.dtype == torch.float16 else 0,  # is_f16
            GROUP_M,
            num_xcd,
            xcd_band,
            0,  # tdm_balance (NT-only dealing; NN deals through tdm_nn)
            wmma_b2b,
            epi_fence,
            inkernel_scan,
            0,
            1,
            b_pad,
            b_imm_walk,  # half_n_skip, b_lds_transpose, b_pad, b_imm_walk
            Kred % cfg[2],
            k_tail_peel,
            frag_ring,
            sched_style,
            lock_simd,
            split_bar,  # k_tail, ...
            1,  # split_bar_depth
            tdm_load_cache,
            tdm_store_cache,
            wave_grid,
            0,
            dead_tile_skip,
            0,  # seg_split, dead_tile_skip, dead_tile_exit
            tdm_assign,
            issue_first,
            epi_chunk,
            tdm_nn,
            lds_cosched,
            persist,
            ntp_flags,
        )
        + _nt_tail(
            mc_m,
            mc_n,
            mc_early,
            mc_tile_sync,
            head_pipe,
            hp_opaque,
            hp_epi,
            vec_dec,
            nt_ovl,
            tt_dec,
            nt_seam,
            nt_deal,
            nt_c1,
            mv_dec,
            nt_half,
        )
    )
    return out


def _grouped_gemm_bf16_nn_flydsl_kernel_entry(
    a: torch.Tensor,
    b: torch.Tensor | Sequence[torch.Tensor],
    group_offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    BLOCK_M: int = 0,
    BLOCK_N: int = 0,
    GROUP_M: int = 0,
    num_xcd: int = 1,
    xcd_band: int = 32,
    cap_cu: int = 0,
    b_nt: torch.Tensor | None = None,
    BLOCK_K: int = 0,
    m_warp: int = 0,
    n_warp: int = 0,
    num_buffers: int = 0,
    wmma_b2b: int = -1,
    epi_fence: int = 2,
    m_tiles: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    native: int = 1,
    b_pad: int = 0,
    b_imm_walk: int = 0,
    frag_ring: int = 2,
    sched_style: int = 0,
    lock_simd: int = 0,
    split_bar: int = -1,
    # The pad columns are never read, so this cannot change the answer.
    out_ldc: int = 0,
    # Same tri-state as on the NT entry: -1 = the picker may raise tile_k to 128 through a
    # backed-off tail tile where that costs no occupancy, 0 = never, 1 = always allow.
    allow_ragged_k: int = -1,
    k_tail_peel: int = 1,
    i_have_read_the_hold: bool = False,
    tdm_load_cache: int = 0,
    tdm_store_cache: int = 0,
    wave_grid: int = -1,
    dead_tile_skip: int = 2,
    issue_first: int = -1,
    epi_chunk: int = -1,
    tdm_nn: int = -1,
    tdm_assign: int = -1,
    # -1 = auto (`_LDS_COSCHED_KEYS`); see the launcher's `lds_cosched`.
    lds_cosched: int = -1,
    # Native NN path only; see the launcher's `persist`. -1 = auto (`_STACK_KEYS`), 0 = off, like
    # every knob of the group below: setting one of them by hand turns the lookup off for all.
    persist: int = -1,
    # Native NN path only: in-kernel m-tile decode from the offsets alone (see the NT entry).
    inkernel_scan: int = 0,
    ntp_flags: int = -1,
    # Native NN path only: workgroup cluster + TDM multicast; see the launcher's `mc_m`.
    mc_m: int = -1,
    mc_n: int = -1,
    mc_early: int = -1,
    mc_tile_sync: int = -1,
    # Native NN path only; see the launcher's `head_pipe` and `hp_opaque`.
    head_pipe: int = -1,
    hp_opaque: int = -1,
    hp_epi: int = -1,
    # Branch-free m-tile decode; see the launcher's `vec_dec`.
    vec_dec: int = -1,
    # Store / k-tile 0 overlap and per-tile decode table; see the launcher's `nt_ovl` and `tt_dec`.
    nt_ovl: int = -1,
    tt_dec: int = -1,
    # Native NN path only: persistent tile seam; see the launcher's `nt_seam`. 0 = off.
    nt_seam: int = 0,
    # Native NN path only: branch-free k-tile issue; see the launcher's `nt_deal`. 0 = off.
    nt_deal: int = 0,
    # Native NN path only: C staging in the k-tile 1 job regions; see the launcher's `nt_c1`. 0 = off.
    nt_c1: int = 0,
    # Native NN path only: multi-slot ballot m-tile decode; see the launcher's `mv_dec`. 0 = off.
    mv_dec: int = 0,
    # Native NN path only: half-height wave grid on short tiles; see the launcher's `nt_half`. 0 = off.
    nt_half: int = 0,
    **kw,
) -> torch.Tensor:
    """Grouped NN: ``out[rows] = a[rows] @ b[g]`` for the expert g owning each row run. ``b`` may be a
    sequence of up to ``MAX_SEGMENTS`` weight segments (see ``_segments``)."""
    global _NN_TRANSPOSE_WARNED
    segs = None if isinstance(b, torch.Tensor) else list(b)
    b, G, seg_args, n_segs = _segments(b, "grouped_gemm_bf16_nn_flydsl_kernel", "weight")
    assert a.dim() == 2 and b.dim() == 3, f"a must be [M,K] and b [G,K,N], got {a.dim()}/{b.dim()}"
    _, Kb, N = b.shape
    assert Kb == a.shape[1], f"b K={Kb} != a K={a.shape[1]}"

    if b_nt is None and native:
        assert a.dtype == b.dtype and a.dtype in _F16, f"16-bit float operands only, got {a.dtype}/{b.dtype}"
        assert a.is_contiguous() and b.is_contiguous(), "a and b must be contiguous"
        assert group_offs.numel() == G + 1, f"group_offs len {group_offs.numel()} != G+1 {G + 1}"
        _require_gfx1250(a.device)
        _reject_cap_cu(cap_cu)
        TOTAL_M = a.shape[0]
        # Nearest tuned tier for DeepSeek-V3 (config/knob selection only; the grid uses the real TOTAL_M).
        avg_m = _dsv3_key_avg_m(N, Kb, max(1, TOTAL_M // max(G, 1)))
        cfg = _pick_config_nn(N, Kb, avg_m, G, allow_ragged_k=allow_ragged_k != 0)
        cfg = (
            BLOCK_M or cfg[0],
            BLOCK_N or cfg[1],
            BLOCK_K or cfg[2],
            m_warp or cfg[3],
            n_warp or cfg[4],
            num_buffers or cfg[5],
        )
        ragged_ok = allow_ragged_k == 1 or (allow_ragged_k < 0 and not BLOCK_K)
        why = nn_native_unsupported_reason(N, Kb, cfg[1], cfg[2], cfg[5], allow_ragged_k=ragged_ok)
        if why is None:
            keyed = not (BLOCK_M or BLOCK_N)
            if (GROUP_M or 16, num_xcd, xcd_band) == (16, 1, 32):
                GROUP_M, num_xcd, xcd_band = _TILE_ORDER_NN.get((N, Kb, avg_m), (GROUP_M, num_xcd, xcd_band))
            if issue_first < 0:
                issue_first = _pick_issue_first("nn", N, Kb, avg_m) if keyed else 0
            if epi_chunk < 0:
                epi_chunk = _pick_epi_chunk("nn", N, Kb, avg_m) if keyed else 1
            if tdm_nn < 0:
                tdm_nn = _pick_tdm_nn(N, Kb, avg_m) if keyed else 0
            if tdm_assign < 0:
                tdm_assign = _pick_tdm_assign_nn(N, Kb, avg_m) if (keyed and tdm_nn) else 0
            if wmma_b2b < 0:
                wmma_b2b = _pick_wmma_b2b("nn", N, Kb, avg_m) if keyed else 0
            if lds_cosched < 0:
                lds_cosched = (
                    _pick_nt_lds_cosched("nn", N, Kb, avg_m, cfg, frag_ring, sched_style, issue_first)
                    if keyed
                    else 0
                )
            # The native path pins seg_split, half_n_skip, dead_tile_exit and split_bar_depth, so
            # `persist` only has `epi_fence` left to clash with; the span decode needs the map.
            _passed = (
                persist,
                ntp_flags,
                mc_m,
                mc_n,
                mc_early,
                mc_tile_sync,
                head_pipe,
                hp_opaque,
                hp_epi,
                vec_dec,
                nt_ovl,
                tt_dec,
            )
            (
                _stack,
                (
                    persist,
                    ntp_flags,
                    mc_m,
                    mc_n,
                    mc_early,
                    mc_tile_sync,
                    head_pipe,
                    hp_opaque,
                    hp_epi,
                    vec_dec,
                    nt_ovl,
                    tt_dec,
                ),
            ) = _pick_nt_stack(
                "nn",
                N,
                Kb,
                avg_m,
                _passed,
                cfg,
                keyed and not inkernel_scan and epi_fence >= 2,
                GROUP_M or 16,
                num_xcd,
                xcd_band,
                lds_cosched,
                split_bar if split_bar >= 0 else _auto_split_bar(cfg, 1),
                1,
                Kb % cfg[2],
                0,
            )
            out, _ = _resolve_out_ldc(
                out, TOTAL_M, N, out_ldc, a.device, out_dtype, "grouped_gemm_bf16_nn_flydsl_kernel"
            )
            if out is None:
                out = torch.empty(TOTAL_M, N, device=a.device, dtype=out_dtype)
            _nn_native_launch(
                a,
                b,
                group_offs,
                out,
                cfg,
                GROUP_M or 16,
                num_xcd,
                xcd_band,
                wmma_b2b,
                epi_fence,
                m_tiles,
                b_pad,
                b_imm_walk,
                frag_ring,
                sched_style,
                lock_simd,
                split_bar,
                out_ldc,
                k_tail_peel,
                i_have_read_the_hold,
                tdm_load_cache,
                tdm_store_cache,
                wave_grid,
                dead_tile_skip=dead_tile_skip,
                issue_first=issue_first,
                epi_chunk=epi_chunk,
                tdm_nn=tdm_nn,
                tdm_assign=tdm_assign,
                lds_cosched=lds_cosched,
                persist=persist,
                inkernel_scan=inkernel_scan,
                ntp_flags=ntp_flags,
                mc_m=mc_m,
                mc_n=mc_n,
                mc_early=mc_early,
                mc_tile_sync=mc_tile_sync,
                head_pipe=head_pipe,
                hp_opaque=hp_opaque,
                hp_epi=hp_epi,
                vec_dec=vec_dec,
                nt_ovl=nt_ovl,
                tt_dec=tt_dec,
                nt_seam=nt_seam,
                nt_deal=nt_deal,
                nt_c1=nt_c1,
                mv_dec=mv_dec,
                nt_half=nt_half,
                G=G,
                seg_args=seg_args,
                n_segs=n_segs,
            )
            return out[:, :N] if out_ldc else out
        if out_ldc:
            raise NotImplementedError(
                f"grouped_gemm_bf16_nn_flydsl_kernel: out_ldc={out_ldc} is only wired on "
                f"the native NN path, and this shape falls back to materialising a "
                f"transposed weight copy. Refusing rather than silently ignoring it."
            )
        if sched_style:
            raise NotImplementedError(
                f"grouped_gemm_bf16_nn_flydsl_kernel: sched_style=1 is supported on the "
                f"native NN path only, and this shape cannot run it ({why}), so the call "
                f"falls back to the NT pipeline with a materialised transpose -- which is "
                f"the geometry sched_style measures NEGATIVE on. Refusing rather than "
                f"running it there."
            )
        key = (N, Kb, cfg[1], cfg[2])
        if key not in _NN_FALLBACK_WARNED:
            _NN_FALLBACK_WARNED.add(key)
            warnings.warn(
                f"grouped_gemm_bf16_nn_flydsl_kernel: the native gfx1250 NN pipeline cannot run this "
                f"shape ({why}), so it fell back to materialising a transposed weight copy. Pass "
                f"b_nt=make_nn_weight_nt(b) to hoist that copy out of the call. (Warned once per shape.)",
                RuntimeWarning,
                stacklevel=2,
            )

    if b_nt is None:
        if not _NN_TRANSPOSE_WARNED:
            _NN_TRANSPOSE_WARNED = True
            warnings.warn(
                "grouped_gemm_bf16_nn_flydsl_kernel materialised make_nn_weight_nt(b) -- a "
                "parameter-sized copy that runs at ~1.07 TB/s on this part. This is no longer "
                "the default path; you get here only with native=0 or on a shape the native NN "
                "pipeline cannot run (a separate warning names which). (Warned once.)",
                RuntimeWarning,
                stacklevel=2,
            )
        b_nt = make_nn_weight_nt(b) if segs is None else [make_nn_weight_nt(s) for s in segs]
    else:
        if segs is not None:
            raise ValueError("grouped_gemm_bf16_nn_flydsl_kernel: b_nt is not taken with weight segments")
        assert b_nt.shape == (G, N, Kb), (
            f"b_nt must be make_nn_weight_nt(b) of shape {(G, N, Kb)}, got {tuple(b_nt.shape)}. "
            f"Passing b itself computes garbage of the right shape when N == K."
        )

    if GROUP_M == 0:
        GROUP_M = 16
    if wmma_b2b < 0:
        wmma_b2b = 0

    return grouped_gemm_bf16_nt_flydsl_kernel(
        a,
        b_nt,
        group_offs,
        out_dtype=out_dtype,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        m_warp=m_warp,
        n_warp=n_warp,
        num_buffers=num_buffers,
        GROUP_M=GROUP_M,
        num_xcd=num_xcd,
        xcd_band=xcd_band,
        wmma_b2b=wmma_b2b,
        epi_fence=epi_fence,
        m_tiles=m_tiles,
        out=out,
        cap_cu=cap_cu,
        frag_ring=frag_ring,
        sched_style=sched_style,
        lock_simd=lock_simd,
        split_bar=split_bar,
        allow_ragged_k=allow_ragged_k,
        k_tail_peel=k_tail_peel,
        i_have_read_the_hold=i_have_read_the_hold,
        tdm_load_cache=tdm_load_cache,
        tdm_store_cache=tdm_store_cache,
        wave_grid=wave_grid,
        dead_tile_skip=dead_tile_skip,
        **kw,
    )


# The keyed-kwargs tuning data (Muse / MiniMax / Kimi sets and the _KWARGS_KEYS whole-argument table) lives
# in the gfx1250 package. It is pure host data, read only by the nearest-matching group below and by no
# @flyc.jit, so it is in no kernel's FlyDSL cache key. The underscore names come back through
# _tables_data.__all__.
from .gfx1250._tables_data import *  # noqa: F401,F403


def _nearest_avg_m(avg_m: int, keyed) -> int | None:
    """The keyed avg_m serving a call at ``avg_m`` (>= 1): ``avg_m`` itself if keyed, else the keyed one nearest
    on a log scale if it is within a factor ``_AVG_M_REACH`` (a tie goes to the smaller), else None."""
    if avg_m in keyed:
        return avg_m
    if not keyed:
        return None
    ratio, near = min((max(m, avg_m) / min(m, avg_m), m) for m in keyed)
    return near if ratio <= _AVG_M_REACH else None


def _kwargs_rows(kind: str, key: tuple) -> list:
    """The ``_KWARGS_KEYS[kind]`` rows that may serve ``key`` = (N, K, avg_m), in the order they are tried: the keyed
    avg_m of its (N, K) that `_nearest_avg_m` picks, then each one it picks with those before it left out."""
    n, k, avg_m = key
    keyed = {row[2] for row in _KWARGS_KEYS[kind] if row[:2] == (n, k)}
    rows = []
    while True:
        key_m = _nearest_avg_m(avg_m, keyed)
        if key_m is None:
            return rows
        rows.append((n, k, key_m))
        keyed.discard(key_m)


def _kwargs_key(kind: str, key: tuple):
    """The ``_KWARGS_KEYS[kind]`` row nearest to ``key`` (the first `_kwargs_rows` tries); None without one."""
    rows = _kwargs_rows(kind, key)
    return rows[0] if rows else None


def _key_fits(kind: str, key: tuple, row: tuple, G: int, keyed: dict, kw: dict) -> bool:
    """Whether the set ``keyed`` of ``row`` can serve a call at ``key`` on G experts with the pass-through ``kw``."""
    if kind == "vk" and keyed.get("persist", 0) > 0:
        # The variable-K launcher refuses a persistent grid that does not divide the call's tile count into
        # two or more tiles per workgroup, which another G at the same avg_m can give.
        tm, tn = keyed.get("BLOCK_M") or 256, keyed.get("BLOCK_N") or 256
        tiles = G * (-(-key[0] // tm)) * (-(-key[1] // tn))
        return not (tiles % keyed["persist"] or tiles // keyed["persist"] < 2)
    if kind not in ("nt", "nn"):
        return True
    if keyed.get("vec_dec") and G > 32:
        # The NT and NN launchers drop vec_dec above 32 experts, and nt_seam bit 2 then refuses the set.
        return False
    # A set is measured on the tile its row count gets at many experts, and declines any other. At 128 rows
    # or fewer `_pick_config_shape` hands out a 128-row tile; when the experts hold 8 or fewer 256-row tiles
    # in all, 128 x 128, whose 4 x 4 warp tile has as many fragment reads per sub-step as matrix ops, and the
    # launchers refuse lds_cosched >= 2 there.
    pick = _pick_config if kind == "nt" else _pick_config_nn
    base = pick(key[0], key[1], key[2], G)
    if base != pick(*row):
        return False
    # A set that pins its own tile height is borrowed only where, at the call's row count, it pads each expert's
    # rows to no more than the default tile does (ceil(avg_m / BLOCK_M) * BLOCK_M against ceil(avg_m / base) *
    # base), and by no smaller a margin than at its key. The rows past an expert's last row are matrix work on
    # zero-filled A. The 293 key's 160-row tile pads 293 rows to 320 where the default 256 pads them to 512; at 250
    # rows it pads to 320 against 256 (measured 9-17% slower than the default path on the forward and dgrad), at 414
    # to 480 against 512, where the 585 key's set measured +19% to +23% against the 160-row set's +1% to +13%.
    tile_m = keyed.get("BLOCK_M") or base[0]
    (pad, pad_base), (pad_key, pad_base_key) = (
        (-(-m // tile_m) * tile_m, -(-m // base[0]) * base[0]) for m in (key[2], row[2])
    )
    if pad > pad_base or pad * pad_base_key > pad_key * pad_base:
        return False
    # A prebuilt m_tiles is checked against the tile height it was built for (`check_prebuilt`).
    prov = getattr(kw.get("m_tiles"), _PROV, None)
    return prov is None or prov[3] == tile_m


def _keyed_kwargs(kind: str, key: tuple, G: int, n_pos: int, kw: dict) -> dict:
    """The kwargs of the key serving this call, or {} when the call tunes anything or no key serves it: the first
    of `_kwargs_rows` whose set fits the call (`_key_fits`), so a key that cannot serve it gives way to the next
    nearest one within reach."""
    # The positional extras the entry points take: out_dtype (NT / NN), masked_k and out_dtype (variable-K).
    if n_pos > (2 if kind in ("vk", "vk_accum") else 1) or not set(kw) <= _KWARGS_PASSTHROUGH[kind]:
        return {}
    for row in _kwargs_rows(kind, key):
        keyed = _KWARGS_KEYS[kind][row]
        if _key_fits(kind, key, row, G, keyed, kw):
            if kind == "vk_accum" and keyed.get("persist", 0) > 0:
                # The accumulate's persistent walk takes a 16-bit out, through LDS (accum_impl "auto" / "tdm",
                # not the register path), and a grid that cuts the call's tiles into whole rounds of two or more
                # (another G at the same avg_m, e.g. EP8's fc2, does not); elsewhere its k-loop knobs run without
                # the walk members (persist, vk_ovl, vk_seam, vk_stagger).
                tm, tn = keyed.get("BLOCK_M") or 256, keyed.get("BLOCK_N") or 256
                tiles = G * (-(-key[0] // tm)) * (-(-key[1] // tn))
                walk_ok = not (tiles % keyed["persist"] or tiles // keyed["persist"] < 2)
                out = kw.get("out")
                tdm = kw.get("accum_impl", "auto") in ("auto", "tdm")
                if not (walk_ok and tdm and out is not None and out.dtype in _F16):
                    return {k: v for k, v in keyed.items() if k not in _VK_ACCUM_WALK}
            return dict(keyed)
    return {}


def _segments_shape(b) -> tuple | None:
    """``(G, dim 1, dim 2)`` of a weight given as one tensor or as segments, or None if it is not 3D;
    segments key the same tuning row as the one tensor that holds all their groups."""
    segs = [b] if isinstance(b, torch.Tensor) else list(b)
    if not segs or any(s.dim() != 3 for s in segs):
        return None
    return (sum(s.shape[0] for s in segs), segs[0].shape[1], segs[0].shape[2])


@functools.wraps(_grouped_gemm_bf16_nt_flydsl_kernel_entry, assigned=("__doc__",), updated=())
def grouped_gemm_bf16_nt_flydsl_kernel(
    a: torch.Tensor, b: torch.Tensor | Sequence[torch.Tensor], group_offs: torch.Tensor, *args, **kw
):
    shape = _segments_shape(b)
    if a.dim() == 2 and shape is not None:
        G, N, K = shape
        kw.update(_keyed_kwargs("nt", (N, K, max(1, a.shape[0] // max(G, 1))), G, len(args), kw))
    return _grouped_gemm_bf16_nt_flydsl_kernel_entry(a, b, group_offs, *args, **kw)


@functools.wraps(_grouped_gemm_bf16_nn_flydsl_kernel_entry, assigned=("__doc__",), updated=())
def grouped_gemm_bf16_nn_flydsl_kernel(
    a: torch.Tensor, b: torch.Tensor | Sequence[torch.Tensor], group_offs: torch.Tensor, *args, **kw
):
    shape = _segments_shape(b)
    if a.dim() == 2 and shape is not None:
        G, K, N = shape
        kw.update(_keyed_kwargs("nn", (N, K, max(1, a.shape[0] // max(G, 1))), G, len(args), kw))
    return _grouped_gemm_bf16_nn_flydsl_kernel_entry(a, b, group_offs, *args, **kw)


@functools.wraps(_grouped_gemm_bf16_variable_k_flydsl_kernel_entry, assigned=("__doc__",), updated=())
def grouped_gemm_bf16_variable_k_flydsl_kernel(
    a: torch.Tensor, b: torch.Tensor, group_k_offsets: torch.Tensor, *args, **kw
):
    if a.dim() == 2 and b.dim() == 2:
        G = max(group_k_offsets.numel() - 1, 1)
        kind = "vk_accum" if kw.get("accumulate") else "vk"
        kw.update(_keyed_kwargs(kind, (a.shape[1], b.shape[1], max(1, a.shape[0] // G)), G, len(args), kw))
    return _grouped_gemm_bf16_variable_k_flydsl_kernel_entry(a, b, group_k_offsets, *args, **kw)


__all__ = [
    "grouped_gemm_bf16_nt_flydsl_kernel",
    "grouped_gemm_bf16_nn_flydsl_kernel",
    "grouped_gemm_bf16_variable_k_flydsl_kernel",
    "grouped_gemm_bf16_nt_supported",
    "grouped_gemm_bf16_nn_supported",
    "grouped_gemm_bf16_variable_k_supported",
    "grouped_gemm_bf16_variable_k_accum_supported",
    "wgrad_tn_ok",
    "m_tile_upper_bound",
    "build_m_tile_map",
    "build_m_tile_table",
    "build_expert_table",
    "check_prebuilt",
    "make_nn_weight_nt",
    "nn_native_unsupported_reason",
]
