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

"""What the gfx1250 kernels outside the grouped GEMM still take from it: the bf16 MegaMoE
(``flydsl/mega/gfx1250/bf16``) and the Zero collective GEMMs (``flydsl/fused_collective_gemm/gfx1250``).

The grouped GEMMs are Kernel Cells, ``primus_turbo/kernels/grouped_gemm/gfx1250/bf16_*``, which import nothing from
here; the ``BackendType.FLYDSL`` entries of ``grouped_gemm_impl.py`` run them. What is left is constants, small
helpers of launch bodies and host checks, as they were, and one function that Primus releases older than
``primus_turbo.capabilities`` look for at this path (``tests/pytorch/core/test_arch.py``). It goes when its users
are Cells.
"""

from __future__ import annotations

import functools
import weakref
from collections.abc import Mapping
from types import MappingProxyType

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu
from flydsl.expr.rocdl import tdm_ops

_F16 = (torch.bfloat16, torch.float16)

_GFX1250_LDS_BYTES = 320 * 1024
_WG_BARRIER = -1

# TDM cache policy (SCOPE / TH). Read-only views rather than dicts: the launches check their
# tdm_*_cache arguments against these, flydsl snapshots every global a launch reads and folds it
# into the disk-cache key, and a launch must not read a mutable one (see
# test_no_launch_reads_a_mutable_global in tests/pytorch/ops/test_flydsl_autotune.py).
_TDM_TH_LOAD = MappingProxyType({0: "RT", 1: "NT", 2: "HT", 3: "LU", 4: "NT_RT", 5: "RT_NT", 6: "NT_HT"})

_TDM_TH_STORE = MappingProxyType(
    {0: "RT", 1: "NT", 2: "HT", 3: "WB", 4: "NT_RT", 5: "RT_NT", 6: "NT_HT", 7: "NT_WB"}
)

_TDM_SCOPE = MappingProxyType({0: "WGP", 1: "SE", 2: "DEV", 3: "SYS"})
_VK_SPLIT_BAR_MIN_WINDOWS = 11

# optional: only used for a friendlier LDS-overflow message
try:
    from flydsl.runtime.device import get_rocm_arch as _rocm_arch
except Exception:  # pragma: no cover - older/newer flydsl layouts
    _rocm_arch = None


def _get_arch():
    # flydsl >= 0.5 raises without a detectable GPU (compile-only hosts) unless FLYDSL_GPU_ARCH is set
    try:
        return _rocm_arch() if _rocm_arch is not None else "gfx1250"
    except Exception:
        return "gfx1250"


try:  # flydsl >= 0.5 moved it from utils.smem_allocator to runtime.device
    from flydsl.runtime.device import check_smem_capacity as _check_smem
except Exception:  # pragma: no cover
    try:
        from flydsl.utils.smem_allocator import check_smem_capacity as _check_smem
    except Exception:

        def _check_smem(nbytes, arch):
            return None


def _make_lds_copy_ops(bits: int):
    if bits not in (32, 64, 128):
        raise ValueError(f"bits must be 32/64/128, got {bits}")
    elem_count = bits // fx.Int32.width
    layout = fx.make_layout(elem_count, 1)
    atom = fx.make_copy_atom(fx.UniversalCopy(bits), fx.Int32)
    ptr_ty = fx.PointerType.get(
        elem_ty=fx.Int32.ir_type,
        address_space=fx.AddressSpace.Shared,
        alignment=bits // 8,
    )

    def _view(lds_base_idx, byte_offset):
        addr_i32 = fx.Int32(lds_base_idx) + fx.Int32(byte_offset)
        return fx.Tensor(fx.make_view(fx.inttoptr(ptr_ty, addr_i32), layout))

    def load(lds_base_idx, byte_offset):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        fx.copy_atom_call(atom, _view(lds_base_idx, byte_offset), rmem)
        return rmem.load()

    def store(lds_base_idx, byte_offset, data):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        rmem.store(data)
        fx.copy_atom_call(atom, rmem, _view(lds_base_idx, byte_offset))

    return load, store


def _i32_table(arg):
    i32_ptr = fx.PointerType.get(elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4)
    return fx.recast_iter(i32_ptr, arg)


def _nn_b_pad(tile_n: int, eb: int = 2) -> int:
    pad = (32 - tile_n * eb) % 64
    return pad if pad >= 16 else pad + 64


def _workgroup_barrier():
    gpu.barrier()


def _pipeline_fence(outstanding: int = 0):
    tdm_ops.tensor_wait(outstanding)
    gpu.barrier()


def _group_m_tile_decode(tile, n_blocks_m: int, n_blocks_n: int, group_m: int):
    if const_expr(group_m <= 1):
        return tile // fx.Int32(n_blocks_n), tile % fx.Int32(n_blocks_n)
    n_in_group = fx.Int32(group_m * n_blocks_n)
    gid = tile // n_in_group
    first_m = gid * fx.Int32(group_m)
    rem_m = fx.Int32(n_blocks_m) - first_m
    size_m = (rem_m < fx.Int32(group_m)).select(rem_m, fx.Int32(group_m))
    t = tile % n_in_group
    return first_m + (t % size_m), t // size_m


def _xcd_band_remap(pid, total_tiles: int, num_xcd: int, band: int):
    if const_expr(num_xcd <= 1 or band <= 0):
        return pid
    span = band * num_xcd
    n_full = (total_tiles // span) * span
    if const_expr(n_full == 0):
        return pid
    s = pid // fx.Int32(span)
    r = pid % fx.Int32(span)
    xcd = r % fx.Int32(num_xcd)
    idx = r // fx.Int32(num_xcd)
    remapped = s * fx.Int32(span) + xcd * fx.Int32(band) + idx
    return (pid < fx.Int32(n_full)).select(remapped, pid)


def _check_tdm_cache(value: int, table: Mapping, what: str) -> None:
    if value == 0:
        return
    th, scope = value & 0x7, (value >> 3) & 0x3
    if value < 0 or value >> 5:
        raise ValueError(
            f"{what}={value} is out of range: the field is TH (bits 2:0) | SCOPE << 3 (bits 4:3), so 0..31."
        )
    if th not in table:
        raise ValueError(
            f"{what}={value} selects TH={th}, which has no mnemonic on this side of the "
            f"transfer (legal: {sorted(table)}). The backend would emit `th:{th:#x}` and "
            f"the assembler would fail with `expected an identifier`."
        )
    if scope not in _TDM_SCOPE:  # pragma: no cover -- two bits, all four are named
        raise ValueError(f"{what}={value} selects SCOPE={scope}, which is not 0..3")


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
            f"this kernel is built for gfx1250 only -- it uses wave32, WMMA and the TDM engine, none of which "
            f"exist elsewhere -- but device {index} reports gcnArchName={arch!r}."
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
            f"(build_expert_table) rather than constructing it by hand"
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


def _vk_windows(cfg, avg_m: int) -> int:
    nb = cfg[5]
    return max(-(-avg_m // cfg[2]), nb - 1) - (nb - 1)


def _vk_stride_aligned(out_m: int, out_n: int, eb: int = 2) -> bool:
    return (out_m * eb) % 256 == 0 and (out_n * eb) % 256 == 0


def _vk_auto_split_bar(cfg, out_m: int, out_n: int, avg_m: int) -> int:
    if not _vk_stride_aligned(out_m, out_n):
        return 0
    return 1 if _vk_windows(cfg, avg_m) >= _VK_SPLIT_BAR_MIN_WINDOWS else 0


def grouped_gemm_bf16_variable_k_accum_supported(
    OUT_M: int, OUT_N: int, avg_m: int = 0, out_dtype: torch.dtype = torch.float32
) -> bool:
    """Whether the variable-K GEMM can add this shape into an ``out`` of ``out_dtype``. Asked by older Primus
    releases, of the Cell that runs it."""
    from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_tdm_flydsl.src.config import refusal

    return out_dtype in (torch.float32, *_F16) and refusal(OUT_M, OUT_N, True) is None
