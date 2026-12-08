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

"""gfx1250 grouped-GEMM shared device helpers + the three trace-time predicates
(_nt_lds_cosched_ok / _vk_lds_cosched_ok / _head_pipe_fits, called inside the kernels' bodies) and
the _get_arch/_check_smem fallback. Must stay in the same directory as the @flyc.jit kernels:
FlyDSL hashes a kernel's same-directory helper sources into its cache key, and from a subdirectory
an edit here would go unnoticed and serve stale machine code."""

from __future__ import annotations

from collections.abc import Mapping

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import tdm_ops

from ._consts import *  # noqa: F401,F403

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


def _claim_simd():
    imm_val = _raw(fx.Int32(26 | (2 << 6) | (0 << 11)))
    val_val = _raw(fx.Int32(1))
    _llvm.call_intrinsic(None, "llvm.amdgcn.s.setreg", [imm_val, val_val], [], [])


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


def _tt_off(n_groups: int) -> int:
    """Word offset of the per-tile records behind ``[incl(G) | offs(G+1)]`` (32-byte aligned)."""
    return (2 * n_groups + 1 + 7) // 8 * 8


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


# The launchers raise on these and the entry points lower a keyed level with them, so both read one
# rule. The tables above name a shape, but the tile also follows the expert count: one expert at a
# keyed avg_m=2048 gets 128x128 (`_pick_config_shape`), whose 4x4 warp tile has as many fragment
# reads per sub-step (16) as matrix ops.
def _nt_lds_cosched_ok(
    lds_cosched: int, wmma_m_rep: int, wmma_n_rep: int, frag_ring: int, sched_style: int, issue_first: int
) -> bool:
    # From level 2 a sub-step's fragment reads are issued one per matrix op of the previous sub-step.
    return lds_cosched < 2 or bool(
        frag_ring == 2
        and not sched_style
        and issue_first
        and 2 * (wmma_m_rep + wmma_n_rep) < wmma_m_rep * wmma_n_rep
    )


def _vk_lds_cosched_ok(lds_cosched: int, wmma_m_rep: int, wmma_n_rep: int, frag_pipeline: int) -> bool:
    return not lds_cosched or bool(
        frag_pipeline == 1 and (lds_cosched < 2 or 2 * (wmma_m_rep + wmma_n_rep) < wmma_m_rep * wmma_n_rep)
    )


def _head_pipe_fits(head_pipe: int, wmma_m_rep: int, wmma_n_rep: int) -> bool:
    # The next sub-step 0's 2 * (wm + wn) fragment reads go one per matrix op between the wm * wn -
    # head_pipe deferred ones left after the barrier wait; with the chain off there are none.
    return not head_pipe or head_pipe + 2 * (wmma_m_rep + wmma_n_rep) <= wmma_m_rep * wmma_n_rep


__all__ = [
    "_get_arch",
    "_check_smem",
    "_make_lds_copy_ops",
    "_i32_table",
    "_nn_b_pad",
    "_workgroup_barrier",
    "_pipeline_fence",
    "_claim_simd",
    "_group_m_tile_decode",
    "_xcd_band_remap",
    "_tt_off",
    "_check_tdm_cache",
    "_nt_lds_cosched_ok",
    "_vk_lds_cosched_ok",
    "_head_pipe_fits",
]
