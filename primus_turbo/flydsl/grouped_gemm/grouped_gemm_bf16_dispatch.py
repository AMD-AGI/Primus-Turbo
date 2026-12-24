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

"""Architecture dispatch for the FlyDSL bf16 grouped GEMM.

Two implementations of the same three operators exist and they share nothing
below the public signature:

  ``grouped_gemm_bf16_kernel.py``          gfx950 / MI355X -- MFMA, wave64, SRD
  ``primus_turbo/kernels/grouped_gemm/gfx1250/bf16_*``  gfx1250 / MI455X -- WMMA, wave32, TDM; Kernel Cells

Why two implementations rather than ``if arch ==`` inside one
----------------------------------------------------
1. **Import cost and import safety.** The gfx1250 Cells build WMMA/TDM atoms;
   the gfx950 module imports ``primus_turbo.flydsl.utils.gemm_helper``, 2200
   lines of gfx9 MFMA/DPP/SRD primitives. Neither belongs in the other's import
   graph, and a flydsl too old to carry the gfx1250 surface must not break an
   otherwise working gfx950 install -- here that is a caught ``ImportError``,
   not a crash. (That surface is present from flydsl 0.2.4; ``setup.py`` pins
   0.3.4.1.)

2. **Almost nothing is shared.** Wave size, matrix engine, accumulator storage,
   global->LDS path, OOB mechanism and barrier primitive all differ, so an
   in-file branch would be two disjoint bodies under one ``def``.

3. **The tuning tables are per-arch.** ``pick_config`` on gfx1250 encodes
   thresholds fitted to MI455X measurements. Sharing a function between arches
   would invite exactly the cross-arch extrapolation those thresholds cannot
   support.

What this module is *not*
-------------------------
It is not the production dispatch path. Inside Primus-Turbo, grouped GEMM is
selected through the backend registry in
``primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_impl.py``
(``BackendType.FLYDSL``), which additionally checks dtype, layout, ``trans_*``,
``schedule``, ``num_cu`` and what the kernel supports of the shape, and falls back
to Triton when any of them fails. Use that from the torch layer.

This module exists for the cases the registry does not cover: bring-up scripts,
micro-benchmarks and tests that want the flydsl kernel directly but should still
get the right one for the device they happen to be on.
"""

from __future__ import annotations

import functools

import torch

__all__ = [
    "grouped_gemm_bf16_arch",
    "grouped_gemm_bf16_nt",
    "grouped_gemm_bf16_nn",
    "grouped_gemm_bf16_variable_k",
]


@functools.lru_cache(maxsize=16)
def _gcn_arch(device_index: int) -> str:
    props = torch.cuda.get_device_properties(device_index)
    # gcnArchName carries target features too, e.g. "gfx1250:xnack-".
    return str(getattr(props, "gcnArchName", "") or "")


def grouped_gemm_bf16_arch(device: torch.device | int | None = None) -> str:
    """``"gfx1250"`` or ``"gfx950"`` for ``device``, else raise.

    Deliberately an allow-list. A new CDNA/RDNA part would otherwise silently pick
    whichever branch came first and produce wrong results or a fault rather than a
    message naming the arch nobody has ported to yet.
    """
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise RuntimeError(f"the FlyDSL grouped GEMM needs a ROCm device, got '{device}'")
        index = device.index if device.index is not None else torch.cuda.current_device()
    elif isinstance(device, int):
        index = device
    else:
        index = torch.cuda.current_device()

    arch = _gcn_arch(index)
    for known in ("gfx1250", "gfx950"):
        if known in arch:
            return known
    raise RuntimeError(
        f"no FlyDSL bf16 grouped-GEMM implementation for device {index} (gcnArchName={arch!r}). "
        f"Ported arches: gfx950 (MI355X, MFMA/wave64/SRD) and gfx1250 (MI455X, WMMA/wave32/TDM). "
        f"Use the Triton or CK backend on this part."
    )


@functools.lru_cache(maxsize=4)
def _impl(arch: str):
    """Import the module for ``arch`` -- lazily, so only one ever enters the graph."""
    if arch == "gfx1250":
        return _Gfx1250Cells
    from primus_turbo.flydsl.grouped_gemm import grouped_gemm_bf16_kernel as mod

    return mod


class _Gfx1250Cells:
    """gfx1250's Cells under the names and the contract of the gfx950 module, without its tuning arguments."""

    @staticmethod
    def grouped_gemm_bf16_nt_flydsl_kernel(a, b, group_offs):
        from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nt_grouped_m_tdm_flydsl.src.entry import (
            grouped_gemm_nt,
        )

        out = torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
        grouped_gemm_nt(a, b, group_offs, out)
        return out

    @staticmethod
    def grouped_gemm_bf16_nn_flydsl_kernel(a, b, group_offs):
        from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nn_grouped_m_tdm_flydsl.src.entry import (
            grouped_gemm_nn,
        )

        out = torch.empty((a.shape[0], b.shape[2]), dtype=a.dtype, device=a.device)
        grouped_gemm_nn(a, b, group_offs, out)
        return out

    @staticmethod
    def grouped_gemm_bf16_variable_k_flydsl_kernel(a, b, group_k_offsets, masked_k=None):
        from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_tdm_flydsl.src.entry import (
            grouped_gemm_variable_k_into,
        )

        shape = (group_k_offsets.numel() - 1, a.shape[1], b.shape[1])
        out = torch.empty(shape, dtype=a.dtype, device=a.device)
        grouped_gemm_variable_k_into(a, b, group_k_offsets, masked_k, out)
        return out


def _pick(a: torch.Tensor):
    return _impl(grouped_gemm_bf16_arch(a.device))


def grouped_gemm_bf16_nt(a: torch.Tensor, b: torch.Tensor, group_offs: torch.Tensor, **kw):
    """``out[rows] = a[rows] @ b[g].T``  --  ``a[M,K]``, ``b[G,N,K]``.

    Identical contract on both arches. Keyword arguments are **not** identical:
    gfx950 has tuning knobs (``nt_vmcnt`` / ``waves_per_eu`` / ``cap_cu``), which
    are passed straight through, and gfx1250 has none. Pass none of them for
    portable code.
    """
    return _pick(a).grouped_gemm_bf16_nt_flydsl_kernel(a, b, group_offs, **kw)


def grouped_gemm_bf16_nn(a: torch.Tensor, b: torch.Tensor, group_offs: torch.Tensor, **kw):
    """``out[rows] = a[rows] @ b[g]``  --  ``a[M,K]``, ``b[G,K,N]``.

    Both arches read ``b`` in place through their hardware LDS transpose read
    (``ds_read_b64_tr_b16`` on gfx950, ``ds_load_tr16_b128`` on gfx1250), so
    neither materialises a transposed weight copy on the shapes it supports.

    gfx1250 raises a ``ValueError`` for a shape its pipeline cannot run (``N`` not
    a multiple of 8, or narrower than a tile); ask the ``takes`` of the Cell's
    ``src/entry.py`` first.
    """
    return _pick(a).grouped_gemm_bf16_nn_flydsl_kernel(a, b, group_offs, **kw)


def grouped_gemm_bf16_variable_k(
    a: torch.Tensor,
    b: torch.Tensor,
    group_k_offsets: torch.Tensor,
    masked_k: torch.Tensor | None = None,
    **kw,
):
    """``out[g] = a[rows_g].T @ b[rows_g]``  --  ``a[M,OUT_M]``, ``b[M,OUT_N]``.

    The wgrad operator. Both arches read the activations **un-transposed** and do
    the transpose in LDS (``ds_read_b64_tr_b16`` on gfx950,
    ``ds_load_tr16_b128`` on gfx1250), so both are end-to-end and directly
    comparable. gfx1250 additionally requires an output of at least a tile; ask the
    ``takes`` of the Cell's ``src/entry.py``.
    """
    return _pick(a).grouped_gemm_bf16_variable_k_flydsl_kernel(a, b, group_k_offsets, masked_k=masked_k, **kw)
