###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The two-segment MXFP6 GEMM with a gated-residual epilogue, as an op whose fallback goes through the dispatcher
(``gemm_fp6_cat_out_impl``).

Two A6W6 GEMMs that share an output -- ``A @ B^T`` over K and ``A2 @ B2^T`` over K2, e.g. the attention
out-projection and the MLP down-projection of a single-stream transformer block -- followed by::

    h = bf16(bf16(acc) + bias);  out = bf16(gate[row % batch] * h32 + x)       (h32 = float(bf16(acc)) + float(bias))

Its own small dispatcher (``GEMMFP6CatKernelDispatcher``), three backends, **never raced by autotune** (every entry
has ``autotune=False``: the entries round differently, so a race could change the result). Each entry runs the
kernels its name says, so the dispatch report tells which kernels ran:

- ``FLYDSL`` (the default), AITER's layout: **two native FlyDSL ``gemm_fp6_impl`` calls (no inline assembly) and a
  torch epilogue.** It cannot read tilescale operands.
- ``AITER``, AITER's layout: two AITER ``gemm_fp6_impl`` calls and the same torch epilogue.
- ``FLYDSL_HYBRID`` (opt-in), tilescale operands: the two-segment tilescale kernel of ``_gemm_tilescale_cat_out``
  (one fp32 accumulator over both segments, one rounding of the sum). Its ``can_handle`` is False when that kernel
  cannot take the call (``tilescale_cat_shape_ok``, the gate rows, dtypes, overlaps, gfx950, or operands in AITER's
  layout); there is no fallback inside its ``execute``. The dispatcher then falls back to the FLYDSL entry like any
  other op's default (a warning, a FALLBACK row in ``dispatch_report()``, an error under
  ``PRIMUS_TURBO_STRICT_DISPATCH=1``), which needs AITER's layout: a call whose operands are tilescale packs (and so
  cannot be read by the two native GEMMs) raises "no compatible backend" instead. The layout plan avoids that call:
  tilescale packs are planned only where FLYDSL_HYBRID is the resolved backend (``mxfp6_gemm_layout``) and the
  two-segment kernel takes the shape (``mxfp6_cat_supported``); a caller that asked ``mxfp6_cat_supported`` and got
  False plans the separate GEMMs (or AITER's layout and the FLYDSL entry).

The two-GEMM entries round each GEMM to bf16 before the sum, the epilogue then adds the two in fp32 and applies the
contract above, so they differ from the two-segment kernel by the extra rounding of two partial sums (they are held
to the fp64 result by tolerance, and to the kernel by two bf16 steps, not bitwise). That is why no entry is raced and
why FLYDSL_HYBRID is opt-in: the fallback changes the rounding.

Backend selection: the op follows the MXFP6 backend setting of ``gemm_fp6`` (``set_gemm_backend(..., FP6)``,
``PRIMUS_TURBO_GEMM_BACKEND=fp6:...``): ``flydsl`` pins the first entry, ``aiter`` the second, ``flydsl_hybrid`` the
third; ``default_backend`` is a ``BackendType`` value for the config's ``default_backend``
(``Float6QuantConfig``: FLYDSL, AITER or FLYDSL_HYBRID), tried first. The inner GEMMs are always the entry's own
backend (a user pin applies inside as well, and is the same one). With only autotune on, no entry races and the
default applies: ``default_backend`` if given, else FLYDSL on AITER's layout and FLYDSL_HYBRID on tilescale operands
(``_cat_default_choice``).

``gemm_fp6_cat_out_impl`` is the only way to run the two-segment kernel: the kernel op (``_gemm_tilescale_cat_out``, in
``gemm_tilescale_impl``) is private and called from the hybrid entry alone.
"""

from typing import Optional

import torch

from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    BackendChoice,
    BackendEntry,
    BackendType,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
    TuneCache,
)
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    _NO_COMPATIBLE_BACKEND,
    _pack_tags_ok,
    gemm_fp6_impl,
)
from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_impl import (
    _gemm_tilescale_cat_out,
    _overlap,
    _select_cat,
)

__all__ = ["GEMMFP6CatKernelDispatcher", "gemm_fp6_cat_out_impl"]

_CAT_LAYOUTS = ("aiter", "tilescale")


def _hybrid_takes(
    a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout
) -> bool:
    """Whether the two-segment kernel takes the call: tilescale operands (by their tags and sizes) and the kernel's
    own rule (``_select_cat``: shapes, dtypes, gate rows, overlaps, alignment) on gfx950."""
    if layout != "tilescale" or not is_gfx950_device(out.device):
        return False
    if not (
        _pack_tags_ok(a, a_scale, b, b_scale, layout) and _pack_tags_ok(a2, a2_scale, b2, b2_scale, layout)
    ):
        return False
    try:
        _select_cat(a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2)
    except ValueError:
        return False
    return True


def _epilogue_ok(bias, x, gate, out, h) -> bool:
    """The arguments the torch epilogue of the two-GEMM paths takes: the checks of ``_select_cat`` (shapes, dtypes,
    no overlap of ``out`` / ``h`` with each other, ``x``, ``gate`` or ``bias``) plus ``M`` a multiple of the gate rows.
    ``out`` may be ``x`` itself (the residual update in place: the sum is formed before ``out`` is written)."""
    if out.dtype != torch.bfloat16 or out.ndim != 2 or h.shape != out.shape or h.dtype != out.dtype:
        return False
    m, n = out.shape
    if x.shape != out.shape or x.dtype != out.dtype:
        return False
    if gate.dtype != torch.bfloat16 or gate.ndim != 2 or gate.shape[1] != n or gate.stride(1) != 1:
        return False
    if gate.shape[0] < 1 or m % gate.shape[0]:
        return False
    if bias.dtype != torch.bfloat16 or bias.shape != (n,):
        return False
    # the kernel refuses these overlaps; here ``h`` is written before ``x`` / ``gate`` / ``bias`` are read
    if _overlap(out, h) or _overlap(h, x) or any(_overlap(r, w) for r in (gate, bias) for w in (out, h)):
        return False
    return True


def _two_gemms(
    a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout, backend
):
    """Two ``gemm_fp6_impl`` calls on ``backend`` (its own, explicitly: not the inner default) and the contract's
    epilogue in torch."""
    m, n = out.shape
    g = ScalingGranularity.MX_BLOCKWISE.value
    acc = gemm_fp6_impl(a, a_scale, b, b_scale, m, n, k, torch.bfloat16, g, None, layout, backend.value)
    acc2 = gemm_fp6_impl(a2, a2_scale, b2, b2_scale, m, n, k2, torch.bfloat16, g, None, layout, backend.value)
    # the contract's epilogue in fp32 on the sum of the two bf16 results (sbhd rows: row = s * batch + b)
    batch = gate.shape[0]
    h32 = (acc.float() + acc2.float()).to(torch.bfloat16).float() + bias.float()
    h.copy_(h32)
    res = h32.view(m // batch, batch, n) * gate.float().unsqueeze(0) + x.float().reshape(m // batch, batch, n)
    out.copy_(res.view(m, n))


class GEMMFP6CatHybridBackend(KernelBackend):
    """FLYDSL_HYBRID: the two-segment tilescale kernel (``_gemm_tilescale_cat_out``: one fp32 accumulator, one
    rounding of the sum). ``can_handle`` is False wherever that kernel cannot take the call, and ``execute`` has no
    other path: the dispatcher's fallback (the FLYDSL entry) is the only one, so it is warned, recorded and subject to
    ``PRIMUS_TURBO_STRICT_DISPATCH``. Tilescale operands only."""

    @staticmethod
    def can_handle(
        a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout, **kwargs
    ):
        return _hybrid_takes(
            a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout
        )

    @staticmethod
    def execute(
        a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout, **kwargs
    ):
        _gemm_tilescale_cat_out(
            a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2
        )


class GEMMFP6CatTwoGemmBackend(KernelBackend):
    """Two ``gemm_fp6_impl`` calls on one backend (the entry's own) and a torch epilogue, AITER's layout: rounds each
    GEMM, then the sum. The FLYDSL entry runs the native FlyDSL GEMMs, the AITER entry AITER's."""

    BACKEND = BackendType.FLYDSL

    @classmethod
    def can_handle(
        cls,
        a,
        a_scale,
        b,
        b_scale,
        a2,
        a2_scale,
        b2,
        b2_scale,
        bias,
        x,
        gate,
        out,
        h,
        k,
        k2,
        layout,
        **kwargs,
    ):
        return (
            layout == "aiter"
            and is_gfx950_device(out.device)
            and _pack_tags_ok(a, a_scale, b, b_scale, layout)
            and _pack_tags_ok(a2, a2_scale, b2, b2_scale, layout)
            and _epilogue_ok(bias, x, gate, out, h)
        )

    @classmethod
    def execute(
        cls,
        a,
        a_scale,
        b,
        b_scale,
        a2,
        a2_scale,
        b2,
        b2_scale,
        bias,
        x,
        gate,
        out,
        h,
        k,
        k2,
        layout,
        **kwargs,
    ):
        _two_gemms(
            a,
            a_scale,
            b,
            b_scale,
            a2,
            a2_scale,
            b2,
            b2_scale,
            bias,
            x,
            gate,
            out,
            h,
            k,
            k2,
            layout,
            cls.BACKEND,
        )


class GEMMFP6CatAITERBackend(GEMMFP6CatTwoGemmBackend):
    BACKEND = BackendType.AITER


# The dict order is the fallback order, as for the GEMM: FLYDSL (the default, two native GEMMs), AITER, then the opt-in
# FLYDSL_HYBRID. No entry autotunes.
_CAT_BACKENDS = {
    BackendType.FLYDSL: BackendEntry(GEMMFP6CatTwoGemmBackend, autotune=False),
    BackendType.AITER: BackendEntry(GEMMFP6CatAITERBackend, autotune=False),
    BackendType.FLYDSL_HYBRID: BackendEntry(GEMMFP6CatHybridBackend, autotune=False),
}

_CAT_DEFAULT = BackendChoice(backend=BackendType.FLYDSL)
_CAT_TILESCALE_DEFAULT = BackendChoice(backend=BackendType.FLYDSL_HYBRID)


def _cat_default_choice(default_backend: Optional[int], layout: str) -> BackendChoice:
    """The default the cat op's dispatch starts from. ``default_backend`` (``Float6QuantConfig.default_backend``) when
    given. Without it, FLYDSL on AITER's layout, and FLYDSL_HYBRID on tilescale operands: the hybrid is the only
    reader of that layout, and the layout plan (``mxfp6_gemm_layout``) packs tilescale only where it chose the hybrid
    for the GEMMs (a pin, a default, or an autotune race it won), so the cat op follows the plan instead of defaulting
    to a backend that cannot read what the plan packed and falling back with a warning (an error under
    ``PRIMUS_TURBO_STRICT_DISPATCH``). An explicit backend choice still wins over the default, as everywhere."""
    if default_backend is not None:
        return BackendChoice(backend=BackendType(default_backend))
    return _CAT_TILESCALE_DEFAULT if layout == "tilescale" else _CAT_DEFAULT


class GEMMFP6CatKernelDispatcher(AutoKernelDispatcher):
    """FLYDSL (two native GEMMs, AITER's layout; the default), AITER (two AITER GEMMs), then the opt-in FLYDSL_HYBRID
    (the two-segment kernel, tilescale operands); no entry autotunes."""

    _backends = _CAT_BACKENDS
    _cache = TuneCache(64)

    @classmethod
    def make_key(cls, out, k, k2, gate, layout="tilescale", **kwargs):
        return (tuple(out.shape), k, k2, gate.shape[0], layout)


@torch.library.custom_op(
    "primus_turbo::gemm_fp6_cat_out_impl", mutates_args=("out", "h"), device_types="cuda"
)
def gemm_fp6_cat_out_impl(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    a2: torch.Tensor,
    a2_scale: torch.Tensor,
    b2: torch.Tensor,
    b2_scale: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    h: torch.Tensor,
    k: int,
    k2: int,
    layout: str = "tilescale",
    default_backend: Optional[int] = None,
) -> None:
    """``h`` and ``out`` of the two-segment MXFP6 GEMM with the gated-residual epilogue (see the module): on AITER's
    layout the FLYDSL entry (two native GEMMs and a torch epilogue) by default; on tilescale operands the two-segment
    kernel (FLYDSL_HYBRID, the only reader of that layout) where it takes the call. Operands in the tilescale layout
    (``layout="tilescale"``: see ``gemm_tilescale_impl`` for the shapes and buffers) or in AITER's layout
    (``layout="aiter"``: ``a`` / ``a2`` packed as the ``"aiter"`` A pack, ``b`` / ``b2`` as its B pack); the packs'
    tags are checked (``tag_mxfp6_pack``). The two-GEMM entries need ``M`` a multiple of ``gate.shape[0]``.

    A ``layout="tilescale"`` call the two-segment kernel does not take has no backend that can read its operands: it
    raises (``ValueError``), after the dispatcher's own fallback rules (an explicit choice that cannot take it raises,
    as everywhere)."""
    if layout not in _CAT_LAYOUTS:
        raise ValueError(f"layout must be one of {_CAT_LAYOUTS}, got {layout!r}")
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP6)
    default = _cat_default_choice(default_backend, layout)
    try:
        GEMMFP6CatKernelDispatcher.dispatch(
            default,
            choice,
            a=a,
            a_scale=a_scale,
            b=b,
            b_scale=b_scale,
            a2=a2,
            a2_scale=a2_scale,
            b2=b2,
            b2_scale=b2_scale,
            bias=bias,
            x=x,
            gate=gate,
            out=out,
            h=h,
            k=k,
            k2=k2,
            layout=layout,
        )
    except ValueError as exc:
        if layout == "tilescale" and str(exc).startswith(_NO_COMPATIBLE_BACKEND):
            raise ValueError(
                "gemm_fp6_cat_out_impl: the two-segment tilescale kernel does not take this call (FLYDSL_HYBRID "
                "cannot handle it) and the other backends read AITER's layout only, so nothing can read the "
                "tilescale operands. Pack the operands in AITER's layout (layout='aiter'), or plan them with "
                "mxfp6_cat_supported / mxfp6_gemm_layout, which pick tilescale only where the kernel takes the shape"
            ) from exc
        raise


@gemm_fp6_cat_out_impl.register_fake
def _gemm_fp6_cat_out_impl_fake(
    a,
    a_scale,
    b,
    b_scale,
    a2,
    a2_scale,
    b2,
    b2_scale,
    bias,
    x,
    gate,
    out,
    h,
    k,
    k2,
    layout="tilescale",
    default_backend=None,
) -> None:
    return None
