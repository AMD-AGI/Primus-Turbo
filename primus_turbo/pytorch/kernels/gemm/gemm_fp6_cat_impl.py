###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The two-segment MXFP6 GEMM with a gated-residual epilogue, as an op behind its own dispatcher
(``gemm_fp6_cat_out_impl``), with the two-GEMM entries for the same contract.

Two A6W6 GEMMs that share an output -- ``A @ B^T`` over K and ``A2 @ B2^T`` over K2, e.g. the attention
out-projection and the MLP down-projection of a single-stream transformer block -- followed by::

    h = bf16(bf16(acc) + bias);  out = bf16(gate[row % batch] * h32 + x)       (h32 = float(bf16(acc)) + float(bias))

Its own small dispatcher (``GEMMFP6CatKernelDispatcher``), three backends, **never raced by autotune** (every entry
has ``autotune=False``: the entries round differently, so a race could change the result). Each entry asks for the
kernels its name says, so the dispatch report tells which kernels were asked for:

- ``FLYDSL`` (the default), AITER's layout: **two native FlyDSL ``gemm_fp6_impl`` calls (no inline assembly) and a
  torch epilogue.** It cannot read tilescale operands.
- ``AITER``, AITER's layout: two AITER ``gemm_fp6_impl`` calls and the same torch epilogue.
- ``FLYDSL_HYBRID`` (opt-in), tilescale operands: the two-segment tilescale kernel of ``_gemm_tilescale_cat_out``
  (one fp32 accumulator over both segments, one rounding of the sum). Its ``can_handle`` is False when that kernel
  cannot take the call (``tilescale_cat_shape_ok``, the gate rows, dtypes, overlaps, gfx950, or operands in AITER's
  layout); there is no fallback inside its ``execute``. The other entries read AITER's layout only, so a tilescale call
  the kernel refuses has no reader: the dispatcher raises "no compatible backend". The layout plan avoids that call:
  tilescale packs are planned only where FLYDSL_HYBRID is the resolved backend (``mxfp6_gemm_layout``) and the
  two-segment kernel takes the shape (``mxfp6_cat_supported``); a caller that asked ``mxfp6_cat_supported`` and got
  False plans the separate GEMMs (or AITER's layout and the FLYDSL entry).

The settings follow ``gemm_fp6``'s rules (``_cat_choices``):

- On AITER's layout, FLYDSL_HYBRID -- pinned (``set_gemm_backend``, ``PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid``) or
  as ``default_backend`` -- selects the FLYDSL entry: for ``gemm_fp6`` it means the hybrid's aiter entry, which returns
  the same bits as the native kernel (``test_gemm_fp6_backends.py``), and the two-segment kernel does not read that
  layout. Nothing raises or falls back. Under a pin the inner GEMMs run on the pin (the hybrid's aiter entry), under
  ``default_backend`` on the native kernel; the dispatch report names the FLYDSL entry either way.
- On tilescale operands, the hybrid is the default only where the setting opted into it (``_fp6_hybrid_opted_in``: a
  pin, a ``default_backend`` of FLYDSL_HYBRID, or ``fp6:autotune``), which is the opt-in under which the layout plan
  packs tilescale. Without one the default is the one ``gemm_fp6`` has (FLYDSL, or the config's ``default_backend``),
  which cannot read tilescale operands, and the dispatcher's warned fallback reaches the hybrid, as for a ``gemm_fp6``
  call on tilescale operands: a warning, a FALLBACK row in ``dispatch_report()``, an error under
  ``PRIMUS_TURBO_STRICT_DISPATCH=1``.

The two-GEMM entries round each GEMM to bf16 before the sum, the epilogue then adds the two in fp32 and applies the
contract above, so they differ from the two-segment kernel by the extra rounding of two partial sums (they are held
to the fp64 result by tolerance, and to the kernel by two bf16 steps, not bitwise). That is why no entry is raced and
why FLYDSL_HYBRID is opt-in: the entries round differently.

Backend selection: the op follows the MXFP6 backend setting of ``gemm_fp6`` (``set_gemm_backend(..., FP6)``,
``PRIMUS_TURBO_GEMM_BACKEND=fp6:...``): ``flydsl`` pins the first entry, ``aiter`` the second, ``flydsl_hybrid`` the
third (on AITER's layout the first: see below); ``default_backend`` is a ``BackendType`` value for the config's ``default_backend``
(``Float6QuantConfig``: FLYDSL, AITER or FLYDSL_HYBRID), tried first. The inner GEMMs ask for the entry's own backend
as their default (a user pin applies inside as well, and is the same one); under an autotune request ``gemm_fp6``'s own
race may pick the kernel of an inner GEMM, bit-identically (the two FlyDSL backends, and AITER without a bias, return
the same bits). With only autotune on, no cat entry races and the default applies (``_cat_default_choice``):
``default_backend`` if given, else FLYDSL, and FLYDSL_HYBRID on tilescale operands where ``fp6:autotune`` opted in.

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
    _fp6_hybrid_opted_in,
    _pack_tags_mismatch,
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


def _hybrid_refusal(
    a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout
) -> Optional[str]:
    """Why the two-segment kernel does not take the call, or None when it does: tilescale operands (by their tags and
    sizes) and the kernel's own rule (``_select_cat``: shapes, dtypes, gate rows and stride, overlaps, alignment) on
    gfx950."""
    if layout != "tilescale":
        return f"the operands are in layout {layout!r}, the kernel reads the tilescale layout"
    if not is_gfx950_device(out.device):
        return f"the kernel runs on gfx950 only, out is on {out.device}"
    for seg, pack in enumerate(((a, a_scale, b, b_scale), (a2, a2_scale, b2, b2_scale))):
        mismatch = _pack_tags_mismatch(*pack, layout)
        if mismatch is not None:
            return f"segment {seg}: {mismatch}"
    try:
        _select_cat(a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2)
    except ValueError as exc:
        return str(exc)
    return None


def _hybrid_takes(
    a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout
) -> bool:
    """``_hybrid_refusal`` is None."""
    return (
        _hybrid_refusal(
            a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout
        )
        is None
    )


def _epilogue_problem(bias, x, gate, out, h) -> Optional[str]:
    """Why the torch epilogue of the two-GEMM paths cannot take these arguments, or None: the checks of ``_select_cat``
    (shapes, dtypes, ``h``, ``x``, ``gate`` and ``bias`` on ``out``'s device, no overlap of ``out``, ``h`` and ``x``
    with each other, nor of ``gate`` or ``bias`` with ``out`` or ``h``) plus ``M`` a multiple of the gate rows. The
    strides and alignment the kernel needs are not asked: the torch epilogue takes any. Overlaps are refused as the
    kernel refuses them, ``out`` being ``x`` itself included: no caller updates the residual in place (they pass a
    fresh ``out``), and one contract is easier to hold than two."""
    if out.dtype != torch.bfloat16 or out.ndim != 2 or h.shape != out.shape or h.dtype != out.dtype:
        return f"cat epilogue writes a 2-D bf16 out and an h of its shape, got {tuple(out.shape)} {out.dtype}"
    m, n = out.shape
    if x.shape != out.shape or x.dtype != out.dtype:
        return f"cat epilogue x must be a bf16 [{m}, {n}], got {tuple(x.shape)} {x.dtype}"
    if gate.dtype != torch.bfloat16 or gate.ndim != 2 or gate.shape[1] != n or gate.stride(1) != 1:
        return f"cat epilogue gate must be bf16 [batch, {n}] with unit column stride"
    if gate.shape[0] < 1 or m % gate.shape[0]:
        return f"cat epilogue needs M ({m}) to be a multiple of the gate rows ({gate.shape[0]})"
    if bias.dtype != torch.bfloat16 or bias.shape != (n,):
        return f"cat epilogue bias must be a bf16 [{n}], got {tuple(bias.shape)} {bias.dtype}"
    # on another device the epilogue fails in torch after both GEMMs ran and ``h`` was written (and pointers of two
    # devices are not comparable for the overlap checks below)
    if any(t.device != out.device for t in (h, x, gate, bias)):
        return (
            "cat epilogue out, h, x, gate and bias must be on one device, got "
            f"out {out.device}, h {h.device}, x {x.device}, gate {gate.device}, bias {bias.device}"
        )
    # the kernel refuses these overlaps; here ``h`` is written before ``x`` / ``gate`` / ``bias`` are read
    if _overlap(out, h) or _overlap(out, x) or _overlap(h, x):
        return "cat epilogue out, h and x must not overlap (out and h are written while x is read)"
    if any(_overlap(r, w) for r in (gate, bias) for w in (out, h)):
        return "cat epilogue gate and bias must not overlap out or h (read while they are written)"
    return None


def _epilogue_ok(bias, x, gate, out, h) -> bool:
    """``_epilogue_problem`` is None."""
    return _epilogue_problem(bias, x, gate, out, h) is None


# The torch epilogue of the two-GEMM paths works in fp32 on chunks of rows of about this many elements: the fp32
# temporaries of a whole [M, N] output would add up to several times its size, and about five chunk-sized fp32
# buffers are live at once. Every step is elementwise (a row's gate row is ``row % batch``, and a chunk is a whole
# number of gate periods), so the chunking changes no bit. Chunks a quarter of this size made the eager epilogue
# slower on a GPU (too many small launches), so the size stays here.
_EPILOGUE_CHUNK_ELEMS = 1 << 24


def _epilogue_chunks(m: int, batch: int, n: int):
    """The ``(r0, r1)`` row ranges the torch epilogue of an ``[m, n]`` output works on: whole gate periods (``batch``
    rows), the fewest chunks that keep each within ``_EPILOGUE_CHUNK_ELEMS`` (one period may exceed it), and of equal
    size to within one period, so that the last one is never a sliver. ``m`` must be whole gate periods: a generator
    raises at its first step, so the error comes before anything is written."""
    if m % batch:
        raise ValueError(f"M ({m}) is not a multiple of the gate rows ({batch})")
    periods = m // batch
    chunks = -(-periods // max(1, _EPILOGUE_CHUNK_ELEMS // max(n, 1) // batch))
    for i in range(chunks):
        yield i * periods // chunks * batch, (i + 1) * periods // chunks * batch


def _two_gemms(
    a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout, backend
):
    """Two ``gemm_fp6_impl`` calls on ``backend`` (its own, explicitly: not the inner default) and the contract's
    epilogue in torch."""
    m, n = out.shape
    g = ScalingGranularity.MX_BLOCKWISE.value
    acc = gemm_fp6_impl(a, a_scale, b, b_scale, m, n, k, torch.bfloat16, g, None, layout, backend.value)
    acc2 = gemm_fp6_impl(a2, a2_scale, b2, b2_scale, m, n, k2, torch.bfloat16, g, None, layout, backend.value)
    # the contract's epilogue in fp32 on the sum of the two bf16 results (sbhd rows: row = s * batch + b), a chunk of
    # rows at a time; acc and acc2 stay live until the last rows are summed
    batch = gate.shape[0]
    bias32, gate32 = bias.float(), gate.float().unsqueeze(0)
    for r0, r1 in _epilogue_chunks(m, batch, n):
        h32 = (acc[r0:r1].float() + acc2[r0:r1].float()).to(torch.bfloat16).float() + bias32
        h[r0:r1].copy_(h32)
        periods = (r1 - r0) // batch
        res = h32.view(periods, batch, n) * gate32 + x[r0:r1].float().reshape(periods, batch, n)
        out[r0:r1].copy_(res.view(r1 - r0, n))


class GEMMFP6CatHybridBackend(KernelBackend):
    """FLYDSL_HYBRID: the two-segment tilescale kernel (``_gemm_tilescale_cat_out``: one fp32 accumulator, one
    rounding of the sum). ``can_handle`` is False wherever that kernel cannot take the call, and ``execute`` has no
    other path: a tilescale call it refuses has no other reader and the dispatcher raises. Tilescale operands only."""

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


def _cat_default_choice(default_backend: Optional[int], layout: str) -> BackendChoice:
    """The default the cat op's dispatch starts from, by ``gemm_fp6``'s rule: ``default_backend``
    (``Float6QuantConfig.default_backend``) if given, else FLYDSL; except

    - on AITER's layout FLYDSL_HYBRID means FLYDSL (see ``_cat_choices``): the two-segment kernel does not read that
      layout, and ``gemm_fp6`` runs the hybrid's aiter entry there, with the native kernel's bits;
    - on tilescale operands FLYDSL_HYBRID is the default where the setting opted into the hybrid
      (``_fp6_hybrid_opted_in``: a pin, a ``default_backend`` of FLYDSL_HYBRID, or ``fp6:autotune``; no cat entry is
      raced, so the opt-in by autotune picks the hybrid here), the opt-in under which the layout plan packs tilescale.
      Without one the default stays FLYDSL (or the config's), which cannot read tilescale operands, and the
      dispatcher's warned fallback reaches the hybrid as it does for ``gemm_fp6``: a FALLBACK row in
      ``dispatch_report()`` and an error under ``PRIMUS_TURBO_STRICT_DISPATCH``.

    An explicit backend choice still wins over the default, as everywhere (``_cat_user_choice``)."""
    default = _CAT_DEFAULT.backend if default_backend is None else BackendType(default_backend)
    if layout == "aiter":
        if default == BackendType.FLYDSL_HYBRID:
            default = BackendType.FLYDSL
    elif _fp6_hybrid_opted_in(default_backend):
        default = BackendType.FLYDSL_HYBRID
    return BackendChoice(backend=default)


def _cat_user_choice(layout: str) -> Optional[BackendChoice]:
    """The user's MXFP6 backend choice as the cat dispatcher takes it. A FLYDSL_HYBRID pin on AITER's layout is the
    FLYDSL entry, the way ``gemm_fp6`` runs the hybrid's aiter entry on that layout (the two return the same bits: the
    native and the hybrid GEMM are bit-identical on AITER's layout, ``test_gemm_fp6_backends.py``): the pin neither
    raises nor falls back, and the inner GEMMs, which read the same pin, run on the hybrid's aiter entry. Every other
    choice is the user's as set."""
    choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP6)
    if layout == "aiter" and choice is not None and choice.backend == BackendType.FLYDSL_HYBRID:
        return BackendChoice(backend=BackendType.FLYDSL, auto_tune=choice.auto_tune)
    return choice


def _cat_choices(default_backend: Optional[int], layout: str):
    """``(default, user choice)`` of one call, the arguments of the dispatcher's ``dispatch``."""
    return _cat_default_choice(default_backend, layout), _cat_user_choice(layout)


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
    kernel (FLYDSL_HYBRID, the only reader of that layout) where it takes the call and the setting opted into the
    hybrid (otherwise the dispatcher's warned fallback reaches it). Operands in the tilescale layout
    (``layout="tilescale"``: see ``gemm_tilescale_impl`` for the shapes and buffers) or in AITER's layout
    (``layout="aiter"``: ``a`` / ``a2`` packed as the ``"aiter"`` A pack, ``b`` / ``b2`` as its B pack); the packs'
    tags are checked (``tag_mxfp6_pack``). The two-GEMM entries need ``M`` a multiple of ``gate.shape[0]``. ``out``,
    ``h`` and ``x`` must not overlap on either layout (``out`` is not ``x``: the update is not in place); the
    two-segment kernel also refuses an operand buffer or scale slab that overlaps ``out`` or ``h`` (they are written
    while the other tiles still read the operands).

    A ``FLYDSL_HYBRID`` pin (``set_gemm_backend``, ``PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid``) or ``default_backend``
    on ``layout="aiter"`` does not run the two-segment kernel, which does not read that layout: it selects the FLYDSL
    entry, silently (no warning; the dispatch report names the FLYDSL entry), and that entry rounds each GEMM's result
    to bf16 before the epilogue adds them, which the kernel's single fp32 accumulator does not do (the results differ
    in the last bf16 bits). Only tilescale operands reach the kernel.

    The tilescale kernel is compiled per shape, ``M`` included, on the first call of each (see ``ts_gemm_a6w6_cat``): a
    variable-``M`` workload, or a CUDA graph capture, needs a warm-up call per ``M`` first.

    A ``layout="tilescale"`` call the two-segment kernel does not take has no backend that can read its operands: it
    raises (``ValueError``), after the dispatcher's own fallback rules (an explicit choice that cannot take it raises,
    as everywhere)."""
    if layout not in _CAT_LAYOUTS:
        raise ValueError(f"layout must be one of {_CAT_LAYOUTS}, got {layout!r}")
    default, choice = _cat_choices(default_backend, layout)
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
        if layout == "tilescale" and choice is not None and choice.backend == BackendType.FLYDSL_HYBRID:
            # a FLYDSL_HYBRID pin fails in the dispatcher as "User specified backend ... cannot handle ...", which
            # does not start with the prefix below and does not say why: add the kernel's reason (a pinned call the
            # kernel takes has none, and its own error is raised as it is)
            why = _hybrid_refusal(
                a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout
            )
            if why is not None:
                raise ValueError(
                    f"gemm_fp6_cat_out_impl: FLYDSL_HYBRID is pinned and cannot handle this call: {why}"
                ) from exc
        if layout == "tilescale" and str(exc).startswith(_NO_COMPATIBLE_BACKEND):
            # the dispatcher only knows that FLYDSL_HYBRID's can_handle said no: ask again for the reason
            why = _hybrid_refusal(
                a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2, layout
            )
            raise ValueError(
                "gemm_fp6_cat_out_impl: the two-segment tilescale kernel does not take this call "
                f"({'FLYDSL_HYBRID cannot handle it' if why is None else why}) and the other backends read "
                "AITER's layout only, so nothing can read the tilescale operands. Pack the operands in AITER's "
                "layout (layout='aiter'), or plan them with mxfp6_cat_supported / mxfp6_gemm_layout, which pick "
                "tilescale only where the kernel takes the shape"
            ) from exc
        if str(exc).startswith(_NO_COMPATIBLE_BACKEND):
            problem = _epilogue_problem(bias, x, gate, out, h)
            if problem is not None:
                raise ValueError(f"gemm_fp6_cat_out_impl: {problem}") from exc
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
