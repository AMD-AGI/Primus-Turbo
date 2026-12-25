###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which kernel runs a dense GEMM. Start here to follow a call to the code that computes it.

::

    turbo.ops.gemm(a, b, ...)                 autograd.py          what is computed, forward and backward
      torch op primus_turbo::gemm_impl        autograd.py          one node of a compiled graph
        dispatch.gemm(...)                    this file            the call as a request: its arguments by name
          _run(dispatcher, default, precision, request)
            dispatcher.choose(...)            -> Choice            which implementation, and why
            dispatcher.run(choice, request)                        records it, then executes it

:func:`_run` is the one way from a call to a kernel, for every precision. Without auto-tune, a call is checked against
the contracts of the Cells once per kind (the dispatcher's ``make_key``): later calls of that kind run what the first
was given, and only a refusal of the Cell has the call checked again. ``choose`` applies five rules, in this order
(``AutoKernelDispatcher.choose`` in ``primus_turbo/kernels/_dispatch.py``):

1. the kernel the user pinned (``set_gemm_backend(kernel=...)``, ``PRIMUS_TURBO_GEMM_BACKEND="BF16:<kernel id>"``):
   that one, or an error that says why it cannot run the call;
2. the backend the user pinned: an implementation of it, or an error;
3. auto-tune, when it is on: the fastest of the implementations that take the call, measured once and then remembered;
4. the default, which ``defaults/<arch>.py`` says for each architecture;
5. any backend that takes the call, with a warning.

The ``Choice`` has the implementation (``impl``), its ``backend``, its ``kernel`` ID, the rule that chose it
(``source``) and where auto-tune had the answer from (``tune``). ``dispatch_report()`` prints the same fields, so what a
report names is what ran.

What the implementations of a precision are, and what each of them takes, is in the file of the precision:
``bf16.py`` (bf16, fp16, fp32), ``fp8.py`` (FP8, MXFP8), ``fp6.py`` (MXFP6) and ``fp4.py`` (MXFP4). ``README.md`` follows
one call from end to end.
"""

from typing import Any, Dict, Optional, Tuple, Type

import torch

import primus_turbo.common.envs as envs
from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity
from primus_turbo.common.mxfp8 import mx1250_only_flydsl, mx1250_out_ok
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.kernels._dispatch import AutoKernelDispatcher, Choice, DispatchSource, _record_dispatch
from primus_turbo.pytorch.ops.gemm import defaults, fp6, fp8
from primus_turbo.pytorch.ops.gemm.bf16 import GEMMKernelDispatcher
from primus_turbo.pytorch.ops.gemm.fp4 import GEMMFP4KernelDispatcher
from primus_turbo.pytorch.ops.gemm.fp6 import GEMMFP6KernelDispatcher
from primus_turbo.pytorch.ops.gemm.fp8 import GEMMFP8KernelDispatcher

__all__ = [
    "adds_mx_into",
    "gemm",
    "gemm_add",
    "gemm_fp4",
    "gemm_fp4_add",
    "gemm_fp6",
    "gemm_fp6_into",
    "gemm_fp8",
    "gemm_fp8_add",
    "gemm_mxfp8_direct",
]


def _run(
    dispatcher: Type[AutoKernelDispatcher],
    default: BackendType,
    precision: PrecisionType,
    request: Dict[str, Any],
) -> Optional[torch.Tensor]:
    """Choose the implementation of a call and execute it. ``precision``: whose pin applies, as the user set it
    (``set_gemm_backend``, else ``PRIMUS_TURBO_GEMM_BACKEND``)."""
    pinned = GlobalBackendManager.get_gemm_backend(precision)
    cells = getattr(dispatcher, "_cells", None)
    if cells is None:
        return dispatcher.run(dispatcher.choose(BackendChoice(backend=default), pinned, request), request)
    key = _kind(dispatcher, default, pinned, request)
    known = None if key is None else dispatcher._chosen.get(key)
    if known is not None:  # a call of this kind was checked: run what it was given
        choice, call = known
        if call is not None:
            request["_worded"] = dispatch_cells.Worded.known(choice.kernel, call)
        try:
            return dispatcher.run(choice, request)
        except dispatch_cells.CellRefused:  # it differs in what the key does not hold: checked below
            del dispatcher._chosen[key]
    # what the call is in the words of the Cells' harness, once for all the steps that ask
    words = request["_worded"] = dispatch_cells.Worded(cells, request)
    choice = dispatcher.choose(BackendChoice(backend=default), pinned, request)
    out = dispatcher.run(choice, request)
    if key is not None:
        if len(dispatcher._chosen) >= _KINDS:
            dispatcher._chosen.clear()
        dispatcher._chosen[key] = (choice, words.memo.get(choice.kernel))
    return out


_KINDS = 4096  # kinds of call whose choice a dispatcher keeps; a process with more starts again


def _kind(dispatcher, default: BackendType, pinned: Optional[BackendChoice], request) -> Optional[tuple]:
    """What a call's choice is kept by, without auto-tune (which keeps its winners itself): the dispatcher's
    ``make_key``, which holds what decides which implementation can run a call, and what the user set (a pin, the
    Cells switched on, ``PRIMUS_TURBO_STRICT_DISPATCH``, which makes a fallback an error)."""
    if GlobalBackendManager.auto_tune_enabled() or torch.compiler.is_compiling():
        return None
    if pinned is not None and pinned.auto_tune:
        return None
    user = None if pinned is None else (pinned.backend, pinned.kernel)
    strict = envs.PRIMUS_TURBO_STRICT_DISPATCH
    return default, user, strict, dispatch_cells.kernel_cells(), dispatcher.make_key(**request)


# ---- what runs when nobody asks for anything else: defaults/<arch>.py, and here what no architecture changes ----

_FP6_DEFAULT = BackendType.AITER


def _default(contract: str, a: torch.Tensor, preferred: Optional[BackendType] = None) -> BackendType:
    """The caller's ``preferred`` backend (``Float8QuantConfig.default_backend``), else the default of the contract on the
    GPU of ``a``. Where a contract has one kernel (``Defaults.single``) nothing else is tried first."""
    here = defaults.of(arch_of(a.get_device()))
    if preferred is not None and contract not in here.single:
        return preferred
    return here.backend[contract]


def _fp4_default(preshuffled: bool, preferred: Optional[BackendType]) -> BackendType:
    """The caller's ``preferred`` backend (``Float4QuantConfig.default_backend``), else AITER for operands in its
    layout, which hipBLASLt refuses, and hipBLASLt for raw ones."""
    return preferred or (BackendType.AITER if preshuffled else BackendType.HIPBLASLT)


# ---- bf16, fp16, fp32 ----


def gemm(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool = False,
) -> torch.Tensor:
    """``op(a) @ op(b)`` in ``out_dtype``, transposed when ``trans_c``."""
    request = dict(a=a, trans_a=trans_a, b=b, trans_b=trans_b, out_dtype=out_dtype, trans_c=trans_c)
    return _run(GEMMKernelDispatcher, _default("gemm", a), PrecisionType.BF16_FP16_FP32, request)


def gemm_add(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    out: torch.Tensor,
) -> None:
    """``out += op(a) @ op(b)`` (transposed when ``trans_c``) in one kernel, its epilogue at beta=1.

    A backend that cannot accumulate does not take the call: pinned, it raises, and auto-tune leaves it
    out. Auto-tune times the candidates on a scratch buffer, so ``out`` is written once, by the winner."""
    request = dict(a=a, trans_a=trans_a, b=b, trans_b=trans_b, out_dtype=out_dtype, trans_c=trans_c)
    request.update(inplace_add_to_out=True, out=out)
    _run(GEMMKernelDispatcher, _default("gemm", a), PrecisionType.BF16_FP16_FP32, request)


# ---- FP8 and MXFP8 ----


def gemm_fp8(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: ScalingGranularity,
    preferred: Optional[BackendType] = None,
) -> torch.Tensor:
    """``op(a) @ op(b)`` of FP8 operands (codes and inverse scales) in ``out_dtype``, transposed when ``trans_c``."""
    request = dict(
        a=a, a_scale_inv=a_scale_inv, trans_a=trans_a, b=b, b_scale_inv=b_scale_inv, trans_b=trans_b
    )
    request.update(out_dtype=out_dtype, trans_c=trans_c, granularity=granularity)
    default = _default(fp8.contract_of(granularity), a, preferred)
    return _run(GEMMFP8KernelDispatcher, default, PrecisionType.FP8, request)


def gemm_fp8_add(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: ScalingGranularity,
    out: torch.Tensor,
    preferred: Optional[BackendType] = None,
) -> None:
    """``out += op(a) @ op(b)`` (transposed when ``trans_c``) in one kernel, its epilogue at beta=1.

    hipBLASLt, the tensorwise Triton Cell and gfx1250's MXFP8 Cell accumulate. Another backend does not take the
    call: pinned, it raises, and auto-tune leaves it out."""
    request = dict(
        a=a, a_scale_inv=a_scale_inv, trans_a=trans_a, b=b, b_scale_inv=b_scale_inv, trans_b=trans_b
    )
    request.update(out_dtype=out_dtype, trans_c=trans_c, granularity=granularity)
    request.update(inplace_add_to_out=True, out=out)
    default = _default(fp8.contract_of(granularity), a, preferred)
    _run(GEMMFP8KernelDispatcher, default, PrecisionType.FP8, request)


def adds_mx_into(out: torch.Tensor) -> bool:
    """Whether gfx1250's MXFP8 GEMM adds into ``out`` in its epilogue: a bf16 or fp32 tensor, contiguous and 16-byte
    aligned, with the Cell's backend the one that runs (no other pinned) and no auto-tune asked for this
    operator."""
    pinned = GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
    return mx1250_only_flydsl(pinned) and mx1250_out_ok(out.shape, None, True, out)


def gemm_mxfp8_direct(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    may_store: bool = False,
) -> Optional[Tuple[torch.Tensor, bool]]:
    """The MXFP8 GEMM (NT, operands in ``block16``) without the steps of :func:`_run`, where they could only end at the
    default: on an architecture where one Cell is all there is for it (``Defaults.single``), with nothing pinned, no
    auto-tune, and operands that Cell takes; ``None`` otherwise. The call is recorded as the dispatcher's.

    Returns the result, a new tensor or ``out`` with the product added, and whether ``out`` was replaced instead,
    which ``may_store`` allows."""
    arch = arch_of(a.device.index)
    here = defaults.of(arch)
    if "gemm_mxfp8" not in here.single:
        return None
    pinned = GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
    if pinned is not None and (pinned.backend is not None or pinned.auto_tune or pinned.kernel is not None):
        return None
    if GlobalBackendManager.auto_tune_enabled():
        return None
    accumulate = out is not None
    if not fp8.block16_takes(a, a_scale_inv, b, b_scale_inv, out_dtype, accumulate, out):
        return None
    backend = here.backend["gemm_mxfp8"]
    kernel_id, _ = defaults.cell(
        arch, GEMMFP8KernelDispatcher._backends[backend].impl.technology, "gemm_mxfp8"
    )
    entry = dispatch_cells.cell_entry(kernel_id, "NT")
    choice = Choice(fp8.CELLS.cell_backend(kernel_id), backend._name_, DispatchSource.DEFAULT, kernel_id)
    request = dict(a=a, b=b, trans_a=False, trans_b=True, trans_c=False, out_dtype=out_dtype)
    request.update(granularity=ScalingGranularity.MX_BLOCKWISE)
    _record_dispatch(GEMMFP8KernelDispatcher, choice, request)
    stored = accumulate and may_store
    return fp8.block16_run(entry, a, a_scale_inv, b, b_scale_inv, out_dtype, out, store=stored), stored


# ---- MXFP6 ----


def gemm_fp6(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    bias: Optional[torch.Tensor] = None,
    layout: str = "aiter",
) -> torch.Tensor:
    """``A[M, K] @ B[N, K].T (+ bias[N])`` on packed operands in ``layout``, into a new ``[M, N]`` tensor."""
    fp6.check(a, a_scale, b, b_scale, m, n, k, out_dtype, granularity, bias, layout)
    if layout == "fp4":
        return _gemm_fp6_as_fp4(a, a_scale, b, b_scale, m, n, k, bias)
    request = dict(a=a, a_scale=a_scale, b=b, b_scale=b_scale, m=m, n=n, k=k, out_dtype=out_dtype)
    request.update(granularity=granularity, bias=bias, layout=layout)
    return _run(GEMMFP6KernelDispatcher, _FP6_DEFAULT, PrecisionType.FP6, request)


def gemm_fp6_into(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    granularity: ScalingGranularity,
    bias: Optional[torch.Tensor] = None,
    layout: str = "aiter",
) -> None:
    """``out[M, N] = A[M, K] @ B[N, K].T (+ bias[N])``: every element of ``out`` is replaced, there is no MXFP6 GEMM
    that adds to it. ``layout="fp4"`` computes into a new tensor and copies it."""
    fp6.check(a, a_scale, b, b_scale, m, n, k, torch.bfloat16, granularity, bias, layout, out)
    if layout == "fp4":
        out.copy_(_gemm_fp6_as_fp4(a, a_scale, b, b_scale, m, n, k, bias))
        return
    request = dict(a=a, a_scale=a_scale, b=b, b_scale=b_scale, m=m, n=n, k=k, out_dtype=torch.bfloat16)
    request.update(granularity=granularity, bias=bias, layout=layout, out=out)
    _run(GEMMFP6KernelDispatcher, _FP6_DEFAULT, PrecisionType.FP6, request)


def _gemm_fp6_as_fp4(a, a_scale, b, b_scale, m: int, n: int, k: int, bias) -> torch.Tensor:
    """An MXFP6 call whose operands were packed as MXFP4 is an MXFP4 GEMM, chosen as any other. A bias is added in a
    second pass, rounding twice."""
    a, a_scale, b, b_scale = fp6.fp4_operands(a, a_scale, b, b_scale, m, n, k)
    mx = ScalingGranularity.MX_BLOCKWISE
    out = gemm_fp4(a, a_scale, False, b, b_scale, True, torch.bfloat16, False, mx)
    if bias is not None:
        out.add_(bias)
    return out


# ---- MXFP4 ----


def gemm_fp4(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: ScalingGranularity,
    preferred: Optional[BackendType] = None,
    preshuffled: bool = False,
) -> torch.Tensor:
    """``op(a) @ op(b)`` of MXFP4 operands in ``out_dtype``, transposed when ``trans_c``. ``preshuffled``: scales and
    ``b`` are already in AITER's layout."""
    request = dict(
        a=a, a_scale_inv=a_scale_inv, trans_a=trans_a, b=b, b_scale_inv=b_scale_inv, trans_b=trans_b
    )
    request.update(out_dtype=out_dtype, trans_c=trans_c, granularity=granularity, preshuffled=preshuffled)
    return _run(GEMMFP4KernelDispatcher, _fp4_default(preshuffled, preferred), PrecisionType.FP4, request)


def gemm_fp4_add(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: ScalingGranularity,
    out: torch.Tensor,
    preferred: Optional[BackendType] = None,
    preshuffled: bool = False,
) -> None:
    """``out += op(a) @ op(b)`` (transposed when ``trans_c``) in one kernel, its epilogue at beta=1: hipBLASLt's.
    Another backend does not take the call: pinned, it raises, and auto-tune leaves it out."""
    request = dict(
        a=a, a_scale_inv=a_scale_inv, trans_a=trans_a, b=b, b_scale_inv=b_scale_inv, trans_b=trans_b
    )
    request.update(out_dtype=out_dtype, trans_c=trans_c, granularity=granularity, preshuffled=preshuffled)
    request.update(inplace_add_to_out=True, out=out)
    _run(GEMMFP4KernelDispatcher, _fp4_default(preshuffled, preferred), PrecisionType.FP4, request)
