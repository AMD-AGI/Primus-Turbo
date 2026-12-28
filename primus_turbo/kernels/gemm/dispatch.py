###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which kernel runs a dense GEMM. Start here to follow a call to the code that computes it.

::

    turbo.ops.gemm(a, b, ...)                 pytorch/ops/gemm/autograd.py   what is computed, forward and backward
      torch op primus_turbo::gemm_impl        pytorch/ops/gemm/autograd.py   one node of a compiled graph
        dispatch.gemm(...)                    this file                      the call as a request: its arguments by name
          _run(dispatcher, default, precision, request)
            dispatcher.dispatch(...)                                         the same for every operator
              dispatcher.choose(...)          -> Choice                      which implementation, and why
              dispatcher.run(choice, request)                                records it, then executes it

:func:`_run` is the one way from a call to a kernel, for every precision. Without auto-tune, a call is checked against
the contracts of the Cells once per kind (the dispatcher's ``make_key``, ``CellDispatcher.dispatch`` in
``primus_turbo/kernels/_dispatch_cells.py``): later calls of that kind run what the first was given. One that adds into
the caller's ``out`` is checked against that choice first and runs once; another is checked again after a refusal of the
Cell. ``choose`` applies five rules, in this order (``AutoKernelDispatcher.choose`` in
``primus_turbo/kernels/_dispatch.py``):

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
``dispatch_bf16.py`` (bf16, fp16, fp32), ``dispatch_fp8.py`` (FP8, MXFP8), ``dispatch_fp6.py`` (MXFP6) and
``dispatch_fp4.py`` (MXFP4). ``pytorch/ops/gemm/README.md`` follows one call from end to end.
"""

from typing import Any, Dict, Optional, Type

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.kernels._dispatch import AutoKernelDispatcher
from primus_turbo.kernels.gemm import defaults
from primus_turbo.kernels.gemm import dispatch_fp4 as fp4
from primus_turbo.kernels.gemm import dispatch_fp6 as fp6
from primus_turbo.kernels.gemm import dispatch_fp8 as fp8
from primus_turbo.kernels.gemm.dispatch_bf16 import GEMMKernelDispatcher
from primus_turbo.kernels.gemm.dispatch_fp4 import GEMMFP4KernelDispatcher
from primus_turbo.kernels.gemm.dispatch_fp6 import GEMMFP6KernelDispatcher
from primus_turbo.kernels.gemm.dispatch_fp8 import GEMMFP8KernelDispatcher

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
    "mxfp8_operand_format",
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
    return dispatcher.dispatch(BackendChoice(backend=default), pinned, **request)


# ---- what runs when nobody asks for anything else: defaults/<arch>.py ----


def _default(contract: str, a: torch.Tensor, preferred: Optional[BackendType] = None) -> BackendType:
    """The caller's ``preferred`` backend (``Float8QuantConfig.default_backend``, ``Float4QuantConfig``'s), else the
    default of the contract on the GPU of ``a``. Where a contract has one kernel (``Defaults.single``) nothing else is
    tried first."""
    here = defaults.of(arch_of(a.get_device()))
    if preferred is not None and contract not in here.single:
        return preferred
    return here.backend[contract]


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
    may_store: bool = False,
) -> bool:
    """``out += op(a) @ op(b)`` (transposed when ``trans_c``) in one kernel, its epilogue at beta=1.

    hipBLASLt, the tensorwise Triton Cell and gfx1250's MXFP8 Cell accumulate. Another backend does not take the
    call: pinned, it raises, and auto-tune leaves it out.

    ``may_store``: ``out`` holds nothing the caller needs, so a Cell that also takes the call with ``out`` replaced
    may store the product instead, which saves reading ``out``. Returns whether it did: ``True`` says that every
    element of ``out`` was replaced, ``False`` that the product was added to what was there."""
    request = dict(
        a=a, a_scale_inv=a_scale_inv, trans_a=trans_a, b=b, b_scale_inv=b_scale_inv, trans_b=trans_b
    )
    request.update(out_dtype=out_dtype, trans_c=trans_c, granularity=granularity)
    request.update(inplace_add_to_out=True, out=out)
    if may_store:
        request["may_store"] = True
    default = _default(fp8.contract_of(granularity), a, preferred)
    return _run(GEMMFP8KernelDispatcher, default, PrecisionType.FP8, request) is True


# ---- what the front ends ask before they quantize: the MXFP8 GEMM of a GPU ----


def _mxfp8_takes(arch: str) -> Optional[Dict[str, list]]:
    """What the kernel that the MXFP8 GEMM runs on ``arch`` for what the user set takes: a Cell's ``takes``, or a
    library's ``TAKES`` (``CellDispatcher.takes``)."""
    pinned = GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
    return GEMMFP8KernelDispatcher.takes(arch, "gemm_mxfp8", "NT", pinned)


@torch.compiler.assume_constant_result
def mxfp8_operand_format(device_index: int) -> str:
    """How the MXFP8 GEMM of a GPU reads its operands (``common/operand_format/mx.py``), so that a front end
    quantizes into it: the ``operand_format`` of the kernel it runs (:func:`_mxfp8_takes`), the first where it reads
    several; ``row_major`` for a library, and where nothing runs it. A compiled graph keeps the answer it was traced
    with."""
    return dispatch_cells.operand_formats(_mxfp8_takes(arch_of(device_index)))[0]


def adds_mx_into(out: torch.Tensor) -> bool:
    """Whether the MXFP8 GEMM of the GPU of ``out`` (the current GPU for a tensor on the host) adds a product into it
    in its epilogue, for what the user set: the kernel it runs (:func:`_mxfp8_takes`), a Cell or a library, adds into
    ``out`` (``_dispatch_cells.adds_into``). False where nothing runs it."""
    return dispatch_cells.adds_into(_mxfp8_takes(arch_of(out.device.index)), out)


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
    return _run(GEMMFP6KernelDispatcher, _default("gemm_mxfp6", a), PrecisionType.FP6, request)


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
    _run(GEMMFP6KernelDispatcher, _default("gemm_mxfp6", a), PrecisionType.FP6, request)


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
    default = _default(fp4.contract_of(preshuffled), a, preferred)
    return _run(GEMMFP4KernelDispatcher, default, PrecisionType.FP4, request)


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
    default = _default(fp4.contract_of(preshuffled), a, preferred)
    _run(GEMMFP4KernelDispatcher, default, PrecisionType.FP4, request)
