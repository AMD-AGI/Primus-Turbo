###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which kernel runs a dense GEMM. Start here to follow a call to the code that computes it.

::

    turbo.ops.gemm(a, b, ...)                 pytorch/ops/gemm/bf16.py       what is computed, forward and backward
      torch op primus_turbo::gemm_impl        pytorch/ops/gemm/bf16.py       one node of a compiled graph
        dispatch.gemm(...)                    this file                      the call as a request: its arguments by name
          _run(dispatcher, default, precision, request)
            dispatcher.dispatch(...)                                         the same for every operator
              dispatcher.choose(...)          -> Choice                      which implementation, and why
              dispatcher.run(choice, request)                                records it, then executes it

:func:`_run` is the one way from a call to a kernel, for every precision. Without auto-tune, a call is checked against
the contracts of the Cells once per kind (the dispatcher's ``make_key``, ``CellDispatcher.dispatch`` in
``primus_turbo/pytorch/core/dispatch/_cells.py``): later calls of that kind run what the first was given. One that adds
into the caller's ``out`` is checked against that choice first and runs once; another is checked again after a refusal
of the Cell. ``choose`` applies five rules, in this order (``AutoKernelDispatcher.choose`` in
``primus_turbo/pytorch/core/dispatch/_select.py``):

1. the kernel the user pinned (``set_gemm_backend(kernel=...)``, ``PRIMUS_TURBO_GEMM_BACKEND="BF16:<kernel id>"``):
   that one, or an error that says why it cannot run the call;
2. the backend the user pinned: an implementation of it, or an error;
3. auto-tune, when it is on: the fastest of the implementations that take the call, measured once and then remembered;
4. the default, which ``policies/<arch>.py`` says for each architecture;
5. any backend that takes the call, with a warning.

The ``Choice`` has the implementation (``impl``), its ``backend``, its ``kernel`` ID, the rule that chose it
(``source``) and where auto-tune had the answer from (``tune``). ``dispatch_report()`` prints the same fields, so what a
report names is what ran.

What the implementations of a precision are, and what each of them takes, is in the file of the precision:
``_bf16.py`` (bf16, fp16, fp32) and ``_fp8.py`` (FP8, MXFP8). ``pytorch/ops/gemm/README.md`` follows one call from
end to end.
"""

from typing import Any, Dict, Optional, Type, Union

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity
from primus_turbo.pytorch.core.dispatch import _cells as dispatch_cells
from primus_turbo.pytorch.core.dispatch._select import AutoKernelDispatcher, stores_allowed
from primus_turbo.pytorch.ops.gemm.dispatch import _fp8 as fp8
from primus_turbo.pytorch.ops.gemm.dispatch import policies
from primus_turbo.pytorch.ops.gemm.dispatch._bf16 import GEMMKernelDispatcher
from primus_turbo.pytorch.ops.gemm.dispatch._fp8 import GEMMFP8KernelDispatcher

__all__ = [
    "adds_mx_into",
    "gemm",
    "gemm_add",
    "gemm_fp8",
    "gemm_fp8_add",
    "mxfp8_operand_format",
    "prefers_nt",
]


def _run(
    dispatcher: Type[AutoKernelDispatcher],
    default: BackendType,
    precision: PrecisionType,
    request: Dict[str, Any],
) -> Union[torch.Tensor, bool]:
    """Choose the implementation of a call and execute it: the product, or for an addition into ``out`` whether the
    kernel stored the product instead. ``precision``: whose pin applies, as the user set it (``set_gemm_backend``, else
    ``PRIMUS_TURBO_GEMM_BACKEND``)."""
    pinned = GlobalBackendManager.get_gemm_backend(precision)
    return dispatcher.dispatch(BackendChoice(backend=default), pinned, **request)


# ---- what runs when nobody asks for anything else: policies/<arch>.py ----


def _default(contract: str, a: torch.Tensor, preferred: Optional[BackendType] = None) -> BackendType:
    """The caller's ``preferred`` backend (``Float8QuantConfig.default_backend``), else the
    default of the contract on the GPU of ``a``; only the default where the contract has one kernel there
    (``Defaults.single``)."""
    here = policies.of(arch_of(a.get_device()))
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

    A Cell takes the call where its manifest takes ``write: add``; another does not: pinned, it raises, and auto-tune
    leaves it out.

    ``may_store``: ``out`` holds nothing the caller needs, so a Cell that also takes the call with ``out`` replaced
    may store the product instead, which saves reading ``out``; only a pinned choice does
    (``_select.stores_allowed``). Returns whether it did: ``True`` says that every element of ``out`` was replaced,
    ``False`` that the product was added to what was there."""
    request = dict(
        a=a, a_scale_inv=a_scale_inv, trans_a=trans_a, b=b, b_scale_inv=b_scale_inv, trans_b=trans_b
    )
    request.update(out_dtype=out_dtype, trans_c=trans_c, granularity=granularity)
    request.update(inplace_add_to_out=True, out=out)
    if stores_allowed(may_store, GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)):
        request["may_store"] = True
    default = _default(fp8.contract_of(granularity), a, preferred)
    return _run(GEMMFP8KernelDispatcher, default, PrecisionType.FP8, request)


# ---- what the front ends ask: how the gradients are best computed, and how the MXFP8 GEMM of a GPU reads ----


def prefers_nt() -> bool:
    """Whether the gradients of an NT product are better computed as NT products of transposed operands on the current
    GPU (``policies/<arch>.py``)."""
    return policies.of(arch_of(torch.cuda.current_device())).gradients_as_nt


def _mxfp8_takes(arch: str) -> Optional[Dict[str, list]]:
    """What the Cell that the MXFP8 GEMM runs on ``arch`` for what the user set takes (``CellDispatcher.takes``)."""
    pinned = GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
    return GEMMFP8KernelDispatcher.takes(arch, "gemm_mxfp8", "NT", pinned)


@torch.compiler.assume_constant_result
def mxfp8_operand_format(device_index: int) -> str:
    """How the MXFP8 GEMM of a GPU reads its operands (``common/operand_format/mx.py``), so that a front end
    quantizes into it: the ``operand_format`` of the kernel it runs (:func:`_mxfp8_takes`), the first where it reads
    several; ``row_major`` where nothing runs it. A compiled graph keeps the answer it was traced
    with."""
    return dispatch_cells.operand_formats(_mxfp8_takes(arch_of(device_index)))[0]


def adds_mx_into(out: torch.Tensor) -> bool:
    """Whether the MXFP8 GEMM of the GPU of ``out`` (the current GPU for a tensor on the host) adds a product into it
    in its epilogue, for what the user set: the Cell it runs (:func:`_mxfp8_takes`) adds into ``out``
    (``_dispatch_cells.adds_into``). False where nothing runs it."""
    return dispatch_cells.adds_into(_mxfp8_takes(arch_of(out.device.index)), out)
