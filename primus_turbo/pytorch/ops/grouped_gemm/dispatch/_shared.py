###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the bf16 / fp16 dispatch (``api.py``) and the FP8 one (``_fp8.py``) of the grouped GEMM share: the library that
runs a contract by default, the pin of a harness, the base of their dispatchers (auto-tune on balanced groups) and the
offsets of the groups. ``api.py`` is what the front ends call, for both."""

import contextlib

import torch

from primus_turbo import kernels
from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.kernels import CellError
from primus_turbo.pytorch.core.dispatch._cells import cell_of
from primus_turbo.pytorch.core.dispatch._select import AutoKernelDispatcher
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import policies


def library_default(arch: str, contract: str, accumulate: bool) -> BackendType:
    """CK where it runs the contract on ``arch`` and the call does not accumulate (CK has no beta=1 epilogue), else
    hipBLASLt. CK runs a contract where ``policies/`` names a Cell of it for CK that can be loaded here (built with CK,
    one of its architectures)."""
    if accumulate:
        return BackendType.HIPBLASLT
    layout = next(iter(_LAYOUTS.get(contract, ())), None)
    found = policies.cell(arch, "ck", contract, layout) if layout is not None else None
    ck = False
    if found is not None:
        cell = cell_of(found[0])
        ck = arch in cell.archs and kernels.available(cell)
    return BackendType.CK if ck else BackendType.HIPBLASLT


# contract -> the layouts of its calls, the one a default is looked up by first
_LAYOUTS = {
    "grouped_gemm": ("NT", "NN"),
    "grouped_gemm_variable_k": ("TN",),
    "grouped_gemm_fp8_tensorwise": ("NT", "NN"),
    "grouped_gemm_fp8_rowwise": ("NT", "NN"),
    "grouped_gemm_fp8_tensorwise_variable_k": ("TN",),
    "grouped_gemm_fp8_rowwise_variable_k": ("TN",),
}


def pinned_for(harness: str, precision: PrecisionType = PrecisionType.BF16_FP16_FP32) -> BackendChoice | None:
    """What the user pinned for the calls of a harness, of the grouped GEMMs of ``precision``. The grouped-M and the
    variable-K GEMM of one signature share the setting, and no Cell runs both: a pinned Cell is that of the calls of its
    own harness, and those of the other go on as if nothing was. A Cell of any other harness stays pinned, and the
    dispatcher refuses it."""
    pinned = GlobalBackendManager.get_grouped_gemm_backend(precision)
    if pinned is None or pinned.kernel is None:
        return pinned
    try:
        own = cell_of(pinned.kernel).harness
    except CellError:
        return pinned  # no such Cell: the dispatcher says so
    pair = own != harness and own.removesuffix("_variable_k") == harness.removesuffix("_variable_k")
    return None if pair else pinned


def group_offs_from_lens(group_lens: torch.Tensor) -> torch.Tensor:
    """``[G + 1]``: where each group starts when they follow each other without gaps, computed on the GPU."""
    assert group_lens.is_cuda, "group_lens must be on CUDA"
    return torch.ops.primus_turbo_cpp_extension.grouped_gemm_compute_offs(group_lens)


def _balanced(group_lens: torch.Tensor, total: int) -> torch.Tensor:
    """``total`` spread evenly over the groups of ``group_lens``."""
    num_groups = int(group_lens.numel())
    if num_groups <= 0:
        return group_lens
    base, rem = divmod(int(total), num_groups)
    out = torch.full((num_groups,), base, dtype=torch.int64, device=group_lens.device)
    if rem:
        out[:rem] += 1
    return out


def _rewritten_call():
    """Marks the profile runs below, whose group layout is not the caller's, so a FlyDSL kernel
    tune on the call's own arguments waits for a real call (see ``runtime.rewritten_call``)."""
    try:
        from primus_turbo.common.flydsl.autotune.runtime import rewritten_call
    except ImportError:
        return contextlib.nullcontext()
    return rewritten_call()


class GroupedDispatcher(AutoKernelDispatcher):
    """Auto-tune of a grouped GEMM: the candidates are timed on balanced groups, whatever the caller's are, because
    the choice is kept for every split of the same shape and an imbalanced one makes the times vary. An
    accumulating call is timed on a scratch buffer, so the caller's ``out`` is written once, by the winner."""

    @staticmethod
    def _grouped_length(kwargs: dict) -> int:
        """What the groups divide: the rows of ``a``."""
        return int(kwargs["a"].size(0))

    @staticmethod
    def _group_step(kwargs: dict) -> int:
        """What the contract of the call has every group's length a multiple of."""
        return 1

    @classmethod
    def _tuning_inputs(cls, kwargs: dict) -> dict:
        step = cls._group_step(kwargs)
        lens = step * _balanced(kwargs["group_lens"], cls._grouped_length(kwargs) // step)
        offs = group_offs_from_lens(lens)
        inputs = {**kwargs, "group_lens": lens, "group_offs": offs}
        inputs.pop("_worded", None)  # worded again: ``out`` and ``may_store`` may be others than the caller's
        if kwargs.get("group_offs_out") is not None:
            inputs["group_offs_out"] = offs
        if kwargs.get("out") is not None:
            inputs.update(out=torch.zeros_like(kwargs["out"]), may_store=False)
        return inputs

    @classmethod
    def profile(cls, backend, **kwargs) -> float:
        with _rewritten_call():
            return super().profile(backend, **kwargs)
