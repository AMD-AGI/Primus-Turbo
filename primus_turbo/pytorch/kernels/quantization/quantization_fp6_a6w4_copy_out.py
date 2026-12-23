###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The one-pass all-gather copy-out of an A6W4 pre-quantized FSDP2 gather, and how to install it.

A group of A6W4 payloads (``quantization_fp6_a6w4_prequant``) holds two kinds of output: the forward planes, gathered like any 1-D
payload, and the dgrad slabs, which FSDP2 concatenates along dim 1 (an ``AllGatherInput(dim=1)`` record) into the K-major dgrad pack
the GEMM reads. Torch's default copy-out function makes two passes over each slab (a rank-major temporary, then a ``cat``), and its
slab rows must be a whole number of bf16 elements, which is the 64-row shard rule of the bf16 payloads. :class:`A6W4CopyOut` is the
function of torch's "Note [All-gather output fn]" contract (``fn(all_gather_output, outputs, *, split_sizes, outer_sizes,
world_size)``) that does the whole group in one pass over the data, for rows of any byte length: the payloads can then be uint8, the
scale rows ``ns / 32`` bytes, and a shard needs only whole 32-row MX blocks (``mxfp6_a6w4_shard_unsupported(...,
one_pass_copy_out=True)``). Layouts it does not cover (the outputs trimmed by an uneven shard, a non-contiguous output, inputs torch
rejects) go to torch's function whole, so the result is byte-for-byte what torch's default writes, for every input
(``tests/pytorch/ops/test_mxfp6_a6w4_copy_out.py`` checks that against the installed torch).

A torch that changes the contract must not break this silently, so the function checks itself: on the first gather of each layout it also
runs torch's default function (the ``fallback``, where the torch has one) into scratch buffers and compares the bytes. On a mismatch it
warns once, and that layout goes to torch's function from then on. The price is one extra copy-out and one comparison per layout, once per
run, and the scratch buffers (one more copy of the group's outputs) for that single gather.

uint8 payloads need this function: with the dim-1 records, torch's default copy-out copies them out slower than the bf16 payloads they replace
(its two-pass path, and a byte view of every output). :func:`install_a6w4_copy_out` installs it on the FSDP param groups that hold A6W4 pre-quantized
weights, and only on those, through the first of these that the installed torch has:

1. ``FSDPModule.set_all_gather_layout(DefaultAllGatherLayout(fn))`` (``torch.distributed.fsdp.experimental``): the layout is the module's,
   so every param group of a module that holds A6W4 weights gets the function (it is byte-equal to torch's for any layout). This is the
   public route, which Primus-Turbo has only run against a stand-in: using it is logged as a warning, and the self-check above is what
   covers it on a real torch;
2. the param group's ``_all_gather_output_fn`` slot, if it exists and takes the contract's keyword arguments;
3. neither: one warning, and torch's default copy-out stays.

:func:`a6w4_copy_out_route` says which one the installed torch has, before any model exists: a framework that builds the payloads decides
``one_pass_copy_out`` with it (``route != "none"``), builds the model, and installs after ``fully_shard``.
"""

import dataclasses
import inspect
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from primus_turbo.common.logger import logger
from primus_turbo.triton.quantization.all_gather_copy_out_kernel import (
    CopyOutConfig,
    CopyOutPlan,
    launch_copy_out,
    plan_copy_out,
    pointer_alignment,
)

try:  # the contract's reference function: the fallback of every layout the kernel does not cover
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
        _default_all_gather_output_fn as _torch_copy_out,
    )
except ImportError:  # a torch without all-gather output functions
    _torch_copy_out = None

__all__ = [
    "A6W4CopyOut",
    "A6W4CopyOutInstall",
    "a6w4_copy_out_route",
    "install_a6w4_copy_out",
]

_SELF_CHECK_FAILED = "self-check failed"

ROUTE_LAYOUT = "set_all_gather_layout"
ROUTE_SLOT = "all_gather_output_fn"
ROUTE_NONE = "none"


class A6W4CopyOut:
    """The one-pass all-gather output function (module docstring). It writes exactly the bytes torch's default function writes into ``outputs``,
    so they need no initial state (FSDP2's own buffers, ``torch.empty``). A call needs the CUDA tensors FSDP2 hands over; ``calls`` counts
    the gathers it served, ``fallback_calls`` those it handed to torch's function (``last_fallback`` says why; each distinct reason also warns
    once). One instance may serve every group.

    The first gather of each layout builds its plan (the segment table, a blocking host-to-device copy), launches it, and, unless
    ``self_check=False`` or the instance has no ``fallback``, compares its bytes with the ``fallback``'s (torch's default function, written into
    scratch buffers): ``layouts_checked`` counts the layouts compared, ``layouts_distrusted`` those that differed (the bytes the function wrote
    are then replaced by the ``fallback``'s, with one warning, and that layout goes to the ``fallback`` from then on). Only the bytes the contract
    writes are compared, so an output larger than its gathered chunks keeps an unspecified tail. Build every plan, with one gather of each layout,
    before a CUDA-graph capture: the first gather of a layout allocates, launches an extra function and synchronizes.

    The cache keeps ``max_plans`` plans and evicts the oldest (one warning). Evicting a plan frees the table a captured CUDA graph reads, so
    keep ``max_plans`` above the number of layouts of a model that captures graphs: a graph whose plan was evicted reads freed memory."""

    def __init__(
        self,
        config: Optional[CopyOutConfig] = None,
        *,
        fallback: Optional[Callable] = _torch_copy_out,
        max_plans: int = 256,
        self_check: bool = True,
    ):
        if max_plans < 1:
            raise ValueError(f"max_plans must be at least 1, got {max_plans}")
        self.config = config if config is not None else CopyOutConfig()
        self._fallback = fallback
        self._max_plans = max_plans
        self._self_check = self_check
        self._plans: Dict[Tuple, CopyOutPlan] = {}
        # layouts compared with the fallback (also those whose plan was evicted since), and those that differed (key -> the reason their gathers report)
        self._checked: set = set()
        self._distrusted: Dict[Tuple, str] = {}
        self._evicted_warned = False
        self.calls = 0
        self.fallback_calls = 0
        self.last_fallback: Optional[str] = None
        self.layouts_checked = 0
        self.layouts_distrusted = 0
        self._warned = set()

    @property
    def fast_calls(self) -> int:
        return self.calls - self.fallback_calls

    def __call__(
        self,
        all_gather_output: torch.Tensor,
        outputs: Sequence[torch.Tensor],
        *,
        split_sizes: Sequence[int],
        outer_sizes: Sequence[int],
        world_size: int,
    ) -> None:
        self.calls += 1
        reason = self._copy_out(all_gather_output, outputs, split_sizes, outer_sizes, world_size)
        if reason is None:
            return
        self.fallback_calls += 1
        self.last_fallback = reason
        # a taken fallback is never silent, and a layout that repeats warns once
        if reason not in self._warned:
            self._warned.add(reason)
            if reason.startswith(_SELF_CHECK_FAILED):
                message = (
                    f"A6W4 one-pass copy-out: {reason}. This layout goes to torch's default all-gather output function from now on (torch "
                    "changed the contract, or the kernel is wrong for it)."
                )
            else:
                message = (
                    f"A6W4 one-pass copy-out: a gather ({reason}) goes to torch's default all-gather output function (the same bytes, written "
                    "more slowly)"
                )
            warnings.warn(message, RuntimeWarning)
        if self._fallback is None:
            raise RuntimeError(
                f"the one-pass copy-out does not cover this layout ({reason}) and this torch has no default all-gather output function"
            )
        self._fallback(
            all_gather_output,
            outputs,
            split_sizes=split_sizes,
            outer_sizes=outer_sizes,
            world_size=world_size,
        )

    def _copy_out(self, ag, outputs, split_sizes, outer_sizes, world) -> Optional[str]:
        """Run the kernel; ``None``, or why the layout is not the kernel's."""
        if ag.dtype != torch.uint8 and any(o.dtype != ag.dtype for o in outputs):
            return (
                f"a {ag.dtype} all-gather buffer with outputs of another dtype (torch's function rejects it)"
            )
        if not ag.is_cuda:
            return "the all-gather buffer is not on a GPU"
        if world <= 1:
            return "one rank"
        if not ag.is_contiguous():
            return "non-contiguous all-gather buffer"
        if ag.numel() != world * sum(split_sizes):
            return "the all-gather buffer is not the world size times the split sizes"
        nbytes, items, aligns = [], [], []
        for o in outputs:
            if not o.is_contiguous():
                return "non-contiguous output"
            if o.device != ag.device:
                return "an output on another device than the all-gather buffer"
            nbytes.append(o.numel() * o.element_size())
            items.append(o.element_size())
            aligns.append(pointer_alignment(o.data_ptr()))
        src_align = pointer_alignment(ag.data_ptr())
        key = (
            world,
            ag.element_size(),
            tuple(split_sizes),
            tuple(outer_sizes),
            tuple(nbytes),
            tuple(items),
            src_align,
            tuple(aligns),
            ag.device,
        )
        distrusted = self._distrusted.get(key)
        if distrusted is not None:
            return distrusted
        plan = self._plans.get(key)
        if plan is not None:
            launch_copy_out(plan, self.config, ag, outputs, world)
            return None
        plan, reason = plan_copy_out(
            self.config,
            world,
            ag.element_size(),
            split_sizes,
            outer_sizes,
            nbytes,
            items,
            src_align,
            aligns,
            ag.device,
        )
        if plan is None:
            return reason
        if self._self_check and self._fallback is not None and key not in self._checked:
            reason = self._launch_and_check(plan, ag, outputs, split_sizes, outer_sizes, world, nbytes)
            self._checked.add(key)
            self.layouts_checked += 1
            if reason is not None:
                self._distrusted[key] = reason
                self.layouts_distrusted += 1
                return reason
        else:
            launch_copy_out(plan, self.config, ag, outputs, world)
        if len(self._plans) >= self._max_plans:
            del self._plans[next(iter(self._plans))]  # the oldest plan
            if not self._evicted_warned:
                self._evicted_warned = True
                warnings.warn(
                    f"A6W4 one-pass copy-out: the plan cache is full ({self._max_plans} layouts) and a new layout evicts the oldest plan. A "
                    "model that cycles through more layouts than that plans again on every gather (a blocking host-to-device copy), and a "
                    "CUDA graph captured with an evicted plan reads freed memory: raise max_plans above the number of layouts.",
                    RuntimeWarning,
                )
        self._plans[key] = plan
        return None

    def _launch_and_check(self, plan, ag, outputs, split_sizes, outer_sizes, world, nbytes) -> Optional[str]:
        """The first gather of a layout: the reference function writes scratch buffers, the plan launches into the real outputs, and the bytes the
        contract writes are compared. ``None`` when equal, else the reason (the real outputs then hold the plan's bytes: the caller has the
        fallback overwrite them)."""
        scratch = [torch.empty_like(o) for o in outputs]
        # the reference first: it raises what torch raises on an input torch rejects, before anything is written
        self._fallback(ag, scratch, split_sizes=split_sizes, outer_sizes=outer_sizes, world_size=world)
        launch_copy_out(plan, self.config, ag, outputs, world)
        for i, (out, ref) in enumerate(zip(outputs, scratch)):
            # the contract writes this prefix of the output
            n = min(nbytes[i], world * split_sizes[i] * ag.element_size())
            if n == 0:
                continue
            got = out.reshape(-1).view(torch.uint8)[:n]
            want = ref.reshape(-1).view(torch.uint8)[:n]
            if not torch.equal(got, want):
                return f"{_SELF_CHECK_FAILED}: output {i} differs from torch's default function in {int((got != want).sum())} of {n} bytes"
        return None


# ------------------------------------------------------------------------------------------------------------------ install


def _accepts_contract(fn: Callable) -> bool:
    """Whether ``fn`` can be called as torch's "Note [All-gather output fn]" says: two positional arguments and the keywords."""
    try:
        inspect.signature(fn).bind(None, None, split_sizes=None, outer_sizes=None, world_size=None)
    except (TypeError, ValueError):
        return False
    return True


def _layout_class():
    """``torch.distributed.fsdp.experimental.DefaultAllGatherLayout``, or ``None``."""
    try:
        from torch.distributed.fsdp.experimental import DefaultAllGatherLayout
    except ImportError:
        return None
    return DefaultAllGatherLayout


def a6w4_copy_out_route() -> str:
    """Which way the installed torch lets a copy-out function in (module docstring): ``"set_all_gather_layout"``, ``"all_gather_output_fn"``
    or ``"none"``. The slot's route is judged from the function that reads it, so the answer is the same before and after a model is
    sharded; :func:`install_a6w4_copy_out` checks each param group's slot when it installs.

    ``"set_all_gather_layout"`` is taken exactly when ``FSDPModule`` has that method, and ``reset_fsdp2_gather_layout``
    (``primus_turbo.pytorch.dist.fsdp2``, which a recipe calls when it changes the gathered payloads, as the FP8 switch
    does) refuses a torch that has it with ``FSDP2GatherLayoutError``: on such a torch a recipe that calls the reset
    cannot use this route until the reset knows that method's layout state."""
    try:
        from torch.distributed.fsdp import FSDPModule
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives
    except ImportError:
        return ROUTE_NONE
    if hasattr(FSDPModule, "set_all_gather_layout") and _layout_class() is not None:
        return ROUTE_LAYOUT
    reader = getattr(_fsdp_collectives, "foreach_all_gather_copy_out", None)
    reference = getattr(_fsdp_collectives, "_default_all_gather_output_fn", None)
    if (
        reader is not None
        and "all_gather_output_fn" in inspect.signature(reader).parameters
        and reference is not None
        and _accepts_contract(reference)
    ):
        return ROUTE_SLOT
    return ROUTE_NONE


@dataclasses.dataclass(frozen=True)
class A6W4CopyOutInstall:
    """What :func:`install_a6w4_copy_out` did."""

    route: str  #: the route taken: ``"set_all_gather_layout"``, ``"all_gather_output_fn"`` or ``"none"``
    copy_out: Optional[Callable]  #: the function installed (``None`` when no group runs it)
    groups: int  #: param groups that hold A6W4 pre-quantized weights
    hooked: int  #: of those, the groups that now run ``copy_out``

    def summary(self) -> str:
        return f"A6W4 one-pass copy-out: route {self.route}, {self.hooked} of {self.groups} A6W4 param groups"


def _a6w4_groups(
    model: torch.nn.Module, is_a6w4_shard: Callable[[torch.Tensor], bool]
) -> Optional[List[Tuple[Any, List[Any]]]]:
    """``(FSDP module, its param groups that hold A6W4 weights)`` for every FSDP module of ``model`` that has one (the first of the modules that
    share one FSDP state, after ``fully_shard([m1, m2])``); ``None`` when a module's FSDP state does not list its param groups
    (``_fsdp_param_groups``, or ``_fsdp_param_group`` of a torch with one group per module): a torch that changed that finds nothing, so
    installs nothing."""
    from torch.distributed.fsdp import FSDPModule

    found = []
    seen = {}  # id -> state, which keeps each alive: modules that share one state (``fully_shard([m1, m2])``) have one set of groups, counted once
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        state = module._get_fsdp_state()
        if id(state) in seen:
            continue
        seen[id(state)] = state
        if hasattr(state, "_fsdp_param_groups"):
            param_groups = list(state._fsdp_param_groups)
        elif hasattr(state, "_fsdp_param_group"):  # a torch with one param group per module
            param_groups = [] if state._fsdp_param_group is None else [state._fsdp_param_group]
        else:
            return None
        groups = [
            g for g in param_groups if any(is_a6w4_shard(p.sharded_param.to_local()) for p in g.fsdp_params)
        ]
        if groups:
            found.append((module, groups))
    return found


def install_a6w4_copy_out(
    model: torch.nn.Module,
    is_a6w4_shard: Callable[[torch.Tensor], bool],
    *,
    copy_out: Optional[Callable] = None,
) -> A6W4CopyOutInstall:
    """Run ``copy_out`` (default: a new :class:`A6W4CopyOut`) as the all-gather output function of the FSDP param groups of ``model`` that hold
    A6W4 pre-quantized weights, through the route :func:`a6w4_copy_out_route` names; every other group keeps torch's default (on the layout
    route the layout is the FSDP module's, so a module that holds an A6W4 group has all its groups on ``copy_out``, which writes torch's bytes for any
    layout; ``groups`` and ``hooked`` count the A6W4 groups). Call it after
    ``fully_shard`` and before the first forward (FSDP2 takes a layout only before the first all-gather).

    ``is_a6w4_shard(local_shard)`` says whether a sharded parameter, given as its local tensor, is an A6W4 pre-quantized weight (the
    framework's shard-weight class): a group holds A6W4 weights if any of its parameters is one. Returns the :class:`A6W4CopyOutInstall`
    that says which route was taken and how many groups run the function (modules that share one FSDP state count once); without a route,
    or for a group whose slot is missing or does not take the contract, one warning is issued and those groups keep torch's default function
    (correct for any payloads, but slower on uint8 ones than on the bf16 payloads: build the payloads with ``one_pass_copy_out=False`` then).

    ``hooked`` says the function is installed, not that this torch calls it: a torch that keeps the slot but stops reading it would run torch's
    default silently. After the first training step, check that ``report.copy_out.calls > 0`` (and ``layouts_distrusted == 0``). The public
    route (``set_all_gather_layout``) is logged as a warning when it is used: it has not been run against a real torch here, and the
    function's self-check against torch's default function covers it."""
    route = a6w4_copy_out_route()
    found = _a6w4_groups(model, is_a6w4_shard)
    if found is None:
        warnings.warn(
            "A6W4 one-pass copy-out: this torch's FSDP2 modules do not list their param groups (FSDPState._fsdp_param_groups), so none can be "
            "found: torch's default all-gather copy-out stays everywhere. A6W4 payloads built with one_pass_copy_out=True copy out slower there than "
            "the bf16 ones: build them with one_pass_copy_out=False.",
            RuntimeWarning,
        )
        return A6W4CopyOutInstall(route=ROUTE_NONE, copy_out=None, groups=0, hooked=0)
    total = sum(len(groups) for _, groups in found)
    copy_out = copy_out if copy_out is not None else A6W4CopyOut()
    hooked = 0
    if route == ROUTE_LAYOUT:
        layout_cls = _layout_class()
        for module, groups in found:
            module.set_all_gather_layout(layout_cls(copy_out))
            hooked += len(groups)
        if hooked:
            checked = (
                "its first gather of each layout is compared with torch's default function"
                if getattr(copy_out, "_self_check", False)
                and getattr(copy_out, "_fallback", None) is not None
                else "it is NOT self-checked here (no reference function, or the check is off)"
            )
            logger.warning(
                f"A6W4 one-pass copy-out: installed through FSDPModule.set_all_gather_layout, the public route of this torch ({hooked} A6W4 "
                f"param groups). Primus-Turbo has only run that route against a stand-in; {checked}. Check that copy_out.calls grows.",
                once=True,
                rank=0,
            )
    elif route == ROUTE_SLOT:
        for _, groups in found:
            for group in groups:
                slot = getattr(group, "_all_gather_output_fn", None)
                if slot is not None and _accepts_contract(slot):
                    group._all_gather_output_fn = copy_out
                    hooked += 1
    if hooked < total:
        warnings.warn(
            f"A6W4 one-pass copy-out: {total - hooked} of {total} A6W4 param groups keep torch's default all-gather copy-out "
            f"(route {route!r}: this torch has no way to install an output function there, or the group's slot is missing). "
            "A6W4 payloads built with one_pass_copy_out=True copy out slower there than the bf16 ones: build them with one_pass_copy_out=False.",
            RuntimeWarning,
        )
    return A6W4CopyOutInstall(route=route, copy_out=copy_out if hooked else None, groups=total, hooked=hooked)
