###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Reset of FSDP2's per-parameter all-gather state after a parameter's gather payloads change.

FSDP2 sizes a parameter's all-gather outputs on the first all-gather and keeps them: for a parameter whose
local tensor defines ``fsdp_pre_all_gather`` / ``fsdp_post_all_gather`` the payloads that first call returned
(how many, their dtypes and sizes) fix the outputs, the unsharded parameter and the extension's bookkeeping
for the rest of the run. A parameter whose local tensor changes what ``fsdp_pre_all_gather`` returns in the
middle of training (for example a format switch that gathers three payloads instead of four) fails at the
next all-gather, or gathers into outputs of the old layout. :func:`reset_fsdp2_gather_layout` clears exactly
that state so the next all-gather builds it again from the new payloads.

torch has no public way to do this. Checked on torch 2.16.0a0 (``FSDPModule`` has no
``set_all_gather_layout`` there; the all-gather layout contract of pytorch/pytorch#199726 was closed, and the
open drafts of it define how the *collective's* output is laid out and refuse replacement while unsharded
parameters are live, not a change of an extension parameter's payloads). So the reset works on FSDP2's
per-parameter objects: it drops the all-gather outputs and the unsharded parameter, and rebuilds the
extension state with torch's own ``FSDPParam._init_extensions()``, the function FSDP2 itself runs when it
creates the parameter. That covers every layout of the extension state torch has had (``_extensions_data``
in 2.11 and 2.14; ``_extensions_data`` plus ``_release_all_gather_outputs_after_post_all_gather`` in 2.15;
``_all_gather_metadata`` with the ``_extension_*`` layout cache in 2.16) and runs torch's own validation of
the new hooks. Where FSDP2 also decides which parameters let autograd leave their gradient in the compute dtype
(torch 2.16: ``FSDPParam.defers_grad_upcast``, never true for a weight with all-gather hooks, whose backward may
read ``grad_dtype``), it does so at lazy init and again, for the whole group, on an explicit
``FSDPModule.unshard()``, but not in the group's own pre-forward unshard. So the reset decides again for the
parameters it resets, and a weight that changes between a plain tensor and an extension gets the decision of its
new kind. Nothing is patched. On a torch whose internals look different (no ``_init_extensions``, or a
``FSDPModule.set_all_gather_layout``, which means FSDP2 holds layout state this reset does not know) the call
raises :class:`FSDP2GatherLayoutError` naming what is missing; it never silently does nothing.

When to call it: at a step boundary, after the backward of a synchronised step and the optimizer step,
before the next forward, on every rank at the same point. Never between a forward and its backward (the
backward needs the unsharded parameter the forward used; FSDP2 records a forward under ``no_grad`` the same
way as one that will get a backward, so this is not detected, and the backward then fails in autograd).
Accumulated gradients that exist only on the unsharded parameter (a no-sync microbatch) would be lost, so
the call refuses them. Anything a framework attached to the unsharded parameter object (``main_grad``,
``grad_added_to_main_grad``, hooks) is dropped with it, because that object is rebuilt. A ``torch.compile``
region that reads the unsharded parameter recompiles once if its class or dtype changes.

The parameters must be sharded and idle: the helper calls ``module.reshard()`` first (``reshard=True``) and
refuses a group with an all-gather in flight or in the middle of forward / backward. A ``reshard_after_forward``
that is an integer (a post-forward shard of a smaller world) is not supported. It works on a 1-D mesh and on
an HSDP mesh, with ``reshard_after_forward`` true or false, eager or compiled (FSDP2's hooks run outside the
compiled region), and on modules wrapped together (``fully_shard([m1, m2])``) or with several parameter groups.
"""

from collections.abc import Callable, Iterable
from typing import Any, Optional, Union

import torch
from torch import nn

__all__ = ["FSDP2GatherLayoutError", "reset_fsdp2_gather_layout"]


class FSDP2GatherLayoutError(RuntimeError):
    """The reset cannot be done: this torch's FSDP2 internals are not the ones it knows, or the parameters are not idle and sharded."""


def _fail(message: str, cause: Optional[BaseException] = None) -> None:
    error = FSDP2GatherLayoutError(f"{message} (torch {torch.__version__})")
    if cause is None:
        raise error
    raise error from cause


def _fsdp2_internals():
    """The FSDP2 classes the reset reads, checked once per call (a missing one is a clear error, not an ImportError)."""
    try:
        from torch.distributed.fsdp import FSDPModule
        from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
        from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam, ShardedState
    except ImportError as exc:
        _fail(f"reset_fsdp2_gather_layout needs torch's FSDP2 (fully_shard) internals: {exc}")
    if hasattr(FSDPModule, "set_all_gather_layout"):
        _fail(
            "FSDPModule.set_all_gather_layout exists: FSDP2 keeps all-gather layout state that this reset does not "
            "know, and it has not been checked against it"
        )
    for name in ("init_all_gather_outputs", "init_unsharded_param", "_init_extensions"):
        if not callable(getattr(FSDPParam, name, None)):
            _fail(f"FSDPParam.{name} is missing: FSDP2 builds the all-gather state differently on this torch")
    return FSDPModule, TrainingState, ShardedState


def _name(fsdp_param) -> str:
    """The parameter's name for messages: its FQN once FSDP2 knows it, else its unprefixed name (safe on any state)."""
    fqn = getattr(fsdp_param, "_param_fqn", None)
    if fqn:
        return str(fqn)
    return str(getattr(getattr(fsdp_param, "_module_info", None), "param_name", "<parameter>"))


def _local_tensor(fsdp_param) -> torch.Tensor:
    """The sharded parameter's local tensor (the one whose ``fsdp_pre_all_gather`` is called)."""
    if hasattr(fsdp_param, "_sharded_local_tensor"):
        return fsdp_param._sharded_local_tensor
    local = getattr(getattr(fsdp_param, "sharded_param", None), "_local_tensor", None)
    if local is None:
        _fail(
            f"cannot find the local tensor of {_name(fsdp_param)} "
            "(neither FSDPParam._sharded_local_tensor nor sharded_param._local_tensor exists)"
        )
    return local


def _has_or_had_extension(fsdp_param) -> bool:
    """Whether the parameter gathers payloads of its own now, or holds extension state from when it did.

    The second half matters for a weight that switches from an extension to a plain tensor: its all-gather
    outputs (more than one) and its extension bookkeeping are stale and have to go too. Torch 2.16 clears
    ``_all_gather_metadata`` after every ``fsdp_post_all_gather``, so at a step boundary the signals there are
    ``_extension_all_gather_output_layouts`` (it persists), the number of outputs and the inner tensors.
    """
    if hasattr(_local_tensor(fsdp_param), "fsdp_pre_all_gather"):
        return True
    outputs = getattr(fsdp_param, "all_gather_outputs", [])
    if not isinstance(outputs, list):  # an unknown torch: say so, whether or not the weight ends up selected
        _fail(
            f"cannot look at the all-gather state of {_name(fsdp_param)}: all_gather_outputs is a "
            f"{type(outputs).__name__}, expected a list"
        )
    metadata = getattr(fsdp_param, "_all_gather_metadata", None)  # torch 2.16: in flight only
    layouts = getattr(fsdp_param, "_extension_all_gather_output_layouts", None)  # torch 2.16: persists
    return (
        hasattr(fsdp_param, "_extensions_data")  # torch 2.11 to 2.15
        or metadata is not None
        or layouts is not None
        or len(outputs) > 1
        or bool(getattr(fsdp_param, "_unsharded_inner_tensors", ()))
    )


def _param_groups(state) -> list:
    """Every parameter group of an FSDP state: ``_fsdp_param_groups`` (torch 2.14 and later; ``_fsdp_param_group`` is a property over it that raises for more than one group), else the single ``_fsdp_param_group``."""
    if hasattr(state, "_fsdp_param_groups"):
        groups = state._fsdp_param_groups
        if not isinstance(groups, (list, tuple)):
            _fail("FSDPState._fsdp_param_groups is not a list")
        return list(groups)
    if hasattr(state, "_fsdp_param_group"):
        group = state._fsdp_param_group
        return [] if group is None else [group]
    _fail("FSDPState has neither _fsdp_param_groups nor _fsdp_param_group")


def _check_fsdp_param(fsdp_param, ShardedState) -> None:
    """Raise unless ``fsdp_param`` has every attribute the reset touches, with the expected type."""
    problems = []

    def need(name: str, kind: Any, expected: str) -> None:
        if not hasattr(fsdp_param, name):
            problems.append(f"{name} is missing")
        elif not isinstance(getattr(fsdp_param, name), kind):
            problems.append(f"{name} is a {type(getattr(fsdp_param, name)).__name__}, expected {expected}")

    need("all_gather_outputs", list, "a list")
    need("sharded_state", ShardedState, "a ShardedState")
    need("sharded_param", nn.Parameter, "an nn.Parameter")
    if hasattr(fsdp_param, "all_gather_outputs") and isinstance(fsdp_param.all_gather_outputs, list):
        if not all(isinstance(t, torch.Tensor) for t in fsdp_param.all_gather_outputs):
            problems.append("all_gather_outputs holds something that is not a tensor")
    if hasattr(fsdp_param, "_unsharded_param"):
        need("_unsharded_param", nn.Parameter, "an nn.Parameter")
    if not callable(getattr(fsdp_param, "_init_extensions", None)):
        problems.append("_init_extensions is missing")
    if problems:
        _fail(f"cannot reset the all-gather state of {_name(fsdp_param)}: " + "; ".join(problems))


def _pending_gradient(fsdp_param) -> Optional[str]:
    """What gradient state of a microbatch without gradient synchronisation this parameter holds, or None.

    ``set_requires_gradient_sync(False)`` and ``reduce_grads=False`` leave the gradient on the unsharded parameter,
    which the reset drops (torch 2.16 always keeps it there; 2.11 and 2.14 do when ``reduce_dtype`` is None). With a
    ``reduce_dtype`` 2.11 and 2.14 move it to ``FSDPParam.unsharded_accumulated_grad``, which the reset leaves alone
    (measured: it survives), and which 2.16 maps to the same leaf gradient. It is refused as well: a reset in the
    middle of gradient accumulation is outside the contract, whatever the torch version keeps it in.
    """
    leaf = getattr(fsdp_param, "_unsharded_param", None)
    if leaf is not None and getattr(leaf, "grad", None) is not None:
        return "its unsharded parameter holds a gradient that was not reduced yet"
    if getattr(fsdp_param, "unsharded_accumulated_grad", None) is not None:
        return "it holds an accumulated unsharded gradient that was not reduced yet"
    return None


def _grad_upcast_deferral(group, chosen: list) -> Optional[list]:
    """The group's ``_fsdp_params_deferring_grad_upcast`` as it has to be once the parameters in ``chosen`` have their new local tensors, or None if there is nothing to change.

    Torch 2.16 decides which parameters let autograd leave their gradient in the compute dtype
    (``FSDPParam.defers_grad_upcast``) at lazy init and again, for the whole group, on an explicit
    ``FSDPModule.unshard()``, but not in the group's own pre-forward unshard. The decision depends on the local
    tensor: not for a weight with all-gather hooks, whose backward may read ``grad_dtype``. A weight that switches
    between a plain tensor and an extension would keep the old kind's decision, and an extension's unsharded
    parameter would get ``grad_dtype=None``. The answer is the group's list with the chosen parameters decided again
    (torch's own property, the group's order); the others keep their membership. None where torch has no such list
    (2.11, 2.14, 2.15), or before the first forward, when lazy init has not run and will decide from the current
    local tensors.
    """
    current = getattr(group, "_fsdp_params_deferring_grad_upcast", None)
    if current is None:
        return None
    if not isinstance(current, list):
        _fail("FSDPParamGroup._fsdp_params_deferring_grad_upcast is not a list")
    if not all(hasattr(fp, name) for fp in chosen for name in ("orig_dtype", "param_dtype", "reduce_dtype")):
        return None
    for fp in chosen:
        if not hasattr(type(fp), "defers_grad_upcast"):
            _fail(
                f"FSDPParam.defers_grad_upcast is missing for {_name(fp)}, but its group keeps "
                "_fsdp_params_deferring_grad_upcast: FSDP2 decides the gradient upcast differently on this torch"
            )
    chosen_ids = {id(fp) for fp in chosen}
    kept_ids = {id(fp) for fp in current}
    try:
        return [
            fp
            for fp in group.fsdp_params
            if (fp.defers_grad_upcast if id(fp) in chosen_ids else id(fp) in kept_ids)
        ]
    except Exception as exc:  # noqa: BLE001 - before anything changed: a clear error, not a raw one
        _fail(
            f"cannot decide the gradient upcast of the parameters to reset: {type(exc).__name__}: {exc}", exc
        )


def _targets(module, select, FSDPModule):
    """``[(FSDPModule, [(group, [FSDPParam])])]``: per FSDP state under ``module`` (once, however many modules share it), every parameter group and the parameters of it the reset applies to."""
    roots = [module] if isinstance(module, nn.Module) else list(module)
    seen_states, seen_groups, seen_params, targets = set(), set(), set(), []
    for root in roots:
        if not isinstance(root, nn.Module):
            _fail(f"expected an nn.Module or an iterable of modules, got {type(root).__name__}")
        for sub in root.modules():
            if not isinstance(sub, FSDPModule):
                continue
            state = sub._get_fsdp_state()
            if id(state) in seen_states:
                continue
            seen_states.add(id(state))
            per_group = []
            for group in _param_groups(state):
                if id(group) in seen_groups:
                    continue
                seen_groups.add(id(group))
                fsdp_params = group.fsdp_params
                if not isinstance(fsdp_params, list):
                    _fail("FSDPParamGroup.fsdp_params is not a list")
                chosen = []
                for fp in fsdp_params:
                    if id(fp) in seen_params:
                        continue
                    seen_params.add(id(fp))
                    info = getattr(fp, "_module_info", None)
                    if info is None or not hasattr(info, "module") or not hasattr(info, "param_name"):
                        _fail("FSDPParam._module_info has no module / param_name")
                    if select is None:
                        keep = _has_or_had_extension(fp)
                    else:
                        keep = bool(select(info.module, info.param_name))
                    if keep:
                        chosen.append(fp)
                per_group.append((group, chosen))
            if any(chosen for _group, chosen in per_group):
                targets.append((sub, per_group))
    return targets


def reset_fsdp2_gather_layout(
    module: Union[nn.Module, Iterable[nn.Module]],
    select: Optional[Callable[[nn.Module, str], bool]] = None,
    *,
    reshard: bool = True,
) -> int:
    """Make FSDP2 build the all-gather state of some parameters again from their current ``fsdp_pre_all_gather`` payloads.

    Call it after a parameter's local tensor changed what ``fsdp_pre_all_gather`` returns (a different number of
    payloads, dtypes or sizes, or another representation of the unsharded weight), at a step boundary: after the
    backward of a synchronised step and the optimizer step, before the next forward, on every rank at the same
    point. It resets, for every selected FSDP2 parameter: the all-gather outputs (re-allocated at the next
    all-gather, from the new payloads), the unsharded parameter and its inner tensors (rebuilt by
    ``fsdp_post_all_gather``), and the extension state, rebuilt by torch's own ``FSDPParam._init_extensions()``
    (it re-reads the hooks of the *current* local tensor and validates them). The sharded parameter, its gradient,
    the optimizer's view of it and the group's streams and events stay as they are; the optimizer states belong to
    the sharded parameters, so they are not touched. On a torch that decides at lazy init (and on an explicit
    ``FSDPModule.unshard()``) which parameters defer the gradient upcast (2.16) the group's list is updated for the
    reset parameters, so that a weight that switched between a plain tensor and an extension gets the decision of
    its new kind. It is not torch's ``FSDPModule.set_all_gather_layout`` (how the collective's output is laid out,
    which this function leaves alone): it starts FSDP2's cached state of one parameter's payload layout over.

    What it does not do, and what it refuses:

    * It must not run between a forward and its backward: the backward needs the unsharded parameter the forward
      used. FSDP2 cannot tell that state from the end of a forward under ``no_grad``, so it is not detected; the
      backward fails in autograd.
    * Anything attached to the unsharded parameter object (``main_grad``, ``grad_added_to_main_grad``, hooks,
      other Python attributes) is dropped with it, because the object is rebuilt. Attach it again after the reset.
      A ``torch.compile`` region that reads the unsharded parameter recompiles once when the new parameter's class
      or dtype differs.
    * A gradient that exists only on the unsharded parameter would be lost: a no-sync microbatch
      (``set_requires_gradient_sync(False)``, ``reduce_grads=False``) leaves it there. The call raises before it
      changes anything while any selected parameter holds one (or a group has a backward pending without its
      reduction). Run the reset after the synchronised backward.

    Args:
        module: an FSDP2 module (``fully_shard`` applied), a module that contains some, or an iterable of modules.
            Every ``FSDPModule`` below (and including) it is looked at; modules wrapped together
            (``fully_shard([m1, m2])``) and states with several parameter groups are handled once each.
        select: ``select(owning_module, parameter_name) -> bool`` picks the parameters to reset (the module that
            owns the parameter and its unprefixed name, e.g. ``"weight"``). The default selects every parameter
            that gathers payloads of its own (its local tensor defines ``fsdp_pre_all_gather``) *or did* (FSDP2
            still holds extension state for it), so a weight that switches from an extension to a plain tensor is
            reset too. Pass ``select`` to reset a chosen set, whatever their state.
        reshard: call ``reshard()`` on every FSDP module that holds a selected parameter first (the parameters have
            to be sharded: a group that stays unsharded after forward, ``reshard_after_forward=False``, is sharded
            by it). With ``False`` an unsharded parameter is an error.

    Returns:
        The number of parameters reset (distinct ``FSDPParam`` objects, across all groups).

    Raises:
        FSDP2GatherLayoutError: the module holds no FSDP2 module or no selected parameter; a group is not idle
            (an all-gather in flight, or inside forward / backward) or its parameters are not sharded; a selected
            parameter holds a gradient that would be lost (see above); a group reshards to a smaller world after
            forward (integer ``reshard_after_forward``); this torch's FSDP2 state does not have the attributes the
            reset needs, with the expected types (the message names them); or rebuilding the extension state fails,
            for instance because torch rejects the new hooks (then every parameter is restored first). All of these
            except the last are raised before any parameter's state is changed; ``reshard=True`` may have resharded
            the modules by then, and after the last they stay resharded too, which is their resting state.
    """
    FSDPModule, TrainingState, ShardedState = _fsdp2_internals()
    targets = _targets(module, select, FSDPModule)
    if not targets:
        _fail(
            "reset_fsdp2_gather_layout found no selected FSDP2 parameter below the module (is fully_shard applied?)"
        )
    # Nothing is changed before every parameter and group passed its checks.
    plan = []  # the selected FSDPParams, each once
    deferrals = []  # (group, its _fsdp_params_deferring_grad_upcast once the selected parameters are decided again)
    for _fsdp_module, per_group in targets:
        for group, fsdp_params in per_group:
            state = getattr(group, "_training_state", None)
            if state is not TrainingState.IDLE:
                _fail(f"an FSDP group is in training state {state}, not IDLE: reset between iterations")
            if getattr(group, "_all_gather_result", object()) is not None:
                _fail("an FSDP group has an all-gather in flight (an unshard that was not waited for)")
            if fsdp_params and getattr(group, "_post_backward_pending", False):
                _fail(
                    "an FSDP group has a backward whose gradients were not reduced (reduce_grads=False, "
                    "set_requires_gradient_sync(False)): the reset would lose them; reset after the synchronised backward"
                )
            for fp in fsdp_params:
                _check_fsdp_param(fp, ShardedState)
                post = getattr(fp, "post_forward_mesh_info", None)
                if post is not None and post != getattr(fp, "mesh_info", None):
                    _fail(
                        f"parameter {_name(fp)} reshards after forward to a smaller world (integer reshard_after_forward), "
                        "which this reset does not support"
                    )
                pending = _pending_gradient(fp)
                if pending is not None:
                    _fail(
                        f"cannot reset the all-gather state of {_name(fp)}: {pending} (a microbatch without gradient "
                        "synchronisation); the reset would lose it: reset after the synchronised backward"
                    )
                plan.append(fp)
            deferral = _grad_upcast_deferral(group, fsdp_params) if fsdp_params else None
            if deferral is not None:
                deferrals.append((group, deferral))
    if reshard:
        for fsdp_module, _per_group in targets:
            fsdp_module.reshard()
    for fp in plan:
        if fp.sharded_state is not ShardedState.SHARDED:
            _fail(
                f"parameter {_name(fp)} is {fp.sharded_state}, not SHARDED: reshard its module first (reshard=True does)"
            )
    _rebuild(plan)
    for group, deferral in deferrals:  # only after torch accepted every parameter's hooks
        group._fsdp_params_deferring_grad_upcast = deferral
    return len(plan)


def _rebuild(plan: list) -> None:
    """Drop the all-gather state of every parameter in ``plan`` and let torch rebuild the extension state; restore all of them if torch rejects one."""
    saved = []
    try:
        for fp in plan:
            saved.append((fp, dict(vars(fp))))
            _drop_gather_state(fp)
            fp._init_extensions()
            flag = getattr(fp, "_release_all_gather_outputs_after_post_all_gather", False)
            if not isinstance(flag, bool):
                _fail(
                    f"_release_all_gather_outputs_after_post_all_gather of {_name(fp)} is a {type(flag).__name__} after "
                    "the extension state was rebuilt, expected a bool"
                )
    except Exception as exc:
        for fp, attributes in saved:
            vars(fp).clear()
            vars(fp).update(attributes)
        if isinstance(exc, FSDP2GatherLayoutError):
            raise
        name = _name(saved[-1][0]) if saved else "<parameter>"
        _fail(
            f"failed while rebuilding the extension state of {name} (torch's _init_extensions, which also validates "
            f"the all-gather hooks): {type(exc).__name__}: {exc}",
            exc,
        )


def _drop_gather_state(fp) -> None:
    """The parts of the state that ``_init_extensions()`` does not own: the outputs of the old layout, the unsharded parameter built from them, and an extension record of the old tensor."""
    fp.all_gather_outputs = []
    fp._unsharded_inner_tensors = []
    if hasattr(fp, "_unsharded_param"):
        del fp._unsharded_param
    # ``_init_extensions`` (torch 2.11 to 2.15) only creates ``_extensions_data`` when the tensor has the hooks: a weight
    # that is a plain tensor now must not keep the record of the extension it was
    vars(fp).pop("_extensions_data", None)
