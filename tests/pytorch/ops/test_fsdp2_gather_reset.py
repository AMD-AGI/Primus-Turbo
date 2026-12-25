###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``reset_fsdp2_gather_layout``: FSDP2 keeps the all-gather state of a parameter that gathers payloads of its own (a tensor
subclass with ``fsdp_pre_all_gather`` / ``fsdp_post_all_gather``) after the first all-gather; a parameter whose payload layout
changes later needs it reset.

* Unit tests (no process group): the feature detection (every attribute the reset touches, with its type), the refusals (a busy
  group, a gradient that would be lost, an unknown torch), what is reset and what is not, with stand-ins for FSDP2's objects in
  the three layouts of the extension state torch has had (``_extensions_data``; plus the release flag; ``_all_gather_metadata``).
* Real FSDP2 on CPU (gloo, 2 ranks, and 2 replicate x 2 shard HSDP on 4) and on GPU (2 GPUs, and HSDP 2x2 on 4), eager and with the
  wrap units compiled (``block.compile(fullgraph=True)`` after ``fully_shard``): a toy tensor subclass weight is an fp32 shard
  whose all-gather payloads are its raw bytes, in three layouts (A: two uint8 payloads of the low and high half-words; B: three
  uint8 payloads of the bytes 0, 1 and the high half-word: other count, other sizes; C: A's payloads, but the gathered weight is
  another tensor subclass). It switches A -> B -> C -> A during training; after every switch the reset is called. Asserted at
  every step: the gathered weight (``unshard()``) equals the full-tensor reference (a plain, unsharded model trained with the
  same updates) bitwise, the forward output and the sharded gradients equal it too (eager) and equal a control run whose payloads
  never change (eager and compiled), the gathered weight has the class its layout builds, and training continues. Compiled, the
  switch to C compiles exactly one new graph per block (a new class of the weight) and no other switch compiles any.
* The same on real FSDP2 for what the reset must refuse or cover: a no-sync microbatch before the reset (refused; without the
  guard its gradient is silently lost), a weight that switches from an extension to a plain tensor (default selection),
  modules wrapped together (``fully_shard([m1, m2])``), the rebuild of the unsharded parameter (needed when its class changes),
  and the failure FSDP2 gives without the reset (its own error message is asserted).
* On a torch that decides at lazy init (and on an explicit ``FSDPModule.unshard()``) which parameters defer autograd's
  gradient upcast (2.16: ``FSDPParam.defers_grad_upcast``, never for a weight with all-gather hooks), a real FSDP2 run
  that switches weights plain -> extension -> plain: the group's decision follows the weight (stand-ins check the
  bookkeeping on every torch).

The tests that need FSDP2 ``extension`` payloads skip with a reason on a torch whose FSDP2 does not have ``fully_shard`` with
tensor-subclass all-gather hooks; the one that needs the deferred gradient upcast skips with a reason on a torch without it.
GPU tests carry the ``multigpu`` marker (run with ``pytest --dist-only``).
"""

import copy
import importlib.util
import os
import re
import shutil
import socket
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils import _pytree as pytree

try:
    from torch.distributed.fsdp import FSDPModule, fully_shard
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
    from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam, ShardedState

    HAS_FSDP2 = True
except ImportError:
    FSDPModule = fully_shard = TrainingState = FSDPParam = ShardedState = None
    HAS_FSDP2 = False

needs_fsdp2 = pytest.mark.skipif(
    not HAS_FSDP2, reason="this torch has no FSDP2 (fully_shard, FSDPParam, TrainingState)"
)
#: torch 2.16 decides at lazy init, per parameter, whether autograd may leave its gradient in the compute dtype
HAS_GRAD_UPCAST_DEFERRAL = HAS_FSDP2 and hasattr(FSDPParam, "defers_grad_upcast")
needs_grad_upcast_deferral = pytest.mark.skipif(
    not HAS_GRAD_UPCAST_DEFERRAL,
    reason="this torch's FSDP2 does not decide a deferred gradient upcast per parameter "
    "(FSDPParam.defers_grad_upcast, torch 2.16): nothing can go stale",
)

HELPER_FILE = Path(__file__).resolve().parents[3] / "primus_turbo" / "pytorch" / "dist" / "fsdp2.py"


def load_helper():
    """The helper module, loaded by file: its only imports are torch's, so a CPU-only test process (a spawned worker) needs no GPU."""
    spec = importlib.util.spec_from_file_location("fsdp2_gather_reset_under_test", HELPER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------------------------------------------------
# unit tests: stand-ins for FSDP2's objects
# ---------------------------------------------------------------------------------------------------------------------


class _ExtensionsData:
    """FSDP2's per-parameter extension record (torch 2.11 to 2.15)."""

    def __init__(self, stale=False):
        self.all_gather_metadata = ("stale",) if stale else None
        self.all_gather_input_sizes = (torch.Size([2]),) if stale else ()


class _Local:
    """A local tensor with all-gather hooks (a stand-in: the reset reads only ``hasattr`` and the release hook)."""

    def __init__(self, release=None):
        self._release = release

    def fsdp_pre_all_gather(self, *args):
        return [], None

    def fsdp_post_all_gather(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        if (
            name == "fsdp_should_release_all_gather_outputs_after_post_all_gather"
            and self._release is not None
        ):
            return lambda: self._release
        raise AttributeError(name)


#: the three layouts of the extension state: torch 2.11 and 2.14 (``_extensions_data``), 2.15 (the same plus the release
#: flag), 2.16 (``_all_gather_metadata`` with the ``_extension_*`` layout cache, plus the flag)
LAYOUTS = ["extensions_data", "extensions_data_release", "metadata"]
RELEASE_LAYOUTS = ["extensions_data_release", "metadata"]


class _FakeParam:
    """An ``FSDPParam`` stand-in with the state after a few all-gathers, in one of the layouts of the extension state.

    ``_init_extensions`` does what torch's does in that layout: it builds the extension state from the *current* local tensor
    (``sharded_param._local_tensor``), re-reading its release hook, and raises like torch when the hook's answer is not a bool.
    """

    def __init__(
        self, layout, *, local=None, name="weight", state=None, unsharded=True, stale_extension=True
    ):
        from torch.distributed.fsdp._fully_shard import _fsdp_param

        self.layout = layout
        self.init_calls = 0
        if stale_extension:  # the state after the first gathers of payloads: two outputs, inner tensors of the unsharded weight
            self.all_gather_outputs = [torch.zeros(4, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)]
            self._unsharded_inner_tensors = [torch.zeros(2)]
        else:  # a plain weight: one output, no inner tensors
            self.all_gather_outputs = [torch.zeros(4)]
            self._unsharded_inner_tensors = []
        if unsharded:
            self._unsharded_param = nn.Parameter(torch.zeros(2, 2))
        self.sharded_state = state if state is not None else _fsdp_param.ShardedState.SHARDED
        self.sharded_param = nn.Parameter(torch.zeros(1))
        self._sharded_local_tensor = local if local is not None else _Local()
        self.sharded_param._local_tensor = self._sharded_local_tensor
        self._module_info = types.SimpleNamespace(module=nn.Linear(1, 1), param_name=name)
        self.post_forward_mesh_info = None
        self.mesh_info = object()
        if stale_extension:
            if layout == "metadata":
                self._all_gather_metadata = ("stale",)
                self._extension_all_gather_output_layouts = (object(),)
                self._extension_layouts_by_key = {1: (object(),)}
            else:
                self._extensions_data = _ExtensionsData(stale=True)
            if layout in RELEASE_LAYOUTS:
                self._release_all_gather_outputs_after_post_all_gather = False

    def _init_extensions(self):
        self.init_calls += 1
        local = self.sharded_param._local_tensor
        if self.layout == "metadata":
            self._all_gather_metadata = None
            self._extension_all_gather_output_layouts = None
            self._extension_layouts_by_key = {}
        elif hasattr(local, "fsdp_pre_all_gather"):
            self._extensions_data = _ExtensionsData()
        if self.layout in RELEASE_LAYOUTS:
            self._release_all_gather_outputs_after_post_all_gather = False
            release = getattr(local, "fsdp_should_release_all_gather_outputs_after_post_all_gather", None)
            if release is not None:
                flag = release()
                if not isinstance(flag, bool):
                    raise AssertionError(
                        f"fsdp_should_release_all_gather_outputs_after_post_all_gather must return a bool, got {type(flag)}"
                    )
                self._release_all_gather_outputs_after_post_all_gather = flag
        self._unsharded_inner_tensors = []


def _fake_param(layout, **kwargs):
    return _FakeParam(layout, **kwargs)


def _group(fsdp_params, training_state=None, all_gather_result=None, post_backward_pending=False):
    return types.SimpleNamespace(
        fsdp_params=fsdp_params,
        _training_state=training_state if training_state is not None else TrainingState.IDLE,
        _all_gather_result=all_gather_result,
        _post_backward_pending=post_backward_pending,
    )


class _SingleGroupState:
    """torch 2.11: an FSDP state has one parameter group."""

    def __init__(self, group):
        self._fsdp_param_group = group


class _PluralGroupState:
    """torch 2.14 and later: ``_fsdp_param_groups``; ``_fsdp_param_group`` is a property that raises for more than one group."""

    def __init__(self, *groups):
        self._fsdp_param_groups = list(groups)

    @property
    def _fsdp_param_group(self):
        if len(self._fsdp_param_groups) > 1:
            raise AssertionError("expected at most one FSDP param group")
        return self._fsdp_param_groups[0] if self._fsdp_param_groups else None


class _FakeFSDPModule(nn.Module):
    """Stands in for an FSDP module: ``isinstance`` of the real ``FSDPModule`` is faked through the helper's lookup."""

    def __init__(
        self, fsdp_params=(), training_state=None, all_gather_result=None, *, state=None, **group_kwargs
    ):
        super().__init__()
        self.resharded = 0
        if state is None:
            state = _SingleGroupState(
                _group(list(fsdp_params), training_state, all_gather_result, **group_kwargs)
            )
        self._state = state

    @property
    def _groups(self):
        s = self._state
        return s._fsdp_param_groups if hasattr(s, "_fsdp_param_groups") else [s._fsdp_param_group]

    def _get_fsdp_state(self):
        return self._state

    def reshard(self):
        self.resharded += 1
        for group in self._groups:
            for fp in group.fsdp_params:
                fp.sharded_state = ShardedState.SHARDED


def _patched_helper(monkeypatch):
    """The helper with ``FSDPModule`` replaced by the stand-in class, so a unit test needs no process group."""
    helper = load_helper()
    real = helper._fsdp2_internals

    def internals():
        _, training_state, sharded_state = real()
        return _FakeFSDPModule, training_state, sharded_state

    monkeypatch.setattr(helper, "_fsdp2_internals", internals)
    return helper


@needs_fsdp2
@pytest.mark.parametrize("layout", LAYOUTS)
def test_reset_clears_exactly_the_gather_state(monkeypatch, layout):
    helper = _patched_helper(monkeypatch)
    fp = _fake_param(layout, local=_Local(release=True))
    sharded = fp.sharded_param
    stale = fp._extensions_data if layout != "metadata" else None
    mod = _FakeFSDPModule([fp])
    assert helper.reset_fsdp2_gather_layout(mod) == 1
    assert mod.resharded == 1 and fp.init_calls == 1  # torch's own initializer, once
    assert (
        fp.all_gather_outputs == []
        and fp._unsharded_inner_tensors == []
        and not hasattr(fp, "_unsharded_param")
    )
    assert fp.sharded_param is sharded and fp.sharded_state is ShardedState.SHARDED
    if layout == "metadata":
        assert fp._all_gather_metadata is None and fp._extension_all_gather_output_layouts is None
        assert fp._extension_layouts_by_key == {}
    else:
        assert fp._extensions_data is not stale  # a fresh record, built from the current local tensor
        assert (
            fp._extensions_data.all_gather_metadata is None
            and fp._extensions_data.all_gather_input_sizes == ()
        )
    if layout in RELEASE_LAYOUTS:  # re-read from the (new) local tensor's class: the stale False becomes True
        assert fp._release_all_gather_outputs_after_post_all_gather is True


@needs_fsdp2
@pytest.mark.parametrize("layout", RELEASE_LAYOUTS)
def test_a_release_flag_that_is_not_a_bool_is_refused_and_everything_is_restored(monkeypatch, layout):
    helper = _patched_helper(monkeypatch)
    good, bad = _fake_param(layout), _fake_param(layout, local=_Local(release="yes"))
    before = {id(p): dict(vars(p)) for p in (good, bad)}
    with pytest.raises(
        helper.FSDP2GatherLayoutError, match="failed while rebuilding the extension state.*must return a bool"
    ) as info:
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([good, bad]))
    assert isinstance(info.value.__cause__, AssertionError)
    for p in (good, bad):  # the good one was reset first and is put back
        assert vars(p) == before[id(p)]


@needs_fsdp2
@pytest.mark.parametrize("layout", RELEASE_LAYOUTS)
def test_a_torch_that_stores_a_non_bool_release_flag_is_caught_by_the_type_check(monkeypatch, layout):
    helper = _patched_helper(monkeypatch)
    fp = _fake_param(layout)

    def init_without_validation():  # a torch whose initializer takes the hook's answer as it is
        fp._release_all_gather_outputs_after_post_all_gather = 1
        fp._unsharded_inner_tensors = []

    fp._init_extensions = init_without_validation
    before = dict(vars(fp))
    with pytest.raises(
        helper.FSDP2GatherLayoutError, match="_release_all_gather_outputs_after_post_all_gather.*is a int"
    ):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([fp]))
    assert vars(fp) == before


@needs_fsdp2
def test_select_and_default_selection(monkeypatch):
    helper = _patched_helper(monkeypatch)
    plain = _fake_param(
        "metadata", local=nn.Identity(), name="bias", stale_extension=False
    )  # no hooks, no extension state: not selected by default
    ext = _fake_param("metadata", name="weight")
    mod = _FakeFSDPModule([plain, ext])
    assert helper.reset_fsdp2_gather_layout(mod) == 1
    assert plain.all_gather_outputs and not ext.all_gather_outputs
    ext2 = _fake_param("metadata", name="weight")
    plain2 = _fake_param("metadata", local=nn.Identity(), name="bias", stale_extension=False)
    seen = []

    def select(module, name):
        seen.append((type(module).__name__, name))
        return name == "bias"

    assert helper.reset_fsdp2_gather_layout(_FakeFSDPModule([ext2, plain2]), select) == 1
    assert ext2.all_gather_outputs and not plain2.all_gather_outputs
    assert seen == [("Linear", "weight"), ("Linear", "bias")]


@needs_fsdp2
@pytest.mark.parametrize("layout", LAYOUTS)
def test_default_selection_includes_a_weight_that_switched_from_an_extension_to_a_plain_tensor(
    monkeypatch, layout
):
    helper = _patched_helper(monkeypatch)
    # plain now; the stale extension state is still there
    switched = _fake_param(layout, local=nn.Identity(), name="weight")
    stays = _fake_param(layout, name="other")
    head = _fake_param(layout, local=nn.Identity(), name="head", stale_extension=False)
    assert helper.reset_fsdp2_gather_layout(_FakeFSDPModule([switched, stays, head])) == 2
    for fp in (switched, stays):
        assert fp.all_gather_outputs == [] and not hasattr(fp, "_unsharded_param")
    # a plain weight that never had an extension is left alone
    assert head.all_gather_outputs and head.init_calls == 0
    # the switched weight has no extension record, as a fresh plain parameter has none (torch 2.11 to 2.15)
    assert not hasattr(switched, "_extensions_data")
    assert hasattr(stays, "_extensions_data") == (layout != "metadata")


@needs_fsdp2
@pytest.mark.parametrize("signal", ["extensions_data", "output_layouts", "outputs", "inner_tensors"])
def test_each_trace_of_an_extension_alone_selects_a_weight_that_is_plain_now(monkeypatch, signal):
    """At a step boundary torch 2.16 has no ``_all_gather_metadata`` (cleared after every post-all-gather): any one of the
    other traces (the persisted output layouts, more than one output, inner tensors, torch 2.11 to 2.15's record) is enough."""
    helper = _patched_helper(monkeypatch)
    traced = _fake_param("metadata", local=nn.Identity(), name="traced", stale_extension=False)
    if signal == "extensions_data":
        traced._extensions_data = _ExtensionsData()
    elif signal == "output_layouts":
        traced._all_gather_metadata = None
        traced._extension_all_gather_output_layouts = (object(),)
    elif signal == "outputs":
        traced.all_gather_outputs = [torch.zeros(4), torch.zeros(4)]
    else:
        traced._unsharded_inner_tensors = [torch.zeros(2)]
    clean = _fake_param("metadata", local=nn.Identity(), name="clean", stale_extension=False)
    assert helper.reset_fsdp2_gather_layout(_FakeFSDPModule([traced, clean])) == 1
    assert traced.init_calls == 1 and clean.init_calls == 0


@needs_fsdp2
def test_a_plain_weight_with_an_unknown_kind_of_all_gather_outputs_is_a_clear_error(monkeypatch):
    """The default selection looks at every weight's outputs, including a plain one's: an unknown type is an
    FSDP2GatherLayoutError, not a raw TypeError."""
    helper = _patched_helper(monkeypatch)
    plain = _fake_param("metadata", local=nn.Identity(), name="bias", stale_extension=False)
    plain.all_gather_outputs = None
    with pytest.raises(
        helper.FSDP2GatherLayoutError, match="bias.*all_gather_outputs is a NoneType, expected a list"
    ):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([plain, _fake_param("metadata")]))


@needs_fsdp2
@pytest.mark.parametrize("layout", LAYOUTS)
def test_reshard_false_refuses_an_unsharded_parameter_and_changes_nothing(monkeypatch, layout):
    helper = _patched_helper(monkeypatch)
    fp = _fake_param(layout, state=ShardedState.UNSHARDED)
    before = dict(vars(fp))
    with pytest.raises(helper.FSDP2GatherLayoutError, match="not SHARDED"):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([fp]), reshard=False)
    assert vars(fp) == before


@needs_fsdp2
def test_refusals_of_a_busy_or_unsupported_group(monkeypatch):
    helper = _patched_helper(monkeypatch)
    Err = helper.FSDP2GatherLayoutError
    with pytest.raises(Err, match="not IDLE"):
        helper.reset_fsdp2_gather_layout(
            _FakeFSDPModule([_fake_param("metadata")], training_state=TrainingState.FORWARD)
        )
    with pytest.raises(Err, match="in flight"):
        helper.reset_fsdp2_gather_layout(
            _FakeFSDPModule([_fake_param("metadata")], all_gather_result=object())
        )
    fp = _fake_param("metadata")
    fp.post_forward_mesh_info = object()  # a post-forward shard of a smaller world
    with pytest.raises(Err, match="integer reshard_after_forward"):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([fp]))
    with pytest.raises(Err, match="no selected FSDP2 parameter"):
        helper.reset_fsdp2_gather_layout(nn.Linear(2, 2))
    with pytest.raises(Err, match="no selected FSDP2 parameter"):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([_fake_param("metadata")]), lambda m, n: False)
    with pytest.raises(Err, match="expected an nn.Module"):
        helper.reset_fsdp2_gather_layout([_FakeFSDPModule([_fake_param("metadata")]), 3])


def _gradient_stand_in(layout, kind):
    """A parameter that holds a gradient the reset would drop, in the form torch keeps it (see ``_pending_gradient``)."""
    fp = _fake_param(layout)
    if kind == "unsharded_grad":  # torch 2.16 always; 2.11 and 2.14 without reduce_dtype
        fp._unsharded_param.grad = torch.ones(2, 2)
    elif kind == "accumulated":  # torch 2.11 and 2.14 with reduce_dtype
        fp.unsharded_accumulated_grad = torch.ones(2, 2)
    return fp


@needs_fsdp2
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kind", ["unsharded_grad", "accumulated", "post_backward_pending"])
def test_a_gradient_that_the_reset_would_lose_is_refused_before_anything_changes(monkeypatch, layout, kind):
    helper = _patched_helper(monkeypatch)
    clean = _fake_param(layout, name="clean")
    fp = _gradient_stand_in(layout, kind)
    mod = _FakeFSDPModule([clean, fp], post_backward_pending=(kind == "post_backward_pending"))
    before = [dict(vars(p)) for p in (clean, fp)]
    with pytest.raises(helper.FSDP2GatherLayoutError, match="not reduced"):
        helper.reset_fsdp2_gather_layout(mod)
    assert [dict(vars(p)) for p in (clean, fp)] == before
    assert mod.resharded == 0 and clean.init_calls == fp.init_calls == 0  # refused before the reshard too
    fp._unsharded_param.grad = None
    fp.unsharded_accumulated_grad = None
    mod._groups[0]._post_backward_pending = False
    assert helper.reset_fsdp2_gather_layout(mod) == 2  # the same module is fine once the gradient is reduced


@needs_fsdp2
def test_a_pending_gradient_of_a_parameter_that_is_not_selected_does_not_matter(monkeypatch):
    helper = _patched_helper(monkeypatch)
    selected, other = _fake_param("metadata", name="weight"), _gradient_stand_in("metadata", "unsharded_grad")
    other._module_info.param_name = "other"
    assert (
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([selected, other]), lambda m, n: n == "weight") == 1
    )
    assert other._unsharded_param.grad is not None and other.all_gather_outputs


@needs_fsdp2
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "attribute, value, message",
    [
        ("all_gather_outputs", None, "all_gather_outputs is a NoneType, expected a list"),
        ("sharded_state", "SHARDED", "sharded_state is a str, expected a ShardedState"),
        ("sharded_param", torch.zeros(1), "sharded_param is a Tensor, expected an nn.Parameter"),
        ("_unsharded_param", torch.zeros(1), "_unsharded_param is a Tensor, expected an nn.Parameter"),
        ("all_gather_outputs", ["x"], "holds something that is not a tensor"),
        ("_init_extensions", None, "_init_extensions is missing"),
    ],
)
def test_feature_detection_names_a_wrong_attribute_and_changes_nothing(
    monkeypatch, layout, attribute, value, message
):
    helper = _patched_helper(monkeypatch)
    good, bad = _fake_param(layout), _fake_param(layout)
    setattr(bad, attribute, value)
    good_before = dict(vars(good))
    with pytest.raises(helper.FSDP2GatherLayoutError, match=message) as info:
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([good, bad]))
    assert torch.__version__ in str(info.value)
    assert vars(good) == good_before  # nothing is reset before every parameter passed


@needs_fsdp2
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("missing", ["all_gather_outputs", "sharded_state", "sharded_param"])
def test_feature_detection_names_a_missing_attribute(monkeypatch, layout, missing):
    helper = _patched_helper(monkeypatch)
    fp = _fake_param(layout)
    delattr(fp, missing)
    with pytest.raises(helper.FSDP2GatherLayoutError, match=f"{missing} is missing"):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([fp]))


@needs_fsdp2
def test_the_local_tensor_is_found_through_the_sharded_parameter_and_its_absence_is_an_error(monkeypatch):
    helper = _patched_helper(monkeypatch)
    fp = _fake_param("metadata")
    del fp._sharded_local_tensor
    assert helper.reset_fsdp2_gather_layout(_FakeFSDPModule([fp])) == 1
    fp = _fake_param("metadata")
    del fp._sharded_local_tensor, fp.sharded_param._local_tensor
    with pytest.raises(helper.FSDP2GatherLayoutError, match="cannot find the local tensor"):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule([fp]))


@needs_fsdp2
def test_a_parameter_name_is_safe_to_build_on_any_state():
    helper = load_helper()
    # no _module_info: the error path must not raise
    assert helper._name(types.SimpleNamespace()) == "<parameter>"
    assert helper._name(types.SimpleNamespace(_module_info=types.SimpleNamespace(param_name="w"))) == "w"
    assert helper._name(types.SimpleNamespace(_param_fqn="blocks.0.w", _module_info=None)) == "blocks.0.w"


@needs_fsdp2
@pytest.mark.parametrize(
    "entry_point", ["init_all_gather_outputs", "init_unsharded_param", "_init_extensions"]
)
def test_a_missing_fsdp2_entry_point_is_a_clear_error(monkeypatch, entry_point):
    from torch.distributed.fsdp._fully_shard import _fsdp_param

    helper = load_helper()
    monkeypatch.delattr(_fsdp_param.FSDPParam, entry_point)
    with pytest.raises(helper.FSDP2GatherLayoutError, match=f"FSDPParam.{entry_point} is missing"):
        helper.reset_fsdp2_gather_layout(nn.Linear(2, 2))


@needs_fsdp2
def test_a_torch_with_the_public_all_gather_layout_api_is_refused(monkeypatch):
    helper = load_helper()
    monkeypatch.setattr(
        FSDPModule, "set_all_gather_layout", lambda self, *args, **kwargs: None, raising=False
    )
    with pytest.raises(helper.FSDP2GatherLayoutError, match="set_all_gather_layout exists"):
        helper.reset_fsdp2_gather_layout(nn.Linear(2, 2))


@needs_fsdp2
def test_modules_wrapped_together_share_one_group_and_are_reset_once(monkeypatch):
    """``fully_shard([m1, m2])``: one FSDP state (one group) behind two modules; its parameters are reset once, counted once."""
    helper = _patched_helper(monkeypatch)
    fps = [_fake_param("metadata", name=f"w{i}") for i in range(4)]
    state = _SingleGroupState(_group(fps))
    m1, m2 = _FakeFSDPModule(state=state), _FakeFSDPModule(state=state)
    root = nn.ModuleList([m1, m2])
    assert helper.reset_fsdp2_gather_layout(root) == 4
    assert [fp.init_calls for fp in fps] == [1, 1, 1, 1]
    assert m1.resharded + m2.resharded == 1
    # the same through both modules listed explicitly
    assert helper.reset_fsdp2_gather_layout([m1, m2]) == 4
    assert [fp.init_calls for fp in fps] == [2, 2, 2, 2]


@needs_fsdp2
def test_a_state_with_several_parameter_groups_is_handled_through_the_plural_attribute(monkeypatch):
    """torch 2.14 and later: ``_fsdp_param_group`` raises AssertionError for a state with more than one group."""
    helper = _patched_helper(monkeypatch)
    g1 = _group([_fake_param("metadata", name="a"), _fake_param("metadata", name="b")])
    g2 = _group([_fake_param("metadata", name="c")])
    mod = _FakeFSDPModule(state=_PluralGroupState(g1, g2))
    # what the singular attribute does: the reason the helper must not read it
    with pytest.raises(AssertionError):
        _ = mod._get_fsdp_state()._fsdp_param_group
    assert helper.reset_fsdp2_gather_layout(mod) == 3
    assert all(fp.init_calls == 1 and not fp.all_gather_outputs for g in (g1, g2) for fp in g.fsdp_params)
    # a busy second group refuses the whole call, nothing changed
    g3 = _group([_fake_param("metadata", name="d")], training_state=TrainingState.PRE_BACKWARD)
    mod = _FakeFSDPModule(state=_PluralGroupState(_group([_fake_param("metadata", name="e")]), g3))
    with pytest.raises(helper.FSDP2GatherLayoutError, match="not IDLE"):
        helper.reset_fsdp2_gather_layout(mod)
    assert all(fp.init_calls == 0 for group in mod._groups for fp in group.fsdp_params)


@needs_fsdp2
def test_a_state_without_any_parameter_group_attribute_is_an_error(monkeypatch):
    helper = _patched_helper(monkeypatch)
    mod = _FakeFSDPModule(state=types.SimpleNamespace())
    with pytest.raises(
        helper.FSDP2GatherLayoutError, match="neither _fsdp_param_groups nor _fsdp_param_group"
    ):
        helper.reset_fsdp2_gather_layout(mod)


class _DeferringParam(_FakeParam):
    """A stand-in for torch 2.16's per-parameter gradient-upcast decision: true for a weight without all-gather hooks (as torch's
    property is when the gradient dtype is wider than the compute dtype). ``initialised=False``: lazy init has not run yet."""

    def __init__(self, layout, *, initialised=True, **kwargs):
        super().__init__(layout, **kwargs)
        if initialised:
            self.orig_dtype, self.param_dtype, self.reduce_dtype = torch.float32, None, torch.float64

    @property
    def defers_grad_upcast(self):
        return not hasattr(self.sharded_param._local_tensor, "fsdp_pre_all_gather")


def _deferring_group(fsdp_params, **group_kwargs):
    """A group whose ``_fsdp_params_deferring_grad_upcast`` was decided at lazy init, from the weights' local tensors then."""
    group = _group(fsdp_params, **group_kwargs)
    group._fsdp_params_deferring_grad_upcast = [fp for fp in fsdp_params if fp.defers_grad_upcast]
    return group


def _switch_local(fp, local):
    fp._sharded_local_tensor = local
    fp.sharded_param._local_tensor = local


@needs_fsdp2
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_weight_that_switches_between_plain_and_extension_is_decided_again_for_the_gradient_upcast(
    monkeypatch, layout
):
    helper = _patched_helper(monkeypatch)
    to_ext = _DeferringParam(
        layout, local=nn.Identity(), name="to_ext", stale_extension=False
    )  # plain at lazy init
    to_plain = _DeferringParam(layout, name="to_plain")  # an extension at lazy init
    stays_plain = _DeferringParam(layout, local=nn.Identity(), name="stays_plain", stale_extension=False)
    stays_ext = _DeferringParam(layout, name="stays_ext")
    fps = [to_ext, to_plain, stays_plain, stays_ext]
    group = _deferring_group(fps)
    assert group._fsdp_params_deferring_grad_upcast == [to_ext, stays_plain]  # what lazy init decided
    mod = _FakeFSDPModule(state=_SingleGroupState(group))
    _switch_local(to_ext, _Local())
    _switch_local(to_plain, nn.Identity())
    assert (
        helper.reset_fsdp2_gather_layout(mod) == 3
    )  # to_ext, to_plain (stale extension state); not stays_plain
    # the group's order, the switched weights decided again, the others as they were
    assert group._fsdp_params_deferring_grad_upcast == [to_plain, stays_plain]
    # an explicit selection decides only the selected weights again: here none of the plain ones is selected
    _switch_local(to_plain, _Local())
    _switch_local(stays_plain, _Local())
    assert helper.reset_fsdp2_gather_layout(mod, lambda m, n: n == "to_plain") == 1
    assert group._fsdp_params_deferring_grad_upcast == [
        stays_plain
    ]  # to_plain left; stays_plain was not selected


@needs_fsdp2
def test_the_gradient_upcast_list_is_left_alone_before_lazy_init_and_on_a_torch_without_it(monkeypatch):
    helper = _patched_helper(monkeypatch)
    fp = _DeferringParam("metadata", initialised=False)  # no orig_dtype / param_dtype / reduce_dtype yet
    group = _group([fp])
    group._fsdp_params_deferring_grad_upcast = []  # what the group's constructor sets; lazy init fills it
    assert helper.reset_fsdp2_gather_layout(_FakeFSDPModule(state=_SingleGroupState(group))) == 1
    assert group._fsdp_params_deferring_grad_upcast == []
    other = _fake_param(
        "metadata"
    )  # a group without the list (torch 2.11, 2.14, 2.15): nothing is added to it
    mod = _FakeFSDPModule([other])
    assert helper.reset_fsdp2_gather_layout(mod) == 1
    assert not hasattr(mod._groups[0], "_fsdp_params_deferring_grad_upcast")


@needs_fsdp2
@pytest.mark.parametrize("problem", ["not_a_list", "no_property", "property_raises"])
def test_an_unknown_gradient_upcast_decision_is_refused_before_anything_changes(monkeypatch, problem):
    helper = _patched_helper(monkeypatch)
    good = _DeferringParam("metadata", name="good")
    fp = _DeferringParam("metadata", name="odd")
    if problem == "no_property":

        class _NoProperty(_FakeParam):  # the list exists on the group, FSDPParam.defers_grad_upcast does not
            orig_dtype, param_dtype, reduce_dtype = torch.float32, None, torch.float64

        fp = _NoProperty("metadata", name="odd")
    elif problem == "property_raises":

        class _Raises(_DeferringParam):
            @property
            def defers_grad_upcast(self):
                raise RuntimeError("dtype attributes changed")

        fp = _Raises("metadata", name="odd")
    group = _group([good, fp])
    group._fsdp_params_deferring_grad_upcast = (
        "not a list" if problem == "not_a_list" else [good] if problem == "no_property" else []
    )
    before = [dict(vars(p)) for p in (good, fp)]
    listed = group._fsdp_params_deferring_grad_upcast
    message = {
        "not_a_list": "_fsdp_params_deferring_grad_upcast is not a list",
        "no_property": "defers_grad_upcast is missing for odd",
        "property_raises": "cannot decide the gradient upcast.*RuntimeError: dtype attributes changed",
    }[problem]
    with pytest.raises(helper.FSDP2GatherLayoutError, match=message):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule(state=_SingleGroupState(group)))
    assert [dict(vars(p)) for p in (good, fp)] == before and good.init_calls == fp.init_calls == 0
    assert group._fsdp_params_deferring_grad_upcast is listed  # nothing assigned


@needs_fsdp2
@pytest.mark.parametrize("layout", RELEASE_LAYOUTS)
def test_the_gradient_upcast_list_is_not_touched_when_the_rebuild_fails(monkeypatch, layout):
    helper = _patched_helper(monkeypatch)
    weight = _DeferringParam(layout, local=nn.Identity(), name="weight", stale_extension=False)
    bad = _DeferringParam(
        layout, local=_Local(release="yes"), name="bad"
    )  # torch rejects its release hook's answer
    group = _deferring_group([weight, bad])
    listed = list(group._fsdp_params_deferring_grad_upcast)
    _switch_local(weight, _Local())
    with pytest.raises(helper.FSDP2GatherLayoutError, match="failed while rebuilding the extension state"):
        helper.reset_fsdp2_gather_layout(_FakeFSDPModule(state=_SingleGroupState(group)))
    assert group._fsdp_params_deferring_grad_upcast == listed == [weight]


@needs_fsdp2
def test_the_helper_is_importable_from_the_package():
    from primus_turbo.pytorch.dist import reset_fsdp2_gather_layout

    assert reset_fsdp2_gather_layout.__module__.endswith("pytorch.dist.fsdp2")


# ---------------------------------------------------------------------------------------------------------------------
# the toy weight and model of the real-FSDP2 runs
# ---------------------------------------------------------------------------------------------------------------------

#: the ops that keep the wrapper: FSDP2 builds the sharded parameter and its flat storage from the full one with them
_KEEP_WRAPPER = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}


class _Wrapper(torch.Tensor):
    """A wrapper subclass around one inner tensor; every op runs on the inner tensor, and the ones FSDP2 builds shards with keep the wrapper."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )

    def __init__(self, tensor):
        self._tensor = tensor

    @classmethod
    def __torch_dispatch__(cls, func, types_, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return cls(args[0]._tensor)
        args, kwargs = pytree.tree_map_only(_Wrapper, lambda t: t._tensor, (args, kwargs or {}))
        out = func(*args, **kwargs)
        return pytree.tree_map_only(torch.Tensor, cls, out) if func in _KEEP_WRAPPER else out

    def __tensor_flatten__(self):
        return ["_tensor"], None

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, ctx, outer_size, outer_stride):
        return cls(inner_tensors["_tensor"])

    def __repr__(self):  # not the contents: AOTAutograd prints wrappers around fake tensors in its debug logs
        return f"{type(self).__name__}({self._tensor!r})"


class ToyRefillError(RuntimeError):
    """What the toy's ``fsdp_post_all_gather`` raises when FSDP2 asks it to refill an unsharded parameter of the wrong class."""


class ToyUnsharded(_Wrapper):
    """The gathered weight of layout C: the same fp32 bits as a plain weight, in another tensor subclass."""


class ToyWeight(_Wrapper):
    """A sharded fp32 weight whose all-gather payloads are the raw bytes of its shard (so the gathered weight is bitwise the master).

    ``LAYOUT`` of the subclass is the payload layout: ``"A"`` two uint8 payloads, ``"B"`` three of other sizes, ``"C"``
    A's payloads with the gathered weight in another class (:class:`ToyUnsharded`). The ``out=`` refill FSDP2 uses after the
    first gather only works on a parameter of the class the layout builds.
    """

    LAYOUT = "A"
    RELEASE = False

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        rows, cols = self._tensor.shape
        b = self._tensor.contiguous().view(torch.uint8).reshape(rows, cols, 4)
        if self.LAYOUT in ("A", "C"):
            payloads = [b[:, :, :2].reshape(rows, 2 * cols), b[:, :, 2:].reshape(rows, 2 * cols)]
        else:
            payloads = [b[:, :, 0].contiguous(), b[:, :, 1].contiguous(), b[:, :, 2:].reshape(rows, 2 * cols)]
        return payloads, (self.LAYOUT,)

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        (layout,) = metadata
        rows = all_gather_outputs[0].shape[0]
        assert len(all_gather_outputs) == (3 if layout == "B" else 2), (layout, len(all_gather_outputs))
        cols = all_gather_outputs[0].shape[1] // 2 if layout in ("A", "C") else all_gather_outputs[0].shape[1]
        full = torch.empty(rows, cols, 4, dtype=torch.uint8, device=all_gather_outputs[0].device)
        if layout in ("A", "C"):
            full[:, :, :2] = all_gather_outputs[0].reshape(rows, cols, 2)
            full[:, :, 2:] = all_gather_outputs[1].reshape(rows, cols, 2)
        else:
            full[:, :, 0] = all_gather_outputs[0]
            full[:, :, 1] = all_gather_outputs[1]
            full[:, :, 2:] = all_gather_outputs[2].reshape(rows, cols, 2)
        weight = full.reshape(rows, 4 * cols).view(torch.float32)
        wrapper = ToyUnsharded if layout == "C" else None
        if out is not None:
            if (wrapper is not None) != isinstance(out, ToyUnsharded):
                raise ToyRefillError(
                    f"layout {layout} cannot refill an unsharded parameter of class {type(out).__name__}"
                )
            # FSDP2 refills the parameter it already has; autograd saved it in forward, so its version stays (a compiled region
            # saves the wrapper's inner tensor, an eager one the wrapper)
            target = out if wrapper is None else out._tensor
            with torch.no_grad(), torch.autograd._unsafe_preserve_version_counter(out):
                with torch.autograd._unsafe_preserve_version_counter(target):
                    target.copy_(weight)
            return None
        return (weight if wrapper is None else wrapper(weight)), (weight,)

    def fsdp_should_release_all_gather_outputs_after_post_all_gather(self):
        return self.RELEASE


class ToyWeightA(ToyWeight):
    LAYOUT = "A"
    RELEASE = False


class ToyWeightB(ToyWeight):
    LAYOUT = "B"
    RELEASE = (
        True  # its weight does not alias the all-gather outputs; a reset must pick the new class's answer up
    )


class ToyWeightC(ToyWeight):
    LAYOUT = "C"
    RELEASE = False


TOY_CLASSES = {"A": ToyWeightA, "B": ToyWeightB, "C": ToyWeightC}


class ToyLinear(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * 0.1)

    def forward(self, x):
        return F.linear(x, self.weight)


class ToyBlock(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.up = ToyLinear(width, hidden)
        self.down = ToyLinear(hidden, width)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(x)))


class ToyNet(nn.Module):
    """Two wrap units of toy weights and a root parameter that gathers no payloads (a plain parameter in the root group)."""

    def __init__(self, width, hidden, blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([ToyBlock(width, hidden) for _ in range(blocks)])
        self.head = nn.Parameter(torch.randn(width, width) * 0.05)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x @ self.head


WIDTH, HIDDEN, TOKENS = 64, 128, 16
LAYOUT_SEQUENCE = ["A", "A", "B", "B", "C", "C", "A", "A"]  # the payload layout of every step: three switches
#: the class of the gathered weight each layout builds (``type(parameter).__name__`` of the unsharded parameter)
WEIGHT_CLASS = {"A": "Parameter", "B": "Parameter", "C": "ToyUnsharded"}


def select_toy_weights(module, name):
    return isinstance(module, ToyLinear) and name == "weight"


def toy_fsdp_params(net):
    """The FSDPParam objects of the toy weights (FSDP2's own state: what the reset acts on), each once."""
    found, seen = [], set()
    for module in net.modules():
        if not isinstance(module, FSDPModule):
            continue
        state = module._get_fsdp_state()
        groups = (
            state._fsdp_param_groups if hasattr(state, "_fsdp_param_groups") else [state._fsdp_param_group]
        )
        for group in groups:
            for fp in group.fsdp_params if group is not None else ():
                if (
                    id(fp) not in seen
                    and hasattr(fp, "_sharded_local_tensor")
                    and isinstance(fp._module_info.module, ToyLinear)
                ):
                    seen.add(id(fp))
                    found.append(fp)
    return found


def switch_layout(net, layout):
    """Rebind every toy weight's local tensor to the class with the other payload layout, sharing the shard's storage (the data does not change).

    Through the sharded parameter: the module holds the unsharded one while a group is unsharded."""
    cls = TOY_CLASSES[layout]
    with torch.no_grad():
        for fp in toy_fsdp_params(net):
            fp.sharded_param._local_tensor = cls(fp.sharded_param._local_tensor._tensor)


def data(step, device):
    g = torch.Generator(device="cpu").manual_seed(100 + step)
    return torch.randn(TOKENS, WIDTH, generator=g).to(device)


def build(device, mesh, reshard, *, compiled=False, grouped=False, mp_policy=None, extension=True):
    """A plain reference model and the same model on FSDP2 with every toy weight in layout A (two wrap units, or one group for both).

    ``extension=False``: the toy weights are plain fp32 parameters (the same values)."""
    kwargs = {} if mp_policy is None else {"mp_policy": mp_policy}
    torch.manual_seed(0)
    plain = ToyNet(WIDTH, HIDDEN).to(device)
    net = copy.deepcopy(plain)
    for weight_owner in [m for m in net.modules() if isinstance(m, ToyLinear)]:
        if extension:
            weight_owner.weight = nn.Parameter(ToyWeightA(weight_owner.weight.detach()))
    if grouped:
        fully_shard(list(net.blocks), mesh=mesh, reshard_after_forward=reshard, **kwargs)
    else:
        for block in net.blocks:
            fully_shard(block, mesh=mesh, reshard_after_forward=reshard, **kwargs)
    fully_shard(net, mesh=mesh, reshard_after_forward=reshard, **kwargs)
    if compiled:
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        for block in net.blocks:
            block.compile(backend="inductor", fullgraph=True, dynamic=False)
    return plain, net


def sharded_grads_equal(net, plain, mesh, prefix=""):
    """Whether every sharded gradient of ``net`` (of the parameters whose name starts with ``prefix``) equals its chunk of ``plain``'s full gradient, bitwise."""
    shard_rank = mesh.get_local_rank(mesh_dim=mesh.ndim - 1)
    shards = mesh.shape[-1]
    ok = True
    net_params = dict(net.named_parameters())
    for n, p in plain.named_parameters():
        if not n.startswith(prefix):
            continue
        grad = net_params[n].grad
        if p.grad is None or grad is None:
            return False
        ok &= bool(torch.equal(grad.to_local(), p.grad.chunk(shards, dim=0)[shard_rank].contiguous()))
    return ok


def run_steps(mesh, device, reshard, compiled, layouts, reset, helper, grouped=False):
    """Train the toy net on FSDP2 through ``layouts`` (the payload layout of each step) next to a plain, unsharded reference.

    Returns one record per step: the gathered weights, the forward output, the sharded gradients, whether they equal the reference.
    ``reset`` False skips the helper after a switch (the control that shows it is needed raises at the next gather).
    """
    plain, net = build(device, mesh, reshard, compiled=compiled, grouped=grouped)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    ref_opt = torch.optim.SGD(plain.parameters(), lr=0.1)
    records = []
    current = "A"
    for step, layout in enumerate(layouts):
        if layout != current:
            switch_layout(net, layout)
            if reset:
                # the default selection (the weights with payloads of their own, not the root's plain head) and an explicit one
                select = None if layout == "B" else select_toy_weights
                assert helper.reset_fsdp2_gather_layout(net, select) == 2 * len(net.blocks)
                for fp in toy_fsdp_params(net):
                    assert not fp.all_gather_outputs and not hasattr(fp, "_unsharded_param")
                    assert type(fp._sharded_local_tensor).LAYOUT == layout
                    if hasattr(
                        fp, "_release_all_gather_outputs_after_post_all_gather"
                    ):  # torch with the release hook
                        assert fp._release_all_gather_outputs_after_post_all_gather == (layout == "B")
            current = layout
        # the gathered weights, through the public unshard(): the all-gather itself, before any compute
        gathered, classes = {}, set()
        for bi, block in enumerate(net.blocks):
            block.unshard()
            for name in ("up", "down"):
                weight = getattr(block, name).weight
                classes.add(type(weight).__name__)
                gathered[f"{bi}.{name}"] = weight.detach().clone()
            block.reshard()
        x = data(step, device)
        out = net(x)
        out.float().pow(2).mean().backward()
        grads = {
            n: p.grad.to_local().detach().clone() for n, p in net.named_parameters() if p.grad is not None
        }
        out_ref = plain(x)
        out_ref.float().pow(2).mean().backward()
        rec = {
            "layout": layout,
            "gathered": gathered,
            "weight_classes": classes,
            "out": out.detach().clone(),
            "grads": grads,
            "gathered_equals_reference": all(
                torch.equal(gathered[f"{bi}.{name}"], getattr(plain.blocks[bi], name).weight.detach())
                for bi in range(len(net.blocks))
                for name in ("up", "down")
            ),
            "out_equals_reference": bool(torch.equal(out, out_ref)),
            "grads_equal_reference": sharded_grads_equal(net, plain, mesh),
            "graphs": torch._dynamo.utils.counters["stats"]["unique_graphs"] if compiled else None,
        }
        opt.step()
        opt.zero_grad(set_to_none=True)
        ref_opt.step()
        ref_opt.zero_grad(set_to_none=True)
        records.append(rec)
    return records


def forward_only_switch(mesh, device, reshard, helper):
    """Switch the layout after a forward pass alone (no backward): with ``reshard_after_forward=False`` the weights are still
    unsharded then, and the reset (its ``reshard()``) has to shard them. The next forward gathers the new payloads."""
    plain, net = build(device, mesh, reshard)
    x = data(0, device)
    with torch.no_grad():
        ref = plain(x)
        assert torch.equal(net(x), ref)
        unsharded_before = [fp.sharded_state for fp in toy_fsdp_params(net)]
        assert set(unsharded_before) == {ShardedState.SHARDED if reshard else ShardedState.UNSHARDED}
        switch_layout(net, "B")
        if not reshard:  # reshard=False is an error for an unsharded weight, and changes nothing
            with pytest.raises(helper.FSDP2GatherLayoutError, match="not SHARDED"):
                helper.reset_fsdp2_gather_layout(net, select_toy_weights, reshard=False)
            assert all(fp.all_gather_outputs for fp in toy_fsdp_params(net))
        assert helper.reset_fsdp2_gather_layout(net, select_toy_weights) == 2 * len(net.blocks)
        assert all(fp.sharded_state is ShardedState.SHARDED for fp in toy_fsdp_params(net))
        assert torch.equal(net(x), ref)
        switch_layout(net, "A")
        assert helper.reset_fsdp2_gather_layout(net, select_toy_weights) == 2 * len(net.blocks)
        assert torch.equal(net(x), ref)
    return unsharded_before


def check_records(switched, control, *, compiled, blocks):
    """The assertions of one (mesh, reshard, compile) case: ``switched`` changed its payload layout, ``control`` never did."""
    assert [r["layout"] for r in switched] == LAYOUT_SEQUENCE
    first_c = LAYOUT_SEQUENCE.index("C")
    for step, (a, b) in enumerate(zip(switched, control)):
        # What is gathered is the master, whatever the payloads: it equals the full-tensor reference bitwise. The compiled
        # blocks' kernels round differently from the eager reference after the first update, so there the reference is
        # compared at step 0 only and the control (the same kernels, no switch) at every step.
        if not compiled or step == 0:
            assert a["gathered_equals_reference"], (
                f"step {step}: the gathered weight differs from the full-tensor reference"
            )
            assert b["gathered_equals_reference"], (
                f"step {step}: the control's gathered weight differs from the reference"
            )
        assert a["weight_classes"] == {WEIGHT_CLASS[a["layout"]]}, (step, a["weight_classes"])
        assert b["weight_classes"] == {WEIGHT_CLASS["A"]}, (step, b["weight_classes"])
        assert all(torch.equal(a["gathered"][k], b["gathered"][k]) for k in a["gathered"]), step
        assert torch.equal(a["out"], b["out"]), f"step {step}: forward differs from the control"
        assert set(a["grads"]) == set(b["grads"]) and a["grads"]
        assert all(torch.equal(a["grads"][k], b["grads"][k]) for k in a["grads"]), (
            f"step {step}: gradients differ from the control"
        )
        if compiled:
            # A and B gather a plain weight and compile nothing again. The gathered weight of C is another class: one new
            # graph per compiled block, at the first step of C, and none after it (back at A the cached graph is used).
            assert b["graphs"] == control[0]["graphs"] >= 1, (step, b["graphs"])
            expected = control[0]["graphs"] + (blocks if step >= first_c else 0)
            assert a["graphs"] == expected, (step, a["layout"], a["graphs"], expected)
        else:
            # eager: the same kernels as the plain model, so its output and gradients are bitwise equal to it too
            assert a["out_equals_reference"], f"step {step}: forward differs from the reference"
            assert a["grads_equal_reference"], f"step {step}: gradients differ from the reference"


#: what FSDP2 raises when the payload layout changes and nothing was reset: torch 2.11 and 2.14 (the copy-out into outputs
#: of the old size), torch 2.16 (its layout check on the second call)
FSDP2_LAYOUT_ERROR = re.compile(
    r"split_with_sizes_copy_out expected an out= argument of size \d+, got size \d+"
    r"|fsdp_pre_all_gather for \S+ returned \d+ inputs, but \d+ on its first call"
)


def failure_without_reset(mesh, device, reshard, helper):
    """Switch the layout and gather again without the reset: what FSDP2 does. Returns ``("raised", message)``.

    Only FSDP2's own error counts; any other exception (a bug of this harness, a collective error, the toy's own assert) propagates.
    """
    try:
        records = run_steps(mesh, device, reshard, False, ["A", "B"], reset=False, helper=helper)
    except Exception as exc:  # noqa: BLE001 - the message decides below
        message = f"{type(exc).__name__}: {exc}"
        if not FSDP2_LAYOUT_ERROR.search(message):
            raise
        return "raised", message
    last = records[-1]
    return ("ok" if last["gathered_equals_reference"] and last["out_equals_reference"] else "wrong"), None


def failure_without_rebuilding_the_unsharded_parameter(mesh, device, reshard, helper):
    """The reset without the rebuild of the unsharded parameter (everything else as the helper does it) cannot switch to layout C.

    C builds another class of weight, and FSDP2 refills the parameter it already has, which is of A's class: the toy's hook
    refuses (``ToyRefillError``). The helper itself (with the rebuild) switches A -> C: that is asserted first, on the same model.
    """
    plain, net = build(device, mesh, reshard)
    x = data(0, device)
    net(x).float().pow(2).mean().backward()  # the first gathers: FSDP2 holds the unsharded parameters now
    net.zero_grad(set_to_none=True)
    switch_layout(net, "C")
    assert helper.reset_fsdp2_gather_layout(net) == 2 * len(net.blocks)
    out = net(x)
    assert torch.equal(out, plain(x)) and all(
        isinstance(fp._unsharded_param, ToyUnsharded) for fp in toy_fsdp_params(net)
    )
    plain, net = build(device, mesh, reshard)
    net(x).float().pow(2).mean().backward()
    net.zero_grad(set_to_none=True)
    switch_layout(net, "C")

    def drop_without_the_unsharded_parameter(
        fp,
    ):  # the helper's _drop_gather_state minus the ``del _unsharded_param``
        fp.all_gather_outputs = []
        fp._unsharded_inner_tensors = []
        vars(fp).pop("_extensions_data", None)

    helper._drop_gather_state = drop_without_the_unsharded_parameter
    try:
        assert helper.reset_fsdp2_gather_layout(net) == 2 * len(net.blocks)
        net(x)
    except ToyRefillError as exc:
        return "raised", f"{type(exc).__name__}: {exc}"
    return "wrong", None


def accumulated_without_sync(mesh, device, reshard, helper, *, guard):
    """A no-sync microbatch, a switch and its reset, then the synchronised microbatch: the gradient the optimizer sees.

    Returns ``(grads == x1 + x2 reference, grads == x2-only reference)`` for the toy weights (the root's plain head is not reset:
    it accumulates both either way). With the guard the reset is refused (and changes nothing:
    training goes on in layout A and accumulates both). Without it (the helper's unchecked mutation) the gradient of the first
    microbatch, which sits on the unsharded parameters the reset drops, is lost.
    """
    plain, net = build(device, mesh, reshard)
    x1, x2 = data(0, device), data(1, device)
    net.set_requires_gradient_sync(False)
    net(x1).float().pow(2).mean().backward()
    assert all(
        fp._unsharded_param.grad is not None for fp in toy_fsdp_params(net)
    )  # the gradient is parked there
    switch_layout(net, "B")
    if guard:
        with pytest.raises(helper.FSDP2GatherLayoutError, match="not reduced"):
            helper.reset_fsdp2_gather_layout(net)
        assert all(fp.all_gather_outputs and hasattr(fp, "_unsharded_param") for fp in toy_fsdp_params(net))
        switch_layout(net, "A")  # nothing was reset, so FSDP2 still holds layout A's state
    else:
        for fp in toy_fsdp_params(net):
            helper._drop_gather_state(fp)
            fp._init_extensions()
    net.set_requires_gradient_sync(True)
    net(x2).float().pow(2).mean().backward()
    plain(x1).float().pow(2).mean().backward()
    last_only = copy.deepcopy(plain)
    last_only.zero_grad(set_to_none=True)
    last_only(x2).float().pow(2).mean().backward()
    last_equal = sharded_grads_equal(net, last_only, mesh, "blocks")
    plain(x2).float().pow(2).mean().backward()
    return sharded_grads_equal(net, plain, mesh, "blocks"), last_equal


def refused_with_a_reduce_dtype(mesh, device, reshard, helper):
    """With a ``reduce_dtype`` the no-sync gradient lives elsewhere (2.11, 2.14: ``unsharded_accumulated_grad``; 2.16: the leaf): refused too."""
    from torch.distributed.fsdp import MixedPrecisionPolicy

    _, net = build(device, mesh, reshard, mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.bfloat16))
    net.set_requires_gradient_sync(False)
    net(data(0, device)).float().pow(2).mean().backward()
    switch_layout(net, "B")
    with pytest.raises(helper.FSDP2GatherLayoutError, match="not reduced"):
        helper.reset_fsdp2_gather_layout(net)
    assert all(fp.all_gather_outputs and hasattr(fp, "_unsharded_param") for fp in toy_fsdp_params(net))


def to_plain_and_back(mesh, device, reshard, helper):
    """Two of four toy weights switch from the extension to a plain local tensor, the other two to layout B: the default selection
    resets all four (the plain ones hold two stale outputs and the extension's record), and training continues bitwise."""
    plain, net = build(device, mesh, reshard)
    x = data(0, device)
    net(x).float().pow(2).mean().backward()
    net.zero_grad(set_to_none=True)
    fps = toy_fsdp_params(net)
    for fp in fps[:2]:
        fp.sharded_param._local_tensor = fp.sharded_param._local_tensor._tensor  # a plain shard
    for fp in fps[2:]:
        fp.sharded_param._local_tensor = ToyWeightB(fp.sharded_param._local_tensor._tensor)
    assert all(len(fp.all_gather_outputs) == 2 for fp in fps[:2])
    assert helper.reset_fsdp2_gather_layout(net) == len(fps)  # the default selection: it did gather payloads
    assert all(not fp.all_gather_outputs and not hasattr(fp, "_unsharded_param") for fp in fps)
    assert all(getattr(fp, "_extensions_data", None) is None for fp in fps[:2])
    ref = plain(x)
    assert torch.equal(net(x), ref)
    for fp in fps[:2]:
        assert len(fp.all_gather_outputs) == 1  # gathered as a plain weight
    ref.float().pow(2).mean().backward()
    net(x).float().pow(2).mean().backward()
    return sharded_grads_equal(net, plain, mesh)


def grad_upcast_after_switch(mesh, device, reshard, helper):
    """Plain -> extension -> plain on real FSDP2 with a gradient dtype wider than the compute dtype (``reduce_dtype=float64``):
    torch 2.16 lets autograd leave the gradient of a plain weight in the compute dtype (``grad_dtype=None`` on its unsharded
    parameter from pre-forward to post-backward) but never that of an extension, whose backward may read ``grad_dtype``. The group
    decides at lazy init (and on an explicit ``FSDPModule.unshard()``, not in its own pre-forward unshard), so after a switch the
    reset has to decide again. Asserted at every stage: the group's list, the
    ``grad_dtype`` the unsharded parameters have during the forward, and that training still equals the reference bitwise.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy

    policy = MixedPrecisionPolicy(reduce_dtype=torch.float64)
    plain, net = build(device, mesh, reshard, mp_policy=policy, extension=False)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    ref_opt = torch.optim.SGD(plain.parameters(), lr=0.1)
    fps = toy_fsdp_params(net)

    def deferring():
        return [
            fp
            for fp in fps
            if any(fp is q for q in fp._fsdp_group_of_the_test._fsdp_params_deferring_grad_upcast)
        ]

    for module in net.modules():  # which group each toy weight is in
        if isinstance(module, FSDPModule):
            state = module._get_fsdp_state()
            for group in (
                state._fsdp_param_groups
                if hasattr(state, "_fsdp_param_groups")
                else [state._fsdp_param_group]
            ):
                for fp in group.fsdp_params:
                    fp._fsdp_group_of_the_test = group

    def step(index):
        x = data(index, device)
        out = net(x)
        # the unsharded parameters exist now (pre-forward set their grad_dtype); backward restores it
        grad_dtypes = {fp._unsharded_param.grad_dtype for fp in fps}
        out.float().pow(2).mean().backward()
        ref = plain(x)
        ref.float().pow(2).mean().backward()
        assert torch.equal(out, ref) and sharded_grads_equal(net, plain, mesh), index
        opt.step()
        opt.zero_grad(set_to_none=True)
        ref_opt.step()
        ref_opt.zero_grad(set_to_none=True)
        return grad_dtypes

    # stage 0: plain weights (the premise: they defer, so their gradient dtype is None between pre-forward and post-backward)
    assert step(0) == {None} and deferring() == fps
    # stage 1: plain -> extension (what lazy init decided is stale: the extension would keep the plain weight's deferral)
    with torch.no_grad():
        for fp in fps:
            fp.sharded_param._local_tensor = ToyWeightB(fp.sharded_param._local_tensor)
    assert helper.reset_fsdp2_gather_layout(net) == len(fps)
    assert deferring() == [], "an extension kept the plain weight's gradient-upcast deferral"
    assert step(1) == {torch.float64}, "its unsharded parameter must keep grad_dtype, not None"
    # stage 2: extension -> plain (the other direction)
    with torch.no_grad():
        for fp in fps:
            fp.sharded_param._local_tensor = fp.sharded_param._local_tensor._tensor
    assert helper.reset_fsdp2_gather_layout(net) == len(fps)
    assert deferring() == fps
    assert step(2) == {None}


# ---------------------------------------------------------------------------------------------------------------------
# the workers
# ---------------------------------------------------------------------------------------------------------------------


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _say(rank, text):
    if rank == 0:
        print(text, flush=True)


def _scenario_switches(ctx):
    """Switch A -> B -> C -> A with the reset; bitwise equal to the reference and the control. The forward-only switch too (eager)."""
    for reshard in ctx.reshards:
        switched = run_steps(ctx.mesh, ctx.device, reshard, ctx.compiled, LAYOUT_SEQUENCE, True, ctx.helper)
        control = run_steps(
            ctx.mesh, ctx.device, reshard, ctx.compiled, ["A"] * len(LAYOUT_SEQUENCE), False, ctx.helper
        )
        check_records(switched, control, compiled=ctx.compiled, blocks=2)
        _say(
            ctx.rank,
            f"GATHER_RESET_CASE device={ctx.device_type} mesh={ctx.mesh_shape} compiled={ctx.compiled} reshard={reshard} "
            f"steps={len(switched)} layouts={''.join(r['layout'] for r in switched)} graphs={switched[-1]['graphs']} "
            f"graph_counts={','.join(str(r['graphs']) for r in switched)} bitwise=equal",
        )
    if not ctx.compiled:
        for reshard in ctx.reshards:
            states = forward_only_switch(ctx.mesh, ctx.device, reshard, ctx.helper)
            _say(
                ctx.rank,
                f"GATHER_RESET_FORWARD_ONLY reshard={reshard} states_before_reset={sorted({str(x) for x in states})}",
            )


def _scenario_guards(ctx):
    """The refusals and selections on real FSDP2: a no-sync microbatch, an extension -> plain switch, modules wrapped together, the rebuild."""
    for reshard in ctx.reshards:
        refused = accumulated_without_sync(ctx.mesh, ctx.device, reshard, ctx.helper, guard=True)
        assert refused == (True, False), refused  # refused, and the training accumulated x1 + x2
        lost = accumulated_without_sync(ctx.mesh, ctx.device, reshard, ctx.helper, guard=False)
        assert lost == (False, True), lost  # unguarded: x1 is gone, only x2 was reduced
        _say(
            ctx.rank,
            f"GATHER_RESET_NO_SYNC reshard={reshard} guarded=refused_and_accumulated unguarded=first_microbatch_lost",
        )
        refused_with_a_reduce_dtype(ctx.mesh, ctx.device, reshard, ctx.helper)
        assert to_plain_and_back(ctx.mesh, ctx.device, reshard, ctx.helper)
        _say(ctx.rank, f"GATHER_RESET_TO_PLAIN reshard={reshard} bitwise=equal")
        switched = run_steps(
            ctx.mesh, ctx.device, reshard, False, LAYOUT_SEQUENCE, True, ctx.helper, grouped=True
        )
        control = run_steps(
            ctx.mesh,
            ctx.device,
            reshard,
            False,
            ["A"] * len(LAYOUT_SEQUENCE),
            False,
            ctx.helper,
            grouped=True,
        )
        check_records(switched, control, compiled=False, blocks=2)
        _say(ctx.rank, f"GATHER_RESET_GROUPED reshard={reshard} steps={len(switched)} bitwise=equal")
    # last: the failures leave FSDP2's state unusable
    outcome, message = failure_without_rebuilding_the_unsharded_parameter(
        ctx.mesh, ctx.device, ctx.reshards[0], ctx.helper
    )
    _say(ctx.rank, f"GATHER_RESET_REBUILD_NEEDED outcome={outcome} message={message}")
    assert outcome == "raised"


def _scenario_negative(ctx):
    """Without the reset the switch fails in FSDP2's own all-gather (its error is asserted, not any exception)."""
    outcome, message = failure_without_reset(ctx.mesh, ctx.device, ctx.reshards[0], ctx.helper)
    _say(ctx.rank, f"GATHER_RESET_NEGATIVE reshard={ctx.reshards[0]} outcome={outcome} message={message}")
    assert outcome == "raised", "without the reset the switch must fail in FSDP2's all-gather"


def _scenario_upcast(ctx):
    """The gradient-upcast decision follows a weight that switches between a plain tensor and an extension (torch 2.16)."""
    for reshard in ctx.reshards:
        grad_upcast_after_switch(ctx.mesh, ctx.device, reshard, ctx.helper)
        _say(
            ctx.rank,
            f"GATHER_RESET_GRAD_UPCAST reshard={reshard} plain_to_extension=decided_again extension_to_plain=decided_again bitwise=equal",
        )


SCENARIOS = {
    "switches": _scenario_switches,
    "guards": _scenario_guards,
    "negative": _scenario_negative,
    "upcast": _scenario_upcast,
}


def _worker(
    rank, world, port, store_file, mesh_shape, device_type, compiled, reshards, scenario, helper_file
):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    spec = importlib.util.spec_from_file_location("fsdp2_gather_reset_worker", helper_file)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    if device_type == "cuda":
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
        device = torch.device("cuda", rank)
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{store_file}")
        device = torch.device("cpu")
    try:
        if len(mesh_shape) == 1:
            mesh = init_device_mesh(device_type, mesh_shape)
        else:
            mesh = init_device_mesh(device_type, mesh_shape, mesh_dim_names=("replicate", "shard"))
        ctx = types.SimpleNamespace(
            rank=rank,
            mesh=mesh,
            mesh_shape=mesh_shape,
            device=device,
            device_type=device_type,
            compiled=compiled,
            reshards=reshards,
            helper=helper,
        )
        SCENARIOS[scenario](ctx)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn(world, mesh_shape, device_type, scenario, compiled=False, reshards=None):
    """Run ``scenario`` in ``world`` processes. The CPU (gloo) tests run in the xdist job next to other tests, so their
    ranks meet through a file store in a fresh directory: a port picked by bind-and-close (``_free_port``) can be taken by
    another process before rank 0 binds it. The GPU tests are serial (``multigpu``) and keep the TCP rendezvous."""
    import tempfile

    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as store_dir:
        mp.spawn(
            _worker,
            args=(
                world,
                _free_port() if device_type == "cuda" else None,
                os.path.join(store_dir, "rendezvous"),
                mesh_shape,
                device_type,
                compiled,
                RESHARDS if reshards is None else reshards,
                scenario,
                str(HELPER_FILE),
            ),
            nprocs=world,
            join=True,
        )


RESHARDS = [True, False]


@needs_fsdp2
def test_cpu_two_rank_fsdp2_resets_and_continues_bitwise():
    _spawn(2, (2,), "cpu", "switches")


@needs_fsdp2
def test_cpu_hsdp_2x2_resets_and_continues_bitwise():
    _spawn(4, (2, 2), "cpu", "switches")


@needs_fsdp2
def test_cpu_two_rank_fsdp2_guards_selection_and_rebuild():
    _spawn(2, (2,), "cpu", "guards")


@needs_fsdp2
def test_cpu_two_rank_fsdp2_fails_without_the_reset():
    _spawn(2, (2,), "cpu", "negative", reshards=[True])


@needs_fsdp2
@needs_grad_upcast_deferral
def test_cpu_two_rank_fsdp2_decides_the_gradient_upcast_again():
    _spawn(2, (2,), "cpu", "upcast")


@needs_fsdp2
@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("c++") is None, reason="inductor on CPU needs a C++ compiler"
)
def test_cpu_two_rank_fsdp2_compiled_resets_and_continues_bitwise():
    _spawn(2, (2,), "cpu", "switches", compiled=True)


@needs_fsdp2
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_gpu_two_rank_fsdp2_resets_and_continues_bitwise(compiled):
    _spawn(2, (2,), "cuda", "switches", compiled=compiled)


@needs_fsdp2
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="needs four GPUs")
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_gpu_hsdp_2x2_resets_and_continues_bitwise(compiled):
    _spawn(4, (2, 2), "cuda", "switches", compiled=compiled)


@needs_fsdp2
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_guards_selection_and_rebuild():
    _spawn(2, (2,), "cuda", "guards")


@needs_fsdp2
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_fails_without_the_reset():
    _spawn(2, (2,), "cuda", "negative", reshards=[True])


@needs_fsdp2
@needs_grad_upcast_deferral
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_decides_the_gradient_upcast_again():
    _spawn(2, (2,), "cuda", "upcast")


@needs_fsdp2
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="needs four GPUs")
def test_gpu_hsdp_2x2_fails_without_the_reset():
    _spawn(4, (2, 2), "cuda", "negative", reshards=[True])
