###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The one-pass all-gather copy-out of the A6W4 pre-quantized FSDP2 gather and its install helper
(``quantization_fp6_a6w4_copy_out``, ``triton/quantization/all_gather_copy_out_kernel``).

Host only (any machine): the plan arithmetic (word sizes, fallback reasons, chunking, the inputs torch rejects, the 32-bit index limit), the
function's fallback to torch's default on CPU tensors, and the install routes: the slot of the installed torch on a real FSDP2 model (one gloo
process), with a stand-in slot where the torch has none; a stand-in ``set_all_gather_layout`` (and ``torch.distributed.fsdp.experimental``) for the
public route, and a model whose groups have no slot, so that each route and the warning are tested whichever torch runs the suite.

GPU (any; the kernel is Triton): the contract test. The function must write exactly the bytes of a pure-indexing oracle, into whole output buffers
(so untouched tails and neighbours count), for worlds 2, 8, 32 and 64, bf16 and uint8 all-gather buffers (the latter with outputs of mixed
dtypes), plain splits and K-major slabs with rows of any byte length down to one byte, outputs that are a prefix of a larger buffer, misaligned
buffers, and the real Flux A6W4 unit layouts. A torch that has ``_default_all_gather_output_fn`` adds the comparison with its bytes, which says
which side is wrong if torch changes the contract, and the layouts the function hands back to torch (uneven shards that torch trims); a torch
without it (Turbo's CI image) still runs the kernel against the oracle. The self-check (the first gather of a layout compared with a reference
function) is tested with a deliberately wrong kernel and a deliberately wrong reference.
"""

import dataclasses
import sys
import types
import warnings
from typing import List, Optional

import pytest
import torch

from primus_turbo.pytorch.kernels.quantization import quantization_fp6_a6w4_copy_out as copy_out_mod
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_copy_out import (
    A6W4CopyOut,
    a6w4_copy_out_route,
    install_a6w4_copy_out,
)
from primus_turbo.triton.quantization.all_gather_copy_out_kernel import (
    CopyOutConfig,
    copy_out_segments,
    plan_copy_out,
)

BF16 = torch.bfloat16
FALLBACK_REASON_FEWER = "fewer than"

try:
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
        _default_all_gather_output_fn as TORCH_DEFAULT,
    )
except ImportError:
    TORCH_DEFAULT = None

needs_torch_default = pytest.mark.skipif(
    TORCH_DEFAULT is None, reason="this torch has no FSDP2 all-gather output function"
)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# ---------------------------------------------------------------------------------------------------------------------
# the plan (plain arithmetic)
# ---------------------------------------------------------------------------------------------------------------------


def _segments(
    world=8,
    eb=1,
    split=(64, 96),
    outer=(1, 8),
    out_nbytes=None,
    src_align=8,
    dst_aligns=None,
    cfg=None,
    items=None,
):
    cfg = cfg or CopyOutConfig()
    out_nbytes = out_nbytes or [world * s * eb for s in split]
    return copy_out_segments(
        cfg,
        world,
        eb,
        split,
        outer,
        out_nbytes,
        items or [1] * len(split),
        src_align,
        dst_aligns or [8] * len(split),
    )


def test_a_plain_piece_and_a_slab_are_segments_with_the_largest_word_the_alignment_allows():
    segs, chunk_bytes, why = _segments(world=8, split=(64, 96), outer=(1, 8))
    assert why is None and chunk_bytes == 160
    # (output, byte offset, row bytes, rows, word bytes): the run is 64 bytes at offset 0, the slab 8 rows of 12 bytes at offset 64
    assert segs == [(0, 0, 64, 1, 8), (1, 64, 12, 8, 4)]


def _fsdp2_unit_group(world, linears):
    """The byte pieces of one FSDP2 group of A6W4 linears ``(n, k)`` (each: row q, row scales, K-major q and scale slabs, a bf16 bias)."""
    split, outer, items = [], [], []
    for n, k in linears:
        ns = n // world
        split += [ns * k // 2, ns * k // 32, k * ns // 2, k * ns // 32, ns * 2]
        outer += [1, 1, k, k, 1]
        items += [1, 1, 1, 1, 2]
    return split, outer, items


def test_the_word_size_is_chosen_per_piece_so_a_52_byte_row_takes_4_byte_words_next_to_8_byte_pieces():
    # 2 ranks, the FSDP2 test's block: up, down and a 3328-row linear whose dgrad scale slab has 52-byte rows (1664 / 32 bytes)
    split, outer, items = _fsdp2_unit_group(2, [(12288, 3072), (3072, 12288), (3328, 3072)])
    out_nbytes = [2 * s for s in split]
    segs, chunk_bytes, why = copy_out_segments(
        CopyOutConfig(), 2, 1, split, outer, out_nbytes, items, 8, [8] * len(split)
    )
    assert why is None and chunk_bytes % 8 == 0
    assert {seg[4] for seg in segs} == {4, 8}
    slab = [seg for seg in segs if seg[2] == 52]
    assert len(slab) == 1 and slab[0][3] == 3072 and slab[0][4] == 4
    # without the 3328-row linear (a plain bf16 weight in the group) no piece has a row that is not a multiple of 8
    split, outer, items = _fsdp2_unit_group(2, [(12288, 3072), (3072, 12288)])
    segs, _, why = copy_out_segments(
        CopyOutConfig(), 2, 1, split, outer, [2 * s for s in split], items, 8, [8] * len(split)
    )
    assert why is None and {seg[4] for seg in segs} == {8}


@pytest.mark.parametrize(
    "src_align,dst_align,word",
    [(8, 8, 8), (4, 8, 4), (8, 4, 4), (2, 8, 1), (8, 1, 1), (1, 1, 1)],
)
def test_the_word_size_follows_both_pointers(src_align, dst_align, word):
    segs, _, why = _segments(world=2, split=(64,), outer=(1,), src_align=src_align, dst_aligns=[dst_align])
    assert why is None and segs[0][4] == word


def test_rows_of_three_bytes_are_copied_as_bytes():
    # the 2-D uint8 scale slab of a 96-row shard: ns / 32 = 3 bytes per row, 3072 rows
    segs, _, why = _segments(world=32, split=(3 * 3072,), outer=(3072,))
    assert why is None and segs == [(0, 0, 3, 3072, 1)]


def test_the_word_size_is_capped_by_the_config():
    segs, _, _ = _segments(world=2, split=(64,), outer=(1,), cfg=CopyOutConfig(words=(4, 1)))
    assert segs[0][4] == 4
    segs, _, _ = _segments(world=2, split=(64,), outer=(1,), cfg=CopyOutConfig(words=(1,)))
    assert segs[0][4] == 1


def test_empty_pieces_are_skipped():
    segs, chunk_bytes, why = _segments(world=4, split=(0, 8), outer=(1, 1))
    assert why is None and chunk_bytes == 8 and [s[0] for s in segs] == [1]


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        (
            dict(out_nbytes=[8 * 64 - 8, 8 * 96]),
            FALLBACK_REASON_FEWER,
        ),  # an uneven shard: torch trims the output
        (
            dict(out_nbytes=[8 * 64, 8 * 96 + 8], outer=(1, 8)),
            "rows and",
        ),  # a slab whose output is not the gathered bytes
        (dict(split=(64, 100), outer=(1, 8)), "whole rows"),  # 100 bytes is not 8 whole rows
    ],
)
def test_layouts_the_kernel_does_not_cover_have_a_reason(kwargs, reason):
    segs, _, why = _segments(**kwargs)
    assert segs is None and reason in why


def test_an_output_larger_than_the_gathered_bytes_of_a_plain_piece_is_a_prefix_fill():
    segs, _, why = _segments(world=4, split=(16,), outer=(1,), out_nbytes=[4 * 16 + 40])
    assert why is None and segs == [(0, 0, 16, 1, 8)]


def test_a_plain_piece_that_is_not_whole_output_elements_is_not_the_kernels():
    # torch's function raises on it (view(world, -1) of 3 bytes into bf16 elements): the caller hands it to torch, which raises
    segs, _, why = _segments(world=2, split=(3,), outer=(1,), out_nbytes=[6], items=[2])
    assert segs is None and "whole 2-byte elements" in why
    segs, _, why = _segments(world=2, split=(4,), outer=(1,), out_nbytes=[8], items=[2])
    assert why is None and segs == [(0, 0, 4, 1, 4)]


@pytest.mark.parametrize(
    "kwargs,fast",
    [
        # a run: word * 2**31 bytes is the limit with 8-byte words, the 2**31 bytes of one rank's piece with 1-byte words
        (dict(world=2, split=(8 << 30,), outer=(1,)), True),  # 2**30 words
        (dict(world=2, split=(8 << 31,), outer=(1,)), False),  # 2**31 words
        (dict(world=2, split=(1 << 31,), outer=(1,), dst_aligns=[1]), False),  # 2**31 one-byte words
        (
            dict(world=2, split=((1 << 31) - 1,), outer=(1,), dst_aligns=[1]),
            False,
        ),  # the last tile's padding crosses 2**31
        (dict(world=2, split=(1 << 30,), outer=(1,), dst_aligns=[1]), True),
        # a slab: the ranks' rows side by side make the destination row
        (dict(world=4, split=(8 << 29,), outer=(2,)), True),  # a row of 4 x 2**28 words
        (dict(world=8, split=(8 << 29,), outer=(2,)), False),  # a row of 8 x 2**28 = 2**31 words
    ],
)
def test_a_run_or_row_of_2_to_the_31_words_is_not_the_kernels(kwargs, fast):
    # the kernel's column index is int32: it would wrap, the mask would still pass, and the store would land before the output
    segs, _, why = _segments(**kwargs)
    assert (why is None) == fast and (segs is not None) == fast
    if not fast:
        assert "32-bit" in why


def test_the_rows_of_a_slab_are_int32_too():
    segs, _, why = _segments(world=2, eb=1, split=(1 << 31,), outer=(1 << 31,), dst_aligns=[1])
    assert segs is None and "32-bit" in why


def test_the_plan_is_chunked_by_max_pieces_and_every_chunk_covers_its_pieces_in_the_grid():
    cfg = CopyOutConfig(max_pieces=5, t8=(32, 2, 16), t4=(64, 4, 32), t1=(128, 4, 64))
    world, split, outer = 8, [96] * 12, [1, 4, 8] * 4
    plan, why = plan_copy_out(
        cfg, world, 1, split, outer, [world * s for s in split], [1] * 12, 8, [8] * 12, "cpu"
    )
    assert why is None and [c.pieces for c in plan.chunks] == [5, 5, 2]
    assert [c.pieces_p2 for c in plan.chunks] == [8, 8, 2]
    assert sorted(i for c in plan.chunks for i in c.outputs) == list(range(12))
    for c in plan.chunks:
        starts = c.table[:, 5].tolist()
        assert starts[0] == 0 and starts == sorted(starts) and starts[-1] < c.grid
        assert c.table[:, 0].tolist() == list(
            range(c.pieces)
        )  # the output slot of each piece in the chunk's pointer arguments
    # a run of world * ncb programs: 96 bytes of 8-byte words = 12 words, 32 per block -> one block per rank
    first = plan.chunks[0].table[0].tolist()
    assert first[:4] == [0, 0, 12, 1] and first[6] == 1
    assert (
        plan.chunks[0].table[1, 5].item() == world * 1
    )  # the next piece starts after the run's world programs


# ---------------------------------------------------------------------------------------------------------------------
# the function without a GPU
# ---------------------------------------------------------------------------------------------------------------------


@needs_torch_default
def test_cpu_tensors_go_to_torch_and_are_counted():
    world = 2
    ag = torch.arange(world * 24, dtype=torch.uint8)
    split, outer = [8, 16], [1, 1]
    a = [torch.zeros(world * s, dtype=torch.uint8) for s in split]
    b = [torch.zeros(world * s, dtype=torch.uint8) for s in split]
    TORCH_DEFAULT(ag, a, split_sizes=split, outer_sizes=outer, world_size=world)
    fn = A6W4CopyOut()
    with pytest.warns(RuntimeWarning, match="not on a GPU"):  # a taken fallback is never silent
        fn(ag, b, split_sizes=split, outer_sizes=outer, world_size=world)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert (fn.calls, fn.fallback_calls, fn.fast_calls) == (1, 1, 0) and "not on a GPU" in fn.last_fallback
    with warnings.catch_warnings():  # the same reason again: counted, not warned again
        warnings.simplefilter("error")
        fn(ag, b, split_sizes=split, outer_sizes=outer, world_size=world)
    assert fn.fallback_calls == 2


def test_a_buffer_and_outputs_of_other_dtypes_go_to_the_fallback_which_decides():
    # a bf16 buffer with an fp32 output: torch's function rejects it, so the one-pass function must not copy raw bytes into it
    calls = []

    def reference(all_gather_output, outputs, *, split_sizes, outer_sizes, world_size):
        calls.append(world_size)

    fn = A6W4CopyOut(fallback=reference)
    ag = torch.zeros(16, dtype=BF16)
    with pytest.warns(RuntimeWarning, match="another dtype"):
        fn(ag, [torch.zeros(16, dtype=torch.float32)], split_sizes=[8], outer_sizes=[1], world_size=2)
    assert calls == [2] and "another dtype" in fn.last_fallback and fn.fallback_calls == 1
    # a uint8 buffer takes outputs of any dtype (a mixed-dtype group): not this reason (it is a CPU buffer, so the fallback again, for that one)
    with pytest.warns(RuntimeWarning, match="not on a GPU"):
        fn(
            torch.zeros(16, dtype=torch.uint8),
            [torch.zeros(8, dtype=BF16)],
            split_sizes=[8],
            outer_sizes=[1],
            world_size=2,
        )
    assert "another dtype" not in fn.last_fallback and calls == [2, 2]


@needs_torch_default
def test_what_torch_rejects_is_rejected_by_the_function_too():
    ag = torch.zeros(16, dtype=BF16)
    outs = [torch.zeros(16, dtype=torch.float32)]
    with pytest.raises(RuntimeError):
        TORCH_DEFAULT(ag, outs, split_sizes=[8], outer_sizes=[1], world_size=2)
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError):
        A6W4CopyOut()(ag, outs, split_sizes=[8], outer_sizes=[1], world_size=2)


def test_without_a_fallback_a_layout_the_kernel_does_not_cover_raises():
    fn = A6W4CopyOut(fallback=None)
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match="does not cover this layout"):
        fn(
            torch.zeros(8, dtype=torch.uint8),
            [torch.zeros(8, dtype=torch.uint8)],
            split_sizes=[4],
            outer_sizes=[1],
            world_size=2,
        )
    assert fn.fallback_calls == 1


def test_the_plan_cache_holds_at_least_one_plan():
    with pytest.raises(ValueError, match="max_plans"):
        A6W4CopyOut(max_plans=0)


def test_the_config_is_checked():
    with pytest.raises(ValueError, match="descending"):
        CopyOutConfig(words=(4, 8, 1))
    with pytest.raises(ValueError, match="ends in 1"):
        CopyOutConfig(words=(8, 4))
    with pytest.raises(ValueError, match="max_pieces"):
        CopyOutConfig(max_pieces=0)


# ---------------------------------------------------------------------------------------------------------------------
# the install routes (real FSDP2 on one gloo process: the groups and their slots are torch's own)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def fsdp_world1(tmp_path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if dist.is_initialized():
        pytest.skip("a process group is already initialized")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def is_a6w4_shard(local: torch.Tensor) -> bool:
    """The framework's own test: here a weight with 16 columns is "A6W4"."""
    return local.ndim == 2 and local.shape[1] == 16


def _model(mesh):
    """Two wrap units (one with an "A6W4" weight, one without) and a root with a plain parameter of its own."""
    from torch.distributed.fsdp import fully_shard

    model = torch.nn.Sequential(torch.nn.Linear(16, 8, bias=False), torch.nn.Linear(8, 8, bias=False))
    model.scale = torch.nn.Parameter(torch.ones(4))
    fully_shard(model[0], mesh=mesh)
    fully_shard(model[1], mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _groups(module):
    return list(module._get_fsdp_state()._fsdp_param_groups)


def _slots(model):
    """The all-gather output function of every param group of ``model`` (``None`` where a group has no slot)."""
    return [
        getattr(g, "_all_gather_output_fn", None)
        for m in model.modules()
        if hasattr(m, "_get_fsdp_state")
        for g in _groups(m)
    ]


def _contract_default(all_gather_output, outputs, *, split_sizes, outer_sizes, world_size):
    """A stand-in for torch's default function: the initial value of a slot on a torch that has none."""


def _reads_the_slot(all_gather_result, fsdp_params, group, *, all_gather_output_fn=_contract_default):
    """A stand-in for ``foreach_all_gather_copy_out`` of a torch whose param groups have the slot."""


def _slot_route(monkeypatch, model):
    """Force the slot route: the installed torch's own where it has the slot; where it has none (Turbo's CI image), stand-ins for what it lacks
    (the reader, the default function, a slot on every param group of ``model``), so that the route is tested on any torch."""
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives

    monkeypatch.delattr(FSDPModule, "set_all_gather_layout", raising=False)
    if a6w4_copy_out_route() != copy_out_mod.ROUTE_SLOT:
        monkeypatch.setattr(_fsdp_collectives, "foreach_all_gather_copy_out", _reads_the_slot, raising=False)
        monkeypatch.setattr(
            _fsdp_collectives, "_default_all_gather_output_fn", _contract_default, raising=False
        )
        for module in model.modules():
            if hasattr(module, "_get_fsdp_state"):
                for group in _groups(module):
                    group._all_gather_output_fn = _contract_default
    assert a6w4_copy_out_route() == copy_out_mod.ROUTE_SLOT


def test_the_slot_route_hooks_the_a6w4_group_only(fsdp_world1, monkeypatch):
    model = _model(fsdp_world1)
    _slot_route(monkeypatch, model)
    before = [g._all_gather_output_fn for m in (model[0], model[1], model) for g in _groups(m)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = install_a6w4_copy_out(model, is_a6w4_shard)
    assert (report.route, report.groups, report.hooked) == ("all_gather_output_fn", 1, 1)
    assert isinstance(report.copy_out, A6W4CopyOut)
    assert [g._all_gather_output_fn for g in _groups(model[0])] == [report.copy_out]
    # the unit without an A6W4 weight and the root (whose own parameter is not one) keep torch's function
    after = [g._all_gather_output_fn for m in (model[1], model) for g in _groups(m)]
    assert after == before[1:]
    assert "route all_gather_output_fn, 1 of 1" in report.summary()


def test_a_function_of_the_callers_is_installed_as_it_is(fsdp_world1, monkeypatch):
    model = _model(fsdp_world1)
    _slot_route(monkeypatch, model)
    calls = []

    def mine(all_gather_output, outputs, *, split_sizes, outer_sizes, world_size):
        calls.append(world_size)

    report = install_a6w4_copy_out(model, is_a6w4_shard, copy_out=mine)
    assert report.copy_out is mine and _groups(model[0])[0]._all_gather_output_fn is mine


def test_a_group_without_a_slot_keeps_the_default_with_one_warning(fsdp_world1, monkeypatch):
    model = _model(fsdp_world1)
    _slot_route(monkeypatch, model)
    (group,) = _groups(model[0])
    del group._all_gather_output_fn  # a torch whose groups have no slot
    with pytest.warns(RuntimeWarning, match="1 of 1 A6W4 param groups keep torch's default") as warned:
        report = install_a6w4_copy_out(model, is_a6w4_shard)
    assert len(warned) == 1
    assert (report.groups, report.hooked, report.copy_out) == (1, 0, None)
    assert not hasattr(group, "_all_gather_output_fn")


def test_a_slot_that_does_not_take_the_contract_is_left_alone(fsdp_world1, monkeypatch):
    model = _model(fsdp_world1)
    _slot_route(monkeypatch, model)
    (group,) = _groups(model[0])

    def other(ag, outputs):  # no keyword arguments: not the contract's function
        pass

    group._all_gather_output_fn = other
    with pytest.warns(RuntimeWarning, match="keep torch's default"):
        report = install_a6w4_copy_out(model, is_a6w4_shard)
    assert report.hooked == 0 and group._all_gather_output_fn is other


def test_without_any_route_one_warning_and_the_default_stays(fsdp_world1, monkeypatch):
    model = _model(fsdp_world1)
    before = _slots(model)
    monkeypatch.setattr(copy_out_mod, "a6w4_copy_out_route", lambda: "none")
    with pytest.warns(RuntimeWarning, match="route 'none'") as warned:
        report = install_a6w4_copy_out(model, is_a6w4_shard)
    assert len(warned) == 1
    assert (report.route, report.groups, report.hooked, report.copy_out) == ("none", 1, 0, None)
    assert _slots(model) == before


def test_a_torch_whose_fsdp_state_lists_no_param_groups_gets_one_warning(fsdp_world1, monkeypatch):
    from types import SimpleNamespace

    model = _model(fsdp_world1)
    monkeypatch.setattr(type(model[0]), "_get_fsdp_state", lambda self: SimpleNamespace(), raising=False)
    with pytest.warns(RuntimeWarning, match="do not list their param groups") as warned:
        report = install_a6w4_copy_out(model, is_a6w4_shard)
    assert len(warned) == 1 and (report.route, report.groups, report.hooked, report.copy_out) == (
        "none",
        0,
        0,
        None,
    )


def test_a_torch_with_one_param_group_per_module_is_read_through_that_attribute(fsdp_world1, monkeypatch):
    from types import SimpleNamespace

    model = _model(fsdp_world1)
    _slot_route(monkeypatch, model)
    states = {m: m._get_fsdp_state() for m in model.modules() if hasattr(m, "_get_fsdp_state")}
    singular = {
        m: SimpleNamespace(_fsdp_param_group=st._fsdp_param_groups[0] if st._fsdp_param_groups else None)
        for m, st in states.items()
    }
    monkeypatch.setattr(type(model[0]), "_get_fsdp_state", lambda self: singular[self], raising=False)
    report = install_a6w4_copy_out(model, is_a6w4_shard)
    assert (report.groups, report.hooked) == (1, 1)
    assert singular[model[0]]._fsdp_param_group._all_gather_output_fn is report.copy_out


def test_a_model_without_a6w4_groups_installs_nothing_and_does_not_warn(fsdp_world1, monkeypatch):
    model = _model(fsdp_world1)
    monkeypatch.setattr(copy_out_mod, "a6w4_copy_out_route", lambda: "none")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = install_a6w4_copy_out(model, lambda local: False)
    assert (report.groups, report.hooked) == (0, 0)


def _shared_state_model(mesh):
    """Two A6W4 linears in ONE fully_shard call: the modules share one FSDP state and one param group."""
    from torch.distributed.fsdp import fully_shard

    model = torch.nn.Sequential(
        torch.nn.Linear(16, 8, bias=False),
        torch.nn.Linear(16, 8, bias=False),
        torch.nn.Linear(8, 8, bias=False),
    )
    fully_shard([model[0], model[1]], mesh=mesh)
    fully_shard(model, mesh=mesh)
    assert model[0]._get_fsdp_state() is model[1]._get_fsdp_state()
    return model


def test_modules_that_share_one_fsdp_state_count_their_group_once_on_the_slot_route(fsdp_world1, monkeypatch):
    model = _shared_state_model(fsdp_world1)
    _slot_route(monkeypatch, model)
    report = install_a6w4_copy_out(model, is_a6w4_shard)
    assert (report.groups, report.hooked) == (1, 1) and "1 of 1 A6W4 param groups" in report.summary()
    assert _groups(model[0])[0]._all_gather_output_fn is report.copy_out
    # a second call replaces the function and counts the same
    again = install_a6w4_copy_out(model, is_a6w4_shard)
    assert (again.groups, again.hooked) == (1, 1)
    assert _groups(model[1])[0]._all_gather_output_fn is again.copy_out


class _FakeLayout:
    """Stand-in for ``torch.distributed.fsdp.experimental.DefaultAllGatherLayout(fn)``."""

    def __init__(self, fn):
        self.fn = fn


class _Log:
    """Stand-in for the library logger (it does not propagate, so ``caplog`` cannot see it)."""

    def __init__(self):
        self.lines = []

    def warning(self, msg, *args, **kwargs):
        self.lines.append(msg)


@pytest.fixture
def public_route(monkeypatch):
    """``torch.distributed.fsdp.experimental.DefaultAllGatherLayout`` and ``FSDPModule.set_all_gather_layout`` as stand-ins (a fake
    ``experimental`` module where the torch has none, so that the public route is tested on any torch), and the logger. Returns the calls of
    the setter and the log."""
    import importlib

    from torch.distributed.fsdp import FSDPModule

    try:
        experimental = importlib.import_module("torch.distributed.fsdp.experimental")
    except ImportError:  # Turbo's CI image (torch 2.14): no such module
        experimental = types.ModuleType("torch.distributed.fsdp.experimental")
        monkeypatch.setitem(sys.modules, "torch.distributed.fsdp.experimental", experimental)
    monkeypatch.setattr(experimental, "DefaultAllGatherLayout", _FakeLayout, raising=False)
    installed, log = [], _Log()
    monkeypatch.setattr(
        FSDPModule,
        "set_all_gather_layout",
        lambda self, layout: installed.append((self, layout)),
        raising=False,
    )
    monkeypatch.setattr(copy_out_mod, "logger", log)
    return types.SimpleNamespace(experimental=experimental, installed=installed, log=log)


def test_the_public_setter_is_the_first_route_when_the_torch_has_it(fsdp_world1, public_route):
    assert a6w4_copy_out_route() == "set_all_gather_layout"
    model = _model(fsdp_world1)
    before = _slots(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = install_a6w4_copy_out(model, is_a6w4_shard, copy_out=A6W4CopyOut(fallback=_contract_default))
    assert (report.route, report.groups, report.hooked) == ("set_all_gather_layout", 1, 1)
    # the layout is the module's: set on the unit that holds the A6W4 weight, on no other module
    installed = public_route.installed
    assert len(installed) == 1 and installed[0][0] is model[0]
    assert isinstance(installed[0][1], _FakeLayout) and installed[0][1].fn is report.copy_out
    # and the slot is not touched
    assert _slots(model) == before


def test_the_public_setter_is_logged_when_it_is_used(fsdp_world1, public_route):
    model = _model(fsdp_world1)
    install_a6w4_copy_out(model, is_a6w4_shard, copy_out=A6W4CopyOut(fallback=_contract_default))
    (line,) = public_route.log.lines
    assert "set_all_gather_layout" in line and "compared with torch's default function" in line
    # a function without a reference to compare with says so
    install_a6w4_copy_out(model, is_a6w4_shard, copy_out=A6W4CopyOut(fallback=None))
    assert "NOT self-checked" in public_route.log.lines[-1]


def test_the_slot_route_is_not_logged_as_the_public_one(fsdp_world1, monkeypatch):
    model = _model(fsdp_world1)
    _slot_route(monkeypatch, model)
    log = _Log()
    monkeypatch.setattr(copy_out_mod, "logger", log)
    install_a6w4_copy_out(model, is_a6w4_shard)
    assert log.lines == []


def test_modules_that_share_one_fsdp_state_set_the_layout_once(fsdp_world1, public_route):
    model = _shared_state_model(fsdp_world1)
    report = install_a6w4_copy_out(model, is_a6w4_shard)
    assert (report.groups, report.hooked) == (1, 1) and len(public_route.installed) == 1


def test_the_public_setter_needs_the_layout_class_too(public_route, monkeypatch):
    monkeypatch.delattr(public_route.experimental, "DefaultAllGatherLayout", raising=False)
    assert a6w4_copy_out_route() != "set_all_gather_layout"


def test_the_slot_route_is_judged_from_the_function_that_reads_it(monkeypatch):
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives

    monkeypatch.delattr(FSDPModule, "set_all_gather_layout", raising=False)
    monkeypatch.setattr(_fsdp_collectives, "_default_all_gather_output_fn", _contract_default, raising=False)
    # a reader with the output function argument: the slot
    monkeypatch.setattr(_fsdp_collectives, "foreach_all_gather_copy_out", _reads_the_slot, raising=False)
    assert a6w4_copy_out_route() == "all_gather_output_fn"
    # a reader without it: no slot
    monkeypatch.setattr(
        _fsdp_collectives,
        "foreach_all_gather_copy_out",
        lambda result, fsdp_params, group: None,
        raising=False,
    )
    assert a6w4_copy_out_route() == "none"


# ---------------------------------------------------------------------------------------------------------------------
# the contract test (GPU): the bytes torch's own default function writes
# ---------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Piece:
    """One output of a group. ``rows == 1``: a plain dim-0 split (``outer_size`` 1), a contiguous run of ``row_bytes`` per rank. ``rows > 1``: a
    K-major slab (``outer_size`` = ``rows``), ``rows`` rows of ``row_bytes`` per rank. ``slack``: bytes the output holds beyond the gathered
    ones (a plain piece fills a prefix). ``out_row_bytes``: the bytes of a row of the output, when it holds fewer than the ranks' rows together
    (an uneven shard, whose padding torch drops: the layouts handed back to torch)."""

    rows: int
    row_bytes: int
    dtype: torch.dtype = torch.uint8
    slack: int = 0
    out_row_bytes: Optional[int] = None


def _split(world: int, piece: Piece, eb: int) -> int:
    return piece.rows * piece.row_bytes // eb


def _oracle(ag_bytes: torch.Tensor, world: int, pieces: List[Piece]):
    """What each output must hold (a generator, one piece at a time), by indexing: out[(k * world + r) * rb + j] = ag[r * PR + off + k * rb + j]."""
    pr = sum(p.rows * p.row_bytes for p in pieces)
    src = ag_bytes.view(world, pr)
    off = 0
    for p in pieces:
        cb = p.rows * p.row_bytes
        yield src[:, off : off + cb].reshape(world, p.rows, p.row_bytes).permute(1, 0, 2).reshape(-1)
        off += cb


def _oracle_reference(world: int, pieces: List[Piece]):
    """The indexing oracle as an all-gather output function (a reference for the self-check, on the uint8 buffers of these tests)."""

    def fn(all_gather_output, outputs, *, split_sizes, outer_sizes, world_size):
        assert world_size == world
        for out, want in zip(outputs, _oracle(all_gather_output.view(torch.uint8), world, pieces)):
            out.view(torch.uint8)[: want.numel()] = want

    return fn


GUARD = 0xAB


def _output_buffers(world, pieces, out_off):
    """Output buffers filled with a guard byte, each with the typed output inside it (at ``out_off``, rounded down to its element size) and
    guard bytes around it."""
    bufs, outs = [], []
    for p in pieces:
        nbytes = (
            p.rows * p.out_row_bytes
            if p.out_row_bytes is not None
            else world * p.rows * p.row_bytes + p.slack
        )
        start = out_off - out_off % p.dtype.itemsize
        buf = torch.full((start + nbytes + 32,), GUARD, dtype=torch.uint8, device="cuda")
        bufs.append(buf)
        outs.append(buf[start : start + nbytes].view(p.dtype))
    return bufs, outs


def _assert_the_oracle_bytes(bufs, ag_bytes, world, pieces, out_off):
    """Every byte of the output buffers: the oracle's where the contract writes, the guard everywhere else."""
    for i, (p, buf, want) in enumerate(zip(pieces, bufs, _oracle(ag_bytes, world, pieces))):
        start = out_off - out_off % p.dtype.itemsize
        assert torch.equal(buf[start : start + want.numel()], want), f"output {i} differs from the oracle"
        assert bool((buf[:start] == GUARD).all()) and bool((buf[start + want.numel() :] == GUARD).all()), (
            f"output {i}: bytes outside the gathered ones were written"
        )


def _check_layout(world, buf_dtype, pieces, cfg, *, ag_off=0, out_off=0, expect_fallback=None, seed=0):
    """Run our function on a buffer and compare every byte of the output buffers, guard bytes included, with the indexing oracle and, on a torch
    that has its default function, with the bytes of torch's (identical buffers). The layouts that go to torch need torch's function."""
    dev = "cuda"
    eb = torch.empty((), dtype=buf_dtype).element_size()
    for p in pieces:
        assert (p.rows * p.row_bytes) % eb == 0 and p.row_bytes % p.dtype.itemsize == 0
    if expect_fallback is None:
        expect_fallback = any(p.out_row_bytes is not None for p in pieces)
    if expect_fallback and TORCH_DEFAULT is None:
        pytest.skip("the layout goes to torch's default function, which this torch does not have")
    split = [_split(world, p, eb) for p in pieces]
    outer = [p.rows if p.rows > 1 else 1 for p in pieces]
    pr = sum(p.rows * p.row_bytes for p in pieces)
    n = world * pr
    g = torch.Generator(device=dev).manual_seed(seed)
    base = torch.randint(0, 256, (n + 64,), dtype=torch.uint8, device=dev, generator=g)
    a_off = ag_off - ag_off % eb
    ag = base[a_off : a_off + n].view(buf_dtype)

    bufs_b, outs_b = _output_buffers(world, pieces, out_off)
    # the comparison with torch is this test's: a self-check would hide a wrong kernel
    fn = A6W4CopyOut(cfg, self_check=False)
    fn(ag, outs_b, split_sizes=split, outer_sizes=outer, world_size=world)
    torch.cuda.synchronize()
    assert fn.fallback_calls == int(expect_fallback), fn.last_fallback
    if TORCH_DEFAULT is not None:
        bufs_a, outs_a = _output_buffers(world, pieces, out_off)
        TORCH_DEFAULT(ag, outs_a, split_sizes=split, outer_sizes=outer, world_size=world)
        torch.cuda.synchronize()
        for i, (x, y) in enumerate(zip(bufs_a, bufs_b)):
            assert torch.equal(x, y), f"output {i} differs from torch's default function"
        del bufs_a, outs_a
    if expect_fallback:
        assert FALLBACK_REASON_FEWER in fn.last_fallback
    else:  # a layout the kernel took: the independent oracle, which says which side is wrong if torch changes the contract
        _assert_the_oracle_bytes(bufs_b, ag.view(torch.uint8), world, pieces, out_off)
    return fn


CONFIGS = {
    "default": CopyOutConfig(),
    "words41": CopyOutConfig(words=(4, 1)),
    # tiles smaller than the data, 5 pieces per launch: several tiles per piece, ragged edges, several launches per group
    "small": CopyOutConfig(t8=(32, 2, 16), t4=(64, 4, 32), t1=(128, 4, 64), max_pieces=5),
}
WORLDS = [2, 8, 32, 64]


@needs_gpu
@pytest.mark.parametrize("cfg", CONFIGS.values(), ids=CONFIGS.keys())
@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize(
    "pieces",
    [
        [
            Piece(1, 1),
            Piece(1, 5),
            Piece(1, 64),
            Piece(1, 1000),
            Piece(1, 4099),
        ],  # plain splits of odd byte counts
        [
            Piece(7, 3),
            Piece(64, 1),
            Piece(33, 2),
            Piece(5, 5),
            Piece(12, 12),
            Piece(3072, 3),
        ],  # short rows of any length
        [Piece(256, 48), Piece(256, 96), Piece(512, 768), Piece(40, 192)],  # codes-sized rows
        [
            Piece(1, 4000),
            Piece(40, 3),
            Piece(1, 12),
            Piece(40, 24),
            Piece(1, 3),
        ],  # runs and slabs interleaved
        [Piece(1, 4096, slack=100), Piece(1, 33, slack=7)],  # outputs that are a prefix of a larger buffer
    ],
    ids=["plain", "short_rows", "code_rows", "interleaved", "prefix"],
)
def test_uint8_buffer_is_byte_equal_to_torch(world, pieces, cfg):
    _check_layout(world, torch.uint8, pieces, cfg)


@needs_gpu
@pytest.mark.parametrize("cfg", CONFIGS.values(), ids=CONFIGS.keys())
@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize(
    "pieces",
    [
        [Piece(1, 2, BF16), Piece(1, 6, BF16), Piece(1, 128, BF16), Piece(1, 2002, BF16)],
        [Piece(64, 2, BF16), Piece(3072, 6, BF16), Piece(256, 96, BF16), Piece(5, 14, BF16)],
        [Piece(1, 4096, BF16, slack=26), Piece(8, 4, BF16), Piece(1, 6, BF16, slack=2)],
    ],
    ids=["plain", "slabs", "prefix"],
)
def test_bf16_buffer_is_byte_equal_to_torch(world, pieces, cfg):
    _check_layout(world, BF16, pieces, cfg)


@needs_gpu
@pytest.mark.parametrize("world", [2, 8, 32])
def test_uint8_buffer_with_outputs_of_mixed_dtypes_is_byte_equal_to_torch(world):
    """A group whose payloads differ in dtype is a uint8 buffer with byte split sizes and typed outputs."""
    pieces = [
        Piece(1, 4096, BF16),
        Piece(96, 8, torch.float32),
        Piece(1, 48, torch.float32),
        Piece(48, 6, BF16),
        Piece(1, 16, torch.uint8),
        Piece(96, 3, torch.uint8),
    ]
    _check_layout(world, torch.uint8, pieces, CopyOutConfig())
    _check_layout(world, torch.uint8, pieces, CONFIGS["small"])


@needs_gpu
@pytest.mark.parametrize("ag_off,out_off", [(0, 0), (2, 0), (4, 6), (1, 3), (8, 1), (3, 7)])
@pytest.mark.parametrize("buf_dtype", [torch.uint8, BF16], ids=["uint8", "bf16"])
def test_misaligned_buffers_are_byte_equal_to_torch(buf_dtype, ag_off, out_off):
    """The word size drops with the alignment of either pointer (a view into a bigger buffer, an odd offset)."""
    dtype = BF16 if buf_dtype == BF16 else torch.uint8
    pieces = [Piece(1, 4096, dtype), Piece(64, 12, dtype), Piece(1, 6, dtype), Piece(40, 2, dtype)]
    for world in (2, 8, 32):
        _check_layout(world, buf_dtype, pieces, CopyOutConfig(), ag_off=ag_off, out_off=out_off)


FLUX_WEIGHTS = [(9216, 3072), (3072, 3072), (12288, 3072), (3072, 12288), (3072, 15360), (21504, 3072)]


def _a6w4_unit(weights, world, bf16: bool) -> List[Piece]:
    """The four outputs of each weight of an A6W4 pre-quantized unit: the forward planes (plain) and the two dgrad slabs (K-major records)."""
    dtype = BF16 if bf16 else torch.uint8
    pieces = []
    for n, k in weights:
        ns = n // world
        pieces += [
            Piece(1, ns * k // 2, dtype),
            Piece(1, ns * k // 32, dtype),
            Piece(k, ns // 2, dtype),
            Piece(k, ns // 32, dtype),
        ]
    return pieces


@needs_gpu
@pytest.mark.parametrize("world", [8, 16, 32, 64])
@pytest.mark.parametrize("n,k", FLUX_WEIGHTS)
def test_the_real_a6w4_unit_layouts_with_uint8_payloads(n, k, world):
    """uint8 payloads: a shard of whole 32-row blocks (``ns % 32``), so at 32 ranks the scale rows are 3, 9 or 12 bytes."""
    if n % (world * 32):
        pytest.skip("the shard is not whole 32-row blocks")
    fn = _check_layout(world, torch.uint8, _a6w4_unit([(n, k)], world, bf16=False), CopyOutConfig())
    assert fn.fast_calls == 1


@needs_gpu
@pytest.mark.parametrize("world", [8, 32])
def test_the_real_a6w4_unit_layout_with_bf16_payloads_and_several_weights(world):
    """bf16 payloads (today's, ``ns % 64``): a unit of several weights in one buffer, more pieces than one launch of the small config takes."""
    weights = [
        (3072, 3072),
        (12288, 3072),
        (3072, 12288),
    ] * 2  # at 32 ranks only N=12288 splits into shards of 64 rows
    pieces = _a6w4_unit([w for w in weights if w[0] % (world * 64) == 0], world, bf16=True)
    assert len(pieces) >= 8
    _check_layout(world, BF16, pieces, CopyOutConfig())
    _check_layout(world, BF16, pieces, CONFIGS["small"])


@needs_gpu
@pytest.mark.parametrize("world", [2, 8, 32])
def test_a_unit_with_a_non_quantized_parameter_next_to_the_a6w4_payloads(world):
    """The unit's own bf16 parameters (a norm weight, a bias) are plain pieces of the same uint8 buffer."""
    pieces = _a6w4_unit([(3072, 3072)], world, bf16=False)[:2] + [Piece(1, 6144, BF16), Piece(1, 2, BF16)]
    pieces += _a6w4_unit([(3072, 3072)], world, bf16=False)[2:]
    _check_layout(world, torch.uint8, pieces, CopyOutConfig())


@needs_gpu
@pytest.mark.parametrize("world", [2, 8, 32])
@pytest.mark.parametrize(
    "pieces",
    [
        [Piece(1, 6, out_row_bytes=6 * 5 + 2)],  # a plain piece whose last rank's chunk is padding
        [Piece(40, 6, out_row_bytes=6 * 5 + 2)],  # a slab, as an unevenly sharded Shard(1) parameter
        [
            Piece(1, 4096),
            Piece(24, 12, out_row_bytes=12 * 3 + 4),
            Piece(1, 3),
        ],  # next to pieces the kernel does take
    ],
    ids=["plain_trim", "slab_trim", "mixed"],
)
def test_layouts_torch_trims_go_to_torch_whole(world, pieces):
    """An output smaller than its gathered chunks (an uneven shard): the function hands the whole group to torch and the bytes are torch's."""
    if world < 8:
        pytest.skip("the trimmed row is 5 full chunks and a short one: needs 6 or more ranks")
    fn = _check_layout(world, torch.uint8, pieces, CopyOutConfig(), expect_fallback=True)
    assert fn.calls == 1 and fn.fast_calls == 0


@needs_gpu
def test_a_group_holding_more_than_2_gib_of_bytes_is_addressed_in_64_bits():
    free = torch.cuda.mem_get_info()[0]
    if free < 24 << 30:
        pytest.skip("needs 24 GiB of free GPU memory")
    world = 2
    pieces = [
        Piece(1, (1 << 30) + 12),
        Piece(1, (1 << 30) + 8),
        Piece(4, 3),
        Piece(1, 4096),
    ]  # the last two pieces start past byte 2**31 of each rank's chunk
    _check_layout(world, torch.uint8, pieces, CopyOutConfig())


def _group(world, pieces, seed=0):
    """A uint8 all-gather buffer of random bytes for ``pieces`` (byte split sizes, outputs of the pieces' dtypes), the keyword arguments of the
    function's call, and a maker of fresh zeroed outputs."""
    n = world * sum(p.rows * p.row_bytes for p in pieces)
    g = torch.Generator(device="cuda").manual_seed(seed)
    ag = torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=g)
    kwargs = dict(
        split_sizes=[_split(world, p, 1) for p in pieces],
        outer_sizes=[p.rows if p.rows > 1 else 1 for p in pieces],
        world_size=world,
    )

    def outputs():
        return [
            torch.zeros(
                (world * p.rows * p.row_bytes + p.slack) // p.dtype.itemsize, dtype=p.dtype, device="cuda"
            )
            for p in pieces
        ]

    return ag, kwargs, outputs


def _ours(caught):
    """The warnings of this function among the caught ones (a Triton compile may add its own)."""
    return [w for w in caught if "A6W4 one-pass copy-out" in str(w.message)]


def _equals_the_oracle(ag, outs, world, pieces):
    return all(
        torch.equal(o.view(torch.uint8)[: want.numel()], want)
        for o, want in zip(outs, _oracle(ag, world, pieces))
    )


@needs_gpu
def test_the_plan_is_cached_per_layout_and_pointer_alignment():
    world = 8
    pieces = [Piece(1, 4096), Piece(64, 12)]
    cfg = CopyOutConfig()
    ag, kwargs, outputs = _group(world, pieces)
    fn = A6W4CopyOut(cfg)
    outs = outputs()
    fn(ag, outs, **kwargs)
    fn(ag, outs, **kwargs)  # the same layout takes the cached plan
    assert len(fn._plans) == 1 and fn.calls == 2 and fn.fallback_calls == 0
    # the same layout at another pointer alignment is another plan, with the same bytes
    odd = torch.empty(ag.numel() + 1, dtype=torch.uint8, device="cuda")[1:]
    odd.copy_(ag)
    assert odd.data_ptr() % 8 != 0
    odd_outs = outputs()
    fn(odd, odd_outs, **kwargs)
    assert len(fn._plans) == 2 and fn.fallback_calls == 0
    assert _equals_the_oracle(ag, outs, world, pieces) and _equals_the_oracle(ag, odd_outs, world, pieces)
    # another layout is another plan; a full cache evicts the oldest plan, with one warning (a captured graph that used it would read freed memory)
    small = A6W4CopyOut(cfg, max_plans=1)
    small(ag, outs, **kwargs)
    other = [Piece(1, 8), Piece(1, 8)]
    other_ag, other_kwargs, other_outputs = _group(world, other)
    with pytest.warns(RuntimeWarning, match="evicts the oldest plan") as warned:
        small(other_ag, other_outputs(), **other_kwargs)
    assert len([w for w in warned if "evicts the oldest plan" in str(w.message)]) == 1
    assert len(small._plans) == 1 and small.fallback_calls == 0
    with warnings.catch_warnings(record=True) as caught:  # the next eviction is silent
        warnings.simplefilter("always")
        small(ag, outs, **kwargs)
    assert not _ours(caught) and len(small._plans) == 1


@needs_gpu
def test_the_function_runs_on_the_current_stream_without_a_sync():
    world = 8
    pieces = [Piece(1, 1 << 20), Piece(4096, 3)]
    ag, kwargs, outputs = _group(world, pieces)
    got = outputs()
    stream = torch.cuda.Stream()
    fn = A6W4CopyOut()
    fn(ag, got, **kwargs)  # builds the plan and compiles on the default stream
    for o in got:
        o.zero_()
    torch.cuda.synchronize()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(ag, got, **kwargs)
    stream.synchronize()
    assert _equals_the_oracle(ag, got, world, pieces)


@needs_gpu
def test_it_serves_a_graph_capture_once_the_plan_exists():
    world = 8
    pieces = [Piece(1, 4096), Piece(64, 12)]
    ag, kwargs, outputs = _group(world, pieces, seed=1)
    got = outputs()
    fn = A6W4CopyOut()
    fn(ag, got, **kwargs)  # the plan is built (and checked, and the kernel compiled) before the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(ag, got, **kwargs)
    for o in got:
        o.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert _equals_the_oracle(ag, got, world, pieces)


# ---------------------------------------------------------------------------------------------------------------------
# the self-check: the first gather of each layout against a reference function (torch's default, where the torch has it)
# ---------------------------------------------------------------------------------------------------------------------

SELF_CHECK_PIECES = [
    Piece(1, 4096),
    Piece(64, 12),
    Piece(
        1, 33, slack=7
    ),  # an output larger than its gathered chunks: the tail is not the contract's, and must not be compared
    Piece(48, 8, torch.float32),  # a uint8 buffer with typed outputs
    Piece(1, 6, BF16),
]


class _Counted:
    """A reference function that counts its calls and writes the oracle's bytes, then ``spoil`` (when given) spoils the first output."""

    def __init__(self, world, pieces, spoil=False):
        self.reference = _oracle_reference(world, pieces)
        self.spoil = spoil
        self.calls = 0

    def __call__(self, all_gather_output, outputs, *, split_sizes, outer_sizes, world_size):
        self.calls += 1
        self.reference(
            all_gather_output,
            outputs,
            split_sizes=split_sizes,
            outer_sizes=outer_sizes,
            world_size=world_size,
        )
        if self.spoil:
            outputs[0].view(torch.uint8)[7] += 1


def _spoil_the_kernel(monkeypatch):
    """A deliberately wrong copy: the real launch, then one byte of the first output changed. Returns the list of launches."""
    real = copy_out_mod.launch_copy_out
    launches = []

    def wrong(plan, cfg, ag, outputs, world):
        launches.append(1)
        real(plan, cfg, ag, outputs, world)
        outputs[0].view(torch.uint8)[7] += 1

    monkeypatch.setattr(copy_out_mod, "launch_copy_out", wrong)
    return launches


@needs_gpu
def test_the_self_check_passes_a_right_kernel_once_per_layout():
    world = 8
    ag, kwargs, outputs = _group(world, SELF_CHECK_PIECES)
    reference = _Counted(world, SELF_CHECK_PIECES)
    fn = A6W4CopyOut(fallback=reference)
    outs = outputs()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            fn(ag, outs, **kwargs)
    assert not _ours(caught)
    assert (fn.calls, fn.fallback_calls, fn.layouts_checked, fn.layouts_distrusted) == (3, 0, 1, 0)
    assert reference.calls == 1  # once, not per gather
    assert _equals_the_oracle(ag, outs, world, SELF_CHECK_PIECES)
    # another layout (here: the same pieces at another world size) is checked on its own first gather
    ag2, kwargs2, outputs2 = _group(2, SELF_CHECK_PIECES)
    reference2 = _Counted(2, SELF_CHECK_PIECES)
    fn2 = A6W4CopyOut(fallback=reference2)
    fn2(ag2, outputs2(), **kwargs2)
    assert (fn2.layouts_checked, reference2.calls) == (1, 1)


@needs_gpu
def test_a_plan_that_was_evicted_is_not_checked_again():
    cfg = CopyOutConfig()
    world = 8
    # two layouts, told apart by their number of outputs
    first, second = SELF_CHECK_PIECES[:2], SELF_CHECK_PIECES[:1]
    ag1, kwargs1, outputs1 = _group(world, first)
    ag2, kwargs2, outputs2 = _group(world, second)
    refs = {len(first): _Counted(world, first), len(second): _Counted(world, second)}
    fn = A6W4CopyOut(cfg, fallback=lambda ag, outs, **kw: refs[len(outs)](ag, outs, **kw), max_plans=1)
    with pytest.warns(RuntimeWarning, match="evicts the oldest plan"):
        fn(ag1, outputs1(), **kwargs1)
        fn(ag2, outputs2(), **kwargs2)
    fn(ag1, outputs1(), **kwargs1)  # planned again, not compared again
    assert (fn.layouts_checked, fn.fallback_calls) == (2, 0)
    assert (refs[len(first)].calls, refs[len(second)].calls) == (1, 1)


@needs_gpu
def test_a_wrong_first_gather_is_replaced_and_its_layout_stays_on_the_reference(monkeypatch):
    world = 8
    ag, kwargs, outputs = _group(world, SELF_CHECK_PIECES)
    reference = _Counted(world, SELF_CHECK_PIECES)
    fn = A6W4CopyOut(fallback=reference)
    launches = _spoil_the_kernel(monkeypatch)
    outs = outputs()
    with pytest.warns(RuntimeWarning, match="self-check failed: output 0 differs") as warned:
        fn(ag, outs, **kwargs)
    assert len(warned) == 1 and "torch's default all-gather output function from now on" in str(
        warned[0].message
    )
    assert _equals_the_oracle(ag, outs, world, SELF_CHECK_PIECES), (
        "the wrong bytes must be replaced by the reference's"
    )
    assert (fn.layouts_checked, fn.layouts_distrusted, fn.fallback_calls) == (1, 1, 1)
    assert "self-check failed" in fn.last_fallback and not fn._plans
    # from now on: no new warning, no kernel launch, the reference writes
    for o in outs:
        o.zero_()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn(ag, outs, **kwargs)
    assert not _ours(caught) and _equals_the_oracle(ag, outs, world, SELF_CHECK_PIECES)
    assert launches == [1] and (fn.layouts_checked, fn.layouts_distrusted, fn.fallback_calls) == (1, 1, 2)
    assert reference.calls == 3  # the check, the replacement, the second gather


@needs_gpu
def test_a_torch_that_changed_its_bytes_wins_on_the_layout_the_check_saw():
    # the reference (torch's default, in a torch that changed the contract) writes other bytes than the kernel: torch is the authority
    world = 8
    ag, kwargs, outputs = _group(world, SELF_CHECK_PIECES)
    reference = _Counted(world, SELF_CHECK_PIECES, spoil=True)
    fn = A6W4CopyOut(fallback=reference)
    outs = outputs()
    with pytest.warns(RuntimeWarning, match="self-check failed"):
        fn(ag, outs, **kwargs)
    fresh = outputs()
    reference(ag, fresh, **kwargs)
    # compared as bytes: float outputs of random bytes hold NaNs
    assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(outs, fresh))
    assert (fn.layouts_distrusted, fn.fallback_calls) == (1, 1)


@needs_gpu
def test_without_a_reference_or_with_the_check_off_the_kernel_is_not_compared():
    world = 8
    ag, kwargs, outputs = _group(world, SELF_CHECK_PIECES)
    reference = _Counted(world, SELF_CHECK_PIECES)
    off = A6W4CopyOut(fallback=reference, self_check=False)
    none = A6W4CopyOut(fallback=None)
    for fn in (off, none):
        outs = outputs()
        fn(ag, outs, **kwargs)
        assert (fn.layouts_checked, fn.fallback_calls) == (0, 0) and _equals_the_oracle(
            ag, outs, world, SELF_CHECK_PIECES
        )
    assert reference.calls == 0


@needs_gpu
@needs_torch_default
def test_the_self_check_against_torchs_own_default_function_passes():
    world = 8
    ag, kwargs, outputs = _group(world, SELF_CHECK_PIECES)
    fn = A6W4CopyOut()  # the default fallback is torch's function: that is the reference
    outs = outputs()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn(ag, outs, **kwargs)
    assert not _ours(caught)
    assert (fn.layouts_checked, fn.layouts_distrusted, fn.fallback_calls) == (1, 0, 0)
    assert _equals_the_oracle(ag, outs, world, SELF_CHECK_PIECES)
