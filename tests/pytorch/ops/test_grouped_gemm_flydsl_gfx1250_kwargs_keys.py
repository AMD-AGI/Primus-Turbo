###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The kwargs-mode shape keys of the FlyDSL bf16 grouped GEMM on gfx1250: the six MiniMax-M3 / M3.1 shapes.

``test_grouped_gemm_flydsl_gfx1250_keys.py`` covers ``_STACK_KEYS``, the persistent-cluster group the
DeepSeek-V3 shapes resolve knob by knob. ``_KWARGS_KEYS`` is the other form: per (N, K, avg_m) the
whole set of entry-point arguments measured at that shape, which the three public entry points fill
in for a caller that passes no tuning argument -- as if it had passed them itself, so every gate of
the explicit path still applies. Primus-Turbo's own FlyDSL backend is such a caller.

Two groups:

* Host-only (needs flydsl, no GPU): which shapes are keyed, which row counts each key serves (the
  nearest key on a log scale, within a factor ``_AVG_M_REACH``), that any
  tuning argument switches the key off, that the key names only real arguments, the tile, whole-round
  and expert-count preconditions, and that the wrappers keep the entry points' signatures.
* Numeric, on a gfx1250 card: the six shapes at every keyed avg_m (512, 1024, 2048) and at a row count
  each key serves from nearby, called the way the backend calls them, against an fp32 host reference and
  bit for bit against the same call with the key switched off -- every keyed value moves a schedule, never
  an address or an accumulation order -- and the forward at 64 experts, where the key declines.

It runs on gfx1250 because its name carries the ``gfx1250`` tag (``tests/conftest.py``); without it, it would be skipped there.
"""

import collections
import inspect
import itertools
import math

import pytest
import torch

pytest.importorskip("flydsl", reason="the FlyDSL gfx1250 grouped GEMM lives behind flydsl")

from primus_turbo.flydsl.grouped_gemm import grouped_gemm_bf16_kernel_gfx1250 as gg  # noqa: E402
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (  # noqa: E402
    grouped_gemm_bf16_nn_flydsl_kernel,
    grouped_gemm_bf16_nt_flydsl_kernel,
    grouped_gemm_bf16_variable_k_flydsl_kernel,
)


def _have_gfx1250() -> bool:
    """A gfx1250 device is visible; see the same helper in test_grouped_gemm_flydsl_gfx1250_keys.py."""
    try:
        from primus_turbo.pytorch.core.utils import is_gfx1250

        return bool(torch.cuda.is_available() and is_gfx1250())
    except Exception:
        return False


needs_gfx1250 = pytest.mark.skipif(not _have_gfx1250(), reason="needs a gfx1250 (MI455X) GPU")

# MiniMax-M3's MoE layer: hidden 6144, gated expert FFN 3072, so fc1 is (N, K) = (6144, 6144) and fc2
# (6144, 3072). NT and variable-K keys take the forward (N, K); NN takes (output N, reduction K).
# MiniMax-M3 is keyed at 512 rows per expert; MiniMax-M3.1 (the same shapes, top-16) adds 1024 and 2048.
KEYED_AVG_M = 512
KEYED_AVG_MS = (512, 1024, 2048)
MEASURED_G = 32
SHAPES = (
    ("nt", "fwd_fc1", 6144, 6144),
    ("nt", "fwd_fc2", 6144, 3072),
    ("nn", "dgrad_fc1", 6144, 6144),
    ("nn", "dgrad_fc2", 3072, 6144),
    ("vk", "wgrad_fc1", 6144, 6144),
    ("vk", "wgrad_fc2", 6144, 3072),
)
_IDS = [name for _, name, *_ in SHAPES]
# The forward / dgrad keys (kind, N, K, avg_m) that stay on the full-height grid.
FULL_GRID_KEYS = {("nt", 6144, 3072, 2048)}
# The tile every key was measured on (the variable-K keys then set BLOCK_K and num_buffers themselves).
MEASURED_TILE = (256, 256, 128, 2, 2, 2)
_ENTRY = {
    "nt": gg._grouped_gemm_bf16_nt_flydsl_kernel_entry,
    "nn": gg._grouped_gemm_bf16_nn_flydsl_kernel_entry,
    "vk": gg._grouped_gemm_bf16_variable_k_flydsl_kernel_entry,
}
_PUBLIC = {
    "nt": grouped_gemm_bf16_nt_flydsl_kernel,
    "nn": grouped_gemm_bf16_nn_flydsl_kernel,
    "vk": grouped_gemm_bf16_variable_k_flydsl_kernel,
}
_OPERANDS = {
    "nt": ("a", "b", "group_offs"),
    "nn": ("a", "b", "group_offs"),
    "vk": ("a", "b", "group_k_offsets"),
}
# What a call may pass and still get its key: the output, its dtype and the prebuilt index tables. Written out
# here rather than read from the module, so that widening the module's set fails the tests below.
PASSTHROUGH = {
    "nt": {"out", "out_dtype", "m_tiles"},
    "nn": {"out", "out_dtype", "m_tiles"},
    "vk": {"out", "out_dtype", "masked_k", "expert_table"},
    # `_round_first` (the bf16 accumulate's test hook) too, so that the hook runs the production call's key.
    "vk_accum": {"out", "out_dtype", "masked_k", "expert_table", "accumulate", "accum_impl", "_round_first"},
}


def _tuning_args(kind: str):
    """Every keyword the entry point takes that is neither an operand nor a pass-through."""
    params = inspect.signature(_ENTRY[kind]).parameters
    return [n for n in params if n not in _OPERANDS[kind] and n not in PASSTHROUGH[kind]]


def _picked_tile(kind: str, n: int, k: int, avg_m: int, G: int):
    if kind == "nt":
        return gg._pick_config(n, k, avg_m, G)
    if kind == "nn":
        return gg._pick_config_nn(n, k, avg_m, G)
    return gg._pick_variable_k_config(n, k, avg_m, False)


# ---------------------------------------------------------------------------
# Host-only.
# ---------------------------------------------------------------------------


def test_only_the_minimax_m3_shapes_are_keyed():
    """At the MiniMax-M3 (N, K) shapes, exactly the six keys at avg_m = 512, 1024 and 2048; another row count
    needs its own measurement. Other models' keys (other (N, K)) are covered by their own tests."""
    want = {
        kind: {(n, k, avg_m) for kd, _, n, k in SHAPES if kd == kind for avg_m in KEYED_AVG_MS}
        for kind in ("nt", "nn", "vk")
    }
    minimax = {kind: {(n, k) for kd, _, n, k in SHAPES if kd == kind} for kind in ("nt", "nn", "vk")}
    got = {
        kind: {row for row in gg._KWARGS_KEYS.get(kind, {}) if row[:2] in minimax[kind]}
        for kind in ("nt", "nn", "vk")
    }
    assert got == want


def test_only_outputs_and_index_tables_pass_through():
    assert {kind: set(names) for kind, names in gg._KWARGS_PASSTHROUGH.items()} == PASSTHROUGH


def test_kwargs_rows_on_stack_keys_hold_no_group_member():
    """A key of the `_STACK_KEYS` group may also have a `_KWARGS_KEYS` row, but only with knobs outside the group: the
    group then resolves its own members as it does without the row, so the result cannot depend on which lookup
    runs first."""
    members = {"nt": gg._STACK_NT, "nn": gg._STACK_NT, "vk": gg._STACK_VK}
    for kind, rows in gg._KWARGS_KEYS.items():
        for row in set(rows) & set(gg._STACK_KEYS.get(kind, {})):
            assert not set(rows[row]) & set(members[kind]), (kind, row)


@pytest.mark.parametrize("kind", ["nt", "nn"])
def test_every_key_with_the_half_height_grid_sets_nt_c1(kind):
    """The NT launcher refuses nt_half without nt_c1, under which the half-height wave grid writes wrong output on
    skewed routing, so no forward or dgrad key may ask for that combination."""
    for row, keyed in gg._KWARGS_KEYS[kind].items():
        if keyed.get("nt_half"):
            assert keyed.get("nt_c1", 0) > 0, row


@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_a_key_names_only_entry_point_arguments(kind, name, n, k):
    """Every knob is a tuning argument of its entry point, with an integer value.

    A knob at its default value stays in the set on purpose: the set is what was measured, and passing
    it is what marks the call as tuned.
    """
    tuning = set(_tuning_args(kind))
    for avg_m in KEYED_AVG_MS:
        for knob, value in gg._KWARGS_KEYS[kind][(n, k, avg_m)].items():
            assert knob in tuning, f"{name}: {knob} is not a tuning argument of the {kind} entry point"
            assert isinstance(value, int) and not isinstance(value, bool), f"{name}: {knob}={value!r}"


@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_the_minimax_m31_keys_widen_the_512_set(kind, name, n, k):
    """1024 and 2048 rows: the 512 set with the multicast cluster widened to 4 rows on forward and dgrad, GROUP_M 8
    on the forward at 2048 and `skew_lpt` on the wgrad fc2 at 2048; wgrad otherwise keeps the 512 set. Nothing else
    differs, except that the keys in FULL_GRID_KEYS drop the half-height grid."""
    base = gg._KWARGS_KEYS[kind][(n, k, 512)]
    widen = {} if kind == "vk" else {"mc_m": 4}
    assert gg._KWARGS_KEYS[kind][(n, k, 1024)] == dict(base, **widen)
    group_m = {"GROUP_M": 8} if kind == "nt" else {}
    lpt = {"skew_lpt": 1} if (kind, n, k) == ("vk", 6144, 3072) else {}
    want = dict(base, **widen, **group_m, **lpt)
    if (kind, n, k, 2048) in FULL_GRID_KEYS:
        del want["nt_half"]
    assert gg._KWARGS_KEYS[kind][(n, k, 2048)] == want


@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_forward_and_dgrad_keys_run_the_half_height_grid(kind, name, n, k):
    """The forward and dgrad sets run an expert's last m-tile of at most tile_m / 2 rows on the half-height wave grid
    (`nt_half`), except the keys in FULL_GRID_KEYS, where it measured slower under heavily skewed routing. The
    variable-K wgrad tiles the weight, which routing cannot pad, and has no such knob."""
    for avg_m in KEYED_AVG_MS:
        want = 0 if kind == "vk" or (kind, n, k, avg_m) in FULL_GRID_KEYS else 1
        assert gg._KWARGS_KEYS[kind][(n, k, avg_m)].get("nt_half", 0) == want, avg_m


_NT_HALF_ROWS = [
    (kind, row)
    for kind in ("nt", "nn")
    for row, keyed in gg._KWARGS_KEYS[kind].items()
    if keyed.get("nt_half")
]


@pytest.mark.parametrize(
    "kind, row", _NT_HALF_ROWS, ids=[f"{kd}-{n}x{k}-{m}" for kd, (n, k, m) in _NT_HALF_ROWS]
)
def test_a_half_height_grid_key_meets_the_launcher_gate(kind, row):
    """The NT launcher refuses nt_half without persist, nt_ovl, head_pipe and a one-chunk epilogue, and on a tile
    whose waves hold an odd number of 16-row fragments or whose half-height grid reads as many fragments per
    sub-step as it runs matrix ops. A key only fires on the tile `pick(*row)` gives (`_key_fits`), so every key that
    sets nt_half meets all of them there.

    A row on a `_STACK_KEYS` key holds no member of the group
    (`test_kwargs_rows_on_stack_keys_hold_no_group_member`), so there persist, nt_ovl and head_pipe come from the
    group's own resolution of that key, which fires only on the tile it was measured on."""
    keyed = gg._KWARGS_KEYS[kind][row]
    pick = gg._pick_config if kind == "nt" else gg._pick_config_nn
    cfg = pick(*row)
    group = gg._STACK_KEYS.get(kind, {}).get(row)
    if group is not None:
        assert cfg == group["cfg"], (cfg, group["cfg"])
        keyed = {**{n: group.get(n, gg._STACK_OFF[n]) for n in gg._STACK_NT}, **keyed}
    tile_m, tile_n, _tile_k, m_warp, n_warp, _nb = cfg
    tile_m, tile_n = keyed.get("BLOCK_M") or tile_m, keyed.get("BLOCK_N") or tile_n
    m_warp, n_warp = keyed.get("m_warp") or m_warp, keyed.get("n_warp") or n_warp
    m_rep, n_rep = tile_m // m_warp // 16, tile_n // n_warp // 16
    assert keyed.get("persist", 0) > 0 and keyed.get("nt_ovl") == 1 and keyed.get("head_pipe", 0) > 0
    assert keyed.get("epi_chunk", gg._pick_epi_chunk(kind, *row)) == 1
    assert m_rep % 2 == 0 and 2 * (m_rep // 2 + n_rep) < (m_rep // 2) * n_rep, (m_rep, n_rep)


@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_an_untuned_call_gets_the_whole_key(kind, name, n, k):
    """No tuning argument -- with or without the pass-through arguments -- gets the key's whole set."""
    for avg_m in KEYED_AVG_MS:
        key = (n, k, avg_m)
        want = dict(gg._KWARGS_KEYS[kind][key])
        assert gg._keyed_kwargs(kind, key, MEASURED_G, 0, {}) == want
        passthrough = dict.fromkeys(PASSTHROUGH[kind])
        assert gg._keyed_kwargs(kind, key, MEASURED_G, 0, passthrough) == want
        # the positional extras the entry points take: out_dtype, and masked_k first on variable-K
        n_pos = 2 if kind == "vk" else 1
        assert gg._keyed_kwargs(kind, key, MEASURED_G, n_pos, {}) == want
        assert gg._keyed_kwargs(kind, key, MEASURED_G, n_pos + 1, {}) == {}


@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_any_tuning_argument_switches_the_key_off(kind, name, n, k):
    """One tuning argument, at any value, and the call gets exactly what it passed and nothing else.

    The members need each other (the launchers refuse several pairs outright), so a partial override
    of the set would launch a combination that was never measured, or none at all.
    """
    params = inspect.signature(_ENTRY[kind]).parameters
    for avg_m in KEYED_AVG_MS:
        key = (n, k, avg_m)
        for arg in _tuning_args(kind):
            assert gg._keyed_kwargs(kind, key, MEASURED_G, 0, {arg: params[arg].default}) == {}, (avg_m, arg)


def _served_range():
    """The row counts the 512 / 1024 / 2048 keys serve: a factor _AVG_M_REACH beyond the outer ones."""
    return math.ceil(KEYED_AVG_MS[0] / gg._AVG_M_REACH), math.floor(KEYED_AVG_MS[-1] * gg._AVG_M_REACH)


@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_row_counts_out_of_reach_are_not_keyed(kind, name, n, k):
    """The keys serve a factor _AVG_M_REACH below 512 and above 2048 (128-8192 rows) and nothing past that."""
    lo, hi = _served_range()
    for avg_m in (1, lo - 1, hi + 1, 2 * hi):
        assert gg._keyed_kwargs(kind, (n, k, avg_m), MEASURED_G, 0, {}) == {}, avg_m


# Row count -> the key serving it. Between two keys the nearer on a log scale: 512 and 1024 meet at 724.08
# rows, 1024 and 2048 at 1448.2.
NEARBY = {
    363: 512,
    511: 512,
    513: 512,
    700: 512,
    724: 512,
    725: 1024,
    1000: 1024,
    1448: 1024,
    1449: 2048,
    2047: 2048,
    2049: 2048,
    2896: 2048,
}


@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_nearby_row_counts_get_the_whole_nearest_key(kind, name, n, k):
    """Every row count a key serves gets that key's whole set, as the keyed row count does. The low end itself
    (128 rows) gets a 128-row tile, where an NT / NN key declines (see the few-expert test), so it is checked
    one row above."""
    lo, hi = _served_range()
    for avg_m, key_m in {**NEARBY, lo + 1: 512, hi: 2048}.items():
        want = dict(gg._KWARGS_KEYS[kind][(n, k, key_m)])
        assert gg._keyed_kwargs(kind, (n, k, avg_m), MEASURED_G, 0, {}) == want, avg_m


# Every keyed (kind, N, K): the Muse Spark shapes keyed at 512 to 8192 rows, the MiniMax ones at 512 to 2048.
FAMILIES = sorted({(kind, n, k) for kind, rows in gg._KWARGS_KEYS.items() for n, k, _ in rows})


def _keyed_avg_m(kind, n, k):
    return sorted(row[2] for row in gg._KWARGS_KEYS[kind] if row[:2] == (n, k))


def _ratio(key_avg_m, avg_m):
    """Distance on a log scale, as a ratio >= 1."""
    return max(key_avg_m, avg_m) / min(key_avg_m, avg_m)


@pytest.mark.parametrize("kind, n, k", FAMILIES, ids=[f"{kd}-{n}x{k}" for kd, n, k in FAMILIES])
def test_keys_serve_every_row_count_in_reach(kind, n, k):
    """Under expert parallelism a GPU's rows vary per step: every avg_m from the smallest key of an (N, K) /
    _AVG_M_REACH to the largest x _AVG_M_REACH takes the key nearest to it on a log scale, and nothing outside."""
    keyed = _keyed_avg_m(kind, n, k)
    lo, hi = math.ceil(keyed[0] / gg._AVG_M_REACH), math.floor(keyed[-1] * gg._AVG_M_REACH)
    for avg_m in range(lo, hi + 1):
        got = gg._kwargs_key(kind, (n, k, avg_m))
        assert got is not None, avg_m
        assert _ratio(got[2], avg_m) == min(_ratio(key, avg_m) for key in keyed), (avg_m, got)
    assert gg._kwargs_key(kind, (n, k, lo - 1)) is None
    assert gg._kwargs_key(kind, (n, k, hi + 1)) is None
    for avg_m in keyed:  # the keyed row counts themselves are exact hits
        assert gg._kwargs_key(kind, (n, k, avg_m)) == (n, k, avg_m)


def test_the_geometric_midpoint_splits_two_keys(monkeypatch):
    """512 and 1024 meet at 724.08 rows, 1024 and 2048 at 1448.2; an exact tie goes to the smaller key. The reach
    bounds every key, not only the outer ones, so keys more than a factor 16 apart leave the row counts midway
    between them unserved."""
    for kind, n, k in FAMILIES:
        if [m for m in _keyed_avg_m(kind, n, k) if 512 <= m <= 2048] == [512, 1024, 2048]:
            got = [gg._kwargs_key(kind, (n, k, avg_m))[2] for avg_m in (724, 725, 1448, 1449)]
            assert got == [512, 1024, 1024, 2048], (kind, n, k)
    monkeypatch.setitem(gg._KWARGS_KEYS, "nt", {(1, 1, 400): {}, (1, 1, 484): {}})
    assert gg._kwargs_key("nt", (1, 1, 440)) == (1, 1, 400)
    monkeypatch.setitem(gg._KWARGS_KEYS, "nt", {(1, 1, 512): {}, (1, 1, 2048): {}})
    assert gg._kwargs_key("nt", (1, 1, 1024)) == (1, 1, 512)
    monkeypatch.setitem(gg._KWARGS_KEYS, "nt", {(1, 1, 128): {}, (1, 1, 4096): {}})
    got = [gg._kwargs_key("nt", (1, 1, avg_m)) for avg_m in (512, 513, 1023, 1024)]
    assert got == [(1, 1, 128), None, None, (1, 1, 4096)]


def test_the_nearest_key_rule():
    """`_nearest_avg_m`, the rule `_kwargs_key` reads: the keyed avg_m itself, else the nearest on a log scale within a
    factor _AVG_M_REACH, a tie going to the smaller; else none."""
    near = gg._nearest_avg_m
    assert [near(avg_m, {512}) for avg_m in (127, 128, 2048, 2049)] == [None, 512, 512, None]
    assert [near(avg_m, {512}) for avg_m in (511, 512, 513)] == [512] * 3
    assert [near(avg_m, {512, 1024}) for avg_m in (724, 725)] == [512, 1024]
    assert near(440, {400, 484}) == 400 and near(1024, {512, 2048}) == 512
    assert near(700, {128, 4096}) is None
    assert near(512, ()) is None and near(512, frozenset()) is None
    assert [near(avg_m, {2048}) for avg_m in (511, 512, 8192, 8193)] == [None, 2048, 2048, None]


def test_the_nearest_key_rule_collapses_to_exact_at_reach_one(monkeypatch):
    """``_AVG_M_REACH`` is the whole rule: at 1 only an exact row count is keyed, because the early
    return for an exact member runs before the reach is consulted."""
    monkeypatch.setattr(gg, "_AVG_M_REACH", 1)
    got = [gg._nearest_avg_m(avg_m, {512, 1024}) for avg_m in (511, 512, 724, 1024)]
    assert got == [None, 512, None, 1024]


@pytest.mark.parametrize("kind, n, k", FAMILIES, ids=[f"{kd}-{n}x{k}" for kd, n, k in FAMILIES])
def test_at_reach_one_only_the_keyed_row_counts_take_a_key(kind, n, k, monkeypatch):
    """Every row count a shape serves comes from ``_AVG_M_REACH``: at 1 the table is a point lookup."""
    monkeypatch.setattr(gg, "_AVG_M_REACH", 1)
    for avg_m in _keyed_avg_m(kind, n, k):
        assert gg._kwargs_key(kind, (n, k, avg_m)) == (n, k, avg_m)
        assert gg._kwargs_key(kind, (n, k, avg_m - 1)) is None
        assert gg._kwargs_key(kind, (n, k, avg_m + 1)) is None


@pytest.mark.parametrize("kind, n, k", [f for f in FAMILIES if f[0] in ("nt", "nn")])
def test_a_key_declines_the_few_expert_tile(kind, n, k):
    """When the experts hold 8 or fewer 256-row tiles, the picker hands out 128 x 128, where the launchers
    refuse lds_cosched=3, and at 128 rows a 128-row tile: the key declines and the call runs the untuned path.
    Wherever a key fires, the call runs on the tile the keys were measured on."""
    pick = gg._pick_config if kind == "nt" else gg._pick_config_nn
    for G in (1, 2, 3, 4, 8, 16, 32):
        for avg_m in (363, 512, 600, 724, 1024, 1448, 2048, 2896, 4096, 8192):
            if gg._keyed_kwargs(kind, (n, k, avg_m), G, 0, {}):
                assert pick(n, k, avg_m, G) == MEASURED_TILE, (G, avg_m)
            elif gg._kwargs_key(kind, (n, k, avg_m)) is not None:
                assert pick(n, k, avg_m, G)[:2] == (128, 128), (G, avg_m)
    assert not gg._keyed_kwargs(kind, (n, k, 512), 4, 0, {})
    # 128 rows take a key only where a family reaches that low: the MiniMax-M3 / Muse Spark ones key at 512, which
    # reaches 128 (512 / _AVG_M_REACH); the Kimi forward / dgrad ones key at 585 / 1170 now (the 293 set was
    # dropped), whose reach floor is 147, so 128 rows take no key there -- and so cannot hit the 128-row tile.
    if gg._kwargs_key(kind, (n, k, 128)) is not None:
        assert pick(n, k, 128, MEASURED_G)[0] == 128 and not gg._keyed_kwargs(
            kind, (n, k, 128), MEASURED_G, 0, {}
        )


@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_the_picker_still_hands_out_the_measured_tile(kind, name, n, k):
    """The keys were measured on one tile; a picker change would apply them to another one.

    Kept as an assertion rather than left to a benchmark: the answer would stay right, so the only
    symptom would be the speed -- or, for a cluster that no longer cuts the tile grid, a refusal.
    """
    for G in (8, 16, MEASURED_G, 64):
        for avg_m in (363, 512, 724, 1024, 1448, 2048, 2896, 4096, 8192):
            assert _picked_tile(kind, n, k, avg_m, G) == MEASURED_TILE, (G, avg_m)
    # The low end of what the key serves. At 128 rows, and at 8 experts below 256 rows, the picker hands out a
    # narrower tile, where an NT / NN key declines (see the few-expert test above).
    for G in (16, MEASURED_G, 64):
        for avg_m in (129, 256):
            assert _picked_tile(kind, n, k, avg_m, G) == MEASURED_TILE, (G, avg_m)


@pytest.mark.parametrize(
    "kind, name, n, k", [s for s in SHAPES if s[0] == "vk"], ids=["wgrad_fc1", "wgrad_fc2"]
)
def test_variable_k_key_needs_whole_persistent_rounds(kind, name, n, k):
    """The variable-K launcher refuses a persistent grid that leaves a partial round, so the key declines it.

    256 workgroups over G x (n / 256) x (k / 256) tiles: whole rounds of two or more need G >= 4 on
    fc1 (576 tiles per expert) and G >= 8 on fc2 (288). Below that the call runs the untuned path.
    """
    for avg_m in KEYED_AVG_MS:
        key = (n, k, avg_m)
        persist = gg._KWARGS_KEYS[kind][key]["persist"]
        for G in (1, 2, 4, 8, 16, 32, 64):
            tiles = G * (n // 256) * (k // 256)
            fits = tiles % persist == 0 and tiles // persist >= 2
            assert bool(gg._keyed_kwargs(kind, key, G, 0, {})) == fits, (avg_m, G)


def _experts_per_cluster(n_blocks_n, n_blocks_k, G, persist, mc, num_xcd, xcd_band):
    """The experts each cluster of the variable-K persistent walk visits: cluster c takes the cluster tiles
    c, c + persist / mc, ... through `_xcd_band_remap`, and a cluster tile belongs to expert tile // (its tiles)."""
    c_per = n_blocks_n * n_blocks_k // mc
    c_total, c_step, band = G * c_per, persist // mc, xcd_band // mc
    span = band * num_xcd
    n_full = c_total // span * span if band > 0 else 0

    def remap(raw):
        if num_xcd <= 1 or n_full == 0 or raw >= n_full:
            return raw
        s, r = divmod(raw, span)
        return s * span + (r % num_xcd) * band + r // num_xcd

    return [len({remap(c + t * c_step) // c_per for t in range(c_total // c_step)}) for c in range(c_step)]


@pytest.mark.parametrize(
    "kind, name, n, k", [s for s in SHAPES if s[0] == "vk"], ids=["wgrad_fc1", "wgrad_fc2"]
)
def test_variable_k_keys_take_a_narrow_band_under_skew(kind, name, n, k):
    """A variable-K tile runs one k-step per BLOCK_K rows of its expert, so under skewed routing a cluster's time
    is the rows of the experts its walk visits, and the slowest cluster sets the kernel's. The keys keep the wide
    XCD band, whose L2 locality wins at near-balanced routing, and name a skew band that the launcher switches to
    when an expert holds more than 1.25x the mean rows: narrow enough that every cluster visits as many experts as
    it has rounds, up to G, at every expert count the key serves."""
    for avg_m in KEYED_AVG_MS:
        keyed = gg._KWARGS_KEYS[kind][(n, k, avg_m)]
        mc = keyed["mc_m"] * keyed["mc_n"]
        skew, wide = keyed["xcd_band_skew"], keyed["xcd_band"]
        assert skew < wide and skew % mc == 0 and keyed["num_xcd"] > 1, (avg_m, skew, wide)
        n_blocks_n, n_blocks_k = n // 256, k // 256
        for G in (8, 16, MEASURED_G, 64):
            rounds = G * n_blocks_n * n_blocks_k // keyed["persist"]
            reach = _experts_per_cluster(
                n_blocks_n, n_blocks_k, G, keyed["persist"], mc, keyed["num_xcd"], skew
            )
            assert min(reach) == min(G, rounds), (avg_m, G, min(reach), rounds)


def _skew_lpt_slots(rows, P, tile_k=64):
    """The expert in each walk slot under ``skew_lpt``, dealt as the launcher deals them: experts by rows, descending
    (ties by index), each to the class (slot % P) with the fewest k-tiles so far, then the fewest members, then the
    lowest index, that is not full; member n of class q takes slot q + n * P."""
    G = len(rows)
    sums, members = [0] * P, [[] for _ in range(P)]
    for g in sorted(range(G), key=lambda g: (-rows[g], g)):
        open_ = [q for q in range(P) if len(members[q]) < G // P]
        q = min(open_, key=lambda q: (sums[q], len(members[q]), q))
        members[q].append(g)
        sums[q] += -(-min(rows[g], 32767 * tile_k) // tile_k)
    return [members[s % P][s // P] for s in range(G)]


def _skew_lpt_routings(G):
    """Skewed routings at 1024 rows per expert: lognormal (sigma 0.3 / 1.0 / 1.7), one hot expert, empty and short
    experts, ties."""
    gen = torch.Generator().manual_seed(1206)
    out = []
    for sigma in (0.3, 1.0, 1.7):
        w = torch.exp(torch.randn(G, generator=gen, dtype=torch.float64) * sigma)
        out.append([int(v) for v in (w / w.sum() * G * 1024).floor()])
    out.append([G * 1024 - (G - 1) * 64] + [64] * (G - 1))
    out.append([0, 0, 1, 255, 256, 257] + [(G * 1024 - 769) // (G - 6)] * (G - 6))
    out.append([512 * (1 + g % 3) for g in range(G)])
    return out


def _check_skew_lpt(n_blocks_n, n_blocks_k, persist, mc, num_xcd, band, Gs):
    """The walk under ``band`` keeps every cluster on one position per round, so the tiles past whole rounds of the
    experts in slots s, s + P, ... land on the same clusters; the deal is a permutation the walk covers tile by tile
    once, opens with the P heaviest experts, and leaves the clusters within one expert's k-tiles of each other."""
    c_per, c_step, b = n_blocks_n * n_blocks_k // mc, persist // mc, band // mc
    span = b * num_xcd
    assert num_xcd > 1 and c_step % span == 0, (c_step, span)
    P = c_step // math.gcd(c_step, c_per)
    for G in Gs:
        assert G % P == 0 and P <= 32 and G // P <= 32, (G, P)
        c_total = G * c_per
        walk = []
        for c in range(c_step):
            seq = []
            for raw in range(c, c_total, c_step):
                s, r = divmod(raw, span)
                seq.append(divmod(s * span + (r % num_xcd) * b + r // num_xcd, c_per))
            walk.append(seq)
        for rows in _skew_lpt_routings(G):
            slots = _skew_lpt_slots(rows, P)
            assert sorted(slots) == list(range(G)), (G, rows)
            assert slots[:P] == sorted(range(G), key=lambda g: (-rows[g], g))[:P], (G, rows)
            taken = collections.Counter((slots[s], lc) for seq in walk for s, lc in seq)
            assert len(taken) == c_total and set(taken.values()) == {1}, (G, rows)
            k_tiles = [-(-r // 64) for r in rows]
            loads = [sum(k_tiles[slots[s]] for s, _ in seq) for seq in walk]
            assert max(loads) - min(loads) <= max(k_tiles), (G, rows, loads)


def test_variable_k_keys_deal_experts_longest_first_under_skew():
    """Under the skew band a cluster's k-tiles are a constant plus the k-tiles of one class of expert slots (its
    tiles past whole rounds), so the slowest cluster is the one whose class holds the heaviest experts. The wgrad
    fc2 key at 2048 rows sets ``skew_lpt``: under skewed routing the launcher deals the experts to the classes
    longest first, at every expert count the key serves."""
    kind, n, k = "vk", 6144, 3072
    for avg_m in (2048,):
        keyed = gg._KWARGS_KEYS[kind][(n, k, avg_m)]
        assert keyed["skew_lpt"] == 1, avg_m
        _check_skew_lpt(
            n // 256,
            k // 256,
            keyed["persist"],
            keyed["mc_m"] * keyed["mc_n"],
            keyed["num_xcd"],
            keyed["xcd_band_skew"],
            (8, 16, MEASURED_G, 64),
        )


@pytest.mark.parametrize(
    "kind, name, n, k", [s for s in SHAPES if s[0] != "vk"], ids=[s[1] for s in SHAPES if s[0] != "vk"]
)
def test_a_vec_dec_key_needs_at_most_32_experts(kind, name, n, k):
    """The NT and NN launchers drop vec_dec above 32 experts, where nt_seam bit 2 then refuses the set.

    So a key with vec_dec (the forward ones) declines there and the call runs the untuned path, e.g.
    MiniMax-M3 at EP2 with MBS 2 (64 experts, 512 rows each). The dgrad keys decode through tt_dec and
    fire at every expert count.
    """
    for avg_m in KEYED_AVG_MS:
        key = (n, k, avg_m)
        has_vec_dec = bool(gg._KWARGS_KEYS[kind][key].get("vec_dec"))
        assert has_vec_dec == (kind == "nt")
        for G in (8, 16, 32, 33, 64, 128):
            assert bool(gg._keyed_kwargs(kind, key, G, 0, {})) == (G <= 32 or not has_vec_dec), (avg_m, G)


# Kimi K3.1 Pro's accumulating wgrads (its bf16 main_grad): fc1 OUT (6144, 3584), fc2 (3584, 3072), 224 experts a GPU.
KIMI_VK_ACCUM = {(6144, 3584): (4, 2), (3584, 3072): (2, 4)}  # the cluster each one runs
# What the accumulate path refuses (the launcher raises): the chunked epilogue and the experiment-only knobs.
_NOT_ACCUM = {"epi_chunk", "out_ldc", "issue_first", "k_tiles_const"}
# Stand-ins for the out an accumulating call passes: only its dtype is read.
BF16_OUT = torch.empty(0, dtype=torch.bfloat16)
FP32_OUT = torch.empty(0, dtype=torch.float32)


def _k_loop_part(keyed):
    return {k: v for k, v in keyed.items() if k not in gg._VK_ACCUM_WALK}


def test_kimi_accumulate_keys_name_only_knobs_the_accumulate_path_takes():
    for (n, k), (mc_m, mc_n) in KIMI_VK_ACCUM.items():
        rows = sorted(row[2] for row in gg._KWARGS_KEYS["vk_accum"] if row[:2] == (n, k))
        assert rows == [293, 585, 1170]
        for avg_m in rows:
            keyed = gg._KWARGS_KEYS["vk_accum"][(n, k, avg_m)]
            assert set(keyed) <= set(_tuning_args("vk")), (n, k, avg_m)
            assert not set(keyed) & _NOT_ACCUM, (n, k, avg_m)
            # the persistent walk's knobs the accumulate path takes: vk_ovl, vk_seam bits 1 to 3, vk_stagger
            assert keyed.get("vk_seam", 0) & ~14 == 0, (n, k, avg_m)
            assert (keyed["mc_m"], keyed["mc_n"]) == (mc_m, mc_n)
            # whole clusters per expert at any expert count, and the tile the cluster cuts is the keyed one
            assert (n // 256) % mc_m == 0 and (k // 256) % mc_n == 0
            assert (keyed["BLOCK_K"], keyed["num_buffers"]) == (64, 4)


@pytest.mark.parametrize("n, k", list(KIMI_VK_ACCUM), ids=["wgrad_fc1", "wgrad_fc2"])
def test_kimi_accumulate_keys_reach_accumulating_calls_only(n, k):
    """An accumulating call into a bf16 out at a Kimi row count takes the nearest key whole at EP4's 224 experts; the
    overwrite keeps its own table, and a tuning argument switches the key off."""
    for avg_m in (147, 293, 414, 585, 827, 1170, 2340):
        want = gg._KWARGS_KEYS["vk_accum"][gg._kwargs_key("vk_accum", (n, k, avg_m))]
        kw = {"out": BF16_OUT, "accumulate": 1}
        assert gg._keyed_kwargs("vk_accum", (n, k, avg_m), 224, 0, kw) == want
        assert gg._keyed_kwargs("vk_accum", (n, k, avg_m), 224, 0, {**kw, "group_m": 16}) == {}
        assert gg._keyed_kwargs("vk", (n, k, avg_m), 224, 0, {}) != want
    assert gg._kwargs_key("vk_accum", (n, k, 414))[2] == 293
    assert gg._kwargs_key("vk_accum", (n, k, 415))[2] == 585


@pytest.mark.parametrize("n, k", list(KIMI_VK_ACCUM), ids=["wgrad_fc1", "wgrad_fc2"])
def test_kimi_accumulate_keys_keep_their_k_loop_part_off_the_walk(n, k):
    """Where the persistent walk cannot run -- an fp32 out, or a grid that does not cut the call's tiles into whole
    rounds (EP8's 112 experts on fc2: 18816 tiles over 256 workgroups) -- a key gives its k-loop knobs alone."""
    tiles_per_expert = (n // 256) * (k // 256)
    for G in (8, 16, 112, 224):
        for avg_m in (293, 585, 1170):
            keyed = gg._KWARGS_KEYS["vk_accum"][(n, k, avg_m)]
            persist = keyed.get("persist", 0)
            walk = (
                bool(persist)
                and (G * tiles_per_expert) % persist == 0
                and G * tiles_per_expert >= 2 * persist
            )
            got = gg._keyed_kwargs("vk_accum", (n, k, avg_m), G, 0, {"out": BF16_OUT, "accumulate": 1})
            assert got == (keyed if walk else _k_loop_part(keyed)), (G, avg_m)
            got = gg._keyed_kwargs("vk_accum", (n, k, avg_m), G, 0, {"out": FP32_OUT, "accumulate": 1})
            assert got == _k_loop_part(keyed), (G, avg_m)
            # the walk keeps the old C in LDS: the register path takes the k-loop part, "tdm" the whole key
            kw = {"out": BF16_OUT, "accumulate": 1}
            got = gg._keyed_kwargs("vk_accum", (n, k, avg_m), G, 0, {**kw, "accum_impl": "reg"})
            assert got == _k_loop_part(keyed), (G, avg_m)
            got = gg._keyed_kwargs("vk_accum", (n, k, avg_m), G, 0, {**kw, "accum_impl": "tdm"})
            assert got == (keyed if walk else _k_loop_part(keyed)), (G, avg_m)
    assert gg._keyed_kwargs("vk_accum", (n, k, 585), 112, 0, {"out": BF16_OUT}) == (
        gg._KWARGS_KEYS["vk_accum"][(n, k, 585)]
        if n == 6144
        else _k_loop_part(gg._KWARGS_KEYS["vk_accum"][(n, k, 585)])
    )


# DeepSeek-V3's accumulating wgrads (its bf16 main_grad): fc1 OUT (4096, 7168), fc2 (7168, 2048); 32 experts a GPU at
# EP4 and 1024 / 2048 / 4096 rows per expert at MBS 1 / 2 / 4.
DSV3_VK_ACCUM = ((4096, 7168), (7168, 2048))
DSV3_ACCUM_AVG_MS = (1024, 2048, 4096)


@pytest.mark.parametrize("n, k", DSV3_VK_ACCUM, ids=["wgrad_fc1", "wgrad_fc2"])
def test_dsv3_accumulate_keys_are_the_overwrite_keys_sets(n, k):
    """Accumulating sets persist=0, which switches the `_STACK_KEYS` group off, so the DeepSeek-V3 overwrite keys never
    reach an accumulating call. Its keys pass those keys' sets explicitly: the group, the tile, and what the entry point
    gives the group on these shapes (lds_cosched level 2, the split barrier, wmma_b2b), without the chunked epilogue."""
    rows = sorted(row[2] for row in gg._KWARGS_KEYS["vk_accum"] if row[:2] == (n, k))
    assert rows == list(DSV3_ACCUM_AVG_MS)
    for avg_m in rows:
        key = (n, k, avg_m)
        stack = gg._STACK_KEYS["vk"][key]
        tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers = stack["cfg"]
        # the parts of the tile a key does not name come from the picker, as for the overwrite
        picked = gg._pick_variable_k_config(n, k, avg_m)
        assert (tile_m, tile_n, m_warp, n_warp) == (picked[0], picked[1], picked[3], picked[4])
        want = {m: v for m, v in stack.items() if m != "cfg"}
        want.update(
            BLOCK_K=tile_k,
            num_buffers=num_buffers,
            lds_cosched=gg._STACK_LDS_COSCHED["vk"][key],
            split_bar=1,
            wmma_b2b=gg._pick_wmma_b2b("vk", n, k, avg_m),
        )
        keyed = gg._KWARGS_KEYS["vk_accum"][key]
        assert keyed == want
        assert set(keyed) <= set(_tuning_args("vk")) and not set(keyed) & _NOT_ACCUM
        assert all(isinstance(v, int) and not isinstance(v, bool) for v in keyed.values())


@pytest.mark.parametrize("n, k", DSV3_VK_ACCUM, ids=["wgrad_fc1", "wgrad_fc2"])
def test_dsv3_accumulate_keys_reach_accumulating_calls_only(n, k):
    """An accumulating call into a bf16 out at EP4's 32 experts takes the key of the tier its overwrite takes (the
    nearest of 1024 / 2048 / 4096 within a factor 4) whole; the overwrite keeps `_STACK_KEYS`, and a tuning argument
    switches the key off."""
    kw = {"out": BF16_OUT, "accumulate": 1}
    for avg_m in (256, 700, 1024, 1448, 1449, 2048, 2896, 2897, 4096, 16384):
        row = gg._kwargs_key("vk_accum", (n, k, avg_m))
        assert row[2] == gg._dsv3_key_avg_m(n, k, avg_m), avg_m
        assert gg._keyed_kwargs("vk_accum", (n, k, avg_m), 32, 0, kw) == gg._KWARGS_KEYS["vk_accum"][row]
        assert gg._keyed_kwargs("vk_accum", (n, k, avg_m), 32, 0, {**kw, "group_m": 16}) == {}
        assert gg._keyed_kwargs("vk", (n, k, avg_m), 32, 0, {}) == {}
    for avg_m in (255, 16385):
        assert gg._keyed_kwargs("vk_accum", (n, k, avg_m), 32, 0, kw) == {}


@pytest.mark.parametrize("n, k", DSV3_VK_ACCUM, ids=["wgrad_fc1", "wgrad_fc2"])
def test_dsv3_accumulate_keys_apply_only_where_the_walk_runs(n, k):
    """The walk runs where its 256 workgroups cut the tiles into whole rounds of two or more (fc1 at G % 4 == 0, fc2 at
    G % 8 == 0: EP2 / EP4 / EP8 / EP16 all walk) on a bf16 out through LDS. The overwrite group these sets come from runs
    them only with the walk, so elsewhere -- an fp32 out, the register path, another expert count -- the key gives
    nothing and the call keeps the untuned accumulate."""
    assert gg._VK_ACCUM_WALK_ONLY == set(DSV3_VK_ACCUM)
    tiles_per_expert = (n // 256) * (k // 256)
    for avg_m in DSV3_ACCUM_AVG_MS:
        keyed = gg._KWARGS_KEYS["vk_accum"][(n, k, avg_m)]
        for G in (1, 2, 4, 8, 12, 16, 32, 64, 128):
            tiles = G * tiles_per_expert
            walk = tiles % keyed["persist"] == 0 and tiles >= 2 * keyed["persist"]
            assert walk == (G % (4 if n == 4096 else 8) == 0), G
            assert walk == gg._vk_stack_cluster_ok(keyed, n // 256, k // 256, tiles, 16), G
            want = keyed if walk else {}
            for kw, expect in (
                ({"out": BF16_OUT}, want),
                ({"out": BF16_OUT, "accum_impl": "tdm"}, want),
                ({"out": BF16_OUT, "accum_impl": "reg"}, {}),
                ({"out": FP32_OUT}, {}),
            ):
                got = gg._keyed_kwargs("vk_accum", (n, k, avg_m), G, 0, {**kw, "accumulate": 1})
                assert got == expect, (G, avg_m, kw)


@pytest.mark.parametrize("n, k", DSV3_VK_ACCUM, ids=["wgrad_fc1", "wgrad_fc2"])
def test_dsv3_accumulate_keys_take_a_narrow_band_under_skew(n, k):
    """A bf16 accumulate walks the overwrite's tiles, so under skew a cluster's time is the rows of the experts it visits.
    fc2's wide band leaves a cluster on 16 of 32 experts and its key names the overwrite key's skew band; fc1's band
    already reaches them all. Where the walk runs, every cluster visits min(G, rounds) experts under skew."""
    for avg_m in DSV3_ACCUM_AVG_MS:
        keyed = gg._KWARGS_KEYS["vk_accum"][(n, k, avg_m)]
        mc = keyed["mc_m"] * keyed["mc_n"]
        skew = keyed.get("xcd_band_skew")
        assert skew == gg._STACK_KEYS["vk"][(n, k, avg_m)].get("xcd_band_skew")
        if skew:
            assert skew < keyed["xcd_band"] and skew % mc == 0 and keyed["num_xcd"] > 1
        for G in (8, 16, 32, 64):
            rounds = G * (n // 256) * (k // 256) // keyed["persist"]
            reach = _experts_per_cluster(
                n // 256, k // 256, G, keyed["persist"], mc, keyed["num_xcd"], skew or keyed["xcd_band"]
            )
            assert min(reach) == min(G, rounds), (avg_m, G, min(reach), rounds)


def test_the_wrappers_keep_the_entry_point_signatures():
    """Callers and tests read defaults off the public names (``inspect.signature`` follows ``__wrapped__``)."""
    for kind, public in _PUBLIC.items():
        assert inspect.signature(public) == inspect.signature(_ENTRY[kind]), kind
        assert public.__doc__ == _ENTRY[kind].__doc__, kind


# ---------------------------------------------------------------------------
# Numeric: the six MiniMax-M3 / M3.1 shapes, on a gfx1250 card.
# ---------------------------------------------------------------------------

# The smallest expert count at which both variable-K keys fire (see the whole-round test), which keeps
# the fp32 host reference affordable: the key is read on M_total // G, not on M_total.
NUMERIC_G = 8
NUMERIC_M = NUMERIC_G * KEYED_AVG_M


def _offs(rows, device="cuda") -> torch.Tensor:
    return torch.tensor([0, *itertools.accumulate(rows)], dtype=torch.int64, device=device)


def _assert_matches(got: torch.Tensor, ref: torch.Tensor, dtype) -> None:
    """SNR floor, then the element-wise tolerances (imported here, see _have_gfx1250)."""
    from tests.pytorch.test_utils import compute_snr, get_tolerances

    snr = compute_snr(ref, got)
    assert snr > 45, f"out SNR {snr:.2f} dB is below the bf16 threshold of 45 dB"
    torch.testing.assert_close(got, ref, **get_tolerances(dtype))


def _ref(kind, a, b, offs):
    """fp32-accumulated reference on the CPU (no device matmul; see test_grouped_gemm_flydsl_gfx1250_keys.py)."""
    bounds = offs.cpu().tolist()
    a32, b32 = a.detach().float().cpu(), b.detach().float().cpu()
    out = []
    for g in range(len(bounds) - 1):
        lo, hi = bounds[g], bounds[g + 1]
        if kind == "nt":
            out.append((a32[lo:hi] @ b32[g].t()).to(a.dtype))
        elif kind == "nn":
            out.append((a32[lo:hi] @ b32[g]).to(a.dtype))
        else:
            out.append((a32[lo:hi].t() @ b32[lo:hi]).to(a.dtype))
    return torch.stack(out) if kind == "vk" else torch.cat(out)


def _operands(kind, n, k, rows):
    """The call as Primus-Turbo's FlyDSL backend makes it: no tuning argument, masked_k on variable-K."""
    torch.manual_seed(0)
    M, G = sum(rows), len(rows)
    offs = _offs(rows)
    if kind == "nt":
        args = (
            torch.randn(M, k, dtype=torch.bfloat16, device="cuda"),
            torch.randn(G, n, k, dtype=torch.bfloat16, device="cuda"),
            offs,
        )
        kw = {"out_dtype": torch.bfloat16}
    elif kind == "nn":
        args = (
            torch.randn(M, k, dtype=torch.bfloat16, device="cuda"),
            torch.randn(G, k, n, dtype=torch.bfloat16, device="cuda"),
            offs,
        )
        kw = {"out_dtype": torch.bfloat16}
    else:
        args = (
            torch.randn(M, n, dtype=torch.bfloat16, device="cuda"),
            torch.randn(M, k, dtype=torch.bfloat16, device="cuda"),
            offs,
        )
        kw = {"masked_k": torch.tensor(rows, dtype=torch.int64, device="cuda"), "out_dtype": torch.bfloat16}
    return args, kw


def _call_four_times(entry, *args, **kwargs):
    """Four calls, checking the fourth (the NN entry records wrong results on a fresh process's first calls)."""
    for _ in range(3):
        entry(*args, **kwargs)
    return entry(*args, **kwargs)


def _check(kind, n, k, rows):
    args, kw = _operands(kind, n, k, rows)
    G = len(rows)
    assert gg._keyed_kwargs(kind, (n, k, sum(rows) // G), G, 0, kw), "the call would not take the key"
    keyed = _call_four_times(_PUBLIC[kind], *args, **kw)
    # persist=0 is a tuning argument: the key is off and the call runs the untuned path
    plain = _call_four_times(_PUBLIC[kind], *args, persist=0, **kw)
    _assert_matches(keyed.detach().cpu(), _ref(kind, *args), torch.bfloat16)
    torch.testing.assert_close(keyed, plain, rtol=0, atol=0)


@needs_gfx1250
@pytest.mark.parametrize("avg_m", KEYED_AVG_MS)
@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_keyed_shape_numeric(kind, name, n, k, avg_m):
    """Balanced routing at each key's row count: right, and bit-identical to the untuned path."""
    _check(kind, n, k, [avg_m] * NUMERIC_G)


@needs_gfx1250
@pytest.mark.parametrize("kind, name, n, k", [SHAPES[1], SHAPES[3], SHAPES[4]], ids=["nt", "nn", "vk"])
def test_keyed_shape_ragged_numeric(kind, name, n, k):
    """An empty expert, a one-row expert and runs that do not fill a tile, still M_total // G = 512.

    The cluster's peer reads and the persistent walk follow the per-expert spans, which the balanced
    case cannot reach; the key still fires because it is read on M_total // G.
    """
    rows = [0, 1, 40, 255, KEYED_AVG_M + 7, 2 * KEYED_AVG_M, 3 * KEYED_AVG_M]
    rows.append(NUMERIC_M - sum(rows))
    assert len(rows) == NUMERIC_G and min(rows) >= 0
    _check(kind, n, k, rows)


@needs_gfx1250
@pytest.mark.parametrize("avg_m", (700, 1448, 2896))
@pytest.mark.parametrize("kind, name, n, k", SHAPES, ids=_IDS)
def test_nearby_row_count_ragged_numeric(kind, name, n, k, avg_m):
    """The same uneven routing at an M_total // G each key serves from nearby: 700 takes the 512 key, 1448 the
    1024 one and 2896 the 2048 one."""
    rows = [0, 1, 40, 255, avg_m + 7, 2 * avg_m, 3 * avg_m]
    rows.append(NUMERIC_G * avg_m - sum(rows))
    assert len(rows) == NUMERIC_G and min(rows) >= 0
    _check(kind, n, k, rows)


@needs_gfx1250
@pytest.mark.parametrize("kind, name, n, k", SHAPES[:2], ids=_IDS[:2])
def test_forward_above_32_experts_runs_untuned(kind, name, n, k):
    """64 experts at the key's row count: the forward key declines (see the host-only test) and the call runs.

    Had it fired, the launcher would refuse the call (nt_seam bit 2 without vec_dec). Bit-identical to the
    untuned path is the check; no host reference, which would cost minutes at 32768 rows.
    """
    G = 64
    args, kw = _operands(kind, n, k, [KEYED_AVG_M] * G)
    assert not gg._keyed_kwargs(kind, (n, k, KEYED_AVG_M), G, 0, kw)
    got = _call_four_times(_PUBLIC[kind], *args, **kw)
    plain = _call_four_times(_PUBLIC[kind], *args, persist=0, **kw)
    torch.testing.assert_close(got, plain, rtol=0, atol=0)


# Muse Spark EP4 MBS 3 (G = 64): fwd fc1 and dgrad fc2 are keyed at 1536 rows, between the 1024 and 2048 keys.
MUSE_MBS3 = (("nt", 8192, 4096), ("nn", 4096, 4096))


@pytest.mark.parametrize("kind, n, k", MUSE_MBS3, ids=["fwd_fc1", "dgrad_fc2"])
def test_muse_mbs3_key_serves_between_its_neighbours(kind, n, k):
    """The 1536 key serves from its midpoint with 1024 (1254.1 rows) to the one with 2048 (1773.6); the neighbours
    keep the row counts outside, so the MBS 2 key's own row counts are unchanged."""
    got = [gg._kwargs_key(kind, (n, k, avg_m))[2] for avg_m in (1024, 1254, 1255, 1773, 1774, 2048)]
    assert got == [1024, 1024, 1536, 1536, 2048, 2048]
    want = gg._KWARGS_KEYS[kind][(n, k, 1536)]
    assert gg._keyed_kwargs(kind, (n, k, 1539), 64, 0, {"out_dtype": torch.bfloat16}) == want


@needs_gfx1250
@pytest.mark.parametrize("kind, n, k", MUSE_MBS3, ids=["fwd_fc1", "dgrad_fc2"])
def test_muse_mbs3_key_numeric(kind, n, k):
    """64 experts at 1536 rows each on average, with an empty, a one-row and ragged experts: bit-identical to the
    untuned path."""
    G = 64
    rows = [0, 1, 40, 255, 1543, 2 * 1536, 3 * 1536] + [1536] * (G - 8)
    rows.append(G * 1536 - sum(rows))
    args, kw = _operands(kind, n, k, rows)
    assert gg._keyed_kwargs(kind, (n, k, 1536), G, 0, kw) == gg._KWARGS_KEYS[kind][(n, k, 1536)]
    got = _call_four_times(_PUBLIC[kind], *args, **kw)
    plain = _call_four_times(_PUBLIC[kind], *args, persist=0, **kw)
    torch.testing.assert_close(got, plain, rtol=0, atol=0)
