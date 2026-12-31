###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host-only: the adaptive XCD band's gate (``xcd_band_skew``) of the gfx1250 variable-K grouped GEMM.

The gate's device helpers (``_vk_band_gate_plan`` / ``_vk_band_gate_loads`` / ``_vk_band_gate_pays`` in
``gfx1250/_device_helpers.py``) are integer arithmetic and ``readlane`` on one wave. Here they run on the
host, on a 32-lane NumPy stand-in for the few FlyDSL operations they use (``//`` floors like
``arith.floordivsi``, Int32 wraps at 32 bits, Int64 does not), for every variable-K key that carries
``xcd_band_skew`` -- the MiniMax-M3 / M3.1 wgrad keys and the DeepSeek-V3 wgrad fc2 one -- at every expert
count the key serves out of 4, 8, 16, 32 and 64, on balanced, log-normal and adversarial routing:

* the two makespans the gate computes are the walk's own, replayed here tile by tile from the remap;
* the two bands visit the same multiset of tiles, which is why the band taken cannot change the output;
* the gate's decision is pinned on the DeepSeek-V3 wgrad fc2 cells that were measured on MI455X, so a
  later move of the threshold cannot silently bring the adversarial-2048 regression back;
* the plan stays cheap: a bounded number of buckets, lanes and packed words per band.
"""

import numpy as np
import pytest
import torch

pytest.importorskip("flydsl", reason="the FlyDSL gfx1250 grouped GEMM lives behind flydsl")

from primus_turbo.flydsl.grouped_gemm import grouped_gemm_bf16_kernel_gfx1250 as gg  # noqa: E402
from primus_turbo.flydsl.grouped_gemm.gfx1250 import _device_helpers, _kernel_vk  # noqa: E402

LANES = 32
EXPERTS = (4, 8, 16, 32, 64)
ROUTINGS = ("even", "lognorm10", "lognorm30", "lognorm170", "adv")


def _wrap(x):
    return ((np.asarray(x, dtype=np.int64) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def _lanes(x):
    return x.v if isinstance(x, (_V, _V64, _B)) else np.int64(x)


class _V:
    """One wave's Int32 value: 32 lanes."""

    def __init__(self, v):
        self.v = _wrap(np.broadcast_to(np.asarray(v, dtype=np.int64), (LANES,)))

    def _op(self, o, f):
        return _V(f(self.v, _lanes(o)))

    def __add__(self, o):
        return self._op(o, np.add)

    __radd__ = __add__

    def __sub__(self, o):
        return self._op(o, np.subtract)

    def __mul__(self, o):
        return self._op(o, np.multiply)

    __rmul__ = __mul__

    def __floordiv__(self, o):
        return self._op(o, np.floor_divide)

    def __rshift__(self, o):
        return self._op(o, np.right_shift)

    def __and__(self, o):
        return self._op(o, np.bitwise_and)

    def __lt__(self, o):
        return _B(self.v < _lanes(o))

    def __gt__(self, o):
        return _B(self.v > _lanes(o))

    def __eq__(self, o):
        return _B(self.v == _lanes(o))

    __hash__ = None

    def u(self):
        assert (self.v == self.v[0]).all(), self.v
        return int(self.v[0])


class _V64:
    """One wave's Int64 value: no 32-bit wrap."""

    def __init__(self, v):
        self.v = np.broadcast_to(np.asarray(_lanes(v), dtype=np.int64), (LANES,))

    def __mul__(self, o):
        return _V64(self.v * _lanes(o))

    __rmul__ = __mul__

    def __ge__(self, o):
        return _B(self.v >= _lanes(o))

    def __eq__(self, o):
        return _B(self.v == _lanes(o))

    __hash__ = None


class _B:
    """One wave's i1."""

    def __init__(self, v):
        self.v = np.broadcast_to(np.asarray(v, dtype=bool), (LANES,))

    def __and__(self, o):
        return _B(np.logical_and(self.v, _lanes(o)))

    def select(self, a, b):
        out = np.where(self.v, _lanes(a), _lanes(b))
        return _B(out) if isinstance(a, _B) or isinstance(b, _B) else _V(out)

    def u(self):
        assert (self.v == self.v[0]).all(), self.v
        return bool(self.v[0])


class _Fx:
    Int32 = staticmethod(lambda x: x if isinstance(x, _V) else _V(x))
    Int64 = staticmethod(lambda x: x if isinstance(x, _V64) else _V64(x))


class _Rocdl:
    readlane = staticmethod(lambda _t, v, i: _V(_lanes(v)[i.u() if isinstance(i, _V) else int(i)]))


class _T:
    i32 = None


def _wave(monkeypatch):
    """The gate's helpers, on the stand-in for the test's duration."""
    monkeypatch.setattr(_device_helpers, "fx", _Fx)
    monkeypatch.setattr(_device_helpers, "rocdl", _Rocdl)
    monkeypatch.setattr(_device_helpers, "T", _T)
    return _device_helpers


class _Geom:
    """One variable-K key that carries ``xcd_band_skew``, as the walk sees it."""

    def __init__(self, name, out_m, out_n, avg_m, cfg, keyed, skew=0):
        self.name, self.avg_m = name, avg_m
        self.tile_m, self.tile_n, self.tile_k, self.num_buffers = cfg[0], cfg[1], cfg[2], cfg[5]
        self.mc = keyed["mc_m"] * keyed["mc_n"]
        self.persist, self.num_xcd = keyed["persist"], keyed["num_xcd"]
        self.wide = keyed["xcd_band"]
        self.skew = skew or keyed["xcd_band_skew"]
        self.per_expert = -(-out_m // self.tile_m) * -(-out_n // self.tile_n)
        nb1 = self.num_buffers - 1
        seam, ovl = keyed.get("vk_seam", 0), keyed.get("vk_ovl", 0)
        self.kt_min = nb1 + 3 if seam & 16384 else (nb1 + 1 if ovl & 2 else nb1)

    def key(self):
        return (
            self.tile_m,
            self.tile_n,
            self.tile_k,
            self.num_buffers,
            self.mc,
            self.persist,
            self.num_xcd,
            self.wide,
            self.skew,
            self.per_expert,
            self.kt_min,
        )

    def walk(self, g):
        """(tiles total, tiles per expert, walk slots) of the walk this key runs, or None."""
        if self.per_expert % self.mc or self.persist % self.mc:
            return None
        mc = self.mc
        total, per_expert, step = g * self.per_expert // mc, self.per_expert // mc, self.persist // mc
        if total % step or total // step < 2:
            return None
        return total, per_expert, step

    def ktiles(self, rows):
        cap = ((1 << 15) - 1) * self.tile_k
        return [max(self.kt_min, -(-min(r, cap) // self.tile_k)) for r in rows]


def _geometries():
    out = {}
    for table in (gg._STACK_KEYS["vk"], gg._KWARGS_KEYS["vk"]):
        for (n, k, avg_m), keyed in table.items():
            if not keyed.get("xcd_band_skew"):
                continue
            base = keyed.get("cfg") or gg._pick_variable_k_config(n, k, avg_m, True)
            cfg = (
                keyed.get("BLOCK_M") or base[0],
                keyed.get("BLOCK_N") or base[1],
                keyed.get("BLOCK_K") or base[2],
                base[3],
                base[4],
                keyed.get("num_buffers") or base[5],
            )
            g = _Geom(f"{n}x{k}-{avg_m}", n, k, avg_m, cfg, keyed)
            out.setdefault(g.key(), g)
    # The DeepSeek-V3 wgrad fc2 key the band gate is written for, whether or not the table above
    # already carries the knob: OUT 7168 x 2048, 4 x 4 clusters, 256 workgroups, band 64 -> 32.
    s = gg._STACK_KEYS["vk"][(7168, 2048, 2048)]
    dsv3 = _Geom("dsv3-7168x2048", 7168, 2048, 2048, s["cfg"], s, skew=32)
    # ``setdefault`` returns the geometry the loop already built when the key carries the knob, so the
    # measured cells are pinned on one object either way.
    dsv3 = out.setdefault(dsv3.key(), dsv3)
    return list(out.values()), dsv3


GEOMETRIES, DSV3 = _geometries()


def _routing(mode, total, groups, seed=0):
    """``make_lens`` of the skew harness (``hw/h/pr578.py``), which is what the cells were measured on."""
    if mode == "even":
        return [total // groups] * groups
    if mode == "adv":
        pattern = [0, 1, 255, 256, 257, 511, 4097, 0, 129, 2047, 2049, 3]
        rest = groups - len(pattern) - 1
        remaining = total - sum(pattern)
        if rest < 1 or remaining < 0:
            return None
        each = remaining // rest
        rows = pattern + [each] * rest + [0]
        rows[-2] += remaining - each * rest
        return rows
    sigma = int(mode[len("lognorm") :]) / 100.0
    gen = torch.Generator().manual_seed(1234 + seed)
    w = torch.exp(torch.randn(groups, generator=gen, dtype=torch.float64) * sigma)
    rows = torch.floor(w / w.sum() * total).to(torch.int64).clamp_min(1)
    rows[torch.argmax(rows)] += total - int(rows.sum())
    return [int(v) for v in rows]


def _remap(pid, total, num_xcd, band):
    """``_xcd_band_remap``, written out again so the model does not borrow the helper it checks."""
    span = band * num_xcd
    n_full = (total // span) * span
    if num_xcd <= 1 or band <= 0 or n_full == 0 or pid >= n_full:
        return pid
    s, r = divmod(pid, span)
    return s * span + (r % num_xcd) * band + r // num_xcd


def _slot_tiles(geom, g, band):
    """Per walk slot, the tiles it takes under ``band`` (a band in walk slots)."""
    total, _per_expert, step = geom.walk(g)
    return [
        [_remap(s + r * step, total, geom.num_xcd, band) for r in range(total // step)] for s in range(step)
    ]


def _makespan(geom, g, band, kt):
    _total, per_expert, _step = geom.walk(g)
    return max(sum(kt[t // per_expert] for t in row) for row in _slot_tiles(geom, g, band))


def _plan(geom, g):
    total, per_expert, step = geom.walk(g)
    return _device_helpers._vk_band_gate_plan(
        total, per_expert, step, geom.num_xcd, geom.wide // geom.mc, geom.skew // geom.mc, g
    )


def _gate(dh, geom, g, rows):
    """The device gate's (wide makespan, narrow makespan, does the narrow band pay) for one launch."""
    plan = _plan(geom, g)
    lane = _V(np.arange(LANES))
    cap = ((1 << 15) - 1) * geom.tile_k
    kt_l = []
    for j in range(-(-g // LANES)):
        v = _V([rows[e] if e < g else 0 for e in range(j * LANES, (j + 1) * LANES)])
        v = (v > _V(cap)).select(_V(cap), v)
        k = (v + _V(geom.tile_k - 1)) // _V(geom.tile_k)
        kt_l.append((k < _V(geom.kt_min)).select(_V(geom.kt_min), k))
    wide, narrow = dh._vk_band_gate_loads(plan, kt_l, lane)
    pays = dh._vk_band_gate_pays(wide, narrow, _kernel_vk.VK_BAND_GAIN_NUM, _kernel_vk.VK_BAND_GAIN_DEN)
    return wide.u(), narrow.u(), pays.u()


def _rows_test(rows, g):
    """``band_skewed``'s rows half, as the kernel computes it: max rows * 4G > sum rows * 5."""
    return max(rows) * 4 * g > sum(rows) * 5


SERVED = [(geom, g) for geom in GEOMETRIES for g in EXPERTS if geom.walk(g) is not None]
_SERVED_IDS = [f"{geom.name}-G{g}" for geom, g in SERVED]
CASES = [
    (geom, g, mode)
    for geom, g in SERVED
    for mode in ROUTINGS
    if _routing(mode, g * geom.avg_m, g) is not None
]
_IDS = [f"{geom.name}-G{g}-{mode}" for geom, g, mode in CASES]


@pytest.mark.parametrize("geom, G, mode", CASES, ids=_IDS)
def test_the_gate_weighs_the_two_bands_on_the_walk_itself(monkeypatch, geom, G, mode):
    """The gate's two makespans are the walk's own, replayed tile by tile, and its answer is the
    modelled gain against the threshold."""
    rows = _routing(mode, G * geom.avg_m, G)
    plan = _plan(geom, G)
    assert plan is not None, (geom.name, G)
    kt = geom.ktiles(rows)
    want_w = _makespan(geom, G, geom.wide // geom.mc, kt)
    want_n = _makespan(geom, G, geom.skew // geom.mc, kt)
    wide, narrow, pays = _gate(_wave(monkeypatch), geom, G, rows)
    assert (wide, narrow) == (want_w, want_n)
    num, den = _kernel_vk.VK_BAND_GAIN_NUM, _kernel_vk.VK_BAND_GAIN_DEN
    assert pays == ((want_w - want_n) * den >= num * want_w)


@pytest.mark.parametrize("geom, G", SERVED, ids=_SERVED_IDS)
def test_both_bands_walk_the_same_tiles(geom, G):
    """Whichever band the gate picks, the walk covers every tile exactly once and each slot keeps its
    trip count, so the band cannot change which workgroup computes a tile's k-steps -- the output is
    bit-identical either way."""
    total, _per_expert, step = geom.walk(G)
    seen = []
    for band in (geom.wide // geom.mc, geom.skew // geom.mc):
        tiles = _slot_tiles(geom, G, band)
        assert sorted(t for row in tiles for t in row) == list(range(total))
        assert {len(row) for row in tiles} == {total // step}
        seen.append(sorted(t for row in tiles for t in row))
    assert seen[0] == seen[1]


@pytest.mark.parametrize("geom, G", SERVED, ids=_SERVED_IDS)
def test_the_gate_plan_stays_cheap(geom, G):
    """The prologue the gate costs is bounded by the plan: buckets per band, lanes and packed words.
    A geometry that needed more would make the one-time pick dearer than the walk it is choosing."""
    plan = _plan(geom, G)
    assert plan is not None, (geom.name, G)
    assert plan["fine"] <= 32 and G % plan["fine"] == 0
    for band in plan["bands"]:
        assert band["period"] <= 32 and plan["fine"] % band["period"] == 0
        assert band["slots"] <= LANES and band["bits"] in (1, 2, 4, 8, 16, 32)
        assert len(band["words"][0]) <= 2
        assert all(-(1 << 31) <= w < (1 << 31) for word in band["words"] for w in word)


# MI455X, overwrite path, 1 x card, three rotated rounds, paired medians against the wide band
# (`PR_DESCRIPTION_dsv3_wgrad_final.md` and the adv-2048 follow-up): the DeepSeek-V3 wgrad fc2 cells
# that decided the threshold. "take" and "refuse" are what the measurement says the gate must do;
# "noise" is a cell inside the harness's own spread, where either answer is defensible.
MEASURED = [
    (1024, "even", +0.00, "noise"),
    (2048, "even", -0.04, "noise"),
    (4096, "even", +0.00, "noise"),
    (2048, "lognorm30", +2.25, "take"),
    (1024, "lognorm170", +6.07, "take"),
    (2048, "lognorm170", +6.48, "take"),
    (4096, "lognorm170", +8.05, "take"),
    (1024, "adv", +1.47, "take"),
    (2048, "adv", -1.57, "refuse"),
    (4096, "adv", +0.11, "noise"),
]


@pytest.mark.parametrize("avg_m, mode, delta, want", MEASURED, ids=[f"{m}-{a}" for a, m, _d, _w in MEASURED])
def test_the_gate_decides_the_measured_cells_the_way_they_measured(monkeypatch, avg_m, mode, delta, want):
    """Pins the band the DeepSeek-V3 wgrad fc2 key takes on every cell that was timed, so moving
    ``VK_BAND_GAIN_NUM / VK_BAND_GAIN_DEN`` cannot quietly bring back the 2048-adversarial loss."""
    rows = _routing(mode, 32 * avg_m, 32)
    _wide, _narrow, pays = _gate(_wave(monkeypatch), DSV3, 32, rows)
    took = _rows_test(rows, 32) and pays
    if want != "noise":
        assert took == (want == "take"), (mode, avg_m, delta)
    # The band is never taken on a cell the measurement showed losing.
    assert not (took and delta < -0.5), (mode, avg_m, delta)


def test_the_gate_can_only_refuse_what_the_rows_test_took(monkeypatch):
    """``_vk_band_skewed`` is the rows test *and* the walk model, so the launches that walk the narrow
    band can only be fewer than today's: a call either keeps its schedule or falls back to the wide
    band. That is what makes "no cell is slower than the base" hold without a new measurement, and it
    is checked here on the shipped expression, not on a copy of it."""
    dh = _wave(monkeypatch)
    num, den = _kernel_vk.VK_BAND_GAIN_NUM, _kernel_vk.VK_BAND_GAIN_DEN
    refused, kept = 0, 0
    for geom, g in SERVED:
        for mode in ROUTINGS:
            rows = _routing(mode, g * geom.avg_m, g)
            if rows is None:
                continue
            wide, narrow, _pays = _gate(dh, geom, g, rows)
            w, n = _V(wide), _V(narrow)
            assert dh._vk_band_skewed(_B(False), w, n, num, den).u() is False
            took = dh._vk_band_skewed(_B(_rows_test(rows, g)), w, n, num, den).u()
            assert not took or _rows_test(rows, g)
            refused += _rows_test(rows, g) and not took
            kept += took
    # The one-directional change is live: some cells the rows test took are now refused, and the
    # cells the narrow band was measured to win on are kept.
    assert refused > 0 and kept > 0
