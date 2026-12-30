###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/fp8_tensorwise_autotune_flydsl against the harness (fp64 reference), in every layout,
precision and form it takes, for every launch configuration the race of a shape may pick.

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/fp8_tensorwise_autotune_flydsl

Needs one gfx950 GPU, torch and flydsl; skipped with the reason otherwise.
"""

import functools

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.common.flydsl.autotune import runtime  # noqa: E402
from primus_turbo.dispatch.gemm.contracts import gemm_fp8_tensorwise as harness  # noqa: E402
from primus_turbo.kernels.gemm.gfx950.fp8_tensorwise_autotune_flydsl.src import (  # noqa: E402
    entry,
    kernel,
)

KERNEL = "gemm/gfx950/fp8_tensorwise_autotune_flydsl"
CELL = kernels.by_id(KERNEL)
run = entry.run
LAYOUTS = ("NT", "NN", "TN")
FORMS = [{"write": w, "out": o} for w in ("overwrite", "add") for o in ("bf16", "fp16")]
HI, BIG = 65536, 16384  # the top of m, n and k; a large size of every corner
# The smallest m, n and k of each layout: the rows of a and b hold a multiple of 4 elements (k in NT, k and n in
# NN, m and n in TN) and k is at least 129.
LO = {"NT": (1, 1, 132), "NN": (1, 4, 132), "TN": (4, 4, 129)}


def _name(shape):
    return "x".join(map(str, shape))


def _entry(layout):
    return functools.partial(run, layout=layout)


def _check(layout, shape, **kwargs):
    m, n, k = shape
    result = harness.check(_entry(layout), {"m": m, "n": n, "k": k}, layout, **kwargs)
    assert result["status"] == "pass", result
    return result


def _shapes(layout):
    lm, ln, lk = LO[layout]
    return [
        # every corner of the range up to BIG, and each dimension at the top
        *[(m, n, k) for m in (lm, BIG) for n in (ln, BIG) for k in (lk, BIG)],
        (HI, 48, lk),
        (48, HI, lk),
        (48, 48, HI),
        # 2^32 elements in an operand: m * k or n * k
        (HI, 48, HI),
        (48, HI, HI),
        # around the 256 x 256 tile and the K block of 128, its tail included
        (256, 256, 256),
        (252, 260, 132),
        (260, 252, 260),
        (1000, 776, 520),
        (512, 1024, 4100),
        # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
        (2048, 4096, 4096),
        (2048, 14336, 4096),
        (2048, 4096, 14336),
        (4096, 4096, 4096),
    ]


CASES = [(layout, shape) for layout in LAYOUTS for shape in _shapes(layout)]
# shapes of NT and NN that no other layout takes: m, and in NT n too, of any size
ODD = [
    ("NT", (1, 1, 132)),
    ("NT", (3, 5, 132)),
    ("NT", (255, 257, 4100)),
    ("NN", (3, 4, 132)),
    ("NN", (255, 260, 4100)),
    ("TN", (260, 260, 129)),  # k of no multiple of 4 in TN
    ("TN", (4, 4, 4097)),
]


@pytest.mark.parametrize("layout, shape", CASES + ODD, ids=lambda x: x if isinstance(x, str) else _name(x))
def test_matches_the_reference(layout, shape):
    _check(layout, shape)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_an_output_of_2_to_the_32_elements(layout):
    """m = n = 65536, out of 8 GiB: compared with the fp64 reference a block of rows at a time."""
    m = n = HI
    k = LO[layout][2]
    a, sa, b, sb = harness.inputs({"m": m, "n": n, "k": k}, layout, seed=9)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=a.device)
    run(a, sa, b, sb, out, layout=layout)
    torch.cuda.synchronize()
    a_mk = (a.t() if layout[0] == "T" else a).double() * sa.double()
    b_kn = (b.t() if layout[1] == "T" else b).double() * sb.double()
    for r in range(0, m, 8192):
        ref = a_mk[r : r + 8192] @ b_kn
        checks, metrics = harness.compare(out[r : r + 8192], ref)
        assert all(checks.values()), (r, checks, metrics)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", harness.PRECISIONS[1:])
@pytest.mark.parametrize("shape", [(256, 512, 1024), (1000, 776, 520), (252, 260, 4100)], ids=_name)
def test_precisions(shape, precision, layout):
    """E5M2 operands, and one of each format."""
    _check(layout, shape, precision=precision)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("form", FORMS, ids=lambda f: f"{f['write']}-{f['out']}")
@pytest.mark.parametrize(
    "shape", [(300, 520, 200), (1000, 776, 520), (512, 512, 4096), (4096, 4096, 4096)], ids=_name
)
def test_forms(shape, form, layout):
    """Every form the Cell takes: out overwritten or added to, in bfloat16 or float16."""
    _check(layout, shape, form=form)


def _ranked(layout):
    """The function of kernel.py that lists the candidates of a layout, and how to call it for a shape."""
    if layout == "TN4":
        return "_tn_wave4_candidates", lambda m, n, k: (
            m,
            n,
            k,
            kernel._tn4_plan(m, n, k, kernel._dense_num_cus())[0],
            0,
            0,
            False,
        )
    name = {"NT": "_nt_candidates", "NN": "_nn_candidates", "TN": "_tn_candidates"}[layout]
    args = {
        "NT": lambda m, n, k: (m, n, k, 0, 0, False, False),
        "NN": lambda m, n, k: (m, n, k, 0, 0, False, False, False),
        "TN": lambda m, n, k: (k, 0, 0, False, False),
    }[layout]
    return name, args


# per list of candidates: shapes where the whole loop joins the race (long k), and where it does not; TN4 is the
# whole-loop TN, its macro tiles raced on shapes the 256 x 256 tile fills whole CU passes with, and on shapes whose
# last pass it splits in K
RACED = {
    "NT": [(1000, 776, 4096), (512, 1024, 520)],
    "NN": [(1000, 776, 4096), (512, 1024, 520)],
    "TN": [(1000, 776, 4096), (512, 1024, 520)],
    "TN4": [(4096, 4096, 4096), (4096, 1024, 4096), (512, 512, 4096)],
}


@pytest.mark.parametrize("which", list(RACED))
def test_every_candidate_of_the_race(which, monkeypatch):
    """What the race of a shape may pick: each candidate alone, which the untuned path then takes."""
    name, args = _ranked(which)
    layout = which[:2]
    original = getattr(kernel, name)
    try:
        for m, n, k in RACED[which]:
            count = len(original(*args(m, n, k)))
            assert count >= 1, (which, m, n, k)
            for i in range(count):
                # an accumulating call may race fewer whole-loop tiles: its last candidate stands in for the rest
                monkeypatch.setattr(
                    kernel, name, lambda *a, i=i: [original(*a)[min(i, len(original(*a)) - 1)]]
                )
                runtime.clear()
                for form in ({}, {"write": "add"}):
                    if which == "TN4" and form:
                        continue  # an accumulating TN runs the 8-wave kernel
                    _check(layout, (m, n, k), form=form or None)
    finally:
        monkeypatch.setattr(kernel, name, original)
        runtime.clear()  # or later tests run this configuration


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_race_with_auto_tune_on(layout):
    runtime.force(True)
    try:
        for shape in ((1000, 776, 4096), (512, 512, 4096), (4096, 4096, 4096)):
            for form in (None, {"write": "add"}, {"out": "fp16"}):
                _check(layout, shape, form=form)
    finally:
        runtime.force(None)
        runtime.clear()


@pytest.mark.parametrize("out", ("bf16", "fp16"))
def test_the_split_k_of_the_whole_loop_tn_adds_in_fp32(out):
    """The whole-loop TN splits the K of its last pass in two at most, and the two slices add up in fp32: main also
    splits in three and four through 16-bit partial sums, and hands over in bf16 for a bf16 out, which misses the
    bounds of the contract on these shapes (2048 x 4096 x 4096 among them)."""
    ncu = kernel._dense_num_cus()
    assert kernel._tn4_hand_ty(out == "fp16") is kernel.fx.Float32
    for m, n, k in ((512, 512, 4096), (1024, 1024, 8192), (4096, 1024, 4096), (2048, 4096, 4096)):
        splits = [kernel._tn4_geom_split(m, n, k, ncu, g) for g in kernel._tn4_plan(m, n, k, ncu)[0]]
        assert any(splits), (m, n, k)
        assert all(s is None or s[2] == 2 for s in splits), (m, n, k, splits)
        _check("TN", (m, n, k), form={"out": out})


def test_repeats_bit_for_bit():
    for layout in LAYOUTS:
        a, sa, b, sb = harness.inputs({"m": 2048, "n": 4096, "k": 4096}, layout, seed=2)
        outs = [torch.empty((2048, 4096), dtype=torch.bfloat16, device="cuda") for _ in range(3)]
        for out in outs:
            run(a, sa, b, sb, out, layout=layout)
        for out in outs[1:]:
            assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16)), layout


def test_a_call_captured_into_a_cuda_graph():
    """Each layout, its pick made on an eager call first, then replayed: the TN scratch is kept per shape."""
    for layout, shape in (("NT", (512, 1024, 4096)), ("NN", (512, 1024, 4096)), ("TN", (4096, 4096, 4096))):
        m, n, k = shape
        operands = harness.inputs({"m": m, "n": n, "k": k}, layout, seed=4)
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        run(*operands, out, layout=layout)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(*operands, out, layout=layout)
        ref = harness.reference(*operands, layout)
        for _ in range(2):
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            checks, metrics = harness.compare(out, ref)
            assert all(checks.values()), (layout, metrics)


def _operands(m=64, n=48, k=256, layout="NT", device="cuda"):
    a, sa, b, sb = harness.inputs({"m": m, "n": n, "k": k}, layout)
    a, sa, b, sb = (t.to(device) for t in (a, sa, b, sb))
    return a, sa, b, sb, torch.full((m, n), 7.0, dtype=torch.bfloat16, device=device)


def test_refuses_what_is_outside_the_contract():
    a, sa, b, sb, out = _operands()
    wide = torch.zeros((64, 512), dtype=a.dtype, device=a.device)
    refused = {
        "an operand that is not FP8": (a.to(torch.bfloat16), sa, b, sb, out),
        "an fp32 output": (a, sa, b, sb, out.float()),
        "a scale that is not float32": (a, sa.double(), b, sb, out),
        "a scale of another shape": (a, torch.cat([sa, sa]), b, sb, out),
        "a scale that is not a tensor": (a, 1.0, b, sb, out),
        "a scale on another device": (a, sa.cpu(), b, sb, out),
        "k that does not agree": (a, sa, b[:, :-4].contiguous(), sb, out),
        "an output of another shape": (a, sa, b, sb, out[:, :-1].contiguous()),
        "a 1-D operand": (a[0], sa, b, sb, out),
        "a 3-D operand": (a[None], sa, b, sb, out),
        "an operand that is not contiguous": (wide[:, ::2], sa, b, sb, out),
        "an expanded operand": (a[:1].expand_as(a), sa, b, sb, out),
        "an output that is not contiguous": (
            a,
            sa,
            b,
            sb,
            torch.full((48, 64), 7.0, dtype=torch.bfloat16, device="cuda").t(),
        ),
        "operands that are not on a GPU": _operands(device="cpu"),
        "an output on another device": (a, sa, b, sb, out.cpu()),
        "k below 129": _operands(k=128)[:5],
        "k above the range": None,
        "k of no multiple of 4 in NT": _operands(k=258),
        "m above the range": None,
    }
    big = {"k above the range": (64, 48, HI + 4), "m above the range": (HI + 1, 48, 256)}
    for what, (m, n, k) in big.items():
        e4 = torch.float8_e4m3fn
        refused[what] = (
            torch.empty((m, k), dtype=e4, device="cuda"),
            sa,
            torch.empty((n, k), dtype=e4, device="cuda"),
            sb,
            torch.full((m, n), 7.0, dtype=torch.bfloat16, device="cuda"),
        )
    for what, operands in refused.items():
        for write in ("overwrite", "add"):
            with pytest.raises(ValueError):
                run(*operands, layout="NT", write=write)
                pytest.fail(f"accepted {what} ({write})")
            torch.cuda.synchronize()
            assert (operands[4].float() == 7.0).all(), f"wrote to the output of {what} ({write})"
    for what, form in {
        "TT": {"layout": "TT"},
        "another layout": {"layout": "TX"},
        "flags that do not fit the shapes": {"layout": "TN"},
        "another write": {"layout": "NT", "write": "accumulate"},
    }.items():
        with pytest.raises(ValueError):
            run(a, sa, b, sb, out, **form)
            pytest.fail(f"accepted {what}")
    torch.cuda.synchronize()
    assert (out == 7.0).all()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "shape",
    [(64, 48, 256), (64, 48, 258), (64, 50, 256), (66, 48, 256), (1, 1, 132), (63, 49, 129), (64, 48, 128)],
    ids=_name,
)
def test_supports_agrees_with_the_entry(shape, layout):
    """The rows of a and b: a multiple of 4 elements, which supports and the entry both hold to; and k of 129."""
    m, n, k = shape
    request = kernels.request(CELL, {"m": m, "n": n, "k": k}, layout)
    a, sa, b, sb = harness.inputs({"m": m, "n": n, "k": k}, layout)
    out = torch.full((m, n), 7.0, dtype=torch.bfloat16, device="cuda")
    try:
        run(a, sa, b, sb, out, layout=layout)
        taken = True
    except ValueError:
        taken = False
    torch.cuda.synchronize()
    assert taken == kernels.accepts(CELL, request), (layout, shape, taken)
    if not taken:
        assert (out == 7.0).all()
    assert not kernels.accepts(
        CELL, kernels.request(CELL, {"m": 64, "n": 48, "k": 256}, layout, contiguous=False)
    )
