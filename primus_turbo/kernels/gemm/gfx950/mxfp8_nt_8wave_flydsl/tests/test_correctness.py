###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/mxfp8_nt_8wave_flydsl against the harness (fp64 reference), in every precision and
form it takes, for every launch configuration the race of a shape may pick.

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/mxfp8_nt_8wave_flydsl

Needs one gfx950 GPU, torch and flydsl; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.common.flydsl.autotune import runtime  # noqa: E402
from primus_turbo.dispatch.gemm.contracts import gemm_mxfp8 as harness  # noqa: E402
from primus_turbo.kernels.gemm.gfx950.mxfp8_nt_8wave_flydsl.src import entry, kernel  # noqa: E402

KERNEL = "gemm/gfx950/mxfp8_nt_8wave_flydsl"
CELL = kernels.by_id(KERNEL)
run = entry.run
HI, BIG, KLO = 65536, 16384, 256  # the top of m, n and k; a large size of every corner; the smallest k
E4M3, E8M0 = torch.float8_e4m3fn, torch.float8_e8m0fnu


def _name(shape):
    return "x".join(map(str, shape))


def _check(shape, **kwargs):
    m, n, k = shape
    result = harness.check(run, {"m": m, "n": n, "k": k}, **kwargs)
    assert result["status"] == "pass", result
    return result


SHAPES = [
    # every corner of the range up to BIG, and each dimension at the top
    *[(m, n, k) for m in (1, BIG) for n in (1, BIG) for k in (KLO, BIG)],
    (HI, 48, KLO),
    (48, HI, KLO),
    (48, 48, HI),
    # 2^32 elements in an operand: m * k or n * k
    (HI, 48, HI),
    (48, HI, HI),
    # around the 256 x 256 tile, the 64-row slabs of the scale preshuffle and the 4 K blocks a scale word packs
    (256, 256, 256),
    (255, 257, 384),
    (257, 255, 640),
    (33, 65, 1152),
    (1000, 784, 1152),
    (1000, 3000, 512),
    (512, 1024, 4224),
    # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


@pytest.mark.parametrize("shape", SHAPES, ids=_name)
def test_matches_the_reference(shape):
    _check(shape)


def test_an_output_of_2_to_the_32_elements():
    """m = n = 65536, out of 8 GiB: compared with the fp64 reference a block of rows at a time."""
    m = n = HI
    a, a_scale, b, b_scale = harness.inputs({"m": m, "n": n, "k": KLO}, seed=9)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=a.device)
    run(a, a_scale, b, b_scale, out)
    torch.cuda.synchronize()
    a64, b64 = harness.dequantize(a, a_scale), harness.dequantize(b, b_scale)
    for r in range(0, m, 8192):
        checks, metrics = harness.compare(out[r : r + 8192], a64[r : r + 8192] @ b64.T)
        assert all(checks.values()), (r, checks, metrics)


@pytest.mark.parametrize("out", ("bf16", "fp16"))
@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("shape", [(256, 512, 1024), (1000, 784, 1152), (2048, 4096, 4096)], ids=_name)
def test_every_format_and_output(shape, precision, out):
    _check(shape, precision=precision, form={"out": out})


@pytest.mark.parametrize("out", ("bf16", "fp16"))
@pytest.mark.parametrize("shape", [(256, 512, 1024), (1000, 784, 1152), (4096, 6144, 4096)], ids=_name)
def test_adds_into_out(shape, out):
    _check(shape, form={"write": "add", "out": out})


def _configs(m, n, k):
    """Every configuration the race of a shape may reach: (BLOCK_M, GROUP_M, num_xcd, group_n, k_split, C store),
    k_split 1 (the Cell races no split of K, see test_the_race_offers_no_split_of_k)."""
    return [
        tile + (gn, 1, aux)
        for tile in kernel._MXFP8_NT_CANDIDATES
        for gn in [0] + kernel._mx_nt_gn_cands(n)
        for aux in (0, kernel._MX_CSTORE_NT)
    ]


# (4096, 6144, 4096): 384 tiles, where main's race may split the tail round's K two ways; the rest: edges in m and
# n, wide n
RACED = [(4096, 6144, 4096), (1000, 3000, 1152), (512, 4352, 512)]


def test_the_race_offers_no_split_of_k(monkeypatch):
    """main's race may split K in the tail round, whose bf16 partial sums miss the bounds of the contract (the
    configuration (256, 4, 8, 0, 2, 0) on this shape does): the Cell's search has no such stage."""
    seen = []
    search = kernel._mx_search
    monkeypatch.setattr(kernel, "_mx_search", lambda *a: seen.append(a[-1]) or search(*a))
    runtime.force(True)
    runtime.clear()
    try:
        _check((4096, 6144, 4096))
    finally:
        runtime.force(None)
        runtime.clear()
    assert kernel._mx_ksplit(4096, 6144, 4096, torch.bfloat16, False)[0] == 2
    assert seen == [1]


@pytest.mark.parametrize("shape", RACED, ids=_name)
def test_every_configuration(shape, monkeypatch):
    """What the race may pick: each configuration as the untuned one, bf16 and fp16, overwritten and added to."""
    configs = _configs(*shape)
    try:
        for cfg in configs:
            monkeypatch.setattr(kernel, "_MXFP8_BASE", cfg)
            runtime.clear()
            for form in (None, {"out": "fp16"}, {"write": "add"}):
                result = harness.check(run, dict(zip("mnk", shape)), form=form)
                assert result["status"] == "pass", (cfg, form, result)
    finally:
        monkeypatch.undo()
        runtime.clear()  # or later tests run this configuration


def test_the_race_with_auto_tune_on():
    runtime.force(True)
    try:
        for shape in RACED + [(2048, 4096, 4096)]:
            for form in (None, {"write": "add"}, {"out": "fp16"}):
                _check(shape, form=form)
    finally:
        runtime.force(None)
        runtime.clear()


def test_repeats_bit_for_bit():
    operands = harness.inputs({"m": 2048, "n": 4096, "k": 4096}, seed=2)
    outs = [torch.empty((2048, 4096), dtype=torch.bfloat16, device="cuda") for _ in range(3)]
    for out in outs:
        run(*operands, out)
    for out in outs[1:]:
        assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16))


def test_a_call_captured_into_a_cuda_graph_keeps_its_workspace():
    """The scale workspace of a captured call is the graph's: larger calls made between replays do not take it."""
    small = harness.inputs({"m": 256, "n": 256, "k": 512}, seed=1)
    large = harness.inputs({"m": 4096, "n": 4096, "k": 4096}, seed=2)
    out = torch.empty((256, 256), dtype=torch.bfloat16, device="cuda")
    large_out = torch.empty((4096, 4096), dtype=torch.bfloat16, device="cuda")
    run(*small, out)  # its pick made before the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(*small, out)
    reference = harness.reference(*small)
    for _ in range(3):
        out.zero_()
        run(*large, large_out)
        graph.replay()
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, reference)
        assert all(checks.values()), metrics


def _operands(m=256, n=48, k=512, device="cuda"):
    a, a_scale, b, b_scale = harness.inputs({"m": m, "n": n, "k": k})
    out = torch.full((m, n), 7.0, dtype=torch.bfloat16, device=a.device)
    return tuple(t.to(device) for t in (a, a_scale, b, b_scale, out))


def test_refuses_what_is_outside_the_contract():
    a, a_scale, b, b_scale, out = _operands()
    wide = torch.zeros((256, 1024), dtype=a.dtype, device=a.device)
    shifted = torch.zeros(a_scale.numel() + 1, dtype=torch.uint8, device=a.device)
    shifted[1:] = a_scale.view(torch.uint8).reshape(-1)
    refused = {
        "k that is not a multiple of 128": _operands(k=KLO + 32),
        "k below 256": _operands(k=128),
        "an operand that is not contiguous": (wide[:, ::2], a_scale, b, b_scale, out),
        "a bf16 operand": (a.to(torch.bfloat16), a_scale, b, b_scale, out),
        "an fp32 output": (a, a_scale, b, b_scale, out.to(torch.float32)),
        "a scale of bytes": (a, a_scale.view(torch.uint8), b, b_scale, out),
        "a scale of another shape": (a, a_scale[:, :-4].contiguous(), b, b_scale, out),
        "a scale not aligned to 4 bytes": (a, shifted[1:].view(E8M0).view(a_scale.shape), b, b_scale, out),
        "a scale that is not contiguous": (a, a_scale.t().contiguous().t(), b, b_scale, out),
        "an output of another shape": (a, a_scale, b, b_scale, out[:, :-2].contiguous()),
        "an output that is not contiguous": (
            a,
            a_scale,
            b,
            b_scale,
            torch.full((48, 256), 7.0, dtype=torch.bfloat16, device="cuda").t(),
        ),
        "operands that are not on a GPU": _operands(device="cpu"),
        "a 3-D operand": (a[None], a_scale, b, b_scale, out),
    }
    for what, (m, n, k) in {
        "k above the range": (64, 48, HI + 128),
        "m above the range": (HI + 1, 48, 256),
    }.items():
        refused[what] = (
            torch.empty((m, k), dtype=E4M3, device="cuda"),
            torch.empty((m, k // 32), dtype=E8M0, device="cuda"),
            torch.empty((n, k), dtype=E4M3, device="cuda"),
            torch.empty((n, k // 32), dtype=E8M0, device="cuda"),
            torch.full((m, n), 7.0, dtype=torch.bfloat16, device="cuda"),
        )
    for what, operands in refused.items():
        for write in ("overwrite", "add"):
            with pytest.raises(ValueError):
                run(*operands, write=write)
                pytest.fail(f"accepted {what} ({write})")
            torch.cuda.synchronize()
            if operands[4].dtype == torch.bfloat16:
                assert (operands[4].float() == 7.0).all(), f"wrote to the output of {what} ({write})"
    with pytest.raises(ValueError):
        run(a, a_scale, b, b_scale, out, write="accumulate")
    torch.cuda.synchronize()
    assert (out == 7.0).all()


def test_supports_agrees_with_the_entry():
    for m, n, k in (
        (256, 48, 512),
        (1, 1, 256),
        (255, 257, 384),
        (256, 48, 288),
        (256, 48, 128),
        (256, 48, 640),
    ):
        request = kernels.request(CELL, {"m": m, "n": n, "k": k})
        try:
            run(*_operands(m, n, k))
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        assert taken == kernels.accepts(CELL, request), (m, n, k, taken)
    assert not kernels.accepts(CELL, kernels.request(CELL, {"m": 256, "n": 48, "k": 512}, contiguous=False))
