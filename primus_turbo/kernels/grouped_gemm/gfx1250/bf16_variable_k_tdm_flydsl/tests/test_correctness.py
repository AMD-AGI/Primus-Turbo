###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl against its harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl

Needs one gfx1250 GPU, torch and flydsl; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (12, 5):
    pytest.skip("this Cell is written and validated for gfx1250", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.kernels.grouped_gemm._harness import _groups  # noqa: E402
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm_variable_k as harness  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_tdm_flydsl.src import (  # noqa: E402
    config,
    tables,
)
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_tdm_flydsl.src.entry import (  # noqa: E402
    MAX_DIM,
    MAX_G,
    grouped_gemm_variable_k,
    grouped_gemm_variable_k_into,
)

BF16, F32 = torch.bfloat16, torch.float32
SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range, one dimension at a time
    (1, 64, 64, 1),
    (512, 256, 320, 512 * 90),
    (2, 1 << 24, 64, 256),
    (2, 64, (1 << 21) - 1, 256),
    (3, 72, 65, 1 << 24),
    # around the tiles (64 or 256 a side) and the k-tiles (64 or 128 rows)
    (4, 256, 256, 1024),
    (7, 257, 300, 7 * 129),
    (5, 511, 1000, 5 * 127),
    (9, 1000, 3000, 9 * 1600),
    (9, 2048, 192, 9 * 300),
]
WHOLE = [(4, 256, 256, 1024), (7, 1024, 512, 7 * 129), (5, 192, 2048, 5 * 700), (9, 2048, 1024, 9 * 100)]


def _experts(m, n):
    """The fewest experts for which persistent workgroups fit the tiles of an [m, n], from 8 on."""
    g = 8
    while g * (m // 256) * (n // 256) % 256 or g * (m // 256) * (n // 256) < 512:
        g += 1
    return g


def _tuned(table):
    return [
        (_experts(m, n), m, n, _experts(m, n) * row)
        for (m, n), rows in table.items()
        for row in rows
        if row < 4096
    ]


def _id(shape):
    return "x".join(map(str, shape))


def _add(*args):
    grouped_gemm_variable_k_into(*args, accumulate=1)


def _passes(result):
    assert result["status"] == "pass", result


@pytest.mark.parametrize("shape", SHAPES, ids=_id)
def test_matches_the_reference(shape):
    _passes(harness.check(grouped_gemm_variable_k, dict(zip("gmnk", shape))))


@pytest.mark.parametrize("shape", SHAPES[5:8] + _tuned(config.TUNED)[:1], ids=_id)
def test_fp16(shape):
    _passes(harness.check(grouped_gemm_variable_k, dict(zip("gmnk", shape)), precision="fp16"))


@pytest.mark.parametrize("shape", _tuned(config.TUNED), ids=_id)
def test_measured_sets(shape):
    g, m, n, k = shape
    assert config.pick_config(m, n, k // g, g).persist
    _passes(harness.check(grouped_gemm_variable_k, dict(zip("gmnk", shape))))


@pytest.mark.parametrize("out_precision", ["bf16", "fp32"])
@pytest.mark.parametrize("shape", WHOLE + _tuned(config.TUNED_ACCUMULATE), ids=_id)
def test_accumulates(shape, out_precision):
    _passes(harness.check_accumulate(_add, dict(zip("gmnk", shape)), out_precision=out_precision))


@pytest.mark.parametrize("out_precision", ["fp16", "fp32"])
def test_accumulates_fp16(out_precision):
    shape = dict(zip("gmnk", WHOLE[1]))
    _passes(harness.check_accumulate(_add, shape, precision="fp16", out_precision=out_precision))


@pytest.mark.parametrize("shape", WHOLE + [(8, 7168, 2048, 8 * 1024), (8, 4096, 4096, 8 * 1024)], ids=_id)
def test_first_write(shape):
    """``accumulate=2``: the bits of an accumulation into zeros, whatever ``out`` held."""
    a, b, offs, lens = harness.inputs(dict(zip("gmnk", shape)), split="ragged", padded=True)
    want = torch.zeros(shape[:3], dtype=F32, device="cuda")
    grouped_gemm_variable_k_into(a, b, offs, lens, want, accumulate=1)
    out = torch.full_like(want, float("nan"))
    grouped_gemm_variable_k_into(a, b, offs, lens, out, accumulate=2)
    assert torch.equal(out, want)


@pytest.mark.parametrize("g", [1, 2, 33, 224, 256, 257, 512])
def test_table(g):
    lens = torch.tensor(_groups.split("ragged", 300 * g, g, 3), device="cuda")
    offs = torch.nn.functional.pad((lens + 5).cumsum(0), (1, 0))
    device = torch.cuda.current_device()
    got = tables.expert_table(offs, lens, device)
    assert torch.equal(got, torch.stack((offs[:-1], lens), 1).view(-1).int())
    got = tables.expert_table(offs, None, device)
    assert torch.equal(got, torch.stack((offs[:-1], lens + 5), 1).view(-1).int())


def test_nearby_row_counts_take_the_measured_set():
    m, n = 6144, 3584
    at = {row: config.pick_config(m, n, row, 224) for row in (293, 585, 1170)}
    assert at[293] != at[585] == at[1170]
    for avg_k, row in ((74, 293), (400, 293), (420, 585), (4680, 1170)):
        assert config.pick_config(m, n, avg_k, 224) == at[row], avg_k
    for avg_k in (73, 4681):
        assert not config.pick_config(m, n, avg_k, 224).persist, avg_k
    assert not config.pick_config(m, n, 585, 7).persist, "the tiles of 7 experts are no whole rounds"


def _operands(g=3, m=512, n=768, k=900, dtype=BF16):
    precision = {BF16: "bf16", torch.float16: "fp16"}[dtype]
    operands = harness.inputs(dict(g=g, m=m, n=n, k=k), precision=precision)
    return *operands, torch.full((g, m, n), 7.0, dtype=dtype, device="cuda")


def test_without_lengths():
    a, b, offs, lens, want = _operands()
    grouped_gemm_variable_k(a, b, offs, lens, want)
    out = torch.empty_like(want)
    grouped_gemm_variable_k_into(a, b, offs, None, out)
    assert torch.equal(out, want)


def test_no_rows():
    a, b, offs, lens, out = _operands()
    none = (a[:0], b[:0], offs * 0, lens * 0)
    grouped_gemm_variable_k_into(*none, out, accumulate=1)
    assert (out == 7.0).all()
    grouped_gemm_variable_k(*none, out)
    assert (out == 0.0).all()


def test_operands_that_are_not_aligned():
    a, b, offs, lens, want = _operands()
    grouped_gemm_variable_k(a, b, offs, lens, want)
    moved = [torch.cat((x.new_zeros(4), x.reshape(-1)))[4:].view(x.shape) for x in (a, b)]
    assert all(x.data_ptr() % 16 == 8 for x in moved)
    out = torch.empty_like(want)
    grouped_gemm_variable_k(*moved, offs, lens, out)
    assert torch.equal(out, want)


@pytest.mark.parametrize("accumulate", [0, 1])
def test_captured_in_a_graph(accumulate):
    """A captured call reads the lengths of the replay, not those of the capture."""
    a, b, offs, lens, out = _operands()
    want = out.clone()
    grouped_gemm_variable_k_into(a, b, offs, lens, want, accumulate)  # (compiles)
    first = lens.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped_gemm_variable_k_into(a, b, offs, lens, out, accumulate)
    for new in (first, first // 2):
        lens.copy_(new)
        want.fill_(7.0)
        grouped_gemm_variable_k_into(a, b, offs, new, want, accumulate)
        out.fill_(7.0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, want)


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):  # the current GPU stays 0
        _passes(
            harness.check(grouped_gemm_variable_k, dict(g=3, m=300, n=520, k=1280), device=f"cuda:{index}")
        )


def test_refuses_what_is_outside_the_contract():
    a, b, offs, lens, out = good = _operands()
    refused = {
        "an fp32 operand": (a.float(), b, offs, lens, out),
        "a and b of two dtypes": (a.half(), b, offs, lens, out),
        "an fp32 output": (a, b, offs, lens, out.float()),
        "int32 offsets": (a, b, offs.int(), lens, out),
        "int32 lengths": (a, b, offs, lens.int(), out),
        "too few lengths": (a, b, offs, lens[:-1], out),
        "operands of two lengths": (a[1:], b, offs, lens, out),
        "an output of another shape": (a, b, offs, lens, out[1:]),
        "an output that is not contiguous": (a, b, offs, lens, torch.full((3, 768, 512), 7.0).to(out).mT),
        "an output that is not aligned": (
            *(a, b, offs, lens),
            torch.full((out.numel() + 1,), 7.0).to(out)[1:].view(out.shape),
        ),
        "an operand that is not contiguous": (torch.cat((a, a), 1)[:, :512], b, offs, lens, out),
        "fewer than 64 rows of out": (a[:, :40].contiguous(), b, offs, lens, out[:, :40].contiguous()),
        "operands that are not on a GPU": tuple(t.cpu() for t in good),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            grouped_gemm_variable_k(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"
    partial = a[:, :500].contiguous(), b, offs, lens, out[:, :500].contiguous()
    for accumulate, operands in ((1, partial), (2, good), (3, good)):  # (2: only into fp32)
        with pytest.raises(ValueError):
            grouped_gemm_variable_k_into(*operands, accumulate=accumulate)
        assert (operands[-1] == 7.0).all()


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id("grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl")
    for g, m, n, k in (
        (3, 300, 520, 1280),
        (1, 64, 64, 1),
        (1, 63, 64, 9),
        (2, 300, 63, 9),
        (MAX_G + 1, 64, 64, 9),
    ):
        try:
            grouped_gemm_variable_k(*_operands(g, m, n, k))
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        assert taken == harness.supported(cell, harness.request(dict(g=g, m=m, n=n, k=k))), (g, m, n, k)
    assert MAX_DIM == cell.shapes[0]["m"][1] == cell.shapes[0]["k"][1]
    assert not harness.supported(cell, harness.request(dict(g=3, m=300, n=520, k=1280), contiguous=False))
