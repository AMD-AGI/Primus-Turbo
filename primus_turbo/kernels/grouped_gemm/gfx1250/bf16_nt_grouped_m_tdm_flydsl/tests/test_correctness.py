###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl against its harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl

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
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm as harness  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nt_grouped_m_tdm_flydsl.src import (  # noqa: E402
    config,
    tables,
)
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nt_grouped_m_tdm_flydsl.src.entry import (  # noqa: E402
    MAX_DIM,
    MAX_G,
    grouped_gemm_nt,
)

LAYOUT = "NT"
SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range, one dimension at a time
    (1, 1, 1, 64),
    (8192, 40000, 40, 128),
    (3, 1 << 24, 8, 64),
    (3, 300, (1 << 22) - 1, 64),
    (2, 5, 8, 1 << 24),
    # around the tiles (64, 128 or 256 rows, 128 to 512 columns) and the k-tiles (64 or 128, steps of 32)
    (4, 255, 256, 1024),
    (7, 7 * 129, 1001, 96),
    (9, 9 * 255, 2049, 352),
    (9, 9 * 257, 520, 2080),
    (12, 12 * 1600, 1152, 2880),
    (40, 40 * 128, 7168, 2048),
    (40, 40 * 128, 4096, 1024),
]
_TABLES = [*config.TUNED.items(), *((shape, (1024, 2048, 4096)) for shape in ((4096, 7168), (7168, 2048)))]
# every measured set, at its own row count, with the experts it needs to be taken
TUNED = [(9, 9 * row, n, k) for (n, k), rows in _TABLES for row in rows]


def _id(shape):
    return "x".join(map(str, shape))


@pytest.mark.parametrize("shape", SHAPES, ids=_id)
def test_matches_the_reference(shape):
    result = harness.check(grouped_gemm_nt, dict(zip("gmnk", shape)), LAYOUT)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("shape", SHAPES[5:10] + TUNED[:2], ids=_id)
def test_fp16(shape):
    result = harness.check(grouped_gemm_nt, dict(zip("gmnk", shape)), LAYOUT, "fp16")
    assert result["status"] == "pass", result


@pytest.mark.parametrize("shape", TUNED, ids=_id)
def test_measured_sets(shape):
    g, m, n, k = shape
    cfg = config.pick_config(n, k, m // g, g)
    assert cfg != config.Config(*cfg[:5]), "the plain pipeline"
    result = harness.check(grouped_gemm_nt, dict(zip("gmnk", shape)), LAYOUT)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("m", [2897, 4096])
def test_one_expert_of_deepseek(m):
    """The code this Cell was moved from wrote 16 rows of every 128 wrong here: see ``pick_config``."""
    result = harness.check(grouped_gemm_nt, dict(g=1, m=m, n=7168, k=2048), LAYOUT)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("g", [40, 224])
def test_many_experts(g):
    """Above 32 experts the m-tiles are looked up in another way."""
    for n, k in ((6144, 6144), (4096, 7168), (3584, 3072)):
        result = harness.check(grouped_gemm_nt, dict(g=g, m=g * 300, n=n, k=k), LAYOUT)
        assert result["status"] == "pass", result


def _table(offs, tile_m, records):
    """``tables.m_tile_table`` in PyTorch."""
    g = offs.numel() - 1
    lens = offs[1:] - offs[:-1]
    tiles = -(-lens // tile_m)
    incl = tiles.cumsum(0)
    want = torch.cat((incl, offs))
    if records:
        t = torch.arange(records, device=offs.device)
        e = torch.searchsorted(incl, t, right=True).clamp(max=g - 1)
        first = incl[e] - tiles[e]
        rows = (lens[e] - (t - first) * tile_m).clamp(0, tile_m)
        row = torch.where(rows > 0, offs[e] + (t - first) * tile_m, 0)
        zero = torch.zeros_like(t)
        want = torch.nn.functional.pad(want, (0, -want.numel() % 8))
        want = torch.cat((want, torch.stack((e, row, rows, first, incl[e], zero, zero, zero), 1).view(-1)))
    return want.int()


@pytest.mark.parametrize("g", [1, 2, 7, 32, 33, 128, 224, 255, 256, 257, 512, 8192])
def test_table(g):
    for split in _groups.SPLITS:
        lens = _groups.split(split, 300 * g + 17, g, 3)
        offs = _groups.offsets(lens, "cuda")
        for tile_m in (64, 128, 256):
            count = config.m_tile_count(sum(lens), tile_m, g, 4)
            for records in (0, count):
                got = tables.m_tile_table(offs, tile_m, records, torch.cuda.current_device())
                assert torch.equal(got, _table(offs, tile_m, records)), (split, tile_m, records)


def test_tile_count():
    """The count holds any split, and few counts serve many row totals: each one is a compilation."""
    last = 0
    for m in range(1, 70000, 7):
        exact = -(-m // 256) + 32
        count = config.m_tile_count(m, 256, 32, 4)
        assert exact <= count <= exact * 1.125 + 4 and count % 4 == 0 and count >= last
        last = count
    assert len({config.m_tile_count(m, 256, 32, 4) for m in range(16384, 32768)}) <= 9


def test_nearby_row_counts_take_the_measured_set():
    n, k = 6144, 6144
    at = {row: config.pick_config(n, k, row, 32) for row in (512, 1024, 2048)}
    assert len(set(at.values())) == 3
    for avg_m, row in ((257, 512), (724, 512), (725, 1024), (1448, 1024), (1449, 2048), (8192, 2048)):
        assert config.pick_config(n, k, avg_m, 32) == at[row], avg_m
    for avg_m in (100, 8193):
        assert not config.pick_config(n, k, avg_m, 32).persist, avg_m


def _operands(g=3, m=900, n=520, k=1280, dtype=torch.bfloat16, device="cuda"):
    shape = dict(g=g, m=m, n=n, k=k)
    a, b, offs = harness.inputs(
        shape, LAYOUT, {torch.bfloat16: "bf16", torch.float16: "fp16"}[dtype], device=device
    )
    return a, b, offs, torch.full((m, n), 7.0, dtype=dtype, device=a.device)


def test_operands_that_are_not_aligned():
    a, b, offs, want = _operands()
    grouped_gemm_nt(a, b, offs, want)
    moved = [torch.cat((x.new_zeros(4), x.reshape(-1)))[4:].view(x.shape) for x in (a, b)]
    assert all(x.data_ptr() % 16 == 8 for x in moved)
    out = torch.empty_like(want)
    grouped_gemm_nt(*moved, offs, out)
    assert torch.equal(out, want)


def test_captured_in_a_graph():
    """A captured call reads the lengths of the replay, not those of the capture."""
    a, b, offs, out = _operands()
    want = torch.empty_like(out)
    grouped_gemm_nt(a, b, offs, want)
    first = offs.clone()
    other = _groups.offsets(_groups.split("balanced", 900, 3, 0), "cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped_gemm_nt(a, b, offs, out)
    for new in (first, other):
        offs.copy_(new)
        grouped_gemm_nt(a, b, new, want)
        out.fill_(7.0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, want)


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):  # the current GPU stays 0
        result = harness.check(
            grouped_gemm_nt, dict(g=3, m=900, n=520, k=1280), LAYOUT, device=f"cuda:{index}"
        )
        assert result["status"] == "pass", result


def test_refuses_what_is_outside_the_contract():
    a, b, offs, out = good = _operands()
    refused = {
        "an fp32 operand": (a.float(), b, offs, out),
        "a and b of two dtypes": (a.half(), b, offs, out),
        "an fp32 output": (a, b, offs, out.float()),
        "int32 offsets": (a, b, offs.int(), out),
        "too few offsets": (a, b, offs[:-1], out),
        "an output of another shape": (a, b, offs, out[1:]),
        "an output that is not contiguous": (a, b, offs, torch.full((520, 900), 7.0).to(out).mT),
        "an output that is not aligned": (
            *(a, b, offs),
            torch.full((out.numel() + 1,), 7.0).to(out)[1:].view(out.shape),
        ),
        "an operand that is not contiguous": (torch.cat((a, a), 1)[:, :1280], b, offs, out),
        "k that is not a multiple of 32": (a[:, :1272].contiguous(), b[..., :1272].contiguous(), offs, out),
        "k shorter than the pipeline": (a[:, :32].contiguous(), b[..., :32].contiguous(), offs, out),
        "no rows": (a[:0], b, offs * 0, out[:0]),
        "operands that are not on a GPU": tuple(t.cpu() for t in good),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            grouped_gemm_nt(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id("grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl")
    for g, m, n, k in (
        (3, 900, 520, 1280),
        (1, 1, 128, 64),
        (1, 1, 128, 32),
        (3, 900, 520, 100),
        (3, 900, 516, 1280),
        (3, 900, 64, 1280),
        (9, 9 * 300, 256, 96),
        (MAX_G + 1, 1000, 128, 64),
        (1, 3, 1 << 22, 64),
    ):
        try:
            grouped_gemm_nt(*_operands(g, m, n, k))
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        assert taken == kernels.accepts(cell, kernels.request(cell, dict(g=g, m=m, n=n, k=k), LAYOUT)), (
            g,
            m,
            n,
            k,
        )
    assert MAX_DIM == cell.shapes[0]["m"][1] == cell.shapes[0]["k"][1]
    request = kernels.request(cell, dict(g=3, m=900, n=520, k=1280), LAYOUT, contiguous=False)
    assert not kernels.accepts(cell, request)
