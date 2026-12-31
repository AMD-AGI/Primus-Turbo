###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl against its harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl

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
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.config import (
    MXGemmConfig as C,
)  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.config import (
    pick_config,  # noqa: E402
)
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.entry import (  # noqa: E402
    MAX_DIM,
    MAX_G,
    MAX_N,
    launch,
    run,
)
from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups  # noqa: E402
from primus_turbo.pytorch.ops.grouped_gemm.contracts import grouped_gemm_mxfp8 as harness  # noqa: E402

BF16, F32 = torch.bfloat16, torch.float32
BLOCK16 = {"operand_format": "block16"}
SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range, one dimension at a time
    (1, 1, 32, 128),
    (MAX_G, 5000, 32, 128),
    (3, MAX_DIM - 200, 32, 128),
    (2, 300, MAX_N, 128),
    (2, 5, 32, MAX_DIM),
    # around the tiles (256 or 320 rows, 256 or 384 columns) and the 128-wide K steps, which run in pairs or threes
    (4, 1024, 256, 256),
    (4, 1021, 288, 384),
    (7, 4 * 257, 384, 640),
    (5, 1601, 800, 768),
    (9, 3000, 1056, 1152),
    (64, 700, 512, 512),
    # shapes consumers use: 224 experts of a DeepSeek-V3 class model, 32 experts of 6144 x 6144 and 6144 x 3072
    # (each with a measured configuration of its own), both directions
    (224, 224 * 293, 3584, 6144),
    (224, 224 * 585, 6144, 3584),
    (224, 224 * 585, 3072, 3584),
    (32, 32 * 512, 6144, 6144),
    (32, 32 * 1024, 3072, 6144),
    (32, 32 * 2048, 6144, 3072),
]
# the configurations that differ in how the output is staged and stored
CONFIGS = {
    "pairs": C(256, 256, 2, 2, 2, 2),
    "persistent": C(256, 256, 2, 2, 2, 2, persist=True),
    "deep": C(256, 256, 4, 1, 2, 4),
    "narrow": C(128, 128, 4, 2, 2, 2),
}


def _run(*operands):
    run(*operands, **BLOCK16)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    result = harness.check(run, dict(zip("gmnk", shape)), form=BLOCK16)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("dtype", [BF16, F32])
@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize(
    "shape", [(6, 3000, 1536, 1152), (6, 3000, 1440, 1024)], ids=["whole_n", "partial_n"]
)
def test_launch(shape, config, dtype):
    """``launch`` under ``run``: bf16 and fp32 outputs with a row stride above n and rows past the last group; twice,
    since a second call of one signature takes a shorter path."""
    g, m, n, k = shape
    operands = harness.inputs(dict(zip("gmnk", shape)), split="ragged", seed=5)
    refs, bounds = harness.reference(*operands), operands[-1].tolist()
    blocked = harness.stored(operands, "block16")
    for _ in range(2):
        buffer = torch.full((m + 40, n + 24), float("nan"), dtype=dtype, device="cuda")
        out = buffer[1:-1, 8 : 8 + n]
        launch(*blocked, out, CONFIGS[config])
        torch.cuda.synchronize()
        pairs = [(out[lo:hi], r) for lo, hi, r in zip(bounds, bounds[1:], refs)]
        # (an fp32 out: the scaled dot products of the hardware round, see the contract)
        checks, metrics = _groups.compare(pairs, _groups.TOLERANCE["bf16" if dtype == BF16 else "fp16"])
        assert all(checks.values()), (checks, metrics)
        out[:m].fill_(float("nan"))
        assert torch.isnan(buffer).all(), "a store outside the rows of the groups"


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):
        with torch.cuda.device(index):
            result = harness.check(run, dict(g=3, m=900, n=544, k=256), form=BLOCK16, device=f"cuda:{index}")
        assert result["status"] == "pass", result


def _operands(g=3, m=600, n=64, k=512):
    operands = harness.stored(harness.inputs(dict(g=g, m=m, n=n, k=k)), "block16")
    return *operands, torch.full((m, n), 7.0, dtype=BF16, device=operands[0].device)


def _reversed(offs):
    """The offsets of the same lengths, last group first."""
    return torch.cat((offs[:1], offs.diff().flip(0).cumsum(0)))


@pytest.mark.parametrize("shape", [(3, 600, 64, 512), (32, 32 * 512, 6144, 6144)])
def test_captured_in_a_graph(shape):
    """A captured call reads the lengths of the replay, not those of the capture. The second shape is persistent."""
    *operands, offs, offs_out, out = _operands(*shape)
    want = torch.empty_like(out)
    _run(*operands, offs, offs_out, want)
    splits = [(offs.clone(), offs_out.clone()), (_reversed(offs), _reversed(offs_out))]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(*operands, offs, offs_out, out)
    for new, new_out in splits:
        offs.copy_(new)
        offs_out.copy_(new_out)
        _run(*operands, new, new_out, want)
        out.fill_(7.0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))  # (padding rows of a are NaN)


def test_empty_operands():
    a, a_scale, b, b_scale, offs, offs_out, out = _operands()
    _run(a, a_scale, b, b_scale, offs, offs_out, out[:0])
    assert (out == 7.0).all()
    _run(a[:, :0], a_scale[:, :0], b[..., :0], b_scale[:, :, :0], offs, offs_out, out)
    assert (out == 0.0).all()


def test_refuses_what_is_outside_the_contract():
    a, sa, b, sb, offs, offs_out, out = good = _operands()
    m, n = out.shape
    raw = harness.inputs(dict(g=3, m=600, n=64, k=512))
    refused = {
        "n that is not a multiple of 32": (
            a,
            sa,
            b[:, :48].contiguous(),
            sb,
            offs,
            offs_out,
            out[:, :48].contiguous(),
        ),
        "k that is not a multiple of 128": (
            *(a[:, :192].contiguous(), sa[:, :2].contiguous()),
            *(b[..., :192].contiguous(), sb[:, :, :2].contiguous(), offs, offs_out, out),
        ),
        "a whose storage ends inside its last block": (a[:-6].clone(), sa, b, sb, offs, offs_out, out),
        "scales that are not packed": (a, raw[1], b, raw[3], offs, offs_out, out),
        "scales of floats": (a, sa.view(torch.uint8).float(), b, sb, offs, offs_out, out),
        "a bf16 operand": (a.to(BF16), sa, b, sb, offs, offs_out, out),
        "an operand that is not contiguous": (
            a,
            sa,
            b[..., :256],
            sb[:, :, :2].contiguous(),
            offs,
            offs_out,
            out,
        ),
        "one group too few": (a, sa, b[:2], sb[:2], offs, offs_out, out),
        "int32 offsets": (a, sa, b, sb, offs.int(), offs_out.int(), out),
        "an fp32 output": (a, sa, b, sb, offs, offs_out, out.float()),
        "an output of another width": (a, sa, b, sb, offs, offs_out, out[:, :-32].contiguous()),
        "an output that is not contiguous": (
            a,
            sa,
            b,
            sb,
            offs,
            offs_out,
            torch.full((n, m), 7.0).to(out).t(),
        ),
        "an output that is not aligned": (
            *(a, sa, b, sb, offs, offs_out),
            torch.full((m * n + 1,), 7.0).to(out)[1:].view(m, n),
        ),
        "operands that are not on a GPU": tuple(t.cpu() for t in good),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            _run(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"
    for operand_format in ("row_major", "b_k_blocked"):
        with pytest.raises(ValueError, match="operand_format"):
            run(*good, operand_format=operand_format)
    overlapping = torch.full((m * n,), 7.0, dtype=BF16, device="cuda").as_strided((m, n), (n - 8, 1))
    with pytest.raises(ValueError, match="row stride"):
        launch(*good[:-1], overlapping)
    with pytest.raises(ValueError, match="persist=True needs"):
        launch(*good, config=C(256, 256, 4, 1, 1, 1, persist=True))
    assert (out == 7.0).all()


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id("grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl")
    for g, m, n, k in (
        (3, 600, 64, 512),
        (1, 1, 32, 128),
        (MAX_G + 1, 600, 32, 128),
        (1, 3, MAX_N + 32, 128),
    ):
        request = kernels.request(cell, dict(g=g, m=m, n=n, k=k), form=BLOCK16)
        try:
            _run(*_operands(g, m, n, k))
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        assert taken == kernels.accepts(cell, request), request
    shape = dict(g=3, m=600, n=64, k=512)
    assert not kernels.accepts(cell, kernels.request(cell, shape, contiguous=False, form=BLOCK16))
    assert not kernels.accepts(cell, kernels.request(cell, shape))  # row_major


def test_static_choice():
    """The measured configurations of the consumers' shapes are found, and other calls take the rule's."""
    table = pick_config(6144, 6144, True, 32 * 512, 32)
    assert table.tile_n == 384 and table != pick_config(6144, 6144, True, 32 * 512, 33)
    assert pick_config(6144, 6144, False, 32 * 512, 32).persist is False or not table.persist
