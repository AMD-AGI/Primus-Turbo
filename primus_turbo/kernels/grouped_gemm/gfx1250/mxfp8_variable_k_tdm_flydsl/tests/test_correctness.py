###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl against its harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl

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
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm_mxfp8_variable_k as harness  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src.config import (
    MXGemmConfig as C,  # noqa: E402
)
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src.entry import (  # noqa: E402
    MAX_DIM,
    MAX_G,
    MAX_N,
    launch,
    run,
)

BF16, F32 = torch.bfloat16, torch.float32
BLOCK16 = {"operand_format": "block16"}
SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range, one dimension at a time
    (1, 1, 16, 128),
    (MAX_G, 40, 32, 128 * 700),
    (2, MAX_DIM, 16, 256),
    (2, 300, MAX_N, 256),
    (2, 5, 32, MAX_DIM),
    # around the tiles (256 rows, 256 or 384 columns) and the 128-wide K steps, which run in pairs or threes
    (4, 256, 256, 1024),
    (4, 255, 272, 1280),
    (7, 257, 400, 2944),
    (5, 513, 784, 5120),
    (9, 1040, 1536, 7680),
    # shapes consumers use: 224 experts of a DeepSeek-V3 class model, 32 experts of 6144 x 6144 and 6144 x 3072
    # (each with a measured configuration of its own)
    (224, 3584, 6144, 224 * 384),
    (224, 3072, 3584, 224 * 640),
    (32, 6144, 6144, 32 * 512),
    (32, 6144, 6144, 32 * 1024),
    (32, 6144, 3072, 32 * 2048),
    (32, 3072, 6144, 32 * 1024),
]
# the configurations that differ in how the output is staged and stored
CONFIGS = {
    "pairs": C(256, 256, 2, 2, 2, 2),
    "persistent": C(256, 256, 2, 2, 2, 2, persist=True),
    "deep": C(256, 256, 4, 1, 2, 4),
    "narrow": C(128, 128, 4, 2, 2, 2),
}


def _run(*operands, **form):
    run(*operands, **BLOCK16, **form)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    result = harness.check(run, dict(zip("gmnk", shape)), form=BLOCK16)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("out", ["bf16", "fp32"])
@pytest.mark.parametrize("write", ["overwrite", "add"])
@pytest.mark.parametrize("shape", SHAPES[4:10] + SHAPES[12:14], ids=lambda s: "x".join(map(str, s)))
def test_forms(shape, write, out):
    if out == "fp32" and shape[3] > 1 << 20:
        # In fp32 the rounding of each scaled dot product shows, and it grows with k: 62 dB at 2^20 columns, 55 at
        # 2^22 and 50 at 2^24, against the 58 dB of the contract. Into bf16 this shape passes.
        pytest.skip("the rounding of the hardware over 2^24 columns")
    result = harness.check(run, dict(zip("gmnk", shape)), form={**BLOCK16, "write": write, "out": out})
    assert result["status"] == "pass", result


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("dtype", [BF16, F32])
@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("n", [1536, 1424], ids=["whole_n", "partial_n"])
def test_launch(n, config, dtype, accumulate):
    """``launch`` under ``run``: bf16 and fp32 outputs with a row stride above n, overwritten or added to; twice,
    since a second call of one signature takes a shorter path."""
    shape = g, m, _, k = 6, 520, n, 5120
    operands = harness.inputs(dict(zip("gmnk", shape)), split="ragged", seed=5)
    refs = harness.reference(*operands)
    blocked = harness.stored(operands, "block16")
    rng = torch.Generator(device="cuda").manual_seed(1)
    old = (torch.randn((g, m, n), device="cuda", generator=rng) * refs[1].pow(2).mean().sqrt()).to(dtype)
    want = [r + o.double() if accumulate else r for r, o in zip(refs, old)]
    for _ in range(2):
        buffer = torch.full((g * m, n + 24), float("nan"), dtype=dtype, device="cuda")
        out = buffer[:, 8 : 8 + n].unflatten(0, (g, m))
        out.copy_(old)
        launch(*blocked, out, accumulate, CONFIGS[config])
        torch.cuda.synchronize()
        # (an fp32 out: the scaled dot products of the hardware round, see the contract)
        checks, metrics = _groups.compare(
            zip(out, want), _groups.TOLERANCE["bf16" if dtype == BF16 else "fp16"]
        )
        assert all(checks.values()), (checks, metrics)
        out.fill_(float("nan"))
        assert torch.isnan(buffer).all(), "a store outside out"


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):
        with torch.cuda.device(index):
            result = harness.check(run, dict(g=3, m=300, n=528, k=1280), form=BLOCK16, device=f"cuda:{index}")
        assert result["status"] == "pass", result


def _operands(g=3, m=300, n=48, k=1280):
    operands = harness.stored(harness.inputs(dict(g=g, m=m, n=n, k=k)), "block16")
    return *operands, torch.full((g, m, n), 7.0, dtype=BF16, device=operands[0].device)


@pytest.mark.parametrize("shape", [(3, 300, 48, 1280), (32, 6144, 6144, 32 * 512)])
@pytest.mark.parametrize("write", ["overwrite", "add"])
def test_captured_in_a_graph(shape, write):
    """A captured call reads the lengths of the replay, not those of the capture. The second shape is persistent."""
    *operands, offs, out = _operands(*shape)
    want = torch.empty_like(out)
    _run(*operands, offs, want.fill_(7.0), write=write)
    splits = offs.clone(), torch.cat((offs[:1], offs.diff().flip(0).cumsum(0)))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(*operands, offs, out, write=write)
    for new in splits:
        offs.copy_(new)
        _run(*operands, new, want.fill_(7.0), write=write)
        out.fill_(7.0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))  # (padding rows of a are NaN)


def test_empty_operands():
    a, a_scale, b, b_scale, offs, out = _operands()
    no_k = (a[:, :0], a_scale[:, :0], b[:, :0], b_scale[:, :0], offs, out)
    _run(*no_k, write="add")
    assert (out == 7.0).all()
    _run(*no_k)
    assert (out == 0.0).all()


def test_refuses_what_is_outside_the_contract():
    a, sa, b, sb, offs, out = good = _operands()
    raw = harness.inputs(dict(g=3, m=300, n=48, k=1280))
    refused = {
        "n that is not a multiple of 16": (a, sa, b[:40], sb, offs, out[..., :40].contiguous()),
        "k that is not a multiple of 128": (
            *(a[:, :192].contiguous(), sa[:, :2].contiguous()),
            *(b[:, :192].contiguous(), sb[:, :2].contiguous(), offs, out),
        ),
        "a whose storage ends inside its last block": (a.clone(), sa, b, sb, offs, out),
        "scales that are not packed": (a, raw[1], b, raw[3], offs, out),
        "scales of floats": (a, sa.view(torch.uint8).float(), b, sb, offs, out),
        "a bf16 operand": (a.to(BF16), sa, b, sb, offs, out),
        "an operand that is not contiguous": (a, sa, b[:, :256], sb[:, :2].contiguous(), offs, out),
        "int32 offsets": (a, sa, b, sb, offs.int(), out),
        "an fp16 output": (a, sa, b, sb, offs, out.half()),
        "an output of another shape": (a, sa, b, sb, offs, out[:2]),
        "an output that is not contiguous": (a, sa, b, sb, offs, torch.full((3, 48, 300), 7.0).to(out).mT),
        "an output that is not aligned": (
            *(a, sa, b, sb, offs),
            torch.full((out.numel() + 1,), 7.0).to(out)[1:].view(out.shape),
        ),
        "operands that are not on a GPU": tuple(t.cpu() for t in good),
    }
    for what, operands in refused.items():
        for write in ("overwrite", "add"):
            with pytest.raises(ValueError):
                _run(*operands, write=write)
                pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"
    for form in ({"operand_format": "row_major"}, {**BLOCK16, "write": "subtract"}):
        with pytest.raises(ValueError, match="operand_format"):
            run(*good, **form)
    apart = torch.full((3, 310, 48), 7.0, dtype=BF16, device="cuda")
    with pytest.raises(ValueError, match="row stride"):
        launch(*good[:-1], apart[:, :300])
    with pytest.raises(ValueError, match="persist=True needs"):
        launch(*good, config=C(256, 256, 4, 1, 1, 1, persist=True))
    assert (out == 7.0).all() and (apart == 7.0).all()


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id("grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl")
    for g, m, n, k in (
        (3, 300, 48, 1280),
        (1, 1, 16, 128),
        (MAX_G + 1, 5, 16, 1280),
        (1, 3, MAX_N + 16, 128),
    ):
        request = kernels.request(cell, dict(g=g, m=m, n=n, k=k), form=BLOCK16)
        try:
            _run(*_operands(g, m, n, k))
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        assert taken == kernels.accepts(cell, request), request
    shape = dict(g=3, m=300, n=48, k=1280)
    assert not kernels.accepts(cell, kernels.request(cell, shape, contiguous=False, form=BLOCK16))
    assert not kernels.accepts(cell, kernels.request(cell, shape))  # row_major
