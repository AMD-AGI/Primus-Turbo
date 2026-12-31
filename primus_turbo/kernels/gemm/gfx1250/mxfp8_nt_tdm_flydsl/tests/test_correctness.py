###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx1250/mxfp8_nt_tdm_flydsl against its harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx1250/mxfp8_nt_tdm_flydsl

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
from primus_turbo.common.operand_format import mx  # noqa: E402
from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.config import MXGemmConfig as C  # noqa: E402
from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.entry import launch, run  # noqa: E402
from primus_turbo.pytorch.ops.gemm.contracts import gemm_mxfp8 as harness  # noqa: E402

BF16, F32 = torch.bfloat16, torch.float32
BLOCK16 = {"operand_format": mx.BLOCK16}  # the form of every call of this Cell
M_HI, N_HI, K_HI = 1 << 24, (1 << 21) - 16, 1 << 24  # the top of the claimed range
SHAPES = [
    # the ends of the claimed range, one dimension at a time
    (1, 16, 128),
    (M_HI, 16, 128),
    (1, N_HI, 128),
    (300, N_HI, 128),
    (1, 16, K_HI),
    (70000, 16, 65536),  # a of more than 4 GiB
    (16384, 16384, 16384),
    # around the tiles (128 and 256) and the 128-wide K steps, which run in pairs
    (256, 256, 256),
    (255, 272, 384),
    (257, 240, 640),
    (33, 80, 1152),
    (1000, 3008, 512),
    (17 * 256 + 1, 1536, 2944),
    # shapes consumers use: Llama-3 8B at 2048 tokens, DeepSeek-V3 projections at 8192 (each with a
    # measured configuration of its own)
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (8192, 24576, 1536),
    (8192, 576, 7168),
    (576, 7168, 8192),
    (8192, 512, 32768),
    (7168, 16384, 8192),
]
# the configurations that differ in how the output is staged and stored
CONFIGS = {
    "pairs": C(256, 256, 2, 2, 2, 2),
    "persistent": C(256, 256, 2, 2, 2, 2, persist=True),
    "deep": C(256, 256, 4, 1, 2, 4),
    "narrow": C(128, 128, 4, 2, 2, 2),
}
FORMS = [{"write": write, "out": out} for write in ("overwrite", "add") for out in ("bf16", "fp32")]


def _name(shape):
    return "x".join(map(str, shape))


@pytest.mark.parametrize("shape", SHAPES, ids=_name)
def test_matches_the_reference(shape):
    """With the storage the quantizers allocate after the operands, and without it: the harness checks both."""
    result = harness.check(run, dict(zip("mnk", shape)), form=BLOCK16)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("form", FORMS, ids=lambda f: f"{f['write']}-{f['out']}")
@pytest.mark.parametrize("shape", [(1000, 1536, 1152), (1000, 1424, 1024)], ids=["whole_n", "partial_n"])
def test_forms(shape, form):
    """bf16 and fp32 outputs, overwritten and added to."""
    result = harness.check(run, dict(zip("mnk", shape)), form={**BLOCK16, **form})
    assert result["status"] == "pass", result
    if form["out"] == "fp32":  # what the hardware's accumulation keeps, see the contract
        assert float(result["metrics"]["rms_err_over_rms_ref"]) < 1e-4, result


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("dtype", [BF16, F32])
@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("shape", [(1000, 1536, 1152), (1000, 1424, 1024)], ids=["whole_n", "partial_n"])
def test_configs(shape, config, dtype, accumulate):
    """Every way of staging and storing the output, into a row stride above n; twice, since a second call of one
    signature takes a shorter path."""
    m, n, k = shape
    operands = harness.inputs({"m": m, "n": n, "k": k}, seed=5)
    ref = harness.reference(*operands)
    stored = harness.stored(operands, mx.BLOCK16)
    g = torch.Generator(device="cuda").manual_seed(1)
    old = (torch.randn((m, n), device="cuda", generator=g) * ref.pow(2).mean().sqrt()).to(dtype)
    want = ref + old.double() if accumulate else ref
    for _ in range(2):
        buffer = torch.full((m + 2, n + 24), float("nan"), dtype=dtype, device="cuda")
        out = buffer[1:-1, 8 : 8 + n]
        out.copy_(old)
        launch(*stored, out, accumulate, CONFIGS[config])
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, want, "bf16")
        assert all(checks.values()), (checks, metrics)
        if dtype == F32:
            assert (out.double() - want).pow(2).mean().sqrt() < 1e-4 * ref.pow(2).mean().sqrt()
        out.fill_(float("nan"))
        assert torch.isnan(buffer).all(), "a store outside out"


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):
        with torch.cuda.device(index):
            result = harness.check(run, {"m": 300, "n": 528, "k": 256}, form=BLOCK16, device=f"cuda:{index}")
        assert result["status"] == "pass", result


def test_empty_operands():
    a, a_scale, b, b_scale, out = _operands()
    run(a[:0], a_scale[:0], b, b_scale, out[:0], **BLOCK16)
    no_k = (a[:, :0], a_scale[:, :0], b[:, :0], b_scale[:, :0], out)
    run(*no_k, **BLOCK16, write="add")
    assert (out == 7.0).all()
    run(*no_k, **BLOCK16)
    assert (out == 0.0).all()


def _operands(m=256, n=48, k=512):
    operands = harness.stored(harness.inputs({"m": m, "n": n, "k": k}), mx.BLOCK16)
    return *operands, torch.full((m, n), 7.0, dtype=BF16, device=operands[0].device)


def test_refuses_what_is_outside_the_contract():
    a, a_scale, b, b_scale, out = _operands()
    raw = harness.inputs({"m": 256, "n": 48, "k": 512})
    refused = {
        "n that is not a multiple of 16": (a, a_scale, b[:40], b_scale, out[:, :40].contiguous()),
        "k that is not a multiple of 128": (
            a[:, :192].contiguous(),
            a_scale[:, :2].contiguous(),
            b[:, :192].contiguous(),
            b_scale[:, :2].contiguous(),
            out,
        ),
        "a whose storage ends inside its last block": (a[:250].clone(), a_scale, b, b_scale, out[:250]),
        "an operand that is not contiguous": (
            a[:, :256],
            a_scale[:, :2].contiguous(),
            b[:, :256].contiguous(),
            b_scale[:, :2].contiguous(),
            out,
        ),
        "scales that are not packed": (a, raw[1], b, raw[3], out),
        "scales of floats": (a, a_scale.view(torch.uint8).float(), b, b_scale, out),
        "a bf16 operand": (a.to(BF16), a_scale, b, b_scale, out),
        "an fp16 output": (a, a_scale, b, b_scale, out.half()),
        "an output of another shape": (a, a_scale, b, b_scale, out[:, :-16].contiguous()),
        "an output that is not contiguous": (a, a_scale, b, b_scale, _operands(48, 256)[4].t()),
        "an output that is not aligned": (
            a,
            a_scale,
            b,
            b_scale,
            torch.full((256 * 48 + 1,), 7.0).to(out)[1:].view(256, 48),
        ),
        "operands that are not on a GPU": tuple(t.cpu() for t in (a, a_scale, b, b_scale, out)),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            run(*operands, **BLOCK16)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[4] == 7.0).all(), f"wrote to the output of {what}"
    for what, form in {
        "row-major operands": {"operand_format": mx.ROW_MAJOR},
        "another write": {**BLOCK16, "write": "accumulate"},
    }.items():
        with pytest.raises(ValueError):
            run(a, a_scale, b, b_scale, out, **form)
            pytest.fail(f"accepted {what}")
    overlapping = torch.full((256 * 40 + 48,), 7.0, dtype=BF16, device="cuda").as_strided((256, 48), (40, 1))
    with pytest.raises(ValueError, match="row stride"):
        run(a, a_scale, b, b_scale, overlapping, **BLOCK16)
    # a tile's 256 rows of out span 2 GiB, more than a 32-bit range
    apart = torch.empty(255 * (1 << 22) + 48, dtype=BF16, device="cuda").as_strided((256, 48), (1 << 22, 1))
    with pytest.raises(ValueError, match="too long"):
        run(a, a_scale, b, b_scale, apart, **BLOCK16)
    with pytest.raises(ValueError, match="persist=True needs"):
        launch(a, a_scale, b, b_scale, out, config=C(256, 256, 4, 1, 1, 1, persist=True))
    assert (out == 7.0).all()


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id("gemm/gfx1250/mxfp8_nt_tdm_flydsl")
    for m, n, k in ((256, 48, 512), (1, 16, 128), (300, 16, 1152)):
        request = kernels.request(cell, {"m": m, "n": n, "k": k}, form=BLOCK16)
        try:
            run(*_operands(m, n, k), **BLOCK16)
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        assert taken == kernels.accepts(cell, request), request
    shape = {"m": 256, "n": 48, "k": 512}
    assert not kernels.accepts(cell, kernels.request(cell, shape, contiguous=False, form=BLOCK16))
    # row-major operands: not the format it reads
    assert not kernels.accepts(cell, kernels.request(cell, shape))
    for n, k in ((56, 512), (48, 1056)):  # n or k off the blocks: refused before the kernel's own check
        assert not kernels.accepts(cell, kernels.request(cell, {"m": 512, "n": n, "k": k}, form=BLOCK16))
