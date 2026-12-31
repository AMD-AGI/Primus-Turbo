###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl against the harness (fp64 reference), for every
split of the rows it knows, in every form it takes.

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl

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
from primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_grouped_m_flydsl.src import (  # noqa: E402
    config,
    entry,
)
from primus_turbo.pytorch.ops.grouped_gemm.contracts import (  # noqa: E402
    grouped_gemm_mxfp8 as harness,
)

run = entry.run
BF16, FP16 = torch.bfloat16, torch.float16
G_HI, M_HI, N_HI, K_HI = 256, 4194304, 65536, 32768  # the claimed range; from 1, k from 256

SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range
    (1, 1, 1, 256),
    (G_HI, 5000, 48, 256),
    (2, M_HI, 1, 256),
    (3, 40, N_HI, 256),
    (3, 40, 33, K_HI),
    # around a tile (256 or 128 x 256), a scale slab (64 rows) and the packing of the scales (4 K steps)
    (4, 1024, 256, 384),
    (5, 1283, 255, 512),
    (3, 700, 257, 640),
    (7, 65, 513, 1152),
    (8, 8 * 128, 100, 2176),
    # DeepSeek-V3: 8 experts of a rank, both layers of an expert, forward and dgrad
    (8, 32768, 2048, 7168),
    (8, 32768, 7168, 2048),
    (32, 4096, 2048, 7168),  # 128 rows per expert
]


def _shape(g, m, n, k):
    return {"g": g, "m": m, "n": n, "k": k}


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    result = harness.check(run, _shape(*shape))
    assert result["status"] == "pass", result


@pytest.mark.parametrize("out", ("bf16", "fp16"))
@pytest.mark.parametrize("precision", harness.PRECISIONS)
def test_formats(precision, out):
    result = harness.check(run, _shape(6, 1500, 600, 896), precision=precision, form={"out": out})
    assert result["status"] == "pass", result


@pytest.mark.parametrize("cap_cu", (False, True))
@pytest.mark.parametrize("operand_format", ("row_major", "b_k_blocked"))
@pytest.mark.parametrize("cfg", config.CONFIGS, ids=lambda c: "-".join(map(str, c)))
def test_every_configuration(cfg, operand_format, cap_cu, monkeypatch):
    """What the race may pick, with one workgroup per tile and persistent ones under a limit of CUs, and with ``b``
    K-blocked."""
    monkeypatch.setattr(entry, "CONFIGS", [cfg])
    runtime.clear()
    try:
        for shape in ((5, 2900, 600, 256), (3, 900, 300, 640)):
            result = harness.check(
                run, _shape(*shape), form={"operand_format": operand_format, "cap_cu": cap_cu}
            )
            assert result["status"] == "pass", result
    finally:
        runtime.clear()  # or later tests run this configuration


def test_repeats_bit_for_bit():
    operands = harness.inputs(_shape(8, 5000, 1000, 1024), split="skewed")
    outs = [torch.zeros((5000, 1000), dtype=BF16, device="cuda") for _ in range(4)]
    for out in outs:
        run(*operands, out)
    for out in outs[1:]:
        assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16))


def test_no_rows():
    a, a_scale, b, b_scale, offs, _ = harness.inputs(_shape(3, 60, 48, 256))
    offs = torch.zeros_like(offs)
    run(a[:0], a_scale[:0], b, b_scale, offs, offs, torch.empty((0, 48), dtype=BF16, device="cuda"))
    out = torch.full((60, 48), 7.0, dtype=BF16, device="cuda")
    run(a, a_scale, b, b_scale, offs, offs, out)  # rows of out that no group covers
    torch.cuda.synchronize()
    assert (out == 7.0).all()


def test_replays_in_a_graph():
    """A captured call reads the offsets again at each replay: the groups may be cut differently."""
    operands, others = (
        harness.inputs(_shape(8, 3000, 600, 512), split=split) for split in ("ragged", "skewed")
    )
    got, want = (torch.zeros((3000, 600), dtype=BF16, device="cuda") for _ in range(2))
    run(*operands, got)  # compiles, which a capture cannot
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(*operands, got)
    run(*others, want)
    for tensor, other in zip(operands, others):
        tensor.copy_(other)
    got.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(got, want)


def test_row_counts_share_the_workspaces():
    """The buffers of the scales are kept per power of two of slabs, not per row count, which a training run changes
    every step: these three take 36, 37 and 44 slabs."""
    entry.WORKSPACES.clear()
    for rows in (2000, 2100, 2500):
        result = harness.check(run, _shape(4, rows, 256, 512))
        assert result["status"] == "pass", result
    assert len(entry.WORKSPACES) == 1


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):
        with torch.cuda.device(index):
            result = harness.check(run, _shape(3, 300, 520, 256), device=f"cuda:{index}")
        assert result["status"] == "pass", result


def _operands():
    operands = harness.inputs(_shape(3, 256, 48, 512))
    return (*operands, torch.full((256, 48), 7.0, dtype=BF16, device="cuda"))


def test_refuses_what_is_outside_the_contract():
    a, a_scale, b, b_scale, offs, offs_out, out = _operands()
    scales = (a_scale[:, :6].contiguous(), b_scale[..., :6].contiguous())
    short = (a_scale[:, :4].contiguous(), b_scale[..., :4].contiguous())
    shifted = torch.zeros(a.numel() + 1, dtype=torch.uint8, device="cuda")[1:].view(a.shape).view(a.dtype)
    refused = {
        "k that is not a multiple of 128": (
            *(a[:, :192].contiguous(), scales[0], b[..., :192].contiguous(), scales[1]),
            *(offs, offs_out, out),
        ),
        "k below 256": (
            *(a[:, :128].contiguous(), short[0], b[..., :128].contiguous(), short[1]),
            *(offs, offs_out, out),
        ),
        "an operand that is not contiguous": (a[:, ::2], a_scale, b[..., ::2], b_scale, offs, offs_out, out),
        "an operand that is not aligned": (shifted, a_scale, b, b_scale, offs, offs_out, out),
        "scales of another shape": (a, a_scale[:-1], b, b_scale, offs, offs_out, out),
        "scales of floats": (a, a_scale.view(torch.uint8).float(), b, b_scale, offs, offs_out, out),
        "a bf16 operand": (a.to(BF16), a_scale, b, b_scale, offs, offs_out, out),
        "a 2-D b": (a, a_scale, b[0], b_scale[0], offs, offs_out, out),
        "offsets of int32": (a, a_scale, b, b_scale, offs.int(), offs_out, out),
        "offsets of another number of groups": (a, a_scale, b, b_scale, offs, offs_out[:-1], out),
        "an fp32 output": (a, a_scale, b, b_scale, offs, offs_out, out.float()),
        "an output of another n": (a, a_scale, b, b_scale, offs, offs_out, out[:, :-1].contiguous()),
        "an output that is not contiguous": (
            *(a, a_scale, b, b_scale, offs, offs_out),
            torch.full((48, 256), 7.0, dtype=BF16, device="cuda").t(),
        ),
        "operands that are not on a GPU": tuple(
            t.cpu() for t in (a, a_scale, b, b_scale, offs, offs_out, out)
        ),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            run(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"
    for form in ({"operand_format": "block16"}, {"cap_cu": -1}, {"cap_cu": 2.5}):
        with pytest.raises(ValueError):
            run(a, a_scale, b, b_scale, offs, offs_out, out, **form)
            pytest.fail(f"accepted {form}")
    assert (out == 7.0).all()


def test_refuses_what_32_bit_offsets_do_not_reach():
    """On expanded tensors: only the checks before the first use of the memory see them."""
    offs = torch.zeros(2, dtype=torch.int64, device="cuda")
    fp8, e8 = torch.float8_e4m3fn, torch.uint8
    for rows, n, k, blocked in (
        (1 << 21, 1, 1 << 15, False),
        (1, 1 << 23, 256, False),
        (1, 1 << 18, 1 << 13, True),
    ):
        try:
            a, b = (torch.empty(s, dtype=fp8, device="cuda") for s in ((rows, k), (1, n, k)))
            scales = [torch.empty((*t.shape[:-1], k // 32), dtype=e8, device="cuda") for t in (a, b)]
            out = torch.empty((1, n), dtype=BF16, device="cuda")
        except torch.cuda.OutOfMemoryError:
            pytest.skip("needs about 70 GiB of memory")
        operand_format = "b_k_blocked" if blocked else "row_major"
        with pytest.raises(ValueError, match="too large"):
            run(a, scales[0], b, scales[1], offs, offs, out, operand_format=operand_format)


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id("grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl")
    for shape in ((3, 256, 48, 512), (1, 1, 1, 256), (3, 256, 48, 128)):
        request = kernels.request(cell, _shape(*shape))
        operands = harness.inputs(_shape(*shape))
        try:
            run(*operands, torch.empty(shape[1:3], dtype=BF16, device="cuda"))
            taken = True
        except ValueError:
            taken = False
        assert taken == kernels.accepts(cell, request), request
    assert not kernels.accepts(cell, kernels.request(cell, _shape(3, 256, 48, 512), contiguous=False))
    big = _shape(1, 4194304, 48, 32768)  # scales above 2 GiB
    assert not kernels.accepts(cell, kernels.request(cell, big))
    wide = _shape(1, 1, 65536, 32768)  # a group's b of 2 GiB: in K blocks only
    assert kernels.accepts(cell, kernels.request(cell, wide))
    assert not kernels.accepts(cell, kernels.request(cell, wide, form={"operand_format": "b_k_blocked"}))
