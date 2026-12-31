###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx950/mxfp8_nt_variable_k_triton against the harness (fp64 reference), for every
split of the columns it knows, in every form it takes.

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx950/mxfp8_nt_variable_k_triton

Needs one gfx950 GPU, torch and triton; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.dispatch.grouped_gemm.contracts import (  # noqa: E402
    grouped_gemm_mxfp8_variable_k as harness,
)
from primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_variable_k_triton.src.entry import (  # noqa: E402
    run,
)

KERNEL_ID = "grouped_gemm/gfx950/mxfp8_nt_variable_k_triton"
ADD = {"write": "add"}
BF16, FP32 = torch.bfloat16, torch.float32
G_HI, M_HI, N_HI, K_HI = 1024, 65536, 65536, 16777216  # the claimed range; from 1, k from 128

SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range
    (1, 1, 1, 128),
    (G_HI, 48, 33, 1024 * 384),
    (2, M_HI, 3, 1280),
    (2, 3, N_HI, 1280),
    (2, 5, 3, K_HI),
    # the 32-bit offsets of the kernel: m * k, n * k and m * n just below 2^31
    (1, 16383, 40, 131072),
    (1, 40, 16383, 131072),
    (1, 65535, 32767, 128),
    # around a tile (256 x 128 x 128)
    (4, 256, 256, 4 * 1024),
    (3, 255, 257, 3 * 1152),
    (5, 257, 129, 5 * 896),
    (7, 700, 100, 7 * 128),
    (2, 1030, 1025, 2 * 2176),
    # DeepSeek-V3: the weights of 8 experts, both layers
    (8, 2048, 7168, 32768),
    (8, 7168, 2048, 32768),
    (32, 2048, 7168, 4096),  # 128 columns per expert
]


def _shape(g, m, n, k):
    return {"g": g, "m": m, "n": n, "k": k}


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    result = harness.check(run, _shape(*shape))
    assert result["status"] == "pass", result


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_accumulates_in_fp32(shape):
    """What the fused weight gradient does with main_grad."""
    result = harness.check(run, _shape(*shape), form={**ADD, "out": "fp32"})
    assert result["status"] == "pass", result


@pytest.mark.parametrize("out", ("bf16", "fp16", "fp32"))
@pytest.mark.parametrize("precision", harness.PRECISIONS)
def test_formats(precision, out):
    for write in ("overwrite", "add"):
        result = harness.check(
            run, _shape(6, 700, 600, 8960), precision=precision, form={"write": write, "out": out}
        )
        assert result["status"] == "pass", result


def test_repeats_bit_for_bit():
    operands = harness.inputs(_shape(8, 1000, 1100, 16384), split="skewed")
    outs = [torch.zeros((8, 1000, 1100), dtype=BF16, device="cuda") for _ in range(4)]
    for out in outs:
        run(*operands, out)
    for out in outs[1:]:
        assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16))


def test_k_that_changes_every_call():
    for k in (1280, 5120, 640, 7680):
        result = harness.check(run, _shape(3, 300, 520, k))
        assert result["status"] == "pass", result


def test_no_columns():
    a, a_scale, b, b_scale, offs = harness.inputs(_shape(3, 60, 48, 256))
    offs = torch.zeros_like(offs)
    for operands in ((a, a_scale, b, b_scale), (a[:, :0], a_scale[:, :0], b[:, :0], b_scale[:, :0])):
        operands = [t.contiguous() for t in operands]
        out = torch.full((3, 60, 48), 7.0, dtype=FP32, device="cuda")
        run(*operands, offs, out, **ADD)
        torch.cuda.synchronize()
        assert (out == 7.0).all()
        run(*operands, offs, out)
        torch.cuda.synchronize()
        assert (out == 0.0).all()


def test_uint8_scales():
    a, a_scale, b, b_scale, offs = harness.inputs(_shape(4, 300, 200, 2048))
    want, got = (torch.zeros((4, 300, 200), dtype=BF16, device="cuda") for _ in range(2))
    run(a, a_scale, b, b_scale, offs, want)
    run(a, a_scale.view(torch.uint8), b, b_scale.view(torch.uint8), offs, got)
    torch.cuda.synchronize()
    assert torch.equal(want.view(torch.int16), got.view(torch.int16))


def test_replays_in_a_graph():
    """A captured call reads the offsets again at each replay: the groups may be cut differently."""
    operands, others = (
        harness.inputs(_shape(8, 600, 700, 5120), split=split) for split in ("ragged", "skewed")
    )
    got, want = (torch.zeros((8, 600, 700), dtype=BF16, device="cuda") for _ in range(2))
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


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):
        with torch.cuda.device(index):
            result = harness.check(run, _shape(3, 300, 520, 1280), device=f"cuda:{index}")
        assert result["status"] == "pass", result


def test_refuses_what_is_outside_the_contract():
    a, a_scale, b, b_scale, offs = harness.inputs(_shape(3, 256, 48, 512))
    out = torch.full((3, 256, 48), 7.0, dtype=BF16, device="cuda")
    shifted = torch.zeros(a.numel() + 1, dtype=torch.uint8, device="cuda")[1:].view(a.shape).view(a.dtype)
    k = 1 << 23  # m * k = 2^31 for m = 256
    big = (
        torch.empty((256, k), dtype=a.dtype, device="cuda"),
        torch.empty((256, k // 32), dtype=a_scale.dtype, device="cuda"),
        torch.empty((48, k), dtype=b.dtype, device="cuda"),
        torch.empty((48, k // 32), dtype=b_scale.dtype, device="cuda"),
    )
    refused = {
        "k that is not a multiple of 128": (
            *(a[:, :192].contiguous(), a_scale[:, :6].contiguous()),
            *(b[:, :192].contiguous(), b_scale[:, :6].contiguous(), offs, out),
        ),
        "k that does not agree": (
            a,
            a_scale,
            b[:, :256].contiguous(),
            b_scale[:, :8].contiguous(),
            offs,
            out,
        ),
        "m * k of 2^31": (*big, offs, out),
        "an operand that is not contiguous": (a[:, ::2], a_scale, b[:, ::2], b_scale, offs, out),
        "an expanded operand": (a[:1].expand(a.shape), a_scale, b, b_scale, offs, out),
        "an operand that is not aligned": (shifted, a_scale, b, b_scale, offs, out),
        "scales of another shape": (a, a_scale[:-1], b, b_scale, offs, out),
        "scales of floats": (a, a_scale.view(torch.uint8).float(), b, b_scale, offs, out),
        "a bf16 operand": (a.to(BF16), a_scale, b, b_scale, offs, out),
        "offsets of int32": (a, a_scale, b, b_scale, offs.int(), out),
        "an output of another number of groups": (a, a_scale, b, b_scale, offs[:-1], out),
        "an fp64 output": (a, a_scale, b, b_scale, offs, out.double()),
        "an output of another n": (a, a_scale, b, b_scale, offs, out[..., :-1].contiguous()),
        "an output that is not contiguous": (
            *(a, a_scale, b, b_scale, offs),
            torch.full((3, 48, 256), 7.0, dtype=BF16, device="cuda").transpose(1, 2),
        ),
        "operands that are not on a GPU": tuple(t.cpu() for t in (a, a_scale, b, b_scale, offs, out)),
    }
    for what, operands in refused.items():
        for form in ({}, ADD):
            with pytest.raises(ValueError):
                run(*operands, **form)
                pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"
    for write in ("subtract", None, 1):
        with pytest.raises(ValueError):
            run(a, a_scale, b, b_scale, offs, out, write=write)
    with pytest.raises(TypeError):  # row_major only: the entry has no operand_format
        run(a, a_scale, b, b_scale, offs, out, operand_format="block16")
    assert (out == 7.0).all()


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id(KERNEL_ID)
    for shape in ((3, 256, 48, 512), (1, 1, 1, 128)):
        operands = harness.inputs(_shape(*shape))
        run(*operands, torch.empty(shape[:3], dtype=BF16, device="cuda"))
        assert kernels.accepts(cell, kernels.request(cell, _shape(*shape)))
    assert not kernels.accepts(cell, kernels.request(cell, _shape(3, 256, 48, 512), contiguous=False))
    for shape in ((1, 256, 48, 1 << 23), (1, 48, 256, 1 << 23), (1, 65536, 32768, 128)):  # a product of 2^31
        assert not kernels.accepts(cell, kernels.request(cell, _shape(*shape)))
