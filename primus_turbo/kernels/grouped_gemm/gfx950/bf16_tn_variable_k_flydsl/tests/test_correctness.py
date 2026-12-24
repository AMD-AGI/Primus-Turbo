###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx950/bf16_tn_variable_k_flydsl against the harness (fp64 reference), for every
split it knows, and what the harness has no form for.

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx950/bf16_tn_variable_k_flydsl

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
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm_variable_k as harness  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx950.bf16_tn_variable_k_flydsl.src.entry import (  # noqa: E402
    grouped_gemm_tn,
    grouped_gemm_tn_into,
)

BF16 = torch.bfloat16
G_HI, M_HI, N_HI, K_HI = 64, 65536, 65536, 1048576  # the claimed range; from 1, m and n from 2

SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range
    (1, 2, 2, 1),
    (G_HI, 34, 48, 30000),
    (2, M_HI, 2, 1000),
    (2, 2, N_HI, 1000),
    (3, 66, 34, K_HI),
    # around a tile (256 x 256), a K step (64) and a chunk of them (4)
    (4, 256, 256, 4 * 256),
    (3, 254, 258, 3 * 257),
    (5, 258, 510, 5 * 63),
    (7, 700, 100, 7 * 65),
    (2, 1030, 1024, 2 * 1111),
    (2, 1024, 1030, 2 * 1111),
    # DeepSeek-V3: the weights of 8 experts, both layers
    (8, 2048, 7168, 32768),
    (8, 7168, 2048, 32768),
    (32, 2048, 7168, 4096),  # 128 rows per expert
]


def assert_right(fn, shape, precision="bf16", **kwargs):
    result = harness.check(fn, dict(zip("gmnk", shape)), "TN", precision, **kwargs)
    assert result["status"] == "pass", result


def inputs(shape, **kwargs):
    return harness.inputs(dict(zip("gmnk", shape)), "TN", **kwargs)


def through_transposed(a, b, offs, lens, out, cap_cu=0):
    """The product by way of the transposed form."""
    turned = torch.full(
        (out.shape[0], out.shape[2], out.shape[1]), float("nan"), dtype=out.dtype, device=a.device
    )
    grouped_gemm_tn_into(a, b, offs, lens, turned, trans_c=True, cap_cu=cap_cu)
    out.copy_(turned.transpose(1, 2))


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    assert_right(grouped_gemm_tn, shape)


@pytest.mark.parametrize("shape", SHAPES[4:], ids=lambda s: "x".join(map(str, s)))
def test_transposed_output(shape):
    assert_right(through_transposed, shape)


@pytest.mark.parametrize("fn", (grouped_gemm_tn, through_transposed))
def test_fp16(fn):
    for m, n in ((700, 600), (512, 768)):
        assert_right(fn, (6, m, n, 6000), "fp16")


@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("cap_cu", (1, 32, 100000))
def test_capped_to_some_cus(cap_cu, precision):
    """Persistent workgroups, one of them that computes everything, and more than the GPU has CUs."""
    for fn in (grouped_gemm_tn_into, through_transposed):
        for m, n in ((512, 256), (600, 300)):
            assert_right(functools.partial(fn, cap_cu=cap_cu), (5, m, n, 4000), precision)


def test_operands_of_nearly_4_gib():
    """The last rows of one group are past every 31-bit offset."""
    k, m, n = 262144 - 600, 8192, 34
    a, b = (torch.zeros((k, width), dtype=BF16, device="cuda") for width in (m, n))
    rows = torch.tensor([0, 1, 131071, 131072, k - 65, k - 1], device="cuda")
    a[rows], b[rows] = (torch.randn((6, w), device="cuda").to(BF16) for w in (m, n))
    offs, lens = torch.tensor([0, k], device="cuda"), torch.tensor([k], device="cuda")
    out = torch.empty((1, m, n), dtype=BF16, device="cuda")
    grouped_gemm_tn(a, b, offs, lens, out)
    want = a[rows].double().T @ b[rows].double()
    assert (out[0].double() - want).norm() < 3e-3 * want.norm()
    with pytest.raises(ValueError, match="4 GiB"):
        more = torch.empty((262144, m), dtype=BF16, device="cuda")
        grouped_gemm_tn(more, more[:, :n].contiguous(), offs, lens, out)


def test_k_that_changes_every_call():
    for k in (1000, 5120, 1, 7777):
        assert_right(grouped_gemm_tn, (3, 300, 520, k))


def test_repeats_bit_for_bit():
    operands = inputs((8, 1000, 1100, 16384), split="skewed")
    outs = [torch.zeros((8, 1000, 1100), dtype=BF16, device="cuda") for _ in range(4)]
    for out in outs:
        grouped_gemm_tn(*operands, out)
    for out in outs[1:]:
        assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16))


def test_no_rows():
    a, b, offs, lens = inputs((3, 60, 48, 256))
    for operands in ((a, b), (a[:0], b[:0])):
        out = torch.full((3, 60, 48), 7.0, dtype=BF16, device="cuda")
        grouped_gemm_tn(*operands, torch.zeros_like(offs), torch.zeros_like(lens), out)
        torch.cuda.synchronize()
        assert (out == 0.0).all()


def test_operands_aligned_to_4_bytes():
    a, b, offs, lens = inputs((3, 700, 602, 1000))
    want, got = (torch.zeros((3, 700, 602), dtype=BF16, device="cuda") for _ in range(2))
    grouped_gemm_tn(a, b, offs, lens, want)
    moved = []
    for x in (a, b):
        room = torch.zeros(x.numel() + 2, dtype=BF16, device="cuda")
        moved.append(room[2:].view(x.shape).copy_(x))
    grouped_gemm_tn(*moved, offs, lens, got)
    assert torch.equal(got, want)


def test_replays_in_a_graph():
    """A captured call reads the offsets again at each replay: the groups may be cut differently."""
    operands, others = (inputs((8, 600, 700, 5000), split=split) for split in ("ragged", "skewed"))
    got, want = (torch.zeros((8, 600, 700), dtype=BF16, device="cuda") for _ in range(2))
    grouped_gemm_tn(*operands, got)  # compiles, which a capture cannot
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped_gemm_tn(*operands, got)
    grouped_gemm_tn(*others, want)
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
            assert_right(grouped_gemm_tn, (3, 300, 520, 256), device=f"cuda:{index}")


def test_refuses_what_is_outside_the_contract():
    a, b, offs, lens = inputs((3, 256, 48, 512))
    out = torch.full((3, 256, 48), 7.0, dtype=BF16, device="cuda")
    shifted = torch.zeros(a.numel() + 1, dtype=BF16, device="cuda")[1:].view(a.shape)
    many = torch.zeros(66, dtype=torch.int64, device="cuda")
    refused = {
        "an odd m": (a[:, :255].contiguous(), b, offs, lens, out[:, :255].contiguous()),
        "an odd n": (a, b[:, :47].contiguous(), offs, lens, out[..., :47].contiguous()),
        "65 groups": (a, b, many, many[:65], torch.full((65, 256, 48), 7.0, dtype=BF16, device="cuda")),
        "k that does not agree": (a, b[:256].contiguous(), offs, lens, out),
        "an operand that is not contiguous": (a[::2], b[::2], offs, lens, out),
        "an operand that is not aligned": (shifted, b, offs, lens, out),
        "operands of two dtypes": (a, b.half(), offs, lens, out),
        "an fp32 operand": (a.float(), b.float(), offs, lens, out),
        "offsets of int32": (a, b, offs.int(), lens, out),
        "lengths of int32": (a, b, offs, lens.int(), out),
        "offsets of another number of groups": (a, b, offs[:-1], lens, out),
        "an fp32 output": (a, b, offs, lens, out.float()),
        "an output of another n": (a, b, offs, lens, out[..., :-2].contiguous()),
        "an output that is not contiguous": (
            *(a, b, offs, lens),
            torch.full((3, 48, 256), 7.0, dtype=BF16, device="cuda").transpose(1, 2),
        ),
        "operands that are not on a GPU": tuple(t.cpu() for t in (a, b, offs, lens, out)),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            grouped_gemm_tn(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id("grouped_gemm/gfx950/bf16_tn_variable_k_flydsl")
    for shape in ((3, 256, 48, 512), (1, 2, 2, 1), (3, 255, 48, 512), (3, 256, 47, 512)):
        request = harness.request(dict(zip("gmnk", shape)))
        try:
            grouped_gemm_tn(*inputs(shape), torch.empty(shape[:3], dtype=BF16, device="cuda"))
            taken = True
        except ValueError:
            taken = False
        assert taken == harness.supported(cell, request), request
    good = dict(zip("gmnk", (3, 256, 48, 512)))
    assert not harness.supported(cell, harness.request(good, contiguous=False))
    big = dict(zip("gmnk", (1, 65536, 48, 1048576)))
    assert not harness.supported(cell, harness.request(big))
