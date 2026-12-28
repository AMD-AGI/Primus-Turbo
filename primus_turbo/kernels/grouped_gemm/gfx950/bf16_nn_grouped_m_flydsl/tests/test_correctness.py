###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl against the harness (fp64 reference), for every
split it knows, and what the harness has no form for.

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl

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
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm as harness  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx950.bf16_nn_grouped_m_flydsl.src.entry import run  # noqa: E402

BF16 = torch.bfloat16
G_HI, M_HI, N_HI, K_HI = (
    1024,
    4194304,
    65536,
    16384,
)  # where the claim ended before supports bounded it; from 1, n from 2, k from 128

SHAPES = [  # (g, m, n, k)
    # the ends of the earlier claim
    (1, 1, 2, 128),
    (G_HI, 5000, 48, 128),
    (2, M_HI, 2, 128),
    (3, 40, N_HI, 128),
    (3, 40, 34, K_HI),
    # around a tile (256 x 256) and the number of K steps (64): the last block of columns has a form for each n % 256
    (4, 1024, 256, 192),
    (5, 1283, 34, 256),
    (3, 700, 40, 320),
    (3, 700, 64, 384),
    (3, 700, 100, 448),
    (7, 65, 128, 576),
    (3, 900, 160, 640),
    (3, 700, 254, 704),
    (3, 700, 258, 768),
    (3, 700, 512 + 50, 832),
    # DeepSeek-V3: 8 experts of a rank, both layers of an expert
    (8, 32768, 2048, 7168),
    (8, 32768, 7168, 2048),
    (32, 4096, 2048, 7168),  # 128 rows per expert
    # past those ends in each dimension: the claim reaches what supports takes (32-bit offsets)
    (2 * G_HI, 10000, 48, 128),
    (2, 2 * M_HI, 2, 128),
    (3, 40, 2 * N_HI, 128),
    (3, 40, 34, 2 * K_HI),
]


def assert_right(fn, shape, precision="bf16", **kwargs):
    result = harness.check(fn, dict(zip("gmnk", shape)), "NN", precision, **kwargs)
    assert result["status"] == "pass", result


def inputs(shape, **kwargs):
    return harness.inputs(dict(zip("gmnk", shape)), "NN", **kwargs)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    assert_right(run, shape)


@pytest.mark.parametrize("n", (600, 512 + 40, 512 + 100, 768))
def test_fp16(n):
    assert_right(run, (6, 1500, n, 896), "fp16")


@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("cap_cu", (1, 32, 100000))
def test_capped_to_some_cus(cap_cu, precision):
    """Persistent workgroups, one of them that computes everything, and more than the GPU has CUs."""
    fn = functools.partial(run, cap_cu=cap_cu)
    for n in (256, 300, 360, 600):
        assert_right(fn, (5, 1900, n, 256), precision)


def test_large_weights():
    """One group's b above 24 MiB, where the order of the tiles changes."""
    assert_right(run, (3, 3000, 4096, 4096))


def test_repeats_bit_for_bit():
    operands = inputs((8, 5000, 1000, 1024), split="skewed")
    outs = [torch.zeros((5000, 1000), dtype=BF16, device="cuda") for _ in range(4)]
    for out in outs:
        run(*operands, out)
    for out in outs[1:]:
        assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16))


def test_no_rows():
    a, b, offs = inputs((3, 60, 48, 256))
    offs = torch.zeros_like(offs)
    run(a[:0], b, offs, torch.empty((0, 48), dtype=BF16, device="cuda"))
    out = torch.full((60, 48), 7.0, dtype=BF16, device="cuda")
    run(a, b, offs, out)  # rows that no group covers
    torch.cuda.synchronize()
    assert (out == 7.0).all()


def test_operands_aligned_to_4_bytes():
    a, b, offs = inputs((3, 700, 600, 256))
    want, got = (torch.zeros((700, 600), dtype=BF16, device="cuda") for _ in range(2))
    run(a, b, offs, want)
    moved = []
    for x in (a, b):
        room = torch.zeros(x.numel() + 2, dtype=BF16, device="cuda")
        moved.append(room[2:].view(x.shape).copy_(x))
    run(*moved, offs, got)
    assert torch.equal(got, want)


def test_replays_in_a_graph():
    """A captured call reads the offsets again at each replay: the groups may be cut differently."""
    operands, others = (inputs((8, 3000, 600, 512), split=split) for split in ("ragged", "skewed"))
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


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):
        with torch.cuda.device(index):
            assert_right(run, (3, 300, 520, 256), device=f"cuda:{index}")


def test_refuses_what_is_outside_the_contract():
    a, b, offs = inputs((3, 256, 48, 256))
    out = torch.full((256, 48), 7.0, dtype=BF16, device="cuda")
    shifted = torch.zeros(a.numel() + 1, dtype=BF16, device="cuda")[1:].view(a.shape)
    cut = lambda k: (a[:, :k].contiguous(), b[:, :k].contiguous(), offs, out)  # noqa: E731
    refused = {
        "k that is not a multiple of 64": cut(160),
        "k below 128": cut(64),
        "k that does not agree": (a[:, :128].contiguous(), b, offs, out),
        "an operand that is not contiguous": (a[:, ::2], b[:, ::2], offs, out),
        "an operand that is not aligned": (shifted, b, offs, out),
        "operands of two dtypes": (a, b.half(), offs, out),
        "an fp32 operand": (a.float(), b.float(), offs, out),
        "a 2-D b": (a, b[0], offs, out),
        "offsets of int32": (a, b, offs.int(), out),
        "offsets of another number of groups": (a, b, offs[:-1], out),
        "an fp32 output": (a, b, offs, out.float()),
        "an output of another n": (a, b, offs, out[:, :-1].contiguous()),
        "an output that is not contiguous": (
            *(a, b, offs),
            torch.full((48, 256), 7.0, dtype=BF16, device="cuda").t(),
        ),
        "operands that are not on a GPU": tuple(t.cpu() for t in (a, b, offs, out)),
    }
    odd = b[..., :47].contiguous()
    refused["an odd n"] = (a, odd, offs, torch.full((256, 47), 7.0, dtype=BF16, device="cuda"))
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            run(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id("grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl")
    for shape in ((3, 256, 48, 256), (1, 1, 2, 128), (3, 256, 48, 160), (3, 256, 47, 128)):
        request = kernels.request(cell, dict(zip("gmnk", shape)), "NN")
        try:
            run(*inputs(shape), torch.empty(shape[1:3], dtype=BF16, device="cuda"))
            taken = True
        except ValueError:
            taken = False
        assert taken == kernels.accepts(cell, request), request
    good = dict(zip("gmnk", (3, 256, 48, 256)))
    assert not kernels.accepts(cell, kernels.request(cell, good, "NN", contiguous=False))
    big = dict(zip("gmnk", (1, 256, 65536, 32768)))  # a b of 4 GiB
    assert not kernels.accepts(cell, kernels.request(cell, big, "NN"))
