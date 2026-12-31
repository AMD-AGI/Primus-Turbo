###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx1250/bf16_nt_tdm_flydsl against the GEMM harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx1250/bf16_nt_tdm_flydsl

Needs one gfx1250 GPU, torch and flydsl; skipped with the reason otherwise.
"""

import functools

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (12, 5):
    pytest.skip("this Cell is written and validated for gfx1250", allow_module_level=True)

from primus_turbo.kernels.gemm.gfx1250.bf16_nt_tdm_flydsl.src.entry import run, takes  # noqa: E402
from primus_turbo.pytorch.ops.gemm.contracts import gemm as harness  # noqa: E402

M_HI, N_HI, K_HI = 1 << 24, (1 << 22) - 8, 1 << 24  # the top of the claimed range
SHAPES = [
    # the ends of the claimed range, one dimension at a time
    (1, 8, 128),
    (M_HI, 8, 128),
    (1, N_HI, 128),
    (300, N_HI, 128),
    (1, 8, K_HI),
    (40000, 16, 65536),  # a of more than 4 GiB
    (16384, 16384, 16384),
    # around the tile (256 x 256) and the two k-tiles (64 and 128): full, one short, one over
    (256, 256, 128),
    (255, 264, 192),
    (257, 248, 256),
    (33, 72, 320),
    (1000, 3000, 512),
    (17 * 256 + 1, 1536, 2880),  # a partial group of tiles
    # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    result = harness.check(run, dict(zip("mnk", shape)))
    assert result["status"] == "pass", result


def test_an_output_inside_a_larger_buffer():
    """A contiguous output that does not start at the beginning of its storage, and compiled
    launches reused for another m with the same number of tiles."""
    for m in (300, 301):
        a, b = harness.inputs({"m": m, "n": 520, "k": 128}, seed=3)
        buffer = torch.full((m + 2, 520), float("nan"), dtype=a.dtype, device=a.device)
        out = buffer[1:-1]
        run(a, b, out)
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, harness.reference(a, b))
        assert all(checks.values()), (checks, metrics)
        assert torch.isnan(buffer[0]).all() and torch.isnan(buffer[-1]).all()


def test_operands_that_are_not_aligned_are_copied():
    a, b = harness.inputs({"m": 300, "n": 520, "k": 192}, seed=4)
    want = torch.empty((300, 520), dtype=a.dtype, device=a.device)
    run(a, b, want)

    def shifted(t):
        return torch.cat([t.new_zeros(1), t.reshape(-1)])[1:].view(t.shape)

    for x, y in ((shifted(a), b), (a, shifted(b)), (shifted(a), shifted(b))):
        assert not takes(x, y)
        got = torch.zeros_like(want)
        run(x, y, got)
        assert torch.equal(got, want)


def test_runs_on_the_gpu_of_the_operands():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    assert torch.cuda.current_device() == 0
    for device in ("cuda:0", "cuda:1"):
        assert harness.check(run, {"m": 300, "n": 520, "k": 128}, device=device)["status"] == "pass"
    assert torch.cuda.current_device() == 0


def _operands(m=64, n=48, k=128, dtype=torch.bfloat16, device="cuda"):
    a = torch.ones((m, k), dtype=dtype, device=device)
    b = torch.ones((n, k), dtype=dtype, device=device)
    out = torch.full((m, n), 7.0, dtype=dtype, device=device)
    return a, b, out


def test_refuses_what_is_outside_the_contract():
    a, b, out = _operands()
    cpu, f16 = _operands(device="cpu"), _operands(dtype=torch.float16)
    refused = {
        "another dtype": f16,
        "mixed dtypes": (a, f16[1], out),
        "an output of another dtype": (a, b, f16[2]),
        "k that does not agree": (a, b[:, :64].contiguous(), out),
        "an output of another shape": (a, b, out[:-1]),
        "a 1-D operand": (a[0], b, out),
        "a 3-D operand": (a[None], b, out),
        "operands that are not on a GPU": cpu,
        "an output on another device": (a, b, cpu[2]),
        "an empty dimension": (a[:0], b, out[:0]),
        "n that is not a multiple of 8": _operands(n=44),
        "n above the claimed range": _operands(m=1, n=N_HI + 8),
        "k that is not a multiple of 64": _operands(k=160),
        "k below 128": _operands(k=64),
        "an a that is not contiguous": (a.t().contiguous().t(), b, out),
        "a b that is not contiguous": (a, b.t().contiguous().t(), out),
        "an output that is not contiguous": (a, b, _operands(m=48, n=64)[2].t()),
        "an output that is not aligned": (a, b, torch.full((64 * 48 + 1,), 7.0).to(out)[1:].view(64, 48)),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            run(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[2] == 7.0).all(), f"wrote to the output of {what}"


def test_supports_agrees_with_the_kernel():
    from primus_turbo import kernels

    cell = kernels.by_id("gemm/gfx1250/bf16_nt_tdm_flydsl")
    request = functools.partial(kernels.request, cell)
    harness.check_supports(
        cell,
        run,
        [
            request({"m": 300, "n": 520, "k": 128}),
            request({"m": 1, "n": 8, "k": 192}),
            request({"m": 300, "n": 524, "k": 128}),  # n not a multiple of 8
            request({"m": 300, "n": 520, "k": 200}),  # k not a multiple of 64
            request({"m": 300, "n": 520, "k": 64}),  # below the declared range
            request({"m": 1, "n": N_HI + 8, "k": 128}),  # above it
            request({"m": 300, "n": 520, "k": 128}, contiguous=False),
        ],
    )
    assert not kernels.accepts(cell, request({"m": 300, "n": 520, "k": 128}, layout="NN"))
    assert not kernels.accepts(cell, request({"m": 300, "n": 520, "k": 128}, precision="fp16"))
