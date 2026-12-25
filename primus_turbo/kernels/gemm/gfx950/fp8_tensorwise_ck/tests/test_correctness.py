###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/fp8_tensorwise_ck against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/fp8_tensorwise_ck

Needs one gfx950 GPU, torch, and either hipcc with the 3rdparty/composable_kernel submodule (the
Cell is built on first use, which takes minutes) or a shipped build; skipped with the reason
otherwise.
"""

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.kernels import _build  # noqa: E402
from primus_turbo.kernels.gemm._harness import gemm_fp8_tensorwise as harness  # noqa: E402

KERNEL = "gemm/gfx950/fp8_tensorwise_ck"
CELL = kernels.by_id(KERNEL)
_HEADERS = (
    CELL.root.parent / "3rdparty" / "composable_kernel" / "include" / "ck_tile" / "ops" / "gemm_quant.hpp"
)
if _build.built(CELL) is None and (_build.hipcc() is None or not _HEADERS.is_file()):
    pytest.skip(
        "needs a build of this Cell, or hipcc and the 3rdparty/composable_kernel submodule",
        allow_module_level=True,
    )

LAYOUTS = ("NT", "NN", "TN")
ENTRY = {layout: kernels.entry(KERNEL, layout.lower()) for layout in LAYOUTS}
SHAPES = [
    (256, 256, 128),  # one tile of the 256 x 256 x 128 configuration
    (512, 1024, 256),
    (252, 264, 160),  # n a multiple of neither 128 nor 256, k not a multiple of 128, m of no tile
    (4, 8, 32),
    (300, 384, 96),  # n a multiple of 128
    (1000, 3000, 512),
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (4096, 4096, 4096),
]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape, layout):
    m, n, k = shape
    result = harness.check(ENTRY[layout], {"m": m, "n": n, "k": k}, layout)
    assert result["status"] == "pass", result


def test_tn_takes_a_k_that_is_no_multiple_of_32():
    result = harness.check(ENTRY["TN"], {"m": 300, "n": 520, "k": 100}, "TN")
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", ("NT", "NN"))
def test_nt_and_nn_take_an_m_of_no_tile(layout):
    for m in (1, 3, 255, 257):
        result = harness.check(ENTRY[layout], {"m": m, "n": 264, "k": 96}, layout)
        assert result["status"] == "pass", (m, result)


def _operands(layout="NT", m=256, n=48, k=64):
    a, a_scale_inv, b, b_scale_inv = harness.inputs({"m": m, "n": n, "k": k}, layout)
    out = torch.full((m, n), 7.0, dtype=torch.bfloat16, device=a.device)
    return a, a_scale_inv, b, b_scale_inv, out


def test_refuses_what_is_outside_the_contract():
    a, a_scale_inv, b, b_scale_inv, out = _operands()
    wide = torch.zeros((256, 128), dtype=a.dtype, device=a.device)
    refused = {
        "k that is not a multiple of 32, NT": ("NT", _operands(k=40)),
        "k that is not a multiple of 32, NN": ("NN", _operands("NN", k=40)),
        "n that is not a multiple of 8, NT": ("NT", _operands(n=44)),
        "n that is not a multiple of 8, TN": ("TN", _operands("TN", n=7)),
        "m that is not a multiple of 4, TN": ("TN", _operands("TN", m=254)),
        "an operand that is not contiguous": ("NT", (wide[:, ::2], a_scale_inv, b, b_scale_inv, out)),
        "a bf16 operand": ("NT", (a.to(torch.bfloat16), a_scale_inv, b, b_scale_inv, out)),
        "an fp16 output": ("NT", (a, a_scale_inv, b, b_scale_inv, out.to(torch.float16))),
        "a scale of two elements": ("NT", (a, torch.ones(2, device=a.device), b, b_scale_inv, out)),
        "k that does not agree": ("NT", (a, a_scale_inv, b[:, :32].contiguous(), b_scale_inv, out)),
        "an output of another shape": ("NT", (a, a_scale_inv, b, b_scale_inv, out[:, :-2].contiguous())),
        "operands that are not on a GPU": (
            "NT",
            tuple(t.cpu() for t in (a, a_scale_inv, b, b_scale_inv, out)),
        ),
    }
    for what, (layout, operands) in refused.items():
        with pytest.raises(ValueError):
            ENTRY[layout](*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        if operands[4].dtype == torch.bfloat16:
            assert (operands[4] == 7.0).all(), f"wrote to the output of {what}"


def test_supports_agrees_with_the_kernel():
    cases = [  # (layout, m, n, k, contiguous)
        ("NT", 256, 48, 64, True),
        ("NN", 256, 48, 64, True),
        ("TN", 256, 48, 64, True),
        ("NT", 256, 48, 40, True),
        ("NN", 256, 48, 40, True),
        ("TN", 256, 48, 40, True),
        ("NT", 255, 48, 64, True),
        ("TN", 254, 48, 64, True),
        ("NT", 256, 44, 64, True),
        ("TN", 256, 47, 64, True),
    ]
    for layout, m, n, k, contiguous in cases:
        request = kernels.request(CELL, {"m": m, "n": n, "k": k}, layout, contiguous=contiguous)
        try:
            ENTRY[layout](*_operands(layout, m, n, k))
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        assert taken == kernels.accepts(CELL, request), request
    assert not kernels.accepts(CELL, kernels.request(CELL, {"m": 256, "n": 48, "k": 64}, contiguous=False))
