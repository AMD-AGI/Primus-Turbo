###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/fp8_tensorwise_hipblaslt against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/fp8_tensorwise_hipblaslt

Needs one gfx950 GPU, torch and hipcc (the library is built on first use) or a shipped build;
skipped with the reason otherwise.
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

KERNEL = "gemm/gfx950/fp8_tensorwise_hipblaslt"
CELL = kernels.by_id(KERNEL)
if _build.built(CELL) is None and _build.hipcc() is None:
    pytest.skip("needs hipcc to build the Cell, or a shipped build", allow_module_level=True)

LAYOUTS = ("NT", "NN", "TN")
ENTRY = {layout: kernels.entry(KERNEL, layout.lower()) for layout in LAYOUTS}
LO, HI = 1, 16384  # the claimed range of m, n and k
CORNERS = [(m, n, k) for m in (LO, HI) for n in (LO, HI) for k in (LO, HI)]
SHAPES = [
    (256, 256, 64),
    (255, 257, 63),
    (33, 65, 17),
    (7, 3, 5),  # every dimension different and odd: a swapped dimension cannot pass
    (1000, 3000, 500),
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES + CORNERS, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape, layout):
    m, n, k = shape
    result = harness.check(ENTRY[layout], {"m": m, "n": n, "k": k}, layout)
    assert result["status"] == "pass", result


def _operands(layout="NT", m=256, n=48, k=64):
    a, a_scale_inv, b, b_scale_inv = harness.inputs({"m": m, "n": n, "k": k}, layout)
    out = torch.full((m, n), 7.0, dtype=torch.bfloat16, device=a.device)
    return a, a_scale_inv, b, b_scale_inv, out


def test_refuses_what_is_outside_the_contract():
    a, a_scale_inv, b, b_scale_inv, out = _operands()
    wide = torch.zeros((256, 128), dtype=a.dtype, device=a.device)
    refused = {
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
    for layout in LAYOUTS:
        for m, n, k in ((256, 48, 64), (255, 47, 33), (1, 1, 1)):
            request = kernels.request(CELL, {"m": m, "n": n, "k": k}, layout)
            assert kernels.accepts(CELL, request), request
            ENTRY[layout](*_operands(layout, m, n, k))
            torch.cuda.synchronize()
    assert not kernels.accepts(CELL, kernels.request(CELL, {"m": 256, "n": 48, "k": 64}, contiguous=False))
