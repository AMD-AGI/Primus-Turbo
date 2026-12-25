###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/mxfp8_nt_hipblaslt against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/mxfp8_nt_hipblaslt

Needs one gfx950 GPU, torch and hipcc (the library is built on first use) or a shipped build; skipped with the reason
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
from primus_turbo.kernels.gemm._harness import gemm_mxfp8 as harness  # noqa: E402

KERNEL = "gemm/gfx950/mxfp8_nt_hipblaslt"
CELL = kernels.by_id(KERNEL)
if _build.built(CELL) is None and _build.hipcc() is None:
    pytest.skip("needs hipcc to build the Cell, or a shipped build", allow_module_level=True)

ENTRY = kernels.entry(KERNEL)
KMIN, HI = 128, 16384  # the claimed range: m and n in [16, HI], k in [KMIN, HI]
CORNERS = [(m, n, k) for m in (16, HI) for n in (16, HI) for k in (KMIN, HI)]
SHAPES = [
    (256, 256, 512),  # one tile
    (16, 16, KMIN),
    (48, 80, KMIN + 128),  # less than a tile in m and n
    (272, 1008, 640),  # m and n of no tile
    (1008, 3024, 512),
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


@pytest.mark.parametrize("shape", SHAPES + CORNERS, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    m, n, k = shape
    result = harness.check(ENTRY, {"m": m, "n": n, "k": k})
    assert result["status"] == "pass", result


@pytest.mark.parametrize("out_precision", ["bf16", "fp16"])
@pytest.mark.parametrize("precision", CELL.precisions)
@pytest.mark.parametrize("shape", [(256, 256, 512), (272, 1008, 640), (2048, 4096, 4096)], ids=str)
def test_every_format_and_output(shape, precision, out_precision):
    m, n, k = shape
    result = harness.check(ENTRY, {"m": m, "n": n, "k": k}, precision=precision, form={"out": out_precision})
    assert result["status"] == "pass", result


def _operands(m=256, n=48, k=512):
    a, a_scale, b, b_scale = harness.inputs({"m": m, "n": n, "k": k})
    out = torch.full((m, n), 7.0, dtype=torch.bfloat16, device=a.device)
    return a, a_scale, b, b_scale, out


def test_refuses_what_is_outside_the_contract():
    a, a_scale, b, b_scale, out = _operands()
    wide = torch.zeros((256, 1024), dtype=a.dtype, device=a.device)
    refused = {
        "m that is not a multiple of 16": _operands(m=40),
        "n that is not a multiple of 16": _operands(n=40),
        "k that is not a multiple of 128": _operands(k=KMIN + 32),
        "k below the range": _operands(k=KMIN - 128) if KMIN > 128 else _operands(k=96),
        "an operand that is not contiguous": (wide[:, ::2], a_scale, b, b_scale, out),
        "a bf16 operand": (a.to(torch.bfloat16), a_scale, b, b_scale, out),
        "an fp32 output": (a, a_scale, b, b_scale, out.to(torch.float32)),
        "a scale of bytes": (a, a_scale.view(torch.uint8), b, b_scale, out),
        "a scale of another shape": (a, a_scale[:, :-1].contiguous(), b, b_scale, out),
        "an output of another shape": (a, a_scale, b, b_scale, out[:, :-2].contiguous()),
        "operands that are not on a GPU": tuple(t.cpu() for t in (a, a_scale, b, b_scale, out)),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            ENTRY(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        if operands[4].dtype == torch.bfloat16:
            assert (operands[4] == 7.0).all(), f"wrote to the output of {what}"


def test_supports_agrees_with_the_kernel():
    for m, n, k in ((256, 48, 512), (40, 48, 512), (256, 40, 512), (256, 48, KMIN + 32), (16, 16, KMIN)):
        request = kernels.request(CELL, {"m": m, "n": n, "k": k})
        try:
            ENTRY(*_operands(m, n, k))
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        assert taken == kernels.accepts(CELL, request), request
    assert not kernels.accepts(CELL, kernels.request(CELL, {"m": 256, "n": 48, "k": 512}, contiguous=False))
