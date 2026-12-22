###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``grouped_gemm_variable_k``: the weight-gradient GEMM of ``grouped_gemm``'s backward, as a public op."""

import pytest
import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.ops import grouped_gemm, grouped_gemm_variable_k
from tests.pytorch.test_utils import get_tolerances

# The variable-K kernels grouped_gemm's backward runs, which test_grouped_gemm.py covers on gfx1250 too.
pytestmark = pytest.mark.gfx1250


@pytest.fixture(autouse=True)
def _default_dispatch():
    """The default backend and no auto-tune, whatever the environment sets."""
    GlobalBackendManager.set_grouped_gemm_backend(None)
    GlobalBackendManager.set_auto_tune(False)
    yield
    GlobalBackendManager.reset()


def _group_offs(group_lens: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.pad(group_lens.cumsum(0), (1, 0))


def _poison_freed_blocks(shape, dtype, device, n=8):
    """Free ``n`` blocks of ``shape`` holding NaN, so an output allocated next and left unwritten shows it."""
    blocks = [torch.full(shape, float("nan"), dtype=dtype, device=device) for _ in range(n)]
    del blocks


# Balanced; unbalanced and off the tile grid; empty groups first, in the middle and last, and a one-row group.
GROUP_LENS = [
    [512, 512, 512, 512],
    [1000, 24, 333, 711],
    [0, 384, 0, 0, 128, 511, 1, 0],
]


@pytest.mark.parametrize("group_lens_list", GROUP_LENS)
@pytest.mark.parametrize("M, N", [(256, 512), (320, 2880)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("trans_c", [False, True])
def test_matches_a_per_group_fp32_reference(group_lens_list, M, N, dtype, trans_c):
    device = "cuda"
    torch.manual_seed(0)
    G, rows = len(group_lens_list), sum(group_lens_list)
    group_lens = torch.tensor(group_lens_list, dtype=torch.int64, device=device)
    a = torch.randn(rows, M, dtype=dtype, device=device)
    b = torch.randn(rows, N, dtype=dtype, device=device)
    out_shape = (G, N, M) if trans_c else (G, M, N)
    _poison_freed_blocks(out_shape, dtype, device)

    out = grouped_gemm_variable_k(a, b, group_lens, trans_c=trans_c)

    assert out.shape == out_shape and out.dtype == dtype
    start = 0
    for g, n in enumerate(group_lens_list):
        msg = f"group {g} of {group_lens_list}, trans_c={trans_c}"
        if n == 0:
            assert torch.equal(out[g], torch.zeros_like(out[g])), f"{msg}: a group without rows must be zero"
        ref = a[start : start + n].float().T @ b[start : start + n].float()
        torch.testing.assert_close(
            out[g].float(), ref.T if trans_c else ref, **get_tolerances(dtype), msg=msg
        )
        start += n


@pytest.mark.parametrize(
    "group_lens_list, schedule",
    [
        ([1024, 1024, 1024, 1024], "static"),
        ([1000, 0, 2047, 711, 0, 338], "static"),
        ([1000, 24, 2047, 711, 976, 338], "work_steal"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("trans_b", [False, True])
def test_matches_the_grouped_gemm_weight_gradient_bitwise(group_lens_list, schedule, dtype, trans_b):
    """Called as grouped_gemm's backward calls its wgrad, the op gives ``b.grad`` bit for bit."""
    device = "cuda"
    torch.manual_seed(0)
    G, K, N = len(group_lens_list), 1024, 1024
    group_lens = torch.tensor(group_lens_list, dtype=torch.int64, device=device)
    group_offs = _group_offs(group_lens)
    a = torch.randn(sum(group_lens_list), K, dtype=dtype, device=device)
    b = torch.randn((G, N, K) if trans_b else (G, K, N), dtype=dtype, device=device, requires_grad=True)
    grad_out = torch.randn(a.size(0), N, dtype=dtype, device=device)

    grouped_gemm(a, b, group_lens, group_offs, trans_b=trans_b, schedule=schedule).backward(grad_out)
    grad_b = grouped_gemm_variable_k(a, grad_out, group_lens, group_offs, trans_c=trans_b, schedule=schedule)

    assert grad_b.shape == b.shape and grad_b.dtype == b.dtype
    assert torch.equal(grad_b, b.grad)


def test_picks_the_backend_the_grouped_gemm_backward_picks():
    """grouped_gemm's backward takes Triton for the wgrad by default, and a pinned backend otherwise: so does
    the op."""
    device = "cuda"
    torch.manual_seed(0)
    group_lens = torch.tensor([1024, 1024, 1024, 1024], device=device)
    a = torch.randn(4096, 512, dtype=torch.bfloat16, device=device)
    b = torch.randn(4, 768, 512, dtype=torch.bfloat16, device=device, requires_grad=True)
    grad_out = torch.randn(4096, 768, dtype=torch.bfloat16, device=device)

    def variable_k_picks(run):
        reset_dispatch_report()
        run()
        return {
            (r["backend"], r["source"])
            for r in dispatch_report()
            if r["dispatcher"] == "GroupedGEMMVariableKKernelDispatcher"
        }

    for backend, expected in ((None, ("TRITON", "default")), (BackendType.HIPBLASLT, ("HIPBLASLT", "user"))):
        GlobalBackendManager.set_grouped_gemm_backend(backend)
        backward = variable_k_picks(lambda: grouped_gemm(a, b, group_lens, trans_b=True).backward(grad_out))
        op = variable_k_picks(lambda: grouped_gemm_variable_k(a, grad_out, group_lens, trans_c=True))
        assert backward == op == {expected}, f"backend={backend}"


@pytest.mark.parametrize(
    "a_shape, b_shape, a_dtype, b_dtype",
    [
        ((64, 32, 1), (64, 16), torch.bfloat16, torch.bfloat16),
        ((64, 32), (63, 16), torch.bfloat16, torch.bfloat16),
        ((64, 32), (64, 16), torch.float32, torch.float32),
        ((64, 32), (64, 16), torch.bfloat16, torch.float16),
    ],
    ids=["a-3d", "rows-differ", "fp32", "mixed-dtypes"],
)
def test_rejects_bad_operands(a_shape, b_shape, a_dtype, b_dtype):
    a = torch.zeros(a_shape, dtype=a_dtype, device="cuda")
    b = torch.zeros(b_shape, dtype=b_dtype, device="cuda")
    with pytest.raises(ValueError, match="grouped_gemm_variable_k"):
        grouped_gemm_variable_k(a, b, torch.tensor([32, 32], device="cuda"))


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda lens, offs: dict(group_lens=lens.int()), id="int32-group-lens"),
        pytest.param(lambda lens, offs: dict(group_lens=lens.view(1, 2)), id="2d-group-lens"),
        pytest.param(lambda lens, offs: dict(group_lens=lens, group_offs=offs[:2]), id="short-group-offs"),
        pytest.param(lambda lens, offs: dict(group_lens=lens, group_offs=offs.int()), id="int32-group-offs"),
        pytest.param(lambda lens, offs: dict(group_lens=lens.cpu()), id="cpu-group-lens"),
        pytest.param(
            lambda lens, offs: dict(group_lens=lens, schedule="work_steal", num_cu=64), id="work-steal-num-cu"
        ),
    ],
)
def test_rejects_bad_group_arguments(bad):
    a = torch.zeros(64, 32, dtype=torch.bfloat16, device="cuda")
    b = torch.zeros(64, 16, dtype=torch.bfloat16, device="cuda")
    lens = torch.tensor([32, 32], device="cuda")
    with pytest.raises(ValueError, match="grouped_gemm_variable_k"):
        grouped_gemm_variable_k(a, b, **bad(lens, _group_offs(lens)))


def test_rejects_cpu_tensors():
    a = torch.zeros(64, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        grouped_gemm_variable_k(a, torch.zeros(64, 16, dtype=torch.bfloat16), torch.tensor([32, 32]))
