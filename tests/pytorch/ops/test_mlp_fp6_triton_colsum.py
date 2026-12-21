###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The ``triton_colsum`` option of the MXFP6 MLP ops ``mlp_fp6`` and ``mlp_proj_fp6``: fc1's bias gradient finished with one
Triton column sum of the packer's fp32 partials. CPU checks of the plumbing and of the helper with the Triton kernel
replaced by a torch stand-in, and a GPU check of the kernel."""

import importlib

import pytest
import torch

pytest.importorskip("triton")

from primus_turbo.pytorch.core.utils import is_gfx950  # noqa: E402

BF16 = torch.bfloat16


class _TorchColsum:
    """Stand-in for ``colsum_kernel[grid](src, out, n_rows, n_cols, ...)``: out = src.sum(0) in out's dtype."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(src, out, n_rows, n_cols, **kw):
            self.calls.append((grid, tuple(src.shape), out.dtype, kw))
            out.copy_(src.sum(0))

        return launch


def test_fc1_bias_grad_matches_the_eager_sum(monkeypatch):
    from primus_turbo.pytorch.kernels.gemm import fp6_a6w6_kernel_set as a6w6set

    stand_in = _TorchColsum()
    monkeypatch.setattr(a6w6set, "colsum_kernel", stand_in)
    parts = torch.randn(256, 192)
    eager = a6w6set.fc1_bias_grad(parts, BF16, False)
    assert not stand_in.calls  # the default path never touches the Triton kernel
    fused = a6w6set.fc1_bias_grad(parts, BF16, True)
    assert fused.dtype == BF16 and fused.shape == (192,)
    torch.testing.assert_close(fused, eager, rtol=0, atol=0)
    ((grid, src_shape, out_dtype, kw),) = stand_in.calls
    assert grid == (3,) and src_shape == (256, 192) and out_dtype == BF16 and kw["BLOCK_C"] == 64


@pytest.mark.parametrize("which", ["mlp_fp6", "mlp_proj_fp6"])
def test_triton_colsum_reaches_the_backward_op(monkeypatch, which):
    """The autograd function hands ``triton_colsum`` to the backward op and returns one gradient per forward input."""
    # not ``import primus_turbo.pytorch.ops.mlp_fp6 as ...``: the package binds the function of that name
    ops_mlp = importlib.import_module("primus_turbo.pytorch.ops.mlp_fp6")
    ops_proj = importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6")

    seen = {}
    m, k, f, h = 4, 8, 12, 8

    if which == "mlp_fp6":
        mod, fn = ops_mlp, ops_mlp.FP6MLPMXFunction

        def fwd(x, w1, b1, w2, l1, l2, want_grad, backend):
            return (
                x @ w1.t() @ w2.t(),
                torch.zeros(m, f),
                *(torch.zeros(1) for _ in range(8)),
            )  # out, y1, 8 blobs

        def bwd(grad_out, *rest):
            seen["flag"] = rest[-1]  # triton_colsum, after w1_to_main_grad and w2_to_main_grad
            empty = torch.zeros(0, dtype=torch.uint8)
            return (
                torch.zeros(m, k),
                torch.zeros(f, k),
                torch.zeros(f, dtype=BF16),
                torch.zeros(h, f),
                *(empty.clone() for _ in range(4)),
            )

        monkeypatch.setattr(mod, "mlp_fp6_fwd_impl", fwd)
        monkeypatch.setattr(mod, "mlp_fp6_bwd_impl", bwd)
        ins = [torch.randn(m, k, requires_grad=True), torch.randn(f, k, requires_grad=True)]
        ins += [torch.zeros(f, dtype=BF16, requires_grad=True), torch.randn(h, f, requires_grad=True)]
        args = (*ins, "a", "b", None)
    else:
        mod, fn = ops_proj, ops_proj.FP6MLPProjMXFunction
        monkeypatch.setattr(mod, "mlp_proj_fp6_pack_x", lambda x, layouts, want_grad: (x, x, x, x))

        def fwd(*a):
            return (
                torch.zeros(m, h),
                torch.zeros(m, h),
                torch.zeros(m, f),
                *(torch.zeros(1) for _ in range(10)),
            )

        def bwd(grad_out, *rest):
            seen["flag"] = rest[
                -4
            ]  # triton_colsum, then w1_to_main_grad, w_o_to_main_grad and w_2_to_main_grad
            empty = torch.zeros(0, dtype=torch.uint8)
            return (
                torch.zeros(m, k),
                torch.zeros(f, k),
                torch.zeros(f, dtype=BF16),
                torch.zeros(m, 8),
                torch.zeros(h, 8),
                torch.zeros(h, f),
                *(empty.clone() for _ in range(6)),
            )

        monkeypatch.setattr(mod, "mlp_proj_fp6_fwd_impl", fwd)
        monkeypatch.setattr(mod, "mlp_proj_fp6_bwd_impl", bwd)
        ins = [torch.randn(m, k, requires_grad=True), torch.randn(f, k, requires_grad=True)]
        ins += [torch.zeros(f, dtype=BF16, requires_grad=True), torch.randn(m, 8, requires_grad=True)]
        ins += [torch.randn(h, 8, requires_grad=True), torch.randn(h, f, requires_grad=True)]
        layouts = (
            "aiter,aiter,aiter"  # the backward reads the layouts' packs to decide what the two halves share
        )
        args = (
            *ins,
            layouts,
            layouts,
            layouts,
            None,
            False,
        )  # ..., default_backend, merged_act_pack; triton_colsum is the next one

    for flag in (True, False):
        seen.clear()
        out = fn.apply(*args, flag)
        out.sum().backward()
        assert seen["flag"] is flag


def test_default_of_the_op_schemas_is_off():
    for op in (torch.ops.primus_turbo.mlp_fp6_bwd_impl, torch.ops.primus_turbo.mlp_proj_fp6_bwd_impl):
        schema = op.default._schema
        colsum = next(arg for arg in schema.arguments if arg.name == "triton_colsum")
        assert colsum.default_value is False


@pytest.mark.skipif(not (torch.cuda.is_available() and is_gfx950()), reason="needs a gfx950 GPU")
def test_fc1_bias_grad_triton_colsum_matches_the_eager_sum_on_the_gpu():
    from primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set import fc1_bias_grad

    parts = torch.randn(256, 12288, device="cuda")
    eager = fc1_bias_grad(parts, BF16, False)
    fused = fc1_bias_grad(parts, BF16, True)
    assert fused.dtype == BF16 and fused.shape == eager.shape
    # the same fp32 sums in another order, rounded once to bf16: both within 2**-7 times the largest absolute column sum
    # of the exact sum; in a column whose partial sums cancel they can be more than one bf16 step apart
    ref = parts.double().sum(0)
    assert (fused.double() - ref).abs().max() <= 2**-7 * ref.abs().max()
    assert (eager.double() - ref).abs().max() <= 2**-7 * ref.abs().max()
