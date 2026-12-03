###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""RL attention training (forward + backward) over packed documents of very different lengths, on
each backend: views of a fused QKV projection give the bits of contiguous copies; repeated runs
give equal bits; and the results stay close to an fp32 reference.

Accuracy bound for out / dq / dk / dv: 2.5x the largest error of the same attention written in plain
PyTorch at bf16 (on the same bf16 inputs, against fp32), plus 2e-3 of the reference's largest
magnitude. dsink: 1e-4 relative L2 error with DSINK=exact, 1e-2 with DSINK=fast (from the bf16
output). FLYDSL's dsink misses 1e-4 (3e-4 to 9e-4): its forward sums the bf16-rounded probabilities
into the row sum, so the LSE the backward rebuilds P from is off by that rounding (a known issue;
strict xfail until fixed).

Masks "causal" / "w128" / "mixed" pass visibility intervals (the Triton RL backward); "causal-builtin"
/ "w128-builtin" are the same attention without a mask (on gfx950 Turbo's FlyDSL varlen backward).
"""

import random
from dataclasses import dataclass
from typing import Dict, Optional

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.ops.attention.rl_attention import create_block_mask, rl_flash_attn_varlen_func
from tests.pytorch.ops.rl_engine import _mixed_visibility
from tests.pytorch.ref.rl_attention_ref import rl_attention_ref

BACKENDS = ["TRITON"] + (["FLYDSL"] if is_gfx950() else [])
SHAPES = {
    "llama3": (32, 8, 128),
    "gpt-oss": (64, 8, 64),
    "llama3-tp4": (8, 2, 128),
    "gpt-oss-tp8": (8, 1, 64),
    "group3": (12, 4, 64),
    "mqa-d128": (16, 1, 128),
}
DOC_LENS = (1, 64, 333, 1030, 2500)
MASKS = ("causal", "w128", "mixed", "causal-builtin", "w128-builtin")
BUILTIN_WINDOW = {"causal-builtin": -1, "w128-builtin": 127}
GRADS = ("dq", "dk", "dv", "dsink")


@dataclass
class Pack:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    sinks: torch.Tensor
    grad_out: torch.Tensor
    cu: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    window: Optional[int]  # the kernel call's window_left without a mask; None = pass lo / hi

    @property
    def scale(self):
        return self.q.shape[-1] ** -0.5


def make_pack(heads, mask, seed, *, fused) -> Pack:
    hq, hkv, d = heads
    torch.manual_seed(seed)
    rng = random.Random(seed)
    starts = torch.tensor([0, *torch.tensor(DOC_LENS).cumsum(0).tolist()], dtype=torch.int32)
    total = int(starts[-1])
    proj = torch.randn(total, hq + 2 * hkv, d, device="cuda")
    proj[:, :hq] *= 1.4
    proj = proj.bfloat16()
    parts = proj.split([hq, hkv, hkv], dim=1)
    q, k, v = parts if fused else (p.contiguous() for p in parts)
    lo = torch.empty(total, dtype=torch.int32)
    hi = torch.empty(total, dtype=torch.int32)
    base = mask.removesuffix("-builtin")
    for a, n in zip(starts.tolist(), DOC_LENS):
        if base == "mixed":
            dlo, dhi, _ = _mixed_visibility(n, n, rng)
        else:
            dhi = torch.arange(n, dtype=torch.int32)
            dlo = (dhi - 127).clamp(min=0) if base == "w128" else torch.zeros(n, dtype=torch.int32)
        lo[a : a + n], hi[a : a + n] = dlo + a, dhi + a
    return Pack(q, k, v, torch.randn(hq, device="cuda") * 2.0, torch.randn(total, hq, d, device="cuda").bfloat16(),
                starts.cuda(), lo.cuda(), hi.cuda(), BUILTIN_WINDOW.get(mask))  # fmt: skip


def run_kernel(pack: Pack, backend: str, dsink: str = "fast") -> Dict[str, torch.Tensor]:
    q, k, v, s = (t.detach().requires_grad_() for t in (pack.q, pack.k, pack.v, pack.sinks))
    longest = max(DOC_LENS)
    if pack.window is None:
        attention = dict(block_mask=create_block_mask(pack.lo, pack.hi))
    else:
        attention = dict(window_left=pack.window)
    out = rl_flash_attn_varlen_func(q, k, v, pack.cu, pack.cu, longest, longest, pack.scale, sinks=s,
                                    kernel_options={"BACKEND": backend, "DSINK": dsink}, **attention)  # fmt: skip
    out.backward(pack.grad_out)
    return dict(out=out.detach(), dq=q.grad, dk=k.grad, dv=v.grad, dsink=s.grad)


def run_reference(pack: Pack, dtype) -> Dict[str, torch.Tensor]:
    q, k, v = (t.detach().to(dtype).requires_grad_() for t in (pack.q, pack.k, pack.v))
    s = pack.sinks.detach().clone().requires_grad_()
    out = rl_attention_ref(q, k, v, pack.cu, pack.cu, pack.scale, pack.lo, pack.hi, s, dtype=dtype)
    out.backward(pack.grad_out.to(dtype))
    return {name: t.detach().float() for name, t in dict(out=out, dq=q.grad, dk=k.grad, dv=v.grad, dsink=s.grad).items()}


def _needs(backend, heads):
    if backend == "FLYDSL" and heads[2] not in (64, 128):
        pytest.skip("FLYDSL takes D 64 / 128")


@pytest.mark.parametrize("mask", ["w128", "w128-builtin"])
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_fused_qkv_views_give_contiguous_bits(backend, shape, mask):
    _needs(backend, SHAPES[shape])
    views = run_kernel(make_pack(SHAPES[shape], mask, 3, fused=True), backend)
    copies = run_kernel(make_pack(SHAPES[shape], mask, 3, fused=False), backend)
    assert [n for n in views if not torch.equal(views[n], copies[n])] == []


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_repeated_runs_give_equal_bits(backend, shape, mask):
    _needs(backend, SHAPES[shape])
    pack = make_pack(SHAPES[shape], mask, 4, fused=False)
    first = run_kernel(pack, backend)
    for _ in range(2):
        again = run_kernel(pack, backend)
        assert [n for n in first if not torch.equal(first[n], again[n])] == [], "a run changed the bits"


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_close_to_fp32(backend, shape, mask):
    _needs(backend, SHAPES[shape])
    pack = make_pack(SHAPES[shape], mask, 5, fused=False)
    got, exact, plain = run_kernel(pack, backend), run_reference(pack, torch.float32), run_reference(pack, torch.bfloat16)
    over = {}
    for name in ("out", "dq", "dk", "dv"):
        error = (got[name].float() - exact[name]).abs().max().item()
        allowed = 2.5 * (plain[name] - exact[name]).abs().max().item() + 2e-3 * exact[name].abs().max().item()
        if error > allowed:
            over[name] = f"{error:.3e} > {allowed:.3e}"
    assert not over, over


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_dsink_close_to_fp32(request, backend, shape, mask):
    _needs(backend, SHAPES[shape])
    if backend == "FLYDSL":
        request.applymarker(pytest.mark.xfail(strict=True, reason="FLYDSL's LSE comes from a bf16-rounded row sum"))
    pack = make_pack(SHAPES[shape], mask, 5, fused=False)
    got, exact = run_kernel(pack, backend, "exact")["dsink"].float(), run_reference(pack, torch.float32)["dsink"]
    relative = ((got - exact).norm() / exact.norm()).item()
    assert relative <= 1e-4, f"dsink relative L2 error {relative:.3e}"


@pytest.mark.parametrize("mask", list(BUILTIN_WINDOW))
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("backend", BACKENDS)
def test_fast_dsink_close_to_fp32(backend, shape, mask):
    _needs(backend, SHAPES[shape])
    pack = make_pack(SHAPES[shape], mask, 5, fused=False)
    got, exact = run_kernel(pack, backend, "fast")["dsink"].float(), run_reference(pack, torch.float32)["dsink"]
    relative = ((got - exact).norm() / exact.norm()).item()
    assert relative <= 1e-2, f"dsink relative L2 error {relative:.3e}"
