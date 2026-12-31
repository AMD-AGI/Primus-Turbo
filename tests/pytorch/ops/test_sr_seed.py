###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Seeds of MXFP4 stochastic rounding (SR).

* A base seed set with ``set_sr_seed`` replays the same SR codes, launch for launch.
* Another rank, run seed or iteration (``sr_step_seed``) draws different codes, and so does
  another ``RANK`` when no base seed is set.
* Why it matters: SR errors of identical bits on every data-parallel rank are correlated, so
  they do not average out in the gradient all-reduce; decorrelated bits do.
"""

import json
import os
import subprocess
import sys

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp4_support,
)
from primus_turbo.pytorch.ops import (
    dequantize_fp4,
    quantize_fp4,
    quantize_fp4_with_trans,
    set_sr_seed,
    sr_step_seed,
)
from primus_turbo.pytorch.ops.quantization.fp8_fp4 import _splitmix64

_SR = ScalingRecipe(use_sr=True)
_MX = dict(granularity=ScalingGranularity.MX_BLOCKWISE, block_size=MXFP4_BLOCK_SIZE)


def _require_mxfp4():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    supported, reason = check_mxfp4_support()
    if not supported:
        pytest.skip(reason)


def _x(seed=0, rows=256, cols=1024, dtype=torch.bfloat16):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((rows, cols), device="cuda", dtype=torch.float32, generator=g).to(dtype)


def _codes_single(x):
    """Single-direction quantizer (HIP kernel): the FP4 codes."""
    out, _ = quantize_fp4(x, turbo.float4_e2m1fn_x2, axis=1, scaling_recipe=_SR, **_MX)
    return (out.view(torch.uint8).clone(),)


def _codes_dual(x):
    """Dual quantizer, SR in both directions (FlyDSL for eligible bf16 shapes, else HIP)."""
    out = quantize_fp4_with_trans(
        x, turbo.float4_e2m1fn_x2, scaling_recipe=_SR, scaling_recipe_for_trans=_SR, **_MX
    )
    return out[0].view(torch.uint8).clone(), out[2].view(torch.uint8).clone()


_QUANTIZERS = [
    pytest.param(_codes_single, torch.bfloat16, id="single-bf16"),
    pytest.param(_codes_dual, torch.bfloat16, id="dual-bf16"),
    pytest.param(_codes_dual, torch.float16, id="dual-fp16"),
]


def _same(a, b):
    return all(torch.equal(u, v) for u, v in zip(a, b))


def _next_seed():
    return torch.ops.primus_turbo_cpp_extension.sr_next_seed() & 0xFFFFFFFF


def _expected_seed(base, k):
    """The seed of SR launch k after base was set (sr_seed.cu)."""
    return _splitmix64((base & ((1 << 64) - 1)) ^ _splitmix64(k)) >> 32


def test_sr_step_seed():
    seeds = {sr_step_seed(s, r, i) for s in (1, 2) for r in range(64) for i in range(64)}
    assert len(seeds) == 2 * 64 * 64, "distinct per (run seed, rank, iteration)"
    assert all(0 <= s < 1 << 64 for s in seeds)
    assert sr_step_seed(5, 6, 7) == sr_step_seed(5, 6, 7)


@pytest.mark.deterministic
@pytest.mark.parametrize("quant, dtype", _QUANTIZERS)
def test_same_seed_replays_the_same_codes(quant, dtype):
    _require_mxfp4()
    x = _x(dtype=dtype)
    set_sr_seed(sr_step_seed(1234, 3, 100))
    first = [quant(x) for _ in range(3)]
    set_sr_seed(sr_step_seed(1234, 3, 100))
    again = [quant(x) for _ in range(3)]
    for a, b in zip(first, again):
        assert _same(a, b), "the same base seed must replay the same SR codes, launch for launch"
    assert not _same(first[0], first[1]), "consecutive launches must draw different bits"
    # The top bit set: passed through as a signed int64 and accepted.
    set_sr_seed((1 << 64) - 1)


@pytest.mark.parametrize("quant, dtype", _QUANTIZERS)
@pytest.mark.parametrize(
    "other",
    [(1234, 4, 100), (1235, 3, 100), (1234, 3, 101)],
    ids=["other-rank", "other-run-seed", "next-iteration"],
)
def test_other_rank_seed_or_iteration_draws_differently(quant, dtype, other):
    _require_mxfp4()
    x = _x(1, dtype=dtype)
    set_sr_seed(sr_step_seed(1234, 3, 100))
    a = quant(x)
    set_sr_seed(sr_step_seed(*other))
    b = quant(x)
    assert not _same(a, b)


_FIRST_SR_LAUNCH = """
import hashlib, torch
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import MXFP4_BLOCK_SIZE, ScalingGranularity, ScalingRecipe
from primus_turbo.pytorch.ops import quantize_fp4
g = torch.Generator(device="cuda").manual_seed(0)
x = torch.randn((256, 1024), device="cuda", generator=g).to(torch.bfloat16)
out, _ = quantize_fp4(x, turbo.float4_e2m1fn_x2, granularity=ScalingGranularity.MX_BLOCKWISE,
                      block_size=MXFP4_BLOCK_SIZE, axis=1, scaling_recipe=ScalingRecipe(use_sr=True))
print(hashlib.sha256(out.view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
"""


def _first_sr_launch(rank):
    env = dict(os.environ)
    env.pop("RANK", None)
    if rank is not None:
        env["RANK"] = str(rank)
    out = subprocess.run(
        [sys.executable, "-c", _FIRST_SR_LAUNCH], env=env, capture_output=True, text=True, timeout=600
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def test_default_seed_differs_per_rank():
    """Without set_sr_seed, processes with different RANK draw different SR bits; same RANK, same bits."""
    _require_mxfp4()
    r0, r1, r1_again, unset = (_first_sr_launch(r) for r in (0, 1, 1, None))
    assert r0 != r1
    assert r1 == r1_again
    assert unset == r0, "RANK unset behaves as rank 0"


def test_decorrelated_sr_errors_average_out_in_all_reduce():
    """N emulated data-parallel ranks quantize the same gradient with SR and average it.

    With the same SR bits on every rank (one seed for all) the N copies are identical and the
    mean keeps the full error of one copy; with per-rank seeds the errors are independent and
    the error of the mean shrinks like 1/sqrt(N).
    """
    _require_mxfp4()
    n_ranks = 8
    x = _x(2, rows=512, cols=2048)
    exact = x.float()

    def all_reduced_error(seed_of_rank):
        acc = torch.zeros_like(exact)
        for r in range(n_ranks):
            set_sr_seed(seed_of_rank(r))
            q, s = quantize_fp4(x, turbo.float4_e2m1fn_x2, axis=1, scaling_recipe=_SR, **_MX)
            acc += dequantize_fp4(q, torch.float32, axis=1, scale_inv=s, scaling_recipe=_SR, **_MX)
        return (acc / n_ranks - exact).norm().item() / exact.norm().item()

    correlated = all_reduced_error(lambda r: sr_step_seed(0, 0, 0))
    decorrelated = all_reduced_error(lambda r: sr_step_seed(0, r, 0))
    # Independent errors: ratio ~ 1/sqrt(8) = 0.35.
    assert decorrelated < 0.5 * correlated, (correlated, decorrelated)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_set_sr_seed_survives_torch_compile(backend):
    """A compiled step that calls set_sr_seed must set the seed on every call, not only while
    being traced: a traced op without tensor outputs would be dropped from the graph."""
    torch._dynamo.reset()

    def step(x, seed):
        set_sr_seed(seed)
        return x * 2

    compiled = torch.compile(step, backend=backend)
    x = torch.ones(8)
    compiled(x, 77)  # compiles
    set_sr_seed(999)
    compiled(x, 77)  # runs the compiled code
    assert _next_seed() == _expected_seed(77, 0)


def test_launches_without_sr_do_not_advance_the_seed():
    _require_mxfp4()
    x = _x(3)
    set_sr_seed(42)
    quantize_fp4(x, turbo.float4_e2m1fn_x2, axis=1, scaling_recipe=ScalingRecipe(), **_MX)
    quantize_fp4_with_trans(x, turbo.float4_e2m1fn_x2, **_MX)
    assert _next_seed() == _expected_seed(42, 0)
    _codes_single(x)
    assert _next_seed() == _expected_seed(42, 2)


_DEFAULT_BASE = """
import json, os, sys
import torch
import primus_turbo.pytorch  # loads the library before the launcher variables are set
os.environ.update(json.loads(sys.argv[1]))
print("seed", torch.ops.primus_turbo_cpp_extension.sr_next_seed())
"""

_LAUNCHER_VARS = (
    "RANK",
    "OMPI_COMM_WORLD_RANK",
    "PMIX_RANK",
    "PMI_RANK",
    "SLURM_PROCID",
    "MV2_COMM_WORLD_RANK",
)


@pytest.mark.parametrize(
    "env, rank",
    [
        ({"RANK": "5"}, 5),
        ({"OMPI_COMM_WORLD_RANK": "3"}, 3),
        ({"PMI_RANK": "6"}, 6),
        ({"SLURM_PROCID": "2"}, 2),
        ({"RANK": "7", "SLURM_PROCID": "2"}, 7),
        ({"RANK": "", "SLURM_PROCID": "4"}, 4),
        ({"RANK": "x1", "OMPI_COMM_WORLD_RANK": "9"}, 9),
        ({}, 0),
    ],
    ids=["rank", "ompi", "pmi", "slurm", "rank-first", "empty-rank", "bad-rank", "none"],
)
def test_default_base_seed_is_the_rank_read_at_the_first_sr_launch(env, rank):
    """Without set_sr_seed the base is the global rank, read when the first seed is drawn: a
    launcher that sets the variable after importing primus_turbo is still seen."""
    clean = {k: v for k, v in os.environ.items() if k not in _LAUNCHER_VARS}
    out = subprocess.run(
        [sys.executable, "-c", _DEFAULT_BASE, json.dumps(env)],
        env=clean,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("seed ")][-1]
    assert int(line.split()[1]) & 0xFFFFFFFF == _expected_seed(rank, 0)
