###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx950 FlyDSL variable-K grouped wgrad written into a weight's ``main_grad`` (fp32 or bf16): added to it
(``accumulate=1``) or, for the first write of a step, stored over it (2). The gfx1250 counterpart is
``test_grouped_gemm_flydsl_gfx1250_variable_k_accum.py``.

The shapes are a Muse Spark expert layer as one GPU of an EP8 run sees it: 32 local experts, top-8 routing of
2048 tokens per GPU, fc1 ``[32, 8192, 4096]`` and fc2 ``[32, 4096, 4096]``."""

import pytest
import torch

import primus_turbo.pytorch as pt
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx950

pytest.importorskip("flydsl", reason="the FlyDSL grouped GEMM lives behind flydsl")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="needs a gfx950 (MI355X) GPU"
)

G = 32
ROWS = 512 * G
CASES = [
    # (OUT_M, OUT_N, rows per expert; None: a skewed routing of ROWS rows)
    pytest.param(8192, 4096, None, id="muse_fc1"),
    pytest.param(4096, 4096, None, id="muse_fc2"),
    pytest.param(4096, 4096, [1024, 0] * (G // 2), id="muse_fc2_empty_experts"),
    pytest.param(512, 512, [100, 0, 1, 50], id="short_experts"),
    pytest.param(600, 1000, [300, 77, 0], id="ragged_outputs"),
]


def _kernel(*args, **kw):
    from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel import (
        grouped_gemm_bf16_variable_k_flydsl_kernel,
    )

    return grouped_gemm_bf16_variable_k_flydsl_kernel(*args, **kw)


def _lens(seed):
    g = torch.Generator().manual_seed(seed)
    lens = (torch.softmax(torch.randn(G, generator=g), 0) * ROWS).long()
    lens[0] += ROWS - lens.sum()
    return lens


def _problem(out_m, out_n, counts, seed=0):
    lens = (_lens(seed) if counts is None else torch.tensor(counts, dtype=torch.int64)).cuda()
    offs = torch.cat([lens.new_zeros(1), lens.cumsum(0)])
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    a, b = (
        torch.randn(int(offs[-1]), n, device="cuda", generator=g).to(torch.bfloat16) for n in (out_m, out_n)
    )
    o = offs.tolist()
    ref = torch.stack([a[s:e].float().T @ b[s:e].float() for s, e in zip(o, o[1:])])
    return a, b, lens, offs, ref


def _max_rel_err(got, expected):
    scale = expected.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1.0)
    return ((got.float() - expected).abs() / scale).max().item()


def _old(shape, dtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(1)
    return (torch.randn(*shape, device="cuda", generator=g) * 16).to(dtype)


@pytest.mark.parametrize("out_m, out_n, counts", CASES)
def test_accumulates_once_per_call(out_m, out_n, counts):
    """Three calls add three times, the first included: it compiles the kernel, and a compile that also ran the
    launch would add twice. Experts with no row keep their old value exactly."""
    a, b, lens, offs, ref = _problem(out_m, out_n, counts)
    old = _old(ref.shape)
    out = old.clone()
    for n in (1, 2, 3):
        assert _kernel(a, b, offs, masked_k=lens, out=out, accumulate=1) is out
        assert _max_rel_err(out, old + n * ref) < n * 1e-5
    empty = lens == 0
    assert torch.equal(out[empty], old[empty])


@pytest.mark.parametrize("out_m, out_n, counts", CASES)
def test_first_write_reads_nothing_of_out(out_m, out_n, counts):
    """``accumulate=2`` over NaNs leaves, bit for bit, what ``accumulate=1`` leaves in a zeroed ``out``, and its
    rounding to bf16 is the plain wgrad."""
    a, b, lens, offs, ref = _problem(out_m, out_n, counts)
    added = _kernel(a, b, offs, masked_k=lens, out=torch.zeros_like(ref), accumulate=1)
    stored = _kernel(a, b, offs, masked_k=lens, out=torch.full_like(ref, float("nan")), accumulate=2)
    assert torch.equal(stored, added)
    assert torch.equal(stored.bfloat16(), _kernel(a, b, offs, masked_k=lens))


@pytest.mark.parametrize("out_m, out_n, counts", CASES)
def test_bf16_out_rounds_the_fp32_sum_once(out_m, out_n, counts):
    a, b, lens, offs, ref = _problem(out_m, out_n, counts)
    old = _old(ref.shape, torch.bfloat16)
    fp32 = _kernel(a, b, offs, masked_k=lens, out=old.float(), accumulate=1)
    got = _kernel(a, b, offs, masked_k=lens, out=old.clone(), accumulate=1)
    assert got.dtype == torch.bfloat16 and torch.equal(got, fp32.bfloat16())
    stored = _kernel(a, b, offs, masked_k=lens, out=torch.full_like(old, float("nan")), accumulate=2)
    assert torch.equal(stored, _kernel(a, b, offs, masked_k=lens))


@pytest.mark.parametrize("block_m, block_n", [(256, 128), (128, 256), (128, 128)])
def test_every_tile_gives_the_same_bits(block_m, block_n):
    """A tile whose operands take different numbers of LDS loads per half once read a line still in flight
    (256 x 128: wrong and different on most launches)."""
    a, b, lens, offs, _ = _problem(4096, 4096, None)
    ref = _kernel(a, b, offs, masked_k=lens)
    for _ in range(20):
        assert torch.equal(_kernel(a, b, offs, masked_k=lens, BLOCK_M=block_m, BLOCK_N=block_n), ref)


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_backend_stores_the_first_write_of_a_step(first_write, out_dtype):
    """After ``begin_step`` the first write a caller allows replaces ``out`` and is logged; the others add.
    ``trans_c`` is the operand swap."""
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
        GroupedGEMMVariableKFlyDSLBackend as backend,
    )

    dy, x, lens, offs, ref = _problem(8192, 4096, None)
    kw = dict(trans_a=True, trans_b=False, trans_c=True, num_cu=None)
    assert torch.equal(backend.execute(x, dy, lens, offs, **kw), _kernel(dy, x, offs, masked_k=lens))
    kw["inplace_add_to_out"] = True

    def write(out, **extra):
        assert backend.can_handle(x, dy, lens, offs, **kw, out=out)
        backend.execute(x, dy, lens, offs, **kw, out=out, **extra)

    once = torch.zeros_like(ref, dtype=out_dtype)
    write(once)
    twice = once.clone()
    write(twice)
    out = torch.full_like(once, float("nan"))
    write(out, allow_overwrite=True)  # no consumer: added to the NaNs
    first_write.begin_step()
    write(out)  # not allowed by the caller: added again
    assert out.isnan().all()
    write(out, allow_overwrite=True)
    assert torch.equal(out, once)
    write(out, allow_overwrite=True)
    assert torch.equal(out, twice)
    first_write.begin_step()
    assert (out.data_ptr(), out.numel(), out.dtype) in first_write.first_write_slices()
    assert not backend.can_handle(x, dy, lens, offs, **kw, out=out.transpose(1, 2).contiguous())


@pytest.mark.parametrize("backend", [BackendType.FLYDSL, BackendType.TRITON])
@pytest.mark.parametrize("merge", [1, 2, 4])
def test_micro_batches_into_main_grad(first_write, monkeypatch, backend, merge):
    """Four micro-batches of fc2 through ``grouped_gemm`` with the wgrad fused into an fp32 ``main_grad``, held and
    merged ``merge`` at a time, against the fp32 reference."""
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_MERGE", str(merge))
    GlobalBackendManager.set_grouped_gemm_backend(backend, PrecisionType.BF16_FP16_FP32)
    try:
        g = torch.Generator(device="cuda").manual_seed(7)
        w = torch.nn.Parameter((torch.randn(G, 4096, 4096, device="cuda", generator=g) * 0.02).bfloat16())
        # Triton has no overwriting store: its first write adds, so it needs a cleared main_grad
        fill = float("nan") if backend == BackendType.FLYDSL else 0.0
        w.main_grad = torch.full(w.shape, fill, device="cuda")
        w.grad_added_to_main_grad = False
        ref = torch.zeros(w.shape, device="cuda")
        first_write.begin_step(writes_per_step=4)
        for mb in range(4):
            dy, x, lens, _, dw = _problem(4096, 4096, None, seed=mb)
            before = w.main_grad.clone()
            y = pt.ops.grouped_gemm(
                x.requires_grad_(), w, lens, trans_b=True, fuse_bgrad_accum_pattern="megatron"
            )
            y.backward(dy)
            ref += dw
            held = (mb + 1) % merge != 0
            assert torch.equal(w.main_grad.nan_to_num(7.0), before.nan_to_num(7.0)) == held
        assert _max_rel_err(w.main_grad, ref) < 1e-5
    finally:
        GlobalBackendManager.reset()
