###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP32 overwrite and accumulate epilogues of the gfx1250 Mega variable-K wgrad.

``fp32_out=1`` stores the fp32 accumulators (overwrite, or added to the old value).
The default leaves the bf16 epilogue alone. Group 0 is the first tiles: the launcher's
tile id maps to ``g_idx = tile // tiles_per_expert``, so a caller that wants slot
experts written first puts those groups at the front of ``group_k_offsets``.
"""

import pytest
import torch

import primus_turbo.pytorch  # noqa: F401
from primus_turbo.pytorch.core.utils import is_gfx1250

pytestmark = pytest.mark.skipif(not is_gfx1250(), reason="gfx1250 kernel")

# A store that rounded the accumulators to bf16 first sits near a bf16 ulp (about 2^-8).
# The fp32 store is the accumulator itself, far under that.
_FP32_REL = 1e-4


def _vk():
    from primus_turbo.flydsl.mega.gfx1250.bf16 import variable_k

    return variable_k


def _problem(out_m, out_n, counts, seed):
    """BF16 operands, exact (unpadded) group offsets, and an fp32 reference per group."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    counts_t = torch.tensor(counts, dtype=torch.int64)
    offs = torch.zeros(len(counts) + 1, dtype=torch.int64)
    offs[1:] = counts_t.cumsum(0)
    m = int(offs[-1])
    a = torch.randn(m, out_m, device="cuda", generator=g).to(torch.bfloat16)
    b = torch.randn(m, out_n, device="cuda", generator=g).to(torch.bfloat16)
    ref = torch.zeros(len(counts), out_m, out_n, dtype=torch.float32, device="cuda")
    for e, c in enumerate(counts):
        rows = slice(int(offs[e]), int(offs[e]) + c)
        if c:
            ref[e] = a[rows].float().T @ b[rows].float()
    group = offs.to(torch.int32).cuda()
    masked = torch.tensor(counts, dtype=torch.int32, device="cuda")
    return a, b, group, masked, ref


def _counts(n_groups, seed):
    """``n_groups`` token counts, including a 0 and a non-multiple of the k tile."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 80, (n_groups,), generator=g).tolist()
    raw[0] = 0
    raw[1] = 7  # not a multiple of 64
    raw[-1] = 1
    return raw


def _max_rel(got, ref):
    """Max relative error, scaled per expert so a short group is not hidden by a long one."""
    scale = ref.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return float(((got - ref).abs() / scale).max())


def _closer_than_bf16(got, ref):
    """The fp32 store must be tight to ``ref`` and strictly closer than the same value rounded to bf16."""
    err = _max_rel(got, ref)
    rounded = _max_rel(got, ref.to(torch.bfloat16).float())
    assert err < _FP32_REL, f"fp32 rel {err:.3e} (bf16-rounded rel {rounded:.3e})"
    assert err < rounded, f"fp32 rel {err:.3e} is not closer than the bf16-rounded rel {rounded:.3e}"
    return err


def _guarded_out(n_groups, out_m, out_n, fill):
    """First ``n_groups`` experts, with a NaN expert after them that the kernel must not write."""
    full = torch.full((n_groups + 1, out_m, out_n), float("nan"), device="cuda", dtype=torch.float32)
    if fill is not None:
        full[:n_groups].copy_(fill)
    out = full[:n_groups]
    assert out.is_contiguous()
    return full, out


def _tail_is_nan(full, n_groups):
    assert torch.isnan(full[n_groups]).all()


@pytest.mark.parametrize("n_groups", [8, 72])
def test_fp32_overwrite_is_tighter_than_bf16(n_groups):
    vk = _vk().grouped_gemm_bf16_variable_k_flydsl_kernel
    counts = _counts(n_groups, seed=n_groups)
    a, b, group, masked, ref = _problem(256, 256, counts, seed=n_groups + 3)
    bf16 = vk(a, b, group, masked_k=masked)
    full, fp32 = _guarded_out(n_groups, 256, 256, fill=None)
    vk(a, b, group, masked_k=masked, out=fp32, fp32_out=1)
    torch.cuda.synchronize()
    err_bf16 = _max_rel(bf16.float(), ref)
    err_fp32 = _closer_than_bf16(fp32, ref)
    print(f"overwrite n={n_groups} bf16_rel={err_bf16:.3e} fp32_rel={err_fp32:.3e}")
    _tail_is_nan(full, n_groups)
    for e, c in enumerate(counts):
        if c == 0:
            assert torch.equal(fp32[e], torch.zeros_like(fp32[e]))


@pytest.mark.parametrize("n_groups,out_m", [(8, 256), (40, 256), (8, 320)])
def test_fp32_accumulate_adds_the_previous_value(n_groups, out_m):
    """``out_m`` 320 leaves a partial tile. The previous value is nonzero, including on empty groups."""
    vk = _vk().grouped_gemm_bf16_variable_k_flydsl_kernel
    counts = _counts(n_groups, seed=100 + n_groups + out_m)
    a, b, group, masked, ref = _problem(out_m, out_m, counts, seed=200 + n_groups + out_m)
    g = torch.Generator(device="cuda").manual_seed(7)
    prev = torch.randn(n_groups, out_m, out_m, device="cuda", generator=g, dtype=torch.float32)
    prev = torch.where(prev == 0, torch.ones_like(prev), prev)
    full, out = _guarded_out(n_groups, out_m, out_m, fill=prev)
    vk(a, b, group, masked_k=masked, out=out, accumulate=1, fp32_out=1)
    torch.cuda.synchronize()
    err = _closer_than_bf16(out, prev + ref)
    print(f"accumulate n={n_groups} out={out_m} rel={err:.3e}")
    _tail_is_nan(full, n_groups)
    for e, c in enumerate(counts):
        if c == 0:
            assert torch.equal(out[e], prev[e])


def test_fp32_partial_tile_matches_the_reference():
    """Output 320 is not a multiple of the 256 tile, so the last tile is partial."""
    vk = _vk().grouped_gemm_bf16_variable_k_flydsl_kernel
    counts = _counts(8, seed=11)
    a, b, group, masked, ref = _problem(320, 320, counts, seed=12)
    full, fp32 = _guarded_out(8, 320, 320, fill=None)
    vk(a, b, group, masked_k=masked, out=fp32, fp32_out=1, BLOCK_M=256, BLOCK_N=256)
    torch.cuda.synchronize()
    err = _closer_than_bf16(fp32, ref)
    print(f"partial rel={err:.3e}")
    _tail_is_nan(full, 8)


def test_default_path_is_bf16_and_refuses_fp32_without_the_flag():
    """Two default calls agree. This does not compare against an older binary."""
    vk = _vk().grouped_gemm_bf16_variable_k_flydsl_kernel
    counts = _counts(8, seed=1)
    a, b, group, masked, _ = _problem(256, 256, counts, seed=9)
    first = vk(a, b, group, masked_k=masked)
    second = vk(a, b, group, masked_k=masked)
    assert first.dtype == torch.bfloat16
    assert torch.equal(first, second)
    out32 = torch.empty_like(first, dtype=torch.float32)
    with pytest.raises(ValueError, match="contiguous"):
        vk(a, b, group, masked_k=masked, out=out32, accumulate=1)
