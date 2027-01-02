###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The ring merge of ``usp/attention_ring.py``: the fused Triton kernel on CUDA tensors and the torch path on CPU
tensors, against an fp64 reference of the formula

    out = out - sigmoid(block_lse - lse) * (out - block_out)
    lse = lse - logsigmoid(lse - block_lse)
"""

import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import primus_turbo
from primus_turbo.pytorch.ops.attention.usp.attention_ring import update_out_and_lse

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

BLOCK_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
# (B, S, H, D): odd rows, a head size that is not a power of two, one row, and D above the kernel's widest tile
SHAPES = [(2, 257, 3, 72), (1, 1, 1, 8), (1, 100, 5, 128), (1, 33, 7, 192), (1, 19, 2, 300)]


def ref_merge(out, lse, block_out, block_lse):
    """The formula in fp64 on the CPU."""
    o, l = out.double().cpu(), lse.double().cpu()
    bo, bl = block_out.double().cpu(), block_lse.double().cpu().transpose(-2, -1).unsqueeze(-1)
    return o - torch.sigmoid(bl - l) * (o - bo), l - F.logsigmoid(l - bl)


def make_state(b, s, h, d, gap=2.0, seed=0, device="cpu"):
    """A running state (out fp32 [B,S,H,D], lse fp32 [B,S,H,1] over a [B,H,S] buffer), as a ring step leaves it."""
    g = torch.Generator().manual_seed(seed)
    out = torch.randn(b, s, h, d, generator=g)
    lse = (torch.randn(b, h, s, generator=g) * gap + 3).transpose(-2, -1).unsqueeze(-1)
    return out.to(device), lse.to(device)


def make_block(b, s, h, d, dtype, gap=2.0, seed=1, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    bo = torch.randn(b, s, h, d, generator=g).to(dtype)
    bl = torch.randn(b, h, s, generator=g) * gap + 3
    return bo.to(device), bl.to(device)


def assert_close_to_fp64(out, lse, block_out, block_lse, new_out, new_lse):
    """Per-element bounds: out within 4 ulp (2**-21) of the larger operand, lse within 1e-7 of its value (half an ulp is
    6e-8). The error of out is that of the difference ``out - block_out``, of the weight (an exp, an add and a division
    in fp32) and of the fused product and sum."""
    ref_o, ref_l = ref_merge(out, lse, block_out, block_lse)
    scale = torch.maximum(out.double().cpu().abs(), block_out.double().cpu().abs())
    err_o = (new_out.double().cpu() - ref_o).abs()
    assert bool((err_o <= 2.0**-21 * scale + 1e-30).all()), (
        f"out: worst error {float((err_o / scale).max()):.3g} x scale"
    )
    err_l = (new_lse.double().cpu() - ref_l).abs()
    assert bool((err_l <= 1.0e-7 * ref_l.abs() + 1e-30).all()), (
        f"lse: worst rel error {float((err_l / ref_l.abs()).max()):.3g}"
    )


# ---------------------------------------------------------------------------------------------------------------------
# CPU tensors: the torch path
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", BLOCK_DTYPES)
@pytest.mark.parametrize("shape", SHAPES[:3])
def test_cpu_path_matches_fp64(shape, dtype):
    out, lse = make_state(*shape)
    bo, bl = make_block(*shape, dtype)
    ref_o, ref_l = ref_merge(out, lse, bo, bl)
    new_out, new_lse = update_out_and_lse(out.clone(), lse.clone(), bo, bl)
    scale = torch.maximum(out.abs(), bo.float().abs()).double()
    # the torch path rounds the difference, the weight, the product and the sum (the kernel fuses the last two): 4 ulp
    assert bool(((new_out.double() - ref_o).abs() <= 2.0**-21 * scale + 1e-30).all())
    # and takes the lse formula as written: the error of lse - logsigmoid is that of its subtraction
    l_scale = lse.double().abs() + bl.double().transpose(-2, -1).unsqueeze(-1).abs()
    assert bool(((new_lse.double() - ref_l).abs() <= 2.0**-22 * l_scale).all())


def test_first_call_starts_from_the_block_in_new_tensors():
    bo32, bl = make_block(2, 10, 3, 16, torch.float32)
    out, lse = update_out_and_lse(None, None, bo32, bl)
    assert out.dtype == torch.float32 and lse.shape == (2, 10, 3, 1)
    assert torch.equal(out, bo32) and torch.equal(lse.squeeze(-1).transpose(1, 2), bl)
    # the running state is updated in place later, so it must not be the attention kernel's own tensors
    assert out.data_ptr() != bo32.data_ptr() and lse.data_ptr() != bl.data_ptr()
    assert lse.stride() == bl.transpose(-2, -1).unsqueeze(-1).stride()


def test_later_calls_update_in_place_and_return_the_same_tensors():
    out, lse = make_state(1, 12, 2, 8)
    bo, bl = make_block(1, 12, 2, 8, torch.bfloat16)
    want_o, want_l = ref_merge(out, lse, bo, bl)
    new_out, new_lse = update_out_and_lse(out, lse, bo, bl)
    assert new_out is out and new_lse is lse
    assert torch.allclose(out.double(), want_o, atol=1e-6) and torch.allclose(lse.double(), want_l, atol=1e-6)


def test_a_double_precision_block_lse_keeps_its_dtype_through_the_merge():
    """The CPU math kernels of the ring tests return fp64 lse. The merge keeps that dtype (no narrowing to fp32) and
    works in place on it."""
    bo, bl = make_block(1, 9, 2, 8, torch.float64, seed=3)
    bl = bl.double()
    out, lse = update_out_and_lse(None, None, bo, bl)
    assert out.dtype == torch.float32 and lse.dtype == torch.float64
    bo2, bl2 = make_block(1, 9, 2, 8, torch.float64, seed=4)
    bl2 = bl2.double()
    want_o, want_l = ref_merge(out, lse, bo2, bl2)
    new_out, new_lse = update_out_and_lse(out, lse, bo2, bl2)
    assert new_out is out and new_lse is lse and lse.dtype == torch.float64
    assert torch.allclose(out.double(), want_o, atol=1e-6) and torch.allclose(lse, want_l, atol=1e-12)


@cuda
def test_cuda_tensors_of_dtypes_the_kernel_does_not_read_take_the_torch_path():
    """fp64 block tensors on the GPU (no attention kernel returns them) are merged by the torch operations, not refused."""
    bo, bl = make_block(1, 40, 2, 64, torch.float64, seed=5, device="cuda")
    bl = bl.double()
    out, lse = update_out_and_lse(None, None, bo, bl)
    assert lse.dtype == torch.float64
    bo2, bl2 = make_block(1, 40, 2, 64, torch.float64, seed=6, device="cuda")
    bl2 = bl2.double()
    want_o, want_l = ref_merge(out, lse, bo2, bl2)
    new_out, new_lse = update_out_and_lse(out, lse, bo2, bl2)
    assert new_out is out and new_lse is lse
    assert torch.allclose(out.double().cpu(), want_o, atol=1e-6) and torch.allclose(
        lse.cpu(), want_l, atol=1e-12
    )


def test_first_call_refuses_slice():
    bo, bl = make_block(1, 4, 2, 8, torch.float32)
    with pytest.raises(RuntimeError, match="first update_out_and_lse should not pass slice_"):
        update_out_and_lse(None, None, bo, bl, slice_=(slice(None), slice(0, 2)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_slice_path_merges_only_the_slice_in_place(device):
    """``slice_`` (the zigzag ring merges the second half of the sequence): a view of ``out`` and ``lse`` is merged,
    the rest is untouched."""
    b, s, h, d = 2, 40, 3, 16
    out, lse = make_state(b, s, h, d, device=device)
    out0, lse0 = out.clone(), lse.clone()
    sl = (slice(None), slice(s // 2, None))
    bo, bl = make_block(b, s // 2, h, d, torch.bfloat16, device=device)
    want_o, want_l = ref_merge(out0[sl], lse0[sl], bo, bl)
    new_out, new_lse = update_out_and_lse(out, lse, bo, bl, slice_=sl)
    assert new_out is out and new_lse is lse
    assert torch.equal(out[:, : s // 2], out0[:, : s // 2]) and torch.equal(
        lse[:, : s // 2], lse0[:, : s // 2]
    )
    assert torch.allclose(out[sl].double().cpu(), want_o, atol=1e-5)
    assert torch.allclose(lse[sl].double().cpu(), want_l, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_slice_path_with_an_advanced_index_writes_the_copies_back(device):
    """An index list gives copies, not views: the merged rows must still land in ``out`` and ``lse``."""
    b, s, h, d = 1, 16, 2, 8
    out, lse = make_state(b, s, h, d, device=device)
    out0, lse0 = out.clone(), lse.clone()
    rows = torch.tensor([1, 5, 6, 12])
    sl = (slice(None), rows.to(device))
    bo, bl = make_block(b, len(rows), h, d, torch.float32, device=device)
    want_o, want_l = ref_merge(out0[sl], lse0[sl], bo, bl)
    update_out_and_lse(out, lse, bo, bl, slice_=sl)
    keep = torch.ones(s, dtype=torch.bool)
    keep[rows] = False
    assert torch.equal(out[:, keep.to(device)], out0[:, keep.to(device)])
    assert torch.allclose(out[sl].double().cpu(), want_o, atol=1e-5)
    assert torch.allclose(lse[sl].double().cpu(), want_l, atol=1e-5)


def test_the_usp_code_has_no_torchscript():
    """The first call of a TorchScript function runs unfused, and the later calls fused: nothing in the USP code may
    use it."""
    from primus_turbo.pytorch.ops.attention.usp import attention_a2a_helper, attention_ring

    for module in (attention_ring, attention_a2a_helper):
        scripted = [
            k
            for k, v in vars(module).items()
            if isinstance(v, (torch.jit.ScriptFunction, torch.jit.ScriptModule))
        ]
        assert not scripted, f"{module.__name__} holds TorchScript objects: {scripted}"
    root = Path(primus_turbo.__file__).parent
    files = [
        *(root / "pytorch/ops/attention/usp").glob("*.py"),
        *(root / "triton/attention").glob("ring_merge*.py"),
    ]
    hits = [f.name for f in files if re.search(r"torch\.jit\.script|@_script", f.read_text())]
    assert not hits, f"TorchScript in: {hits}"


# ---------------------------------------------------------------------------------------------------------------------
# CUDA tensors: the Triton kernel
# ---------------------------------------------------------------------------------------------------------------------
@cuda
@pytest.mark.parametrize("gap", [0.5, 8.0, 60.0])
@pytest.mark.parametrize("dtype", BLOCK_DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_kernel_matches_fp64(shape, dtype, gap):
    """Random inputs, including lse gaps of tens (the sigmoid saturates): the error against fp64 is that of fp32
    rounding."""
    out, lse = make_state(*shape, gap=gap, device="cuda")
    bo, bl = make_block(*shape, dtype, gap=gap, device="cuda")
    ref_out, ref_lse = out.clone(), lse.clone()
    new_out, new_lse = update_out_and_lse(out, lse, bo, bl)
    assert_close_to_fp64(ref_out, ref_lse, bo, bl, new_out, new_lse)


def _as_format(x, fmt):
    """The values of ``x`` [B,S,H,D] stored in the qkv format ``fmt`` and viewed as [B,S,H,D]: the strides of the attention
    kernels' output."""
    if fmt == "sbhd":
        return x.transpose(0, 1).contiguous().transpose(0, 1)
    if fmt == "bhsd":
        return x.transpose(1, 2).contiguous().transpose(1, 2)
    return x.contiguous()


@cuda
@pytest.mark.parametrize("block_fmt", ["bshd", "sbhd", "bhsd"])
@pytest.mark.parametrize("out_fmt", ["bshd", "sbhd", "bhsd"])
def test_kernel_bits_do_not_depend_on_the_layout(out_fmt, block_fmt):
    """Every element is computed alone, so ``out`` and ``block_out`` in any qkv-format strides, and ``block_lse`` as a
    slice of a wider buffer, give the bits of the contiguous case."""
    b, s, h, d = 2, 129, 3, 72
    out, lse = make_state(b, s, h, d, device="cuda")
    bo, bl = make_block(b, s, h, d, torch.bfloat16, device="cuda")
    base_out, base_lse = out.clone(), lse.clone()
    update_out_and_lse(base_out, base_lse, bo, bl)

    strided_out = _as_format(out, out_fmt)
    strided_bo = _as_format(bo, block_fmt)
    wide = torch.zeros(b, h, s + 5, device="cuda")
    wide[..., :s] = bl
    strided_bl = wide[..., :s]
    assert (block_fmt == "bshd") or not strided_bo.is_contiguous()
    strided_lse = lse.contiguous()  # [B,S,H,1] contiguous: another lse layout than the ring's transposed view
    update_out_and_lse(strided_out, strided_lse, strided_bo, strided_bl)
    assert torch.equal(strided_out, base_out) and torch.equal(strided_lse, base_lse)


@cuda
def test_kernel_result_does_not_depend_on_the_launch():
    """The same inputs give the same bits on every launch, and the values of the fp64 reference. At this size the
    kernel has thousands of programs in flight: a program reading ``lse`` while another writes it (the in-place update
    of the log-sum-exp) shows as rows with other weights from launch to launch."""
    shape = (1, 37800, 5, 128)  # one ring step of the Wan 14B 75,600-token preset (Ulysses 8 x ring 2)
    out, lse = make_state(*shape, device="cuda")
    bo, bl = make_block(*shape, torch.bfloat16, device="cuda")
    results = []
    for _ in range(8):
        o, l = out.clone(), lse.clone()
        update_out_and_lse(o, l, bo, bl)
        results.append((o, l))
    assert all(torch.equal(o, results[0][0]) and torch.equal(l, results[0][1]) for o, l in results[1:])
    w = torch.sigmoid(bl.double().transpose(-2, -1).unsqueeze(-1) - lse.double())
    ref_out = out.double() - w * (out.double() - bo.double())
    scale = torch.maximum(out.abs(), bo.float().abs()).double()
    assert bool(((results[0][0].double() - ref_out).abs() <= 2.0**-21 * scale + 1e-30).all())


INF, NAN = math.inf, math.nan
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]
# (running lse, block lse) -> the merged lse: a finite pair (held to fp64 instead), a fully masked block, a fully masked running
# row (an lse of -inf adds nothing: the other lse is the merged one), both masked, +inf, NaN, and NaN against -inf (the
# NaN lse is the merged one; ``out`` is the running row for a block of -inf, the block's for a running -inf)
SPECIAL = {
    (0.5, 0.2): None,
    (0.5, -INF): 0.5,
    (-INF, 0.5): 0.5,
    (-INF, -INF): -INF,
    (-INF, INF): INF,
    (INF, -INF): INF,
    (0.5, INF): INF,
    (INF, 0.5): INF,
    (INF, INF): NAN,
    (NAN, 0.5): NAN,
    (0.5, NAN): NAN,
    (NAN, -INF): NAN,
    (-INF, NAN): NAN,
}


@pytest.mark.parametrize("device", DEVICES)
def test_rows_with_an_infinite_or_nan_lse_merge_as_the_mathematics_says(device):
    """A fully masked running row or block (lse of -inf) adds nothing: the merged lse is the other one, and ``out``
    is the other one's too (a block of -inf keeps the running row, a running row of -inf takes the block's ``out``). +inf
    and NaN rows give what the formula gives in fp32, NaN included. The finite row is held to fp64. (A row where both lse
    are -inf has no defined ``out``: it keeps the one it held.)"""
    cases = list(SPECIAL)
    n = len(cases)
    out, _ = make_state(1, n, 1, 64, device=device)
    bo, _ = make_block(1, n, 1, 64, torch.bfloat16, device=device)
    lse = torch.tensor([c[0] for c in cases], device=device).reshape(1, n, 1, 1)
    bl = torch.tensor([c[1] for c in cases], device=device).reshape(1, 1, n)
    w = torch.sigmoid(bl.transpose(-2, -1).unsqueeze(-1) - lse)
    want_out = out - w * (out - bo.float())
    block_lse_col = bl.transpose(-2, -1).unsqueeze(-1)
    want_out = torch.where(
        block_lse_col == -INF, out, torch.where(lse == -INF, bo.float(), want_out)
    )  # the formula gives NaN or rounds where one lse is -inf
    got_out, got_lse = out.clone(), lse.clone()
    update_out_and_lse(got_out, got_lse, bo, bl)

    def same(a, b):
        return bool(((a == b) | (a.isnan() & b.isnan())).all())

    for i, case in enumerate(cases):
        if SPECIAL[case] is None:
            continue  # the finite row: checked against fp64 below
        want = torch.tensor(SPECIAL[case], device=device)
        assert same(got_lse[0, i, 0, 0], want), (
            f"lse of {case}: {got_lse[0, i].item()}, expected {SPECIAL[case]}"
        )
        assert same(got_out[0, i], want_out[0, i]), f"out of {case}"
    assert_close_to_fp64(out[:, :1], lse[:, :1], bo[:, :1], bl[..., :1], got_out[:, :1], got_lse[:, :1])


@pytest.mark.parametrize("device", DEVICES)
def test_a_row_without_keys_in_the_first_block_stays_finite_through_later_merges(device):
    """Row 0 of the first block has an lse of -inf (no key). The merge that brings the first finite block gives that
    block, and the next merge is an ordinary one: no NaN is left in the row."""
    bo0, bl0 = make_block(1, 6, 2, 16, torch.bfloat16, seed=11, device=device)
    bl0[..., 0] = -INF  # sequence position 0 of every head
    bo1, bl1 = make_block(1, 6, 2, 16, torch.bfloat16, seed=12, device=device)
    bo2, bl2 = make_block(1, 6, 2, 16, torch.bfloat16, seed=13, device=device)
    out, lse = update_out_and_lse(None, None, bo0, bl0)
    update_out_and_lse(out, lse, bo1, bl1)
    update_out_and_lse(out, lse, bo2, bl2)
    assert bool(out.isfinite().all()) and bool(lse.isfinite().all())
    # position 0 sees the blocks 1 and 2 only
    want_o, want_l = ref_merge(
        bo1.float()[:, :1], bl1.transpose(-2, -1).unsqueeze(-1)[:, :1], bo2[:, :1], bl2[..., :1]
    )
    assert torch.allclose(out[:, :1].double().cpu(), want_o, atol=1e-6)
    assert torch.allclose(lse[:, :1].double().cpu(), want_l, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("masked_out", [0.0, NAN])
def test_two_masked_blocks_in_a_row_leave_a_row_that_the_next_block_with_keys_fills(device, masked_out):
    """Row 0 has no key in the first two blocks (lse of -inf in both). The merge of the second block has no defined
    ``out`` for it: the row keeps the one it held (``masked_out``, what the attention kernel wrote for a row without keys
    in the first block; the second block writes another value) and its lse of -inf. The third block, the first with keys,
    then gives its ``out`` and lse exactly: no NaN is left in the row, as it was when the formula's NaN weight fed the
    next merge."""
    shape = (1, 6, 2, 16)
    bo0, bl0 = make_block(*shape, torch.bfloat16, seed=21, device=device)
    bo1, bl1 = make_block(*shape, torch.bfloat16, seed=22, device=device)
    bo2, bl2 = make_block(*shape, torch.bfloat16, seed=23, device=device)
    for k, (bo, bl) in enumerate(((bo0, bl0), (bo1, bl1))):
        bo[:, 0] = masked_out + k  # position 0 of every head: the two blocks write different values
        bl[..., 0] = -INF
    out, lse = update_out_and_lse(None, None, bo0, bl0)
    held = torch.nan_to_num(out[:, 0], nan=7.0).clone()  # NaN compares unequal: a stand-in
    update_out_and_lse(out, lse, bo1, bl1)
    assert torch.equal(
        torch.nan_to_num(out[:, 0], nan=7.0), held
    )  # the second masked block left the row as it was
    assert bool((lse[:, 0] == -INF).all())  # the lse of a row without keys stays -inf
    assert bool(out[:, 1:].isfinite().all()) and bool(lse[:, 1:].isfinite().all())
    update_out_and_lse(out, lse, bo2, bl2)
    assert bool(out.isfinite().all()) and bool(lse.isfinite().all())
    assert torch.equal(out[:, 0], bo2[:, 0].float()) and torch.equal(lse[:, 0, :, 0], bl2[..., 0])


@pytest.mark.parametrize("device", DEVICES)
def test_a_masked_block_after_a_finite_one_adds_nothing_whatever_its_out_holds(device):
    """A block whose lse is -inf has no keys: its ``out`` is ignored, so a NaN there does not reach the running row."""
    shape = (1, 6, 2, 16)
    bo0, bl0 = make_block(*shape, torch.bfloat16, seed=31, device=device)
    bo1, bl1 = make_block(*shape, torch.bfloat16, seed=32, device=device)
    bo1[:, 0] = NAN
    bl1[..., 0] = -INF
    out, lse = update_out_and_lse(None, None, bo0, bl0)
    want_o, want_l = out[:, 0].clone(), lse[:, 0].clone()
    update_out_and_lse(out, lse, bo1, bl1)
    assert torch.equal(out[:, 0], want_o) and torch.equal(lse[:, 0], want_l)
    assert bool(out.isfinite().all()) and bool(lse.isfinite().all())


@cuda
@pytest.mark.parametrize("wide", ["out", "block_out"])
def test_channel_offsets_above_2_pow_31_do_not_wrap(wide):
    """``out`` and ``block_out`` may have any strides. A channel stride of 2**30 elements makes the offset of channel 2
    exactly 2**31: the product of the channel index and the stride has to be formed in 64 bits. Only three elements of
    the strided storage are ever read or written; the test skips when the device has no room for it."""
    from primus_turbo.triton.attention.ring_merge import ring_merge_

    n = 2 * 2**30 + 1
    if torch.cuda.mem_get_info()[0] < 24 * 2**30:
        pytest.skip("not enough free device memory for the strided storage")
    shape, wide_stride = (1, 1, 1, 3), (1, 1, 1, 2**30)
    out_dtype = torch.float32
    g = torch.Generator().manual_seed(7)
    out_vals = torch.randn(1, 1, 1, 3, generator=g)
    bo_vals = torch.randn(1, 1, 1, 3, generator=g).to(torch.bfloat16)
    lse = torch.tensor([3.0], device="cuda").reshape(1, 1, 1, 1)
    bl = torch.tensor([3.5], device="cuda").reshape(1, 1, 1)
    if wide == "out":
        out = torch.empty(n, dtype=out_dtype, device="cuda").as_strided(shape, wide_stride)
        bo = bo_vals.cuda()
    else:
        out = out_vals.clone().cuda()
        bo = torch.empty(n, dtype=torch.bfloat16, device="cuda").as_strided(shape, wide_stride)
    out.copy_(out_vals)
    bo.copy_(bo_vals)
    want_o, want_l = ref_merge(out, lse, bo, bl)
    ring_merge_(out, lse, bo, bl)
    torch.cuda.synchronize()
    scale = torch.maximum(out_vals.abs(), bo_vals.float().abs()).double()
    assert bool(((out.double().cpu() - want_o).abs() <= 2.0**-21 * scale).all()), (out.cpu(), want_o)
    assert bool(((lse.double().cpu() - want_l).abs() <= 1e-7 * want_l.abs()).all())


@cuda
def test_kernel_refuses_operands_it_cannot_read():
    from primus_turbo.triton.attention.ring_merge import ring_merge_

    out, lse = make_state(1, 8, 2, 16, device="cuda")
    bo, bl = make_block(1, 8, 2, 16, torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="CUDA tensors"):
        ring_merge_(out.cpu(), lse.cpu(), bo.cpu(), bl.cpu())
    with pytest.raises(ValueError, match="out has dtype"):
        ring_merge_(out.half(), lse, bo, bl)
    with pytest.raises(ValueError, match="lse has dtype"):
        ring_merge_(out, lse.half(), bo, bl)
    with pytest.raises(ValueError, match="block_out has shape"):
        ring_merge_(out, lse, bo[:, :4], bl)
    with pytest.raises(ValueError, match="block_lse has shape"):
        ring_merge_(out, lse, bo, bl.transpose(-2, -1).contiguous())
    with pytest.raises(ValueError, match="lse has shape"):
        ring_merge_(out, lse.squeeze(-1), bo, bl)
    with pytest.raises(ValueError, match="block_out has dtype"):
        ring_merge_(out, lse, bo.to(torch.float64), bl)


@cuda
@pytest.mark.parametrize("shape", [(0, 4, 2, 8), (1, 0, 2, 8), (1, 4, 0, 8)])
def test_kernel_does_nothing_for_an_empty_tensor(shape):
    out, lse = make_state(*shape, device="cuda")
    bo, bl = make_block(*shape, torch.bfloat16, device="cuda")
    update_out_and_lse(out, lse, bo, bl)  # must not launch an empty grid


@cuda
def test_ring_sequence_of_many_blocks_stays_close_to_fp64():
    """A ring of 8 blocks merged one after the other (the lse of each merge feeds the next) against the fp64 merge of
    the same blocks, with a gap of lse values between blocks."""
    b, s, h, d = 1, 200, 4, 128
    blocks = [make_block(b, s, h, d, torch.bfloat16, gap=6.0, seed=10 + i, device="cuda") for i in range(8)]
    out = lse = None
    for bo, bl in blocks:
        out, lse = update_out_and_lse(out, lse, bo, bl)
    ref_o, ref_l = blocks[0][0].double().cpu(), blocks[0][1].double().cpu().transpose(-2, -1).unsqueeze(-1)
    for bo, bl in blocks[1:]:
        blt = bl.double().cpu().transpose(-2, -1).unsqueeze(-1)
        ref_o = ref_o - torch.sigmoid(blt - ref_l) * (ref_o - bo.double().cpu())
        ref_l = ref_l - F.logsigmoid(ref_l - blt)
    assert float((out.double().cpu() - ref_o).abs().max()) < 5e-6
    assert float(((lse.double().cpu() - ref_l).abs() / ref_l.abs()).max()) < 1e-6
