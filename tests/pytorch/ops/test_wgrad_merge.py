###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Several micro-batches' expert wgrads as one (``PRIMUS_TURBO_WGRAD_ACCUM_MERGE``): the merged operands of
``ops/wgrad_merge.py`` (on the host, and on the device where its copy kernel runs) and the holding of
``core.grad_ownership.merge_writes``."""

import pytest
import torch

from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.ops.wgrad_merge import merge_grouped_rows, merge_mx_columns
from tests.pytorch.ref.mxfp8_ref import pack_scales, preshuffle_b16, unpreshuffle_b16

pytestmark = pytest.mark.gfx1250  # on gfx1250 too: that is where the merged wgrad runs

FP8 = torch.float8_e4m3fn
# host tensors take the torch fallback, device tensors the copy kernel
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")),
]


@pytest.fixture
def ownership(monkeypatch):
    """A fresh ``grad_ownership`` state that no consumer has begun a step on."""
    fresh = dict(_written=set(), _skipped=set(), _first_write=set(), _held={}, _writes_per_step=1)
    fresh.update(_previous=frozenset(), _previous_first_write=frozenset(), _step_begun=False)
    for name, value in fresh.items():
        monkeypatch.setattr(grad_ownership, name, value)


def _expert_major(sets, which, starts, lens):
    """Expert by expert, every micro-batch's units ``[starts[i][e], +lens[i][e])`` of operand ``which``."""
    runs = [
        s[which][..., starts[i][e] : starts[i][e] + lens[i][e]]
        for e in range(len(lens[0]))
        for i, s in enumerate(sets)
    ]
    return torch.cat(runs, dim=-1)


@pytest.mark.parametrize("device", DEVICES)
def test_merge_grouped_rows(device):
    """Three micro-batches' rows (empty experts included): each expert's rows next to each other, in micro-batch
    order; a second operand pair over the same group lengths goes by the same plan. Rows of 12 bytes are no whole
    words: they take the fallback on the device too."""
    lens = ([3, 0, 5, 2], [1, 4, 0, 2], [0, 0, 6, 1])
    starts = [[sum(n[:e]) for e in range(4)] for n in lens]
    group_lens = [torch.tensor(n, device=device) for n in lens]
    for seed, widths in ((0, (8, 12)), (1, (6, 4))):
        g = torch.Generator().manual_seed(seed)
        sets = [
            tuple(torch.randn(sum(n), w, generator=g).bfloat16().to(device) for w in widths) + (group_len,)
            for n, group_len in zip(lens, group_lens)
        ]
        a, grad_out, merged_lens, merged_offs = merge_grouped_rows(sets)
        assert merged_lens.tolist() == [4, 4, 11, 5] and merged_offs.tolist() == [0, 4, 8, 19, 24]
        by_column = [(s[0].t(), s[1].t()) for s in sets]  # (the helper cuts the last axis)
        assert torch.equal(a.t(), _expert_major(by_column, 0, starts, lens))
        assert torch.equal(grad_out.t(), _expert_major(by_column, 1, starts, lens))
    group_lens[1][0] += 0  # an in-place write: the plan of these tensors is no longer trusted
    assert merge_grouped_rows(sets)[3].tolist() == [0, 4, 8, 19, 24]


@pytest.mark.parametrize("device", DEVICES)
def test_merge_mx_columns(device):
    """Two micro-batches' column copies in gfx1250's MX GEMM layout (the second with spare columns past its
    experts): each expert's 128-padded runs next to each other, codes and scales, with the storage slack the GEMM
    reads into."""
    rows = (32, 64)  # a's and b's
    pads = ([128, 0, 256], [256, 128, 0])
    spare = (0, 128)
    g = torch.Generator().manual_seed(1)
    plain, sets, starts = [], [], []
    for n, extra in zip(pads, spare):
        T = sum(n) + extra
        codes = [torch.randint(0, 255, (r, T), generator=g, dtype=torch.uint8).to(device) for r in rows]
        scales = [
            torch.randint(0, 255, (r, T // 32), generator=g, dtype=torch.uint8).to(device) for r in rows
        ]
        offs = torch.tensor([0, *torch.tensor(n).cumsum(0).tolist()], device=device)
        plain.append((codes[0], scales[0], codes[1], scales[1]))
        packed = [preshuffle_b16(c.view(FP8)) for c in codes]
        sets.append((packed[0], pack_scales(scales[0]), packed[1], pack_scales(scales[1]), offs))
        starts.append(offs[:-1].tolist())
    a, a_scale, b, b_scale, merged_lens, merged_offs = merge_mx_columns(sets)
    assert merged_offs.tolist() == [0, 384, 512, 768] and merged_lens.tolist() == [384, 128, 256]
    used = int(merged_offs[-1])
    for codes, scale, which, r in ((a, a_scale, 0, rows[0]), (b, b_scale, 2, rows[1])):
        assert codes.dtype == FP8 and codes.shape == (r, used + sum(spare)) and codes.is_contiguous()
        assert codes.untyped_storage().nbytes() - codes.numel() >= 2048
        assert torch.equal(
            unpreshuffle_b16(codes).view(torch.uint8)[:, :used], _expert_major(plain, which, starts, pads)
        )
        raw = scale.permute(0, 2, 1, 3).reshape(r, -1)  # pack_scales' inverse
        blocks = [[x // 32 for x in row] for row in starts], [[x // 32 for x in row] for row in pads]
        assert torch.equal(raw[:, : used // 32], _expert_major(plain, which + 1, *blocks))


def test_merge_writes_holds_until_the_last_write_or_a_full_group(ownership):
    main_grad, ran = torch.empty(4), []

    def flush(grad, held):
        ran.append((grad, held))

    assert grad_ownership.merge_writes(main_grad, ("a",), flush, 4) == [
        ("a",)
    ]  # no consumer: nothing is held
    grad_ownership.begin_step(writes_per_step=3)
    assert grad_ownership.merge_writes(main_grad, ("a",), flush, 2) is None
    assert grad_ownership.merge_writes(main_grad, ("b",), flush, 2) == [("a",), ("b",)]  # a full group
    assert grad_ownership.merge_writes(main_grad, ("c",), flush, 2) == [("c",)]  # the step's last write
    grad_ownership.begin_step(writes_per_step=3)
    assert grad_ownership.merge_writes(main_grad, ("a",), flush, 4) is None
    grad_ownership.flush_held([(0, 4, torch.float32)])  # the consumer reads another buffer
    assert ran == []
    grad_ownership.flush_held([grad_ownership._key(main_grad)])  # this one, before the step's last write
    assert ran == [(main_grad, [("a",)])]
    grad_ownership.flush_held()
    assert len(ran) == 1
    assert grad_ownership.merge_writes(main_grad, ("b",), flush, 4) is None
    grad_ownership.begin_step(writes_per_step=3)  # a step that never read its buffers: dropped with it
    grad_ownership.flush_held()
    assert len(ran) == 1


def test_merge_writes_refuses_a_reused_operand_buffer(ownership):
    main_grad, operand = torch.empty(4), torch.empty(8)
    grad_ownership.begin_step(writes_per_step=2)
    assert grad_ownership.merge_writes(main_grad, (operand,), None, 2) is None
    with pytest.raises(RuntimeError, match="reuses that buffer"):
        grad_ownership.merge_writes(main_grad, (operand,), None, 2)
