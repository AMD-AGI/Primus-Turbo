###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of ep_dispatch_layout/generic/deepep_layout_hip against a torch reference.

    pytest --import-mode=importlib primus_turbo/kernels/moe/ep_dispatch_layout/generic/deepep_layout_hip

Needs one gfx942 or gfx950 GPU; the layout does not communicate. After an edit of the native code:
python -m primus_turbo.kernels build ep_dispatch_layout/generic/deepep_layout_hip
"""

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
if ARCH not in ("gfx942", "gfx950"):
    pytest.skip(f"validated on gfx942 and gfx950, not {ARCH}", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402

KERNEL = "ep_dispatch_layout/generic/deepep_layout_hip"
ENTRY = kernels.entry(KERNEL)


def reference(topk_idx, num_experts, num_ranks):
    """Independent of the kernel: whole-tensor torch ops."""
    idx = topk_idx.long()
    per_rank = num_experts // num_ranks
    experts = torch.arange(num_experts, device=idx.device)
    num_tokens_per_expert = (idx.unsqueeze(-1) == experts).sum(dim=(0, 1)).int()
    rank_of = torch.where(idx >= 0, idx // per_rank, torch.full_like(idx, -1))
    ranks = torch.arange(num_ranks, device=idx.device)
    is_token_in_rank = (rank_of.unsqueeze(-1) == ranks).any(dim=1)
    return is_token_in_rank.sum(dim=0).int(), num_tokens_per_expert, is_token_in_rank


def make_topk(num_tokens, num_topk, num_experts, routing, dtype, generator):
    if routing == "even":
        idx = (torch.arange(num_tokens * num_topk, device="cuda") % num_experts).view(num_tokens, num_topk)
    else:
        scores = torch.rand((num_tokens, num_experts), device="cuda", generator=generator)
        idx = torch.topk(scores, num_topk, dim=-1, sorted=False)[1]
        if routing == "masked":
            drop = torch.rand(idx.shape, device="cuda", generator=generator) < 0.2
            idx = idx.masked_fill(drop, -1)
    return idx.to(dtype).contiguous()


# (tokens, topk, experts, ranks, routing): topk above 16 takes the per-expert / per-rank block kernel
CASES = [
    (1, 1, 8, 8, "random"),
    (1, 8, 128, 4, "random"),
    (777, 1, 64, 2, "random"),
    (777, 9, 256, 8, "masked"),
    (777, 20, 256, 8, "random"),
    (777, 32, 1024, 8, "masked"),
    (4099, 8, 128, 2, "random"),
    (4099, 8, 128, 4, "masked"),
    (4099, 16, 96, 3, "random"),
    (4099, 17, 96, 3, "masked"),
    (4096, 8, 1024, 8, "random"),
    (4096, 6, 1024, 1, "random"),
    (32768, 8, 128, 8, "even"),
    (65536, 8, 256, 8, "random"),
    (65536, 32, 64, 4, "random"),
    (300, 4, 8, 8, "random"),
    (300, 8, 8, 8, "random"),
    (300, 5, 30, 5, "masked"),
    (300, 7, 42, 7, "masked"),
    (300, 6, 36, 6, "random"),
]


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(map(str, c)))
def test_matches_the_reference(case, dtype):
    num_tokens, num_topk, num_experts, num_ranks, routing = case
    generator = torch.Generator(device="cuda").manual_seed(sum(case[:4]))
    topk_idx = make_topk(num_tokens, num_topk, num_experts, routing, dtype, generator)
    got = ENTRY(topk_idx, num_experts, num_ranks)
    want = reference(topk_idx, num_experts, num_ranks)
    torch.cuda.synchronize()
    for name, g, w in zip(("num_tokens_per_rank", "num_tokens_per_expert", "is_token_in_rank"), got, want):
        assert g.dtype == w.dtype and g.shape == w.shape, name
        assert torch.equal(g, w), name


def test_no_tokens():
    topk_idx = torch.empty((0, 8), dtype=torch.int64, device="cuda")
    per_rank, per_expert, in_rank = ENTRY(topk_idx, 64, 8)
    torch.cuda.synchronize()
    assert per_rank.tolist() == [0] * 8 and per_expert.tolist() == [0] * 64 and in_rank.shape == (0, 8)


def test_runs_on_the_current_stream():
    """The work is enqueued on the current stream: it is ordered after what that stream already holds."""
    topk_idx = make_topk(8192, 8, 256, "random", torch.int64, torch.Generator(device="cuda").manual_seed(3))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        source = torch.zeros_like(topk_idx)
        torch.cuda._sleep(10_000_000)
        source.copy_(topk_idx)
        got = ENTRY(source, 256, 8)
    stream.synchronize()
    for g, w in zip(got, reference(topk_idx, 256, 8)):
        assert torch.equal(g, w)


@pytest.mark.parametrize(
    "call",
    [
        lambda t: ENTRY(t[:, ::2], 64, 8),  # not contiguous
        lambda t: ENTRY(t.float(), 64, 8),  # not an index tensor
        lambda t: ENTRY(t, 60, 8),  # experts no multiple of ranks
        lambda t: ENTRY(t, 2048, 8),  # experts above the claim
        lambda t: ENTRY(t, 72, 9),  # ranks above the claim
        lambda t: ENTRY(t.cpu(), 64, 8),  # not on a GPU
        lambda t: ENTRY(t[0], 64, 8),  # not 2-D
    ],
    ids=["strided", "float", "indivisible", "experts", "ranks", "cpu", "1d"],
)
def test_refuses(call):
    topk_idx = make_topk(64, 8, 64, "random", torch.int64, torch.Generator(device="cuda").manual_seed(1))
    with pytest.raises(ValueError):
        call(topk_idx)
