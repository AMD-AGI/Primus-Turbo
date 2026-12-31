###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The staged Mega MoE ops on gfx1250 with the weights in segments, across every visible GPU (EP2+).

Each rank holds L own experts and B replica slots. The same layer runs once with each weight as one
[L + B] tensor and once as the segments [own, slots] held in separate tensors: the kernels read the
same experts through other addresses, so the outputs and the input gradients (per row) must be
bit-identical. A pool block's rows land in the order the dispatch workgroups claim them, which differs
between runs even at EP1, so the wgrads sum in another order: a few elements a bf16 rounding apart, as
between two runs of one tensor. A slot read or written at a wrong address is far off either way.
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import primus_turbo.pytorch  # noqa: F401
from primus_turbo.pytorch.core.utils import is_gfx1250

if not is_gfx1250():
    pytest.skip("gfx1250 kernels", allow_module_level=True)

from primus_turbo.pytorch.kernels.fused_mega_moe import (  # noqa: E402
    fused_mega_moe_stage1_impl,
)
from primus_turbo.pytorch.ops.moe.fused_mega_moe import (  # noqa: E402
    fused_mega_moe,
    fused_mega_moe_stage1,
    fused_mega_moe_stage2,
)

HIDDEN, INTER, OWN, TOPK, TOKENS = 2048, 1024, 8, 4, 512


@instantiate_parametrized_tests
class MegaMoEGfx1250SegmentsTest(MultiProcContinuousTest):
    timeout = timedelta(seconds=600)

    @classmethod
    def backend_str(cls) -> str:
        return "nccl"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _ep1_group(self):
        """A group of this rank alone (every rank creates every one, as new_group requires)."""
        groups = [dist.new_group([r]) for r in range(self.world_size)]
        return groups[self.rank]

    def _layer(self, slots, slots_first, fused, empty_slots=False, ep1=False):
        """One staged forward + backward with every weight once as one tensor and once in segments;
        returns both runs' outputs and gradients (the wgrads split by segment)."""
        torch.cuda.set_device(self.device)
        group = self._ep1_group() if ep1 else dist.group.WORLD
        rank, world = self.rank, group.size()
        per_rank = OWN + slots
        gen = torch.Generator(device=self.device).manual_seed(1234 + rank)

        def randn(*shape, scale=1.0):
            return (torch.randn(*shape, device=self.device, generator=gen) * scale).to(torch.bfloat16)

        w1 = randn(per_rank, 2 * INTER, HIDDEN, scale=2 / HIDDEN**0.5)
        w2 = randn(per_rank, HIDDEN, INTER, scale=2 / INTER**0.5)
        x, dy = randn(TOKENS, HIDDEN), randn(TOKENS, HIDDEN)
        logits = torch.randn(TOKENS, per_rank * world, device=self.device, generator=gen)
        if empty_slots:
            logits.view(TOKENS, world, per_rank)[:, :, OWN:] = float("-inf")
        topk_w, topk_idx = logits.softmax(-1).topk(TOPK, dim=-1)
        prev = [randn(*w.shape) for w in (w1, w2)]

        def leaf(t, main_grad=None):
            t = t.detach().clone().requires_grad_()
            if fused:
                t.main_grad = main_grad.clone()
                t.grad_added_to_main_grad = False
            return t

        def segments(w, main_grad):
            # the slots in their own allocation, before or after the own experts'
            parts = [None, None]
            for i in (1, 0) if slots_first else (0, 1):
                rows = slice(0, OWN) if i == 0 else slice(OWN, per_rank)
                parts[i] = leaf(w[rows], main_grad[rows])
            return parts

        def run(w1s, w2s):
            xl, twl = x.clone().requires_grad_(), topk_w.clone().requires_grad_()
            pattern = "megatron" if fused else None
            l1_out, dispatch_weights, handle = fused_mega_moe_stage1(xl, topk_idx, twl, w1s, group, pattern)
            y = fused_mega_moe_stage2(
                l1_out, dispatch_weights, handle, topk_idx, twl, w2s, group, fuse_wgrad_accum_pattern=pattern
            )
            y.backward(dy)
            return y, xl.grad, twl.grad

        one = [leaf(w, p) for w, p in zip((w1, w2), prev)]
        segs = [segments(w, p) for w, p in zip((w1, w2), prev)]
        out_one = list(run(*one))
        out_segs = list(run(*segs))
        for w, s, p in zip(one, segs, prev):
            if fused:
                # the kernel took the fused path for every segment (a fallback would leave main_grad as it was)
                self.assertTrue(w.grad_added_to_main_grad and all(part.grad_added_to_main_grad for part in s))
                out_one += list(w.main_grad.split([OWN, slots]))
                out_segs += [part.main_grad for part in s]
                if empty_slots:
                    self.assertTrue(torch.equal(s[1].main_grad, p[OWN:]), "a slot no route reaches moved")
            else:
                out_one += list(w.grad.split([OWN, slots]))
                out_segs += [part.grad for part in s]
        return out_one, out_segs

    def _assert_same(self, out_one, out_segs):
        names = ["y", "dx", "d topk_w", "dW1 own", "dW1 slots", "dW2 own", "dW2 slots"]
        for i, (name, a, b) in enumerate(zip(names, out_one, out_segs)):
            if i < 3:
                self.assertTrue(torch.equal(a, b), f"{name} differs on rank {self.rank}")
            else:
                # two runs of one tensor differ by about 2e-5 on DeepSeek-V3-sized wgrads at EP4 (the rows of a
                # pool block are summed in claim order); a slot read or written at a wrong address is off by
                # the order of 1
                rel = ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()
                self.assertLess(rel, 1e-4, f"{name} differs by {rel:.2e} on rank {self.rank}")

    @skip_if_lt_x_gpu(2)
    @parametrize("slots", [0, 4, 8])
    @parametrize("slots_first", [False, True])
    @parametrize("fused", [False, True])
    def test_segments_ep1(self, slots, slots_first, fused):
        self._assert_same(*self._layer(slots, slots_first, fused=fused, ep1=True))

    @skip_if_lt_x_gpu(2)
    @parametrize("fused", [False, True])
    @parametrize("empty_slots", [False, True])
    def test_segments_across_ranks(self, fused, empty_slots):
        # routes reach the slots of every rank; with empty_slots none does, and the slots' main_grad must
        # not move
        self._assert_same(*self._layer(4, True, fused=fused, empty_slots=empty_slots))

    @skip_if_lt_x_gpu(2)
    def test_segments_refused(self):
        torch.cuda.set_device(self.device)
        w = torch.zeros(2, 256, 256, device=self.device, dtype=torch.bfloat16)
        x = torch.zeros(4, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.zeros(4, 2, device=self.device, dtype=torch.int64)
        tw = torch.zeros(4, 2, device=self.device)
        with self.assertRaisesRegex(AssertionError, "staged ops"):
            fused_mega_moe(dist.group.WORLD, x, idx, tw, [w, w], w)
        with self.assertRaisesRegex(AssertionError, "no expert bias"):
            fused_mega_moe_stage2(x, tw, (), idx, tw, [w, w], dist.group.WORLD, fc1_bias=w[:, 0])
        # the gfx950 stages read one weight tensor
        is_gfx1250_orig = fused_mega_moe_stage1_impl.is_gfx1250
        fused_mega_moe_stage1_impl.is_gfx1250 = lambda: False
        try:
            with self.assertRaisesRegex(NotImplementedError, "gfx1250"):
                fused_mega_moe_stage1_impl.fused_mega_moe_stage1_forward_impl(x, [w, w], None, idx, tw)
        finally:
            fused_mega_moe_stage1_impl.is_gfx1250 = is_gfx1250_orig


if __name__ == "__main__":
    run_tests()
