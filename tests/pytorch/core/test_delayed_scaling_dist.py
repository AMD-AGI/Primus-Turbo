###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import copy
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import run_tests

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, ScalingStrategy
from primus_turbo.pytorch.ops import gemm_fp8
from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

_CONFIG = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)


class DelayedScalingReductionTestCase(MultiProcessTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return 2

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _init_process(self):
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        # A collective issued on one rank only times out instead of hanging the test.
        dist.init_process_group(
            backend="nccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timedelta(seconds=60),
        )
        torch.manual_seed(42 + self.rank)

    def _fwd_bwd(self, state, scale):
        a = (torch.randn(256, 512, device=self.device) * scale).bfloat16().requires_grad_()
        b = (torch.randn(512, 512, device=self.device) * scale).bfloat16().requires_grad_()
        c = gemm_fp8(a, b, False, True, torch.bfloat16, _CONFIG, scaling_state=state)
        c.backward(torch.randn_like(c) * scale)

    def _assert_same_on_all_ranks(self, t):
        gathered = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(gathered, t)
        for g in gathered:
            self.assertTrue(torch.equal(g, t))

    @skip_if_lt_x_gpu(2)
    def test_reduced_scales_come_from_the_group_max(self):
        """Ranks that see different operands get the same scales: fp8_max over the group's max amax."""
        self._init_process()
        recipe = DelayedScaling(amax_reduction_group=dist.group.WORLD)
        state = recipe.make_state(_CONFIG, self.device)
        self._fwd_bwd(state, scale=1.0 + self.rank)
        amax = torch.stack(state.amax).clone()
        recipe.step()
        dist.all_reduce(amax, op=dist.ReduceOp.MAX)
        fp8_max = torch.tensor(
            [torch.finfo(_get_fp8_dtype(_CONFIG.format, stage)).max for stage in (True, True, False)],
            device=self.device,
        )
        scale = torch.stack(state.scale)
        self.assertTrue(state.ready)
        self.assertTrue(torch.equal(scale, fp8_max / amax))
        self._assert_same_on_all_ranks(scale)
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_pack_on_one_rank_between_refreshes_issues_no_collective(self):
        """A pack on one rank only (a state registered and dropped there) in a step that does not
        record all-reduces nothing, where that rank would otherwise wait for the others; the next
        step that records reduces on every rank."""
        self._init_process()
        recipe = DelayedScaling(amax_reduction_group=dist.group.WORLD, refresh_interval=2)
        state = recipe.make_state(_CONFIG, self.device)
        for step in range(3):
            self._fwd_bwd(state, scale=1.0 + self.rank + step)
            if step == 1 and self.rank == 0:
                dropped = copy.deepcopy(state)
                recipe.register(dropped)
                del dropped
            recipe.step()
        self._assert_same_on_all_ranks(torch.stack(state.scale))
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_different_states_across_ranks_raise(self):
        """A copy registered on one rank only before the first step(): that step raises on every
        rank instead of all-reducing buffers of different sizes."""
        self._init_process()
        recipe = DelayedScaling(amax_reduction_group=dist.group.WORLD)
        state = recipe.make_state(_CONFIG, self.device)
        kept = copy.deepcopy(state) if self.rank == 0 else None
        if kept is not None:
            recipe.register(kept)
        self._fwd_bwd(state, scale=1.0)
        with self.assertRaisesRegex(RuntimeError, "amax_reduction_group"):
            recipe.step()
        del kept
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_states_are_checked_once(self):
        """The ranks' states are checked in the first step() that finds states on any rank, and
        not after it."""
        self._init_process()
        recipe = DelayedScaling(amax_reduction_group=dist.group.WORLD)
        checks = 0
        check = recipe._check_group_layout

        def counted(group):
            nonlocal checks
            checks += 1
            check(group)

        recipe._check_group_layout = counted
        recipe.step()  # no states yet, so the next step checks again
        state = recipe.make_state(_CONFIG, self.device)
        for _ in range(3):
            self._fwd_bwd(state, scale=1.0 + self.rank)
            recipe.step()
        self.assertEqual(checks, 2)
        self._assert_same_on_all_ranks(torch.stack(state.scale))
        dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
