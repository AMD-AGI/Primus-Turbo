###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The fused Mega MoE op on gfx1250 across every visible GPU (EP2+), against torch.

Each rank holds its slice of the experts and routes its tokens over all of them. The reference
gathers every rank's tokens, routing and expert weights and runs the fp32 MoE of the single-GPU
suite; each rank compares its own tokens and its own experts' gradients. Every call uses fresh
tokens and routing, with the dispatch and combine token buffers filled with NaN bytes in between,
so a missing wait reads NaN rather than a right value an earlier call left.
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

from primus_turbo.pytorch.ops.moe.fused_mega_moe import (  # noqa: E402
    fused_mega_moe,
    fused_mega_moe_stage1,
    fused_mega_moe_stage2,
)
from tests.pytorch.ops.mega_gfx1250_ep_utils import (  # noqa: E402
    assert_snr_all_ranks,
    gather_rows,
    poison_mega_heap,
)
from tests.pytorch.ops.test_mega_bf16_gfx1250_fused_moe import (  # noqa: E402
    ACTIVATIONS,
    _reference,
    _snr,
)


@instantiate_parametrized_tests
class FusedMegaMoEGfx1250EPTest(MultiProcContinuousTest):
    timeout = timedelta(seconds=600)

    @classmethod
    def backend_str(cls) -> str:
        return "nccl"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _gather_rows(self, t):
        return gather_rows(t)

    def _assert_snr(self, results):
        """Every ``(name, got, want)`` above 40 dB on the weakest rank, so all ranks agree (NaN-safe)."""
        assert_snr_all_ranks(self, results, 40, _snr)

    def _run(
        self,
        num_tokens,
        hidden,
        inter,
        experts_per_rank,
        num_topk,
        *,
        activation=None,
        staged=False,
        bias=False,
        token_step=0,
        skew=0.0,
        enable_torch_compile=False,
        l1_gain=2.0,
        calls=2,
    ):
        torch.cuda.set_device(self.device)
        torch._dynamo.reset()
        group, rank = dist.group.WORLD, self.rank
        num_experts = experts_per_rank * self.world_size
        num_tokens += token_step * rank
        activation = ACTIVATIONS[activation]
        gen = torch.Generator(device=self.device).manual_seed(1234 + rank)

        def randn(*shape, scale=1.0):
            return (torch.randn(*shape, device=self.device, generator=gen) * scale).to(torch.bfloat16)

        w1 = randn(experts_per_rank, 2 * inter, hidden, scale=l1_gain / hidden**0.5)
        w2 = randn(experts_per_rank, hidden, inter, scale=2 / inter**0.5)
        b1, b2 = (
            (randn(experts_per_rank, 2 * inter), randn(experts_per_rank, hidden)) if bias else (None, None)
        )

        def run(x, topk_idx, topk_w, w1, w2, b1, b2):
            if staged:
                l1_out, dispatch_weights, handle = fused_mega_moe_stage1(x, topk_idx, topk_w, w1, group)
                return fused_mega_moe_stage2(
                    l1_out, dispatch_weights, handle, topk_idx, topk_w, w2, group, activation, b1, b2
                )
            return fused_mega_moe(group, x, topk_idx, topk_w, w1, w2, activation=activation)

        if enable_torch_compile:
            run = torch.compile(run)
        weights = [w for w in (w1, w2, b1, b2) if w is not None]
        full_weights = [self._gather_rows(w)[0].float() for w in weights]
        experts = slice(rank * experts_per_rank, (rank + 1) * experts_per_rank)
        for _ in range(calls):
            poison_mega_heap()
            x = randn(num_tokens, hidden)
            logits = torch.randn(num_tokens, num_experts, device=self.device, generator=gen)
            logits[:, :experts_per_rank] += skew  # crowd rank 0's experts
            topk_w, topk_idx = logits.softmax(-1).topk(num_topk, dim=-1)
            dy = randn(num_tokens, hidden)
            leaves = [t.clone().requires_grad_() for t in [x, topk_w] + weights]
            lb1, lb2 = (leaves[4], leaves[5]) if bias else (None, None)
            y = run(leaves[0], topk_idx, leaves[1], leaves[2], leaves[3], lb1, lb2)
            y.backward(dy)

            gx, row0 = self._gather_rows(x)
            refs = [
                t.detach().float().requires_grad_() for t in [gx, self._gather_rows(topk_w)[0]] + full_weights
            ]
            rb1, rb2 = (refs[4], refs[5]) if bias else (None, None)
            yr = _reference(refs[0], self._gather_rows(topk_idx)[0], *refs[1:4], activation, rb1, rb2)
            yr.backward(self._gather_rows(dy)[0].float())
            rows = slice(row0, row0 + num_tokens)
            names = ["dx", "d topk_w", "dW1", "dW2", "d fc1_bias", "d fc2_bias"]
            results = [("y", y, yr.detach()[rows])]
            for name, got, want, own in zip(names, leaves, refs, [rows, rows] + [experts] * 4):
                results.append((name, got.grad, want.grad[own]))
            self._assert_snr(results)

    @skip_if_lt_x_gpu(2)
    @parametrize("enable_torch_compile", [False, True])
    def test_deepseek_v3(self, enable_torch_compile):
        # DeepSeek-V3's expert shape with its EP8 expert count per rank
        self._run(1024, 7168, 2048, 32, 8, enable_torch_compile=enable_torch_compile)

    @skip_if_lt_x_gpu(2)
    def test_ragged_skewed(self):
        # ragged, different token counts per rank (one 128-row symmetric-buffer capacity), and
        # most routes crowding rank 0's experts
        self._run(333, 7168, 2048, 32, 8, token_step=7, skew=3.0)

    @skip_if_lt_x_gpu(2)
    def test_one_token(self):
        self._run(1, 2048, 1408, 4, 4)

    @skip_if_lt_x_gpu(2)
    def test_staged_bias_gpt_oss(self):
        # GPT-OSS-20B: 64-wide k-tiles, ragged N; wide L1 weights put the clamp in play
        self._run(1024, 2880, 2880, 8, 4, activation="swigluoai", staged=True, bias=True, l1_gain=5.0)

    @skip_if_lt_x_gpu(2)
    def test_situ_kimi_topk(self):
        # Kimi's SiTU at its top-k 16; wide L1 weights put the gate past its tanh bound
        self._run(1024, 2048, 1408, 16, 16, activation="situ", l1_gain=5.0)

    @skip_if_lt_x_gpu(2)
    def test_symm_buffer_reuses_heap_across_shapes(self):
        # the other tests' layouts after the largest one: each fits its heap, which is laid out anew and
        # zeroed instead of freed and re-allocated
        from primus_turbo.flydsl.mega.gfx1250.symm_buffer import (
            get_symm_buffer_for_mega_moe,
        )

        torch.cuda.set_device(self.device)

        def buffer(tokens, hidden, inter, experts_per_rank, num_topk):
            return get_symm_buffer_for_mega_moe(
                dist.group.WORLD,
                num_experts=experts_per_rank * self.world_size,
                num_max_tokens_per_rank=tokens,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=inter,
            )

        heap = buffer(1024, 7168, 2048, 32, 8).symm_mem
        for shape in [
            (1, 2048, 1408, 4, 4),
            (333, 7168, 2048, 32, 8),
            (1024, 2880, 2880, 8, 4),
            (1024, 2048, 1408, 16, 16),
        ]:
            heap.get_buffer(self.rank, (heap.buffer_size,), torch.int8).fill_(1)
            symm = buffer(*shape)
            self.assertIs(symm.symm_mem, heap)
            self.assertEqual(int(symm.buffer.count_nonzero()), 0)
        # a layout larger than the heap frees it collectively and allocates a new one
        symm = buffer(2048, 7168, 2048, 32, 8)
        self.assertIsNot(symm.symm_mem, heap)
        self.assertEqual(int(symm.buffer.count_nonzero()), 0)


if __name__ == "__main__":
    run_tests()
