###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP8 Mega MoE with the post-norm stage2 on gfx1250 across every visible GPU (EP2+), against torch.

Per routed row the experts compute ``n = RMSNorm((act @ w2^T) * (1 + w))`` and the token takes
``sum_k p_k * n_k`` (Muse Spark's latent MoE). The reference gathers every rank's tokens, routing and expert
weights and runs it in fp32; each rank compares its own tokens, its own experts' gradients and the norm
weight's gradient (summed over ranks, as data parallelism would), at MXFP8's SNR. The Mega heap is filled with
NaN bytes between calls, so a missing wait reads NaN rather than a value an earlier call left.
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import primus_turbo.common.envs as envs
import primus_turbo.pytorch  # noqa: F401
from primus_turbo.flydsl.utils.glu_activation import GLUActivation
from primus_turbo.pytorch.core.utils import is_gfx1250

if not is_gfx1250():
    pytest.skip("gfx1250 kernels", allow_module_level=True)

import primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_gfx1250_fp8_impl as mega_fp8_impl  # noqa: E402
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_combine_kernel import (  # noqa: E402
    combine_only_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import (  # noqa: E402
    run_dispatch_prologue,
)
from primus_turbo.flydsl.mega.gfx1250.symm_buffer import (  # noqa: E402
    get_symm_buffer_for_mega_moe,
)
from primus_turbo.pytorch.core import grad_ownership  # noqa: E402
from primus_turbo.pytorch.kernels.fused_mega_moe.mega_moe_fp8_weights import (  # noqa: E402
    advance_weight_generation,
)
from primus_turbo.pytorch.ops.moe.fused_mega_moe import (  # noqa: E402
    fused_mega_moe_dispatch_prologue,
)
from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import (  # noqa: E402
    fused_mega_moe_fp8_stage1,
    fused_mega_moe_fp8_stage2,
)
from tests.pytorch.ops.mega_gfx1250_ep_utils import (  # noqa: E402
    assert_snr_all_ranks,
    gather_rows,
    late_rank,
    poison_mega_heap,
)

EPS = 1e-8
# MXFP8 GLU / fc2 / dgrad / wgrad operands
SNR_DB = 20


def _reference(x, topk_idx, topk_w, w1, w2, norm_weight, eps):
    """fp32, differentiable in every input but ``topk_idx``; plain SiLU-SwiGLU on the gate||up layout."""
    inter = w2.shape[2]
    y = torch.zeros(x.shape[0], w2.shape[1], device=x.device)
    for e in range(w1.shape[0]):
        t, k = (topk_idx == e).nonzero(as_tuple=True)
        if not t.numel():
            continue
        l1 = x[t] @ w1[e].T
        act = F.silu(l1[:, :inter]) * l1[:, inter:]
        s = (act @ w2[e].T) * (1.0 + norm_weight)
        n = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
        y = y.index_add(0, t, topk_w[t, k, None] * n)
    return y


def _snr(got, want):
    return -20 * torch.log10((got.float() - want).norm() / want.norm()).item()


# Every run starts with advance_weight_generation(), as an optimizer step would: the MXFP8 weight cache is keyed by
# address, and a run's new weights may land on an earlier run's.
@instantiate_parametrized_tests
class MegaMoEMXFP8PostNormGfx1250EPTest(MultiProcContinuousTest):
    timeout = timedelta(seconds=600)

    @classmethod
    def backend_str(cls, device_type: str | None = None) -> str:
        return "nccl"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _run(
        self,
        num_tokens,
        hidden,
        inter,
        experts_per_rank,
        num_topk,
        *,
        token_step=0,
        calls=2,
        fp32_accum=False,
        skew=False,
    ):
        advance_weight_generation()
        torch.cuda.set_device(self.device)
        group, rank = dist.group.WORLD, self.rank
        num_experts = experts_per_rank * self.world_size
        num_tokens += token_step * rank
        activation = GLUActivation.swiglu()
        gen = torch.Generator(device=self.device).manual_seed(1234 + rank)

        def randn(*shape, scale=1.0):
            return (torch.randn(*shape, device=self.device, generator=gen) * scale).to(torch.bfloat16)

        w1 = randn(experts_per_rank, 2 * inter, hidden, scale=2 / hidden**0.5)
        w2 = randn(experts_per_rank, hidden, inter, scale=2 / inter**0.5)
        # every rank holds the same (replicated) norm weight
        norm_weight = (
            torch.randn(hidden, device=self.device, generator=torch.Generator(self.device).manual_seed(7))
            * 0.1
        ).to(torch.bfloat16)
        full_w1, full_w2 = (gather_rows(w)[0].float() for w in (w1, w2))
        experts = slice(rank * experts_per_rank, (rank + 1) * experts_per_rank)
        for _ in range(calls):
            poison_mega_heap()
            x = randn(num_tokens, hidden)
            logits = torch.randn(num_tokens, num_experts, device=self.device, generator=gen)
            if skew:
                logits[:, :experts_per_rank] += 3.0
            topk_w, topk_idx = logits.sigmoid().topk(num_topk, dim=-1)
            dy = randn(num_tokens, hidden)
            lx, ltw, lw1, lw2, lnw = (t.clone().requires_grad_() for t in (x, topk_w, w1, w2, norm_weight))
            accum = {}
            if fp32_accum:
                # Megatron's fused wgrad accumulation: dW is added into an fp32 main_grad holding a prior value
                for w in (lw1, lw2):
                    w.main_grad = torch.full(w.shape, 0.5, device=self.device, dtype=torch.float32)
                    w.grad_added_to_main_grad = False
                accum = {"fuse_wgrad_accum_pattern": "megatron"}
            l1, dispatch_weights, handle, state = fused_mega_moe_fp8_stage1(
                lx, topk_idx, ltw, lw1, group, activation=activation, **accum
            )
            y = fused_mega_moe_fp8_stage2(
                l1,
                dispatch_weights,
                handle,
                state,
                topk_idx,
                ltw,
                lw2,
                group,
                activation,
                post_norm_weight=lnw,
                post_norm_eps=EPS,
                **accum,
            )
            y.backward(dy)
            if fp32_accum:
                dw1, dw2 = (w.main_grad - 0.5 for w in (lw1, lw2))
            else:
                dw1, dw2 = lw1.grad, lw2.grad
            dnw = lnw.grad.float()
            dist.all_reduce(dnw, group=group)

            gx, row0 = gather_rows(x)
            refs = [
                t.detach().float().requires_grad_()
                for t in (gx, gather_rows(topk_w)[0], full_w1, full_w2, norm_weight)
            ]
            yr = _reference(refs[0], gather_rows(topk_idx)[0], *refs[1:], EPS)
            yr.backward(gather_rows(dy)[0].float())
            rows = slice(row0, row0 + num_tokens)
            results = [
                ("y", y, yr.detach()[rows]),
                ("dx", lx.grad, refs[0].grad[rows]),
                ("d topk_w", ltw.grad, refs[1].grad[rows]),
                ("dW1", dw1, refs[2].grad[experts]),
                ("dW2", dw2, refs[3].grad[experts]),
                ("d norm_weight", dnw, refs[4].grad),
            ]
            assert_snr_all_ranks(self, results, SNR_DB, _snr)

    def _two_micro_batches(self, merge, store):
        """dW1 / dW2 of two micro-batches (the same inputs on every call) into fp32 main_grads that start at 0.5,
        under the gradient-buffer ownership with a step of two writes and ``merge`` micro-batches per wgrad; with
        ``store`` the step's first write replaces main_grad. Returns the main_grads after each micro-batch and the
        fp32 reference's dW1 / dW2 of both."""
        advance_weight_generation()
        torch.cuda.set_device(self.device)
        group, rank = dist.group.WORLD, self.rank
        num_tokens, hidden, inter, experts_per_rank, num_topk = 512, 4096, 4096, 16, 8
        num_experts = experts_per_rank * self.world_size
        activation = GLUActivation.swiglu()
        gen = torch.Generator(device=self.device).manual_seed(4321 + rank)

        def randn(*shape, scale=1.0):
            return (torch.randn(*shape, device=self.device, generator=gen) * scale).to(torch.bfloat16)

        w1 = randn(experts_per_rank, 2 * inter, hidden, scale=2 / hidden**0.5)
        w2 = randn(experts_per_rank, hidden, inter, scale=2 / inter**0.5)
        norm_weight = (
            torch.randn(hidden, device=self.device, generator=torch.Generator(self.device).manual_seed(7))
            * 0.1
        ).to(torch.bfloat16)
        full_w1, full_w2 = (gather_rows(w)[0].float() for w in (w1, w2))
        experts = slice(rank * experts_per_rank, (rank + 1) * experts_per_rank)
        lw1, lw2 = (w.clone().requires_grad_() for w in (w1, w2))
        for w in (lw1, lw2):
            w.main_grad = torch.full(w.shape, 0.5, device=self.device, dtype=torch.float32)
            w.grad_added_to_main_grad = False
        accum = {"fuse_wgrad_accum_pattern": "megatron"}
        seen, ref_dw = [], [0.0, 0.0]
        # the env switches are read once and cached: set for this test only
        saved_merge, saved_store = (
            mega_fp8_impl.merge_group,
            envs._cache.get("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT"),
        )
        mega_fp8_impl.merge_group = lambda: merge
        envs._cache["PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT"] = store
        grad_ownership.begin_step(writes_per_step=2)
        try:
            for _ in range(2):
                poison_mega_heap()
                x = randn(num_tokens, hidden)
                logits = torch.randn(num_tokens, num_experts, device=self.device, generator=gen)
                topk_w, topk_idx = logits.sigmoid().topk(num_topk, dim=-1)
                dy = randn(num_tokens, hidden)
                lx, ltw, lnw = (t.clone().requires_grad_() for t in (x, topk_w, norm_weight))
                l1, dispatch_weights, handle, state = fused_mega_moe_fp8_stage1(
                    lx, topk_idx, ltw, lw1, group, activation=activation, **accum
                )
                y = fused_mega_moe_fp8_stage2(
                    l1,
                    dispatch_weights,
                    handle,
                    state,
                    topk_idx,
                    ltw,
                    lw2,
                    group,
                    activation,
                    post_norm_weight=lnw,
                    post_norm_eps=EPS,
                    **accum,
                )
                y.backward(dy)
                seen.append([lw1.main_grad.clone(), lw2.main_grad.clone()])
                refs = [
                    t.detach().float().requires_grad_()
                    for t in (gather_rows(x)[0], gather_rows(topk_w)[0], full_w1, full_w2, norm_weight)
                ]
                yr = _reference(refs[0], gather_rows(topk_idx)[0], *refs[1:], EPS)
                yr.backward(gather_rows(dy)[0].float())
                ref_dw = [ref_dw[0] + refs[2].grad[experts], ref_dw[1] + refs[3].grad[experts]]
        finally:
            mega_fp8_impl.merge_group = saved_merge
            if saved_store is None:
                envs._cache.pop("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", None)
            else:
                envs._cache["PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT"] = saved_store
            grad_ownership.begin_step()
            grad_ownership._step_begun = False
        return seen, ref_dw

    @skip_if_lt_x_gpu(2)
    @parametrize("store", [False, True])
    def test_fp32_wgrad_merged(self, store):
        # two micro-batches' dW1 / dW2 as one merged write per weight (PRIMUS_TURBO_WGRAD_ACCUM_MERGE = 2): main_grad
        # untouched after the first, both after the second (added, or with ``store`` replacing it), as the
        # micro-batches written one by one give them
        merged, ref_dw = self._two_micro_batches(2, store)
        separate, _ = self._two_micro_batches(1, store)
        for name, got in zip(("dW1", "dW2"), merged[0]):
            assert torch.equal(got, torch.full_like(got, 0.5)), f"rank {self.rank}: {name} not held"
        prior = 0.0 if store else 0.5
        results = [
            ("dW1 merged", merged[1][0] - prior, ref_dw[0]),
            ("dW2 merged", merged[1][1] - prior, ref_dw[1]),
        ]
        assert_snr_all_ranks(self, results, SNR_DB, _snr)
        results = [
            ("dW1 merged vs separate", merged[1][0] - prior, (separate[1][0] - prior).float()),
            ("dW2 merged vs separate", merged[1][1] - prior, (separate[1][1] - prior).float()),
        ]
        # the same products, summed over the columns in one GEMM instead of two
        assert_snr_all_ranks(self, results, 80, _snr)

    @skip_if_lt_x_gpu(2)
    def test_prologue_launched_ahead(self):
        """Stage1 with its dispatch prologue launched ahead (other work queued in between) gives the same bits as
        stage1 running the prologue itself, forward and backward."""
        torch.cuda.set_device(self.device)
        group, rank = dist.group.WORLD, self.rank
        num_tokens, hidden, inter, experts_per_rank, num_topk = 1024, 4096, 4096, 16, 8
        activation = GLUActivation.swiglu()
        gen = torch.Generator(device=self.device).manual_seed(4321 + rank)

        def randn(*shape, scale=1.0):
            return (torch.randn(*shape, device=self.device, generator=gen) * scale).to(torch.bfloat16)

        w1 = randn(experts_per_rank, 2 * inter, hidden, scale=2 / hidden**0.5)
        w2 = randn(experts_per_rank, hidden, inter, scale=2 / inter**0.5)
        norm_weight = (
            torch.randn(hidden, device=self.device, generator=torch.Generator(self.device).manual_seed(7))
            * 0.1
        ).to(torch.bfloat16)
        for _ in range(3):
            x, dy = randn(num_tokens, hidden), randn(num_tokens, hidden)
            logits = torch.randn(
                num_tokens, experts_per_rank * self.world_size, device=self.device, generator=gen
            )
            topk_w, topk_idx = logits.sigmoid().topk(num_topk, dim=-1)
            outs = []
            for ahead in (False, True):
                advance_weight_generation()
                lx, ltw, lw1, lw2, lnw = (
                    t.clone().requires_grad_() for t in (x, topk_w, w1, w2, norm_weight)
                )
                prologue = None
                if ahead:
                    prologue = fused_mega_moe_dispatch_prologue(num_tokens, hidden, topk_idx, ltw, lw1, group)
                # the work a launched-ahead prologue runs before (in a model, the projection and norm that make x)
                lx = (lx.float() @ torch.eye(hidden, device=self.device)).to(torch.bfloat16)
                l1, dispatch_weights, handle, state = fused_mega_moe_fp8_stage1(
                    lx, topk_idx, ltw, lw1, group, activation=activation, prologue=prologue
                )
                y = fused_mega_moe_fp8_stage2(
                    l1,
                    dispatch_weights,
                    handle,
                    state,
                    topk_idx,
                    ltw,
                    lw2,
                    group,
                    activation,
                    post_norm_weight=lnw,
                    post_norm_eps=EPS,
                )
                y.backward(dy)
                outs.append([y.detach(), ltw.grad, lw1.grad, lw2.grad, lnw.grad])
            for name, got, want in zip(("y", "d topk_w", "dW1", "dW2", "d norm_weight"), outs[1], outs[0]):
                assert torch.equal(got, want), f"rank {rank}: {name} differs with the prologue launched ahead"
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_muse_spark_shape(self):
        # Muse Spark's latent MoE: hidden (latent) 4096, expert FFN 4096, top-8
        self._run(1024, 4096, 4096, 16, 8)

    @skip_if_lt_x_gpu(2)
    def test_skewed(self):
        self._run(1024, 4096, 4096, 8, 8, skew=True)

    @skip_if_lt_x_gpu(2)
    def test_ragged(self):
        self._run(333, 4096, 4096, 8, 8, token_step=7)

    @skip_if_lt_x_gpu(2)
    def test_fp32_wgrad_accum(self):
        self._run(1024, 4096, 4096, 16, 8, calls=1, fp32_accum=True)

    @skip_if_lt_x_gpu(2)
    def test_small_hidden(self):
        self._run(512, 1024, 512, 4, 4)

    @skip_if_lt_x_gpu(2)
    def test_repeated_calls(self):
        self._run(256, 2048, 1024, 8, 8, calls=3)

    @skip_if_lt_x_gpu(2)
    @parametrize("routing", ["uniform", "skewed", "ragged"])
    def test_combine_only_any_grid(self, routing):
        """``combine_only_gfx1250`` (the post-norm forward's and the dx backward's combine) with fewer workgroups
        than CUs, and launches back to back with no barrier between them (an a2a-overlap schedule's communication
        stream), one rank held back: every output bit for bit the one-workgroup-per-CU launch's alone. A peer that
        pushed into a rank's combine buffer while that rank still reduced the previous launch broke both."""
        torch.cuda.set_device(self.device)
        group, rank = dist.group.WORLD, self.rank
        experts_per_rank, num_topk, hidden = 8, 8, 4096
        num_tokens = 333 + 7 * rank if routing == "ragged" else 1024
        gen = torch.Generator(device=self.device).manual_seed(4242 + rank)
        logits = torch.randn(
            num_tokens, experts_per_rank * self.world_size, device=self.device, generator=gen
        )
        if routing == "skewed":
            logits[:, :experts_per_rank] += 3.0
        topk_w, topk_idx = logits.sigmoid().topk(num_topk, dim=-1)
        x = torch.randn(num_tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
        w1 = torch.empty(
            experts_per_rank, 512, hidden, device=self.device, dtype=torch.bfloat16
        )  # shape only
        handle, dispatch_weights = run_dispatch_prologue(x, w1, group, topk_idx, topk_w)
        pool_rows = handle.pool_row_to_route.numel()
        norm_weight = (torch.randn(hidden, device=self.device, generator=gen) * 0.1).to(torch.bfloat16)
        l2s = [
            torch.randn(pool_rows, hidden, device=self.device, generator=gen).to(torch.bfloat16)
            for _ in range(4)
        ]
        grad_gate = torch.randn(pool_rows, device=self.device, generator=gen)
        # padding pool rows have no rstd
        routed = handle.pool_row_to_recv_token[:pool_rows] < int(
            get_symm_buffer_for_mega_moe().num_max_recv_tokens
        )

        def call(i, num_tail_combine):
            if i % 2:
                return combine_only_gfx1250(
                    l2s[i], handle, topk_idx, grad_gate=grad_gate, num_tail_combine=num_tail_combine
                )
            y, _, rstd = combine_only_gfx1250(
                l2s[i],
                handle,
                topk_idx,
                post_norm=(norm_weight, dispatch_weights, EPS),
                num_tail_combine=num_tail_combine,
            )
            return y, rstd[routed]

        alone = []
        for i in range(len(l2s)):
            poison_mega_heap()
            alone.append([t.clone() for t in call(i, 0)])
        bad = torch.zeros(1, device=self.device)
        for num_tail_combine in (0, 128, 17, 1):
            for delay_rank in (None, 0, -1):
                poison_mega_heap()
                late_rank(delay_rank)
                got = [call(i, num_tail_combine) for i in range(len(l2s))]
                for outs, wants in zip(got, alone):
                    for out, want in zip(outs, wants):
                        bad += int(not torch.equal(out.view(torch.uint8), want.view(torch.uint8)))
        dist.all_reduce(bad, group=group)
        self.assertEqual(int(bad.item()), 0, "a combine-only launch differs from the default grid's alone")


if __name__ == "__main__":
    run_tests()
