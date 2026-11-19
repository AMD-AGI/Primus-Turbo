###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# The reference flow this test drives is derived from DeepEP
# (https://github.com/deepseek-ai/DeepEP); see tests/pytorch/ref/deep_ep_ref.py.
#
# See LICENSE for license information.
###############################################################################

import os
import unittest
from typing import Optional
from unittest import mock

import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import primus_turbo.common.envs as envs
import primus_turbo.flydsl.deep_ep.arch as flydsl_arch
import primus_turbo.pytorch as pt
import primus_turbo.pytorch.deep_ep._compat as deep_ep_compat
import primus_turbo.pytorch.deep_ep.buffer as deep_ep_buffer
import primus_turbo.pytorch.deep_ep.flydsl_intranode as flydsl_intranode
from primus_turbo.flydsl.deep_ep.common import IS_GFX1250
from primus_turbo.flydsl.deep_ep.intranode_v2_kernel import combine_v2_layout, dispatch_v2_layout
from primus_turbo.pytorch.kernels.moe.moe_dispatch_combine_impl import (
    _get_backend_instance,
    _resolve_backend_name,
    clear_backend_instances,
    set_buffer_global_config,
)
from tests.pytorch.ref.deep_ep_ref import (
    get_dispatch_layout_ref,
    tune_and_verify_intranode,
)

# gfx1250 runs v2 and, for the tests, the FlyDSL port of v1 (the C++ DeepEP is not loaded there);
# every other GPU runs the C++ v1, and v2 when asked for (a VGPR copy instead of TDM)
GFX1250_VERSIONS = ["v1", "v2"]
VERSIONS = GFX1250_VERSIONS if IS_GFX1250 else ["v1", "v2"]


@instantiate_parametrized_tests
class DeepEPIntranodeTestCase(MultiProcessTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return torch.cuda.device_count()

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _init_process(self, backend: Optional[str] = "v1", **buffer_kwargs):
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="nccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        buffer = pt.deep_ep.Buffer(dist.group.WORLD, int(1e9), intranode_backend=backend, **buffer_kwargs)
        assert backend is None or buffer.intranode_backend == backend
        return buffer

    @staticmethod
    def _check_round_trip(buffer, num_tokens=512, hidden=4096, num_topk=4, num_experts=64):
        """Dispatch random tokens and combine them back; returns the dispatch's x, outputs and handle."""
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
        topk_idx = torch.topk(torch.rand((num_tokens, num_experts), device="cuda"), num_topk, dim=-1)[1]
        topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
        num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = buffer.get_dispatch_layout(
            topk_idx, num_experts
        )
        recv_x, _, recv_topk_weights, _, handle, _ = buffer.dispatch(
            x,
            num_tokens_per_rank=num_tokens_per_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
        )
        combined_x, combined_topk_weights, _ = buffer.combine(recv_x, handle, topk_weights=recv_topk_weights)
        torch.cuda.synchronize()
        ref_x = x.float() * is_token_in_rank.sum(dim=1, keepdim=True)
        assert torch.allclose(combined_x.float(), ref_x, rtol=2e-2, atol=2e-2)
        assert torch.allclose(combined_topk_weights, topk_weights)
        return x, recv_x, recv_topk_weights, handle

    @skip_if_lt_x_gpu(2)
    @parametrize("num_tokens", [4096])
    @parametrize("hidden", [4096])
    @parametrize("num_topk", [8])
    @parametrize("num_experts", [128])
    @parametrize("num_sms", [24])
    @parametrize("backend", VERSIONS)
    def test_intranode(
        self, num_tokens: int, hidden: int, num_topk: int, num_experts: int, num_sms: int, backend: str
    ):
        # Random data
        buffer = self._init_process(backend)
        group = dist.group.WORLD
        rank = self.rank
        num_ranks = group.size()
        torch.manual_seed(42 + rank)

        tune_and_verify_intranode(
            num_sms, num_tokens, hidden, num_topk, num_experts, rank, num_ranks, rank, buffer, group
        )

    @skip_if_lt_x_gpu(2)
    @parametrize("backend", VERSIONS)
    def test_dispatch_layout(self, backend: str):
        buffer = self._init_process(backend)
        num_ranks = dist.group.WORLD.size()
        torch.manual_seed(42 + self.rank)
        # (num_tokens, num_topk, num_experts, routing); top-k 20 exercises the per-expert fallback.
        cases = [
            (4099, 8, 128, "random"),
            (4099, 8, 128, "masked"),
            (32768, 8, 128, "even"),
            (1, 8, 128, "random"),
            (0, 8, 128, "random"),
            (777, 1, 64, "random"),
            (777, 9, 256, "masked"),
            (777, 20, 256, "random"),
        ]
        for num_tokens, num_topk, num_experts, routing in cases:
            if routing == "even":
                topk_idx = torch.arange(num_tokens * num_topk, device="cuda").view(num_tokens, num_topk)
                topk_idx = topk_idx % num_experts
            else:
                scores = torch.randn((num_tokens, num_experts), device="cuda").abs() + 1
                topk_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)[1]
                if routing == "masked":
                    topk_idx.masked_fill_(torch.rand(topk_idx.shape, device="cuda") < 0.2, -1)

            num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = buffer.get_dispatch_layout(
                topk_idx, num_experts
            )
            ref_per_rank, _, ref_per_expert, ref_in_rank = get_dispatch_layout_ref(
                topk_idx, num_experts, num_ranks=num_ranks
            )
            case = (num_tokens, num_topk, num_experts, routing)
            assert torch.equal(num_tokens_per_rank, ref_per_rank), case
            assert torch.equal(num_tokens_per_expert, ref_per_expert), case
            assert torch.equal(is_token_in_rank, ref_in_rank), case

    @skip_if_lt_x_gpu(2)
    @parametrize("backend", VERSIONS)
    def test_rank_receives_nothing(self, backend: str):
        """No token goes to rank 0: its dispatch receives nothing and its combine pushes nothing."""
        buffer = self._init_process(backend)
        num_ranks = dist.group.WORLD.size()
        num_tokens, hidden, num_topk, num_experts = 64, 4096, 4, 64
        torch.manual_seed(42 + self.rank)
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
        scores = torch.rand((num_tokens, num_experts), device="cuda")
        scores[:, : num_experts // num_ranks] = -1
        topk_idx = torch.topk(scores, num_topk, dim=-1)[1]
        topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")

        num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = buffer.get_dispatch_layout(
            topk_idx, num_experts
        )
        recv_x, _, recv_topk_weights, _, handle, _ = buffer.dispatch(
            x,
            num_tokens_per_rank=num_tokens_per_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
        )
        if self.rank == 0:
            assert recv_x.size(0) == 0, recv_x.shape
        combined_x, combined_topk_weights, _ = buffer.combine(recv_x, handle, topk_weights=recv_topk_weights)
        torch.cuda.synchronize()
        ref_x = x.float() * is_token_in_rank.sum(dim=1, keepdim=True)
        assert torch.allclose(combined_x.float(), ref_x, rtol=2e-2, atol=2e-2)
        assert torch.allclose(combined_topk_weights, topk_weights)

    @skip_if_lt_x_gpu(2)
    @parametrize("backend", VERSIONS)
    def test_combine_ignores_the_worst_case_tail(self, backend: str):
        """After a ``num_worst_tokens`` dispatch, the combine's x has the worst-case row count and
        only the received rows are meaningful: NaN in the rest must not reach any token."""
        buffer = self._init_process(backend)
        num_ranks = dist.group.WORLD.size()
        num_tokens, hidden, num_topk, num_experts = 1024, 4096, 8, 128
        torch.manual_seed(42 + self.rank)
        for _ in range(8):
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
            topk_idx = torch.topk(torch.rand((num_tokens, num_experts), device="cuda"), num_topk, dim=-1)[1]
            topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
            num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = buffer.get_dispatch_layout(
                topk_idx, num_experts
            )
            recv_x, recv_topk_idx, recv_topk_weights, _, handle, _ = buffer.dispatch(
                x,
                num_tokens_per_rank=num_tokens_per_rank,
                is_token_in_rank=is_token_in_rank,
                num_tokens_per_expert=num_tokens_per_expert,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_worst_tokens=num_tokens * num_ranks,
            )
            assert recv_x.size(0) == num_tokens * num_ranks, recv_x.shape
            received = int((recv_topk_idx >= 0).any(dim=1).sum())
            recv_x[received:] = float("nan")
            recv_topk_weights[received:] = float("nan")
            combined_x, combined_topk_weights, _ = buffer.combine(
                recv_x, handle, topk_weights=recv_topk_weights
            )
            torch.cuda.synchronize()
            ref_x = x.float() * is_token_in_rank.sum(dim=1, keepdim=True)
            assert torch.isfinite(combined_x).all(), "the worst-case tail reached the combine"
            assert torch.allclose(combined_x.float(), ref_x, rtol=2e-2, atol=2e-2)
            assert torch.allclose(combined_topk_weights, topk_weights)
        dist.barrier()

    @unittest.skipUnless(IS_GFX1250, "both versions run on gfx1250 only")
    @skip_if_lt_x_gpu(2)
    @parametrize("backend", GFX1250_VERSIONS)
    def test_destroy_and_recreate(self, backend: str):
        """``destroy()`` (collective) frees the heap, and a new buffer on the same group works."""
        buffer = self._init_process(backend, explicitly_destroy=True)
        torch.manual_seed(42 + self.rank)
        for _ in range(2):
            self._check_round_trip(buffer)
            buffer.destroy()
            buffer = pt.deep_ep.Buffer(
                dist.group.WORLD, int(1e9), intranode_backend=backend, explicitly_destroy=True
            )
        self._check_round_trip(buffer)
        buffer.destroy()

    @skip_if_lt_x_gpu(2)
    def test_default_backend(self):
        """A Buffer with no backend takes this GPU's default and runs a dispatch + combine."""
        expected = "v2" if IS_GFX1250 else "v1"
        buffer = self._init_process(None)
        assert buffer.intranode_backend == expected, (buffer.intranode_backend, expected)
        torch.manual_seed(42 + self.rank)
        self._check_round_trip(buffer)
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_v2_channels_of_many_tiles(self):
        """A channel of more tokens than one tile of the v2 dispatch waits for the tails before it copies
        its received rows; a channel of one tile (the other tests) copies each row as it lands, without TDM."""
        buffer = self._init_process("v2")
        num_sms = pt.deep_ep.Buffer.num_sms
        pt.deep_ep.Buffer.set_num_sms(2)
        try:
            self._check_round_trip(buffer, num_tokens=4096)
        finally:
            pt.deep_ep.Buffer.set_num_sms(num_sms)
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_v2_refuses_graph_capture(self):
        """A replay would rerun a call's host-side epochs: v2 dispatch and combine raise under
        capture before touching any state, and the buffer keeps working."""
        buffer = self._init_process("v2")
        torch.manual_seed(42 + self.rank)
        x, recv_x, recv_topk_weights, handle = self._check_round_trip(buffer)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with self.assertRaisesRegex(RuntimeError, "CUDA graph"):
                buffer.dispatch(x, handle=handle)
            with self.assertRaisesRegex(RuntimeError, "CUDA graph"):
                buffer.combine(recv_x, handle, topk_weights=recv_topk_weights)
        self._check_round_trip(buffer)
        dist.barrier()

    @unittest.skipIf(IS_GFX1250, "the SDMA combine writes gfx9 SDMA packets")
    @skip_if_lt_x_gpu(2)
    @parametrize("chunk_rows", [1, 64, 1024])
    def test_v2_sdma_combine_matches_the_cu_push(self, chunk_rows: int):
        """PRIMUS_TURBO_DEEPEP_V2_SDMA: the combine pushes its rows through the SDMA engines, and its outputs
        are bit-identical to the CU push's, over batches of several sizes, a rank that receives nothing and
        a worst-case tail of NaN rows."""
        buffer = self._init_process("v2")
        envs.set_env("PRIMUS_TURBO_DEEPEP_V2_SDMA", "1")
        envs.set_env("PRIMUS_TURBO_DEEPEP_V2_SDMA_CHUNK_ROWS", str(chunk_rows))
        try:
            sdma_buffer = pt.deep_ep.Buffer(dist.group.WORLD, int(1e9), intranode_backend="v2")
        finally:
            envs.set_env("PRIMUS_TURBO_DEEPEP_V2_SDMA", None)
            envs.set_env("PRIMUS_TURBO_DEEPEP_V2_SDMA_CHUNK_ROWS", None)
        assert sdma_buffer.intranode_runtime.sdma_chunk_rows == chunk_rows
        assert buffer.intranode_runtime.sdma_chunk_rows == 0
        num_ranks = dist.group.WORLD.size()
        hidden, num_topk, num_experts = 7168, 8, 256
        torch.manual_seed(42 + self.rank)
        # (tokens, routing): "skip0" sends nothing to rank 0, "worst" adds a NaN worst-case tail
        cases = [(4096, "random"), (1, "random"), (777, "random"), (3000, "skip0"), (1024, "worst")] * 2
        for num_tokens, routing in cases:
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
            scores = torch.rand((num_tokens, num_experts), device="cuda")
            if routing == "skip0":
                scores[:, : num_experts // num_ranks] = -1
            topk_idx = torch.topk(scores, num_topk, dim=-1)[1]
            topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
            outputs = []
            for b in (buffer, sdma_buffer):
                num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = b.get_dispatch_layout(
                    topk_idx, num_experts
                )
                worst = {"num_worst_tokens": num_tokens * num_ranks} if routing == "worst" else {}
                recv_x, recv_topk_idx, recv_topk_weights, _, handle, _ = b.dispatch(
                    x,
                    num_tokens_per_rank=num_tokens_per_rank,
                    is_token_in_rank=is_token_in_rank,
                    num_tokens_per_expert=num_tokens_per_expert,
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                    **worst,
                )
                if routing == "worst":
                    received = int((recv_topk_idx >= 0).any(dim=1).sum())
                    recv_x[received:] = float("nan")
                    recv_topk_weights[received:] = float("nan")
                # what each rank sends back differs from what it received, so the sum is not trivial
                recv_x = recv_x * (self.rank + 1)
                outputs.append(b.combine(recv_x, handle, topk_weights=recv_topk_weights)[:2])
            torch.cuda.synchronize()
            (cu_x, cu_w), (sdma_x, sdma_w) = outputs
            case = (num_tokens, routing, chunk_rows)
            assert torch.isfinite(sdma_x).all(), case
            assert torch.equal(cu_x, sdma_x), case
            assert torch.equal(cu_w, sdma_w), case
        dist.barrier()

    @unittest.skipIf(IS_GFX1250, "the SDMA dispatch writes gfx9 SDMA packets")
    @skip_if_lt_x_gpu(2)
    @parametrize("chunk_rows", [1, 64, 1024])
    def test_v2_sdma_dispatch_matches_the_cu_push(self, chunk_rows: int):
        """PRIMUS_TURBO_DEEPEP_V2_SDMA_DISPATCH: the dispatch sends its rows to the other ranks through the
        SDMA engines, and every output, the handle's included, is bit-identical to the CU dispatch's: bf16 and
        fp8 rows, a fresh and a cached dispatch, a rank that receives nothing, a worst-case allocation and
        channels of more than one tile."""
        buffer = self._init_process("v2")
        env = {
            "PRIMUS_TURBO_DEEPEP_V2_SDMA": "1",
            "PRIMUS_TURBO_DEEPEP_V2_SDMA_DISPATCH": "1",
            "PRIMUS_TURBO_DEEPEP_V2_SDMA_DISPATCH_CHUNK_ROWS": str(chunk_rows),
        }
        for name, value in env.items():
            envs.set_env(name, value)
        try:
            sdma_buffer = pt.deep_ep.Buffer(dist.group.WORLD, int(1e9), intranode_backend="v2")
        finally:
            for name in env:
                envs.set_env(name, None)
        assert sdma_buffer.intranode_runtime.sdma_dispatch_chunk_rows == chunk_rows
        assert buffer.intranode_runtime.sdma_dispatch_chunk_rows == 0
        num_ranks = dist.group.WORLD.size()
        hidden, num_topk, num_experts = 7168, 8, 256
        num_sms = pt.deep_ep.Buffer.num_sms
        torch.manual_seed(42 + self.rank)
        # (tokens, routing, row type, SMs): "skip0" sends nothing to rank 0, "worst" a worst-case allocation;
        # 2 SMs make channels of several tiles
        cases = [
            (4096, "random", "bf16", num_sms),
            (1, "random", "bf16", num_sms),
            (777, "random", "fp8", num_sms),
            (3000, "skip0", "bf16", num_sms),
            (1024, "worst", "bf16", num_sms),
            (4096, "random", "fp8", 2),
        ] * 2

        def as_bytes(t):
            return t.view(torch.uint8) if t.element_size() == 1 else t

        try:
            for num_tokens, routing, row_type, sms in cases:
                pt.deep_ep.Buffer.set_num_sms(sms)
                if row_type == "fp8":
                    x = torch.randint(0, 256, (num_tokens, hidden), dtype=torch.uint8, device="cuda")
                    x = (x.view(torch.float8_e4m3fn), torch.rand((num_tokens, hidden // 128), device="cuda"))
                else:
                    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
                scores = torch.rand((num_tokens, num_experts), device="cuda")
                if routing == "skip0":
                    scores[:, : num_experts // num_ranks] = -1
                topk_idx = torch.topk(scores, num_topk, dim=-1)[1]
                topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
                outputs = []
                for b in (buffer, sdma_buffer):
                    num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = (
                        b.get_dispatch_layout(topk_idx, num_experts)
                    )
                    worst = {"num_worst_tokens": num_tokens * num_ranks} if routing == "worst" else {}
                    recv_x, recv_topk_idx, recv_topk_weights, _, handle, _ = b.dispatch(
                        x,
                        num_tokens_per_rank=num_tokens_per_rank,
                        is_token_in_rank=is_token_in_rank,
                        num_tokens_per_expert=num_tokens_per_expert,
                        topk_idx=topk_idx,
                        topk_weights=topk_weights,
                        **worst,
                    )
                    cached_x = b.dispatch(x, handle=handle)[0]
                    # a worst-case allocation leaves the rows past the received ones unwritten, but for
                    # their top-k indices (-1)
                    received = handle[0][-1, self.rank].item()
                    rows = [recv_x, cached_x] if isinstance(recv_x, torch.Tensor) else [*recv_x, *cached_x]
                    rows += [recv_topk_weights, handle[3]]
                    tensors = [as_bytes(t[:received]) for t in rows] + [recv_topk_idx]
                    tensors += [h for i, h in enumerate(handle) if i != 3]
                    outputs.append(tensors)
                torch.cuda.synchronize()
                case = (num_tokens, routing, row_type, sms, chunk_rows)
                for i, (cu, sdma) in enumerate(zip(*outputs)):
                    assert torch.equal(cu, sdma), (case, i)
        finally:
            pt.deep_ep.Buffer.set_num_sms(num_sms)
        dist.barrier()

    @unittest.skipIf(IS_GFX1250, "the SDMA queues carry gfx9 SDMA packets")
    @skip_if_lt_x_gpu(2)
    def test_v2_sdma_buffers_share_queues(self):
        """Two SDMA buffers of a process share one set of SDMA queues; a combine of one and a cached dispatch
        of the other, on their own streams at once, write into the same queues, and both outputs are
        bit-identical to the CU path's."""
        buffer = self._init_process("v2")
        env = {"PRIMUS_TURBO_DEEPEP_V2_SDMA": "1", "PRIMUS_TURBO_DEEPEP_V2_SDMA_DISPATCH": "1"}
        for name, value in env.items():
            envs.set_env(name, value)
        try:
            a, b = (pt.deep_ep.Buffer(dist.group.WORLD, int(1e9), intranode_backend="v2") for _ in range(2))
        finally:
            for name in env:
                envs.set_env(name, None)
        assert a.intranode_runtime.sdma_queues is b.intranode_runtime.sdma_queues
        num_tokens, hidden, num_topk, num_experts = 4096, 7168, 8, 256
        torch.manual_seed(42 + self.rank)
        for _ in range(4):
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
            topk_idx = torch.topk(torch.rand((num_tokens, num_experts), device="cuda"), num_topk, dim=-1)[1]
            topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
            dispatched = {}
            for name, bb in (("cu", buffer), ("a", a), ("b", b)):
                num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = bb.get_dispatch_layout(
                    topk_idx, num_experts
                )
                recv_x, _, recv_topk_weights, _, handle, _ = bb.dispatch(
                    x,
                    num_tokens_per_rank=num_tokens_per_rank,
                    is_token_in_rank=is_token_in_rank,
                    num_tokens_per_expert=num_tokens_per_expert,
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                )
                # what each rank sends back differs from what it received, so the sum is not trivial
                dispatched[name] = (recv_x * (self.rank + 1), recv_topk_weights, handle)
            x2 = x * 2
            cu_x, cu_w, cu_handle = dispatched["cu"]
            ref_combined = buffer.combine(cu_x, cu_handle, topk_weights=cu_w)[:2]
            ref_dispatched = buffer.dispatch(x2, handle=cu_handle)[0]
            torch.cuda.synchronize()
            a_x, a_w, a_handle = dispatched["a"]
            combined = a.combine(a_x, a_handle, topk_weights=a_w, async_finish=True)
            redispatched = b.dispatch(x2, handle=dispatched["b"][2], async_finish=True)
            combined[2].current_stream_wait()
            redispatched[-1].current_stream_wait()
            torch.cuda.synchronize()
            assert torch.equal(combined[0], ref_combined[0])
            assert torch.equal(combined[1], ref_combined[1])
            assert torch.equal(redispatched[0], ref_dispatched)
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_moe_ops_size_the_v2_buffer(self):
        """moe_dispatch / moe_combine on v2 through init_buffer: the buffer is sized from the
        dispatched tokens and grows for a larger dispatch."""
        if not IS_GFX1250:
            # the moe ops take this GPU's default version, v1 on gfx942 / gfx950
            for module in (flydsl_intranode, deep_ep_buffer):
                self.enterContext(mock.patch.object(module, "default_intranode_backend", return_value="v2"))
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        group = dist.group.WORLD
        num_ranks = group.size()
        clear_backend_instances()
        set_buffer_global_config(num_use_cu=24)
        backend = _get_backend_instance(_resolve_backend_name())
        hidden, num_topk, num_experts = 4096, 4, 64
        torch.manual_seed(42 + self.rank)
        sizes = []
        for num_tokens in (4096, 12288):
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
            topk_idx = torch.topk(torch.rand((num_tokens, num_experts), device="cuda"), num_topk, dim=-1)[1]
            topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
            recv_x, _, _, _, handle = pt.ops.moe_dispatch(x, topk_idx, topk_weights, num_experts, group)
            combined_x = pt.ops.moe_combine(recv_x, group, handle)
            torch.cuda.synchronize()
            in_rank = torch.zeros((num_tokens, num_ranks), dtype=torch.bool, device="cuda")
            in_rank.scatter_(1, topk_idx // (num_experts // num_ranks), True)
            ref_x = x.float() * in_rank.sum(dim=1, keepdim=True)
            assert torch.allclose(combined_x.float(), ref_x, rtol=2e-2, atol=2e-2)
            buffer = backend._buffer
            assert buffer.intranode_backend == "v2"
            hint = pt.deep_ep.Buffer.get_token_buffer_size_hint(num_tokens, 2 * hidden, num_ranks, num_topk)
            assert buffer.num_nvl_bytes >= hint, (buffer.num_nvl_bytes, hint)
            sizes.append(buffer.num_nvl_bytes)
        assert sizes[1] > sizes[0], sizes
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_moe_ops_v2_buffer_with_uneven_tokens(self):
        """moe_dispatch / moe_combine on v2 with a different number of tokens on every rank: the
        buffers are sized from the group's largest dispatch, so later dispatches up to it do not grow them."""
        if not IS_GFX1250:
            # the moe ops take this GPU's default version, v1 on gfx942 / gfx950
            for module in (flydsl_intranode, deep_ep_buffer):
                self.enterContext(mock.patch.object(module, "default_intranode_backend", return_value="v2"))
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        group = dist.group.WORLD
        num_ranks = group.size()
        clear_backend_instances()
        set_buffer_global_config(num_use_cu=24)
        backend = _get_backend_instance(_resolve_backend_name())
        hidden, num_topk, num_experts = 4096, 4, 64
        torch.manual_seed(42 + self.rank)
        max_tokens = 2048 * num_ranks
        sizes = []
        # the last rank sends the most first, then rank 0 does
        for num_tokens in (2048 * (self.rank + 1), 2048 * (num_ranks - self.rank)):
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
            topk_idx = torch.topk(torch.rand((num_tokens, num_experts), device="cuda"), num_topk, dim=-1)[1]
            topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
            recv_x, _, _, _, handle = pt.ops.moe_dispatch(x, topk_idx, topk_weights, num_experts, group)
            combined_x = pt.ops.moe_combine(recv_x, group, handle)
            torch.cuda.synchronize()
            in_rank = torch.zeros((num_tokens, num_ranks), dtype=torch.bool, device="cuda")
            in_rank.scatter_(1, topk_idx // (num_experts // num_ranks), True)
            ref_x = x.float() * in_rank.sum(dim=1, keepdim=True)
            assert torch.allclose(combined_x.float(), ref_x, rtol=2e-2, atol=2e-2)
            hint = pt.deep_ep.Buffer.get_token_buffer_size_hint(max_tokens, 2 * hidden, num_ranks, num_topk)
            assert backend._buffer.num_nvl_bytes >= hint, (backend._buffer.num_nvl_bytes, hint)
            sizes.append(backend._buffer.num_nvl_bytes)
        assert sizes[0] == sizes[1], sizes
        dist.barrier()


class IntranodeBackendSelectionTestCase(TestCase):
    """``get_intranode_backend`` per architecture, host only (``get_rocm_arch`` is patched)."""

    def _resolve(self, arch: str, backend: Optional[str] = None) -> str:
        with mock.patch.object(flydsl_arch, "get_rocm_arch", return_value=arch):
            return flydsl_intranode.get_intranode_backend(backend)

    def test_default_per_architecture(self):
        expected = {"gfx942": "v1", "gfx950": "v1", "gfx942:sramecc+:xnack-": "v1", "gfx1250": "v2"}
        for arch, backend in expected.items():
            assert self._resolve(arch) == backend, arch

    def test_other_architectures_raise(self):
        for arch in ("gfx1260", "gfx1100", "gfx90a"):
            for backend in (None, "v1", "v2"):
                with self.assertRaisesRegex(
                    RuntimeError,
                    rf"not supported on {arch} \(supported: gfx942, gfx950, gfx1250\); use the all-to-all \(RCCL\)",
                ):
                    self._resolve(arch, backend)

    def test_other_architectures_log_the_rccl_fallback(self):
        with mock.patch.object(flydsl_arch.logger, "error") as log_error:
            with self.assertRaises(RuntimeError):
                self._resolve("gfx1260")
        log_error.assert_called_once()
        assert "not supported on gfx1260" in log_error.call_args.args[0]
        assert "all-to-all (RCCL) token dispatcher" in log_error.call_args.args[0]

    def test_no_environment_variable_picks_the_backend(self):
        with mock.patch.dict(os.environ, {"PRIMUS_TURBO_DEEPEP_INTRANODE_BACKEND": "v1"}):
            assert self._resolve("gfx1250") == "v2"
            assert self._resolve("gfx950") == "v1"

    def test_argument_overrides_the_default(self):
        for arch in ("gfx1250", "gfx950"):
            for backend in ("v1", "v2", " V2 "):
                assert self._resolve(arch, backend) == backend.strip().lower()
        for old_name in ("cpp", "flydsl", "flydsl_v2"):
            with self.assertRaisesRegex(ValueError, "Unknown DeepEP intranode backend"):
                self._resolve("gfx1250", old_name)

    def test_v2_on_gfx9_warns_and_names_the_default(self):
        with (
            mock.patch.object(flydsl_arch, "get_rocm_arch", return_value="gfx950"),
            mock.patch.object(flydsl_intranode.FlyDSLIntranodeRuntime, "__init__", return_value=None),
            mock.patch.object(flydsl_intranode.logger, "warning") as warning,
        ):
            flydsl_intranode.FlyDSLIntranodeV2Runtime(None, 0, None)
        warning.assert_called_once()
        self.assertRegex(warning.call_args.args[0], "experimental.*'v1'")


class ArchDependentHostTestCase(TestCase):
    """The host decisions that follow ``get_rocm_arch`` (patched), host only."""

    def _arch(self, arch: str):
        return mock.patch.object(flydsl_arch, "get_rocm_arch", return_value=arch)

    def test_cpp_deepep_loads_on_its_architectures_only(self):
        try:
            import primus_turbo.pytorch._C.deep_ep  # noqa: F401

            built = True
        except ImportError:
            built = False
        for arch in ("gfx942", "gfx950", "gfx1250", "gfx1260"):
            with self._arch(arch):
                module = deep_ep_compat._load_deep_ep_cpp()
            loads = built and arch in flydsl_arch.CPP_DEEPEP_ARCHS
            assert (module is not None) == loads, (arch, built)

    def test_v1_on_gfx1250_takes_larger_combine_chunks(self):
        expected = {
            ("gfx1250", "v1", 2): 48,
            ("gfx1250", "v1", 4): 24,
            ("gfx1250", "v1", 8): 4,
            ("gfx1250", "v2", 2): 10,
            ("gfx1250", None, 2): 10,
            ("gfx950", "v1", 2): 10,
            ("gfx950", None, 4): 9,
        }
        for (arch, backend, num_ranks), send_tokens in expected.items():
            with self._arch(arch):
                config = pt.deep_ep.Buffer.get_combine_config(num_ranks, backend)
            assert config.num_max_nvl_chunked_send_tokens == send_tokens, (arch, backend, num_ranks)

    def test_device_arch_must_match_get_rocm_arch(self):
        props = mock.Mock(gcnArchName="gfx942:sramecc+:xnack-")
        with (
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            with self._arch("gfx942"):
                deep_ep_buffer._check_device_arch()
            with (
                self._arch("gfx1250"),
                self.assertRaisesRegex(
                    RuntimeError, "this GPU is gfx942, but get_rocm_arch\\(\\) returns gfx1250"
                ),
            ):
                deep_ep_buffer._check_device_arch()

    def test_missing_cpp_deepep_names_the_reason(self):
        with mock.patch.object(deep_ep_buffer, "deep_ep_cpp", None):
            with (
                self._arch("gfx1250"),
                self.assertRaisesRegex(
                    RuntimeError,
                    "not loaded on gfx1250: only gfx942 / gfx950 run it. On gfx1250 DeepEP runs intranode only: "
                    "2 / 4 / 8 ranks.*all-to-all \\(RCCL\\) token dispatcher",
                ),
            ):
                deep_ep_buffer._require_deep_ep_cpp("the low-latency mode")
            with (
                self._arch("gfx950"),
                self.assertRaisesRegex(
                    RuntimeError, "this build of primus_turbo does not include.*needs a build with it"
                ),
            ):
                deep_ep_buffer._require_deep_ep_cpp("the low-latency mode")
            with self._arch("gfx1260"), self.assertRaisesRegex(RuntimeError, "not supported on gfx1260"):
                deep_ep_buffer._require_deep_ep_cpp("the low-latency mode")


class TokenBufferSizeHintTestCase(TestCase):
    """``Buffer.get_token_buffer_size_hint``, host only."""

    def test_v2_heap_holds_the_batch(self):
        for num_tokens, num_ranks, hidden, num_topk in (
            (4096, 2, 7168, 8),
            (32768, 4, 2880, 4),
            (1, 8, 256, 1),
        ):
            hidden_bytes, rows = 2 * hidden, num_tokens * num_ranks
            num_bytes = pt.deep_ep.Buffer.get_token_buffer_size_hint(
                num_tokens, hidden_bytes, num_ranks, num_topk, backend="v2"
            )
            # bf16 rows, fp8 rows with per-32 scales, and the combine slots
            assert dispatch_v2_layout(num_bytes, hidden_bytes, num_topk, 8, 0)[1] >= rows
            assert dispatch_v2_layout(num_bytes, hidden, num_topk, 8, hidden // 32)[1] >= rows
            assert combine_v2_layout(num_bytes, hidden_bytes, num_topk)[1] >= rows

    def test_v1_takes_no_token_hint(self):
        assert pt.deep_ep.Buffer.get_token_buffer_size_hint(4096, 8192, 2, 8, backend="v1") == 0
        with self.assertRaises(ValueError):
            pt.deep_ep.Buffer.get_token_buffer_size_hint(0, 8192, 2, 8, backend="v2")


if __name__ == "__main__":
    run_tests()
