###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# The reference flow this test drives is derived from DeepEP
# (https://github.com/deepseek-ai/DeepEP); see tests/pytorch/ref/deep_ep_ref.py.
#
# See LICENSE for license information.
###############################################################################

import ctypes
import functools
import os
import unittest
from typing import Optional
from unittest import mock

import pytest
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

import primus_turbo.flydsl.deep_ep.arch as flydsl_arch
import primus_turbo.flydsl.deep_ep.sdma as sdma_device
import primus_turbo.pytorch as pt
import primus_turbo.pytorch.deep_ep._compat as deep_ep_compat
import primus_turbo.pytorch.deep_ep.buffer as deep_ep_buffer
import primus_turbo.pytorch.deep_ep.flydsl_intranode as flydsl_intranode
import primus_turbo.pytorch.deep_ep.v2_sdma as v2_sdma
from primus_turbo.flydsl.deep_ep.common import IS_GFX1250
from primus_turbo.flydsl.deep_ep.intranode_v2_kernel import (
    MAX_EPOCH,
    combine_v2_layout,
    dispatch_v2_layout,
)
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

# FlyDSL intranode DeepEP (primus_turbo/flydsl/deep_ep) runs on gfx1250; the C++ DeepEP is not loaded there.
pytestmark = pytest.mark.gfx1250

# gfx1250 runs v2 and, for the tests, the FlyDSL port of v1 (the C++ DeepEP is not loaded there);
# every other GPU runs the C++ v1, and v2 when asked for (a VGPR copy instead of TDM). v2 is tested on
# gfx950 and gfx1250 only, so its tests skip elsewhere (gfx942)
GFX1250_VERSIONS = ["v1", "v2"]
V2_TESTED = flydsl_arch.TRAITS.name in ("gfx950", "gfx1250")
VERSIONS = ["v1", "v2"] if V2_TESTED else ["v1"]
needs_v2 = unittest.skipUnless(V2_TESTED, "DeepEP v2 is tested on gfx950 and gfx1250 only")


@functools.lru_cache(maxsize=None)
def _hip():
    """The HIP runtime torch has loaded."""
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps if "libamdhip64" in line)
    return ctypes.CDLL(path)


def _sdma_cursors(pool):
    """The bytes each queue of an SDMA ``pool`` has taken so far: the cursor of its ``DeviceQueue``,
    which the kernels keep in device memory."""
    torch.cuda.synchronize()
    words = (ctypes.c_uint64 * (sdma_device.QUEUE_WORDS * pool.num_queues))()
    source = ctypes.c_void_p(pool.device_queues)
    err = _hip().hipMemcpy(words, source, ctypes.c_size_t(ctypes.sizeof(words)), 2)  # device to host
    assert err == 0, f"hipMemcpy (device to host) of the SDMA queues returned {err}"
    return [words[q * sdma_device.QUEUE_WORDS + sdma_device._CURSOR] for q in range(pool.num_queues)]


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
    def test_v2_sdma_matches_the_cu_path(self):
        """``v2_sdma``, dispatch and combine in 8-row chunks, moves the bytes the CUs move (TDM on gfx1250,
        the register copy on gfx950), call after call: past the wrap of the dispatch epoch and of every
        queue's ring, then once with channels of several tiles."""
        traits = flydsl_arch.TRAITS
        if not traits.sdma_packets:
            self.skipTest(f"DeepEP V2 has no SDMA path on {traits.name}")
        if not v2_sdma.v2_sdma_available():
            self.skipTest("built without the DeepEP V2 SDMA queues")
        cus = self._init_process("v2", explicitly_destroy=True, v2_sdma=pt.deep_ep.V2SdmaConfig(0, 0))
        sdma = pt.deep_ep.Buffer(
            dist.group.WORLD,
            int(1e9),
            intranode_backend="v2",
            explicitly_destroy=True,
            v2_sdma=pt.deep_ep.V2SdmaConfig(combine_chunk_rows=8, dispatch_chunk_rows=8),
        )
        (pool,) = v2_sdma._POOLS.values()
        torch.manual_seed(42 + self.rank)
        hidden, num_topk, num_experts = 4096, 4, 64

        def compare(call, num_tokens):
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
            topk_idx = torch.topk(torch.rand((num_tokens, num_experts), device="cuda"), num_topk, dim=-1)[1]
            topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
            outputs = []
            for buffer in (cus, sdma):
                layout = buffer.get_dispatch_layout(topk_idx, num_experts)
                num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = layout
                recv_x, _, recv_topk_weights, _, handle, _ = buffer.dispatch(
                    x,
                    num_tokens_per_rank=num_tokens_per_rank,
                    is_token_in_rank=is_token_in_rank,
                    num_tokens_per_expert=num_tokens_per_expert,
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                )
                combined_x, combined_topk_weights, _ = buffer.combine(
                    recv_x, handle, topk_weights=recv_topk_weights
                )
                outputs.append((recv_x, recv_topk_weights, combined_x, combined_topk_weights))
            names = ("recv_x", "recv_topk_weights", "combined_x", "combined_topk_weights")
            for name, a, b in zip(names, *outputs):
                self.assertTrue(torch.equal(a, b), f"call {call}: SDMA {name} differs from the CU path")

        min_calls = MAX_EPOCH + 3  # the dispatch epoch goes back to 1 at call MAX_EPOCH + 1
        calls, wrapped = 0, False
        while calls < min_calls or not wrapped:
            if calls >= 8 * MAX_EPOCH:
                self.fail(f"the rings did not wrap: cursors {_sdma_cursors(pool)}, ring {pool.ring_bytes}")
            compare(calls, 512)
            calls += 1
            if calls >= min_calls:
                # the calls are collective: every rank stops after the same one
                wrapped = torch.tensor(int(min(_sdma_cursors(pool)) > pool.ring_bytes), device="cuda")
                dist.all_reduce(wrapped, op=dist.ReduceOp.MIN)
                wrapped = bool(wrapped.item())
        # 2048 tokens a channel, two tiles: without TDM the SDMA dispatch still copies each row as it lands
        num_sms = pt.deep_ep.Buffer.num_sms
        pt.deep_ep.Buffer.set_num_sms(2)
        try:
            compare(calls, 4096)
        finally:
            pt.deep_ep.Buffer.set_num_sms(num_sms)
        for buffer in (cus, sdma):
            buffer.destroy()

    @skip_if_lt_x_gpu(2)
    def test_v2_sdma_push_longer_than_a_ring(self):
        """A combine whose push to each peer is longer than the queue's ring: every token goes to every
        rank and a fence follows every row (``combine_chunk_rows=1``, two copies and a fence, 72 bytes of
        packets a row), so the producer reads the engine's read pointer to wait for room, and the bytes
        still match the CU path. It runs the wait; it cannot show that the wait was needed, as the engine
        may keep up with the producer."""
        traits = flydsl_arch.TRAITS
        if not traits.sdma_packets:
            self.skipTest(f"DeepEP V2 has no SDMA path on {traits.name}")
        if not v2_sdma.v2_sdma_available():
            self.skipTest("built without the DeepEP V2 SDMA queues")
        cus = self._init_process("v2", explicitly_destroy=True, v2_sdma=pt.deep_ep.V2SdmaConfig(0, 0))
        sdma = pt.deep_ep.Buffer(
            dist.group.WORLD,
            int(1e9),
            intranode_backend="v2",
            explicitly_destroy=True,
            v2_sdma=pt.deep_ep.V2SdmaConfig(combine_chunk_rows=1),
        )
        (pool,) = v2_sdma._POOLS.values()
        num_ranks = self.world_size
        torch.manual_seed(42 + self.rank)
        # a small row keeps the heap small; the packets do not depend on the row size
        num_tokens, hidden, num_experts = 98304, 128, 8 * num_ranks
        num_topk = num_ranks
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
        # one expert of every rank: each token goes to every rank
        topk_idx = torch.arange(num_ranks, device="cuda") * (num_experts // num_ranks) + torch.randint(
            0, num_experts // num_ranks, (num_tokens, num_ranks), device="cuda"
        )
        topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
        outputs = []
        before = _sdma_cursors(pool)
        for buffer in (cus, sdma):
            layout = buffer.get_dispatch_layout(topk_idx, num_experts)
            num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = layout
            recv_x, _, recv_topk_weights, _, handle, _ = buffer.dispatch(
                x,
                num_tokens_per_rank=num_tokens_per_rank,
                is_token_in_rank=is_token_in_rank,
                num_tokens_per_expert=num_tokens_per_expert,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
            )
            combined_x, combined_topk_weights, _ = buffer.combine(
                recv_x, handle, topk_weights=recv_topk_weights
            )
            outputs.append((recv_x, recv_topk_weights, combined_x, combined_topk_weights))
        # only the SDMA buffer posts on the pool
        pushed = [after - start for after, start in zip(_sdma_cursors(pool), before)]
        self.assertTrue(
            all(num_bytes > pool.ring_bytes for num_bytes in pushed),
            f"the SDMA combine pushed {pushed} bytes a queue, not more than a ring of {pool.ring_bytes}",
        )
        names = ("recv_x", "recv_topk_weights", "combined_x", "combined_topk_weights")
        for name, a, b in zip(names, *outputs):
            self.assertTrue(torch.equal(a, b), f"SDMA {name} differs from the CU path")
        for buffer in (cus, sdma):
            buffer.destroy()

    @needs_v2
    @skip_if_lt_x_gpu(2)
    def test_v2_sdma_default_and_switches(self):
        """Without ``v2_sdma`` a V2 buffer takes its architecture's default (both operations on SDMA on
        gfx950, both on the CUs on gfx1250); each operation has its own switch, and every setting moves
        the bytes of the CU path. Each buffer launches on its own stream, so the SDMA buffers, which
        share the queues, take turns through ``V2SdmaQueues.order``."""
        traits = flydsl_arch.TRAITS
        own_streams = mock.patch.object(flydsl_intranode.envs, "PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM", False)
        own_streams.start()
        self.addCleanup(own_streams.stop)
        cus = self._init_process("v2", explicitly_destroy=True, v2_sdma=pt.deep_ep.V2SdmaConfig(0, 0))
        self.assertIsNone(cus.intranode_runtime.sdma)
        default = pt.deep_ep.Buffer(
            dist.group.WORLD, int(1e9), intranode_backend="v2", explicitly_destroy=True
        )
        expected = v2_sdma.default_v2_sdma_config(traits.name)
        if expected.enabled and not v2_sdma.v2_sdma_available():
            # a build without the queues: the default falls back to the CUs
            expected = pt.deep_ep.V2SdmaConfig(0, 0)
        self.assertEqual(tuple(default.intranode_runtime.sdma_config), tuple(expected))
        buffers = [default]
        if traits.sdma_packets and v2_sdma.v2_sdma_available():
            for config in (pt.deep_ep.V2SdmaConfig(64, 0), pt.deep_ep.V2SdmaConfig(0, 64)):
                buffers.append(
                    pt.deep_ep.Buffer(
                        dist.group.WORLD,
                        int(1e9),
                        intranode_backend="v2",
                        explicitly_destroy=True,
                        v2_sdma=config,
                    )
                )
        torch.manual_seed(42 + self.rank)
        hidden, num_topk, num_experts = 4096, 4, 64
        for num_tokens in (512, 4096):
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
            topk_idx = torch.topk(torch.rand((num_tokens, num_experts), device="cuda"), num_topk, dim=-1)[1]
            topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda")
            outputs = []
            for buffer in [cus] + buffers:
                layout = buffer.get_dispatch_layout(topk_idx, num_experts)
                num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = layout
                recv_x, _, recv_topk_weights, _, handle, _ = buffer.dispatch(
                    x,
                    num_tokens_per_rank=num_tokens_per_rank,
                    is_token_in_rank=is_token_in_rank,
                    num_tokens_per_expert=num_tokens_per_expert,
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                )
                combined_x, combined_topk_weights, _ = buffer.combine(
                    recv_x, handle, topk_weights=recv_topk_weights
                )
                outputs.append((recv_x, recv_topk_weights, combined_x, combined_topk_weights))
            names = ("recv_x", "recv_topk_weights", "combined_x", "combined_topk_weights")
            for buffer, output in zip(buffers, outputs[1:]):
                config = tuple(buffer.intranode_runtime.sdma_config)
                for name, a, b in zip(names, outputs[0], output):
                    self.assertTrue(torch.equal(a, b), f"{num_tokens} tokens, SDMA {config}: {name} differs")
        for buffer in [cus] + buffers:
            buffer.destroy()

    @skip_if_lt_x_gpu(2)
    def test_v2_sdma_default_falls_back_to_the_cus(self):
        """A default config whose queues cannot be made warns and runs on the CUs on every rank; a passed
        config raises instead."""
        traits = flydsl_arch.TRAITS
        if not traits.sdma_packets:
            self.skipTest(f"DeepEP V2 has no SDMA path on {traits.name}")
        if not v2_sdma.v2_sdma_available():
            self.skipTest("built without the DeepEP V2 SDMA queues")
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        on = pt.deep_ep.V2SdmaConfig(1024, 512)
        # rank 1 cannot make its queues
        failing = mock.patch.object(
            flydsl_intranode,
            "v2_sdma_queues",
            side_effect=RuntimeError("no queue") if self.rank == 1 else v2_sdma.v2_sdma_queues,
        )
        arch_default = mock.patch.object(v2_sdma, "_DEFAULTS", {flydsl_arch.TRAITS.name: on})
        with failing, arch_default, mock.patch.object(v2_sdma.logger, "warning") as warning:
            buffer = pt.deep_ep.Buffer(
                dist.group.WORLD, int(1e9), intranode_backend="v2", explicitly_destroy=True
            )
        self.assertEqual(tuple(buffer.intranode_runtime.sdma_config), (0, 0))
        self.assertIsNone(buffer.intranode_runtime.sdma)
        self.assertTrue(
            any("rank 1: no queue" in call.args[0] for call in warning.call_args_list),
            warning.call_args_list,
        )
        torch.manual_seed(42 + self.rank)
        self._check_round_trip(buffer)
        buffer.destroy()
        with failing, self.assertRaisesRegex(RuntimeError, "rank 1: no queue"):
            pt.deep_ep.Buffer(dist.group.WORLD, int(1e9), intranode_backend="v2", v2_sdma=on)
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_v2_expert_layout_uneven_tokens(self):
        """One common capacity, changing and unequal input sizes, including an empty rank."""
        if flydsl_arch.TRAITS.name != "gfx950" or self.world_size not in (2, 4, 8):
            self.skipTest("MI355X expert layout requires EP2/4/8")
        if not hasattr(v2_sdma._module(), "ExpertLayout"):
            self.skipTest("build without gfx950 SDMA expert layout")
        from primus_turbo.pytorch.modules.moe.token_dispatcher import DeepEPTokenDispatcher

        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        n, rank = self.world_size, self.rank
        limit, hidden, experts, k = 1024, 1024, 128, 8
        torch.manual_seed(31 + rank)
        group = dist.group.WORLD
        dispatcher = DeepEPTokenDispatcher(
            experts, k, group, deepep_intranode_backend="v2", deepep_v2_max_tokens=limit
        )
        for step, tokens in enumerate((limit - rank * 13, rank * 23, limit - (n - 1 - rank) * 17, limit)):
            x = torch.randn(tokens, hidden, device=self.device, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn_like(x)
            scores = torch.rand(tokens, experts, device=self.device)
            idx = scores.topk(k).indices
            if step == 1:
                # Only rank zero receives rows. Its own input is empty.
                idx = torch.arange(k, device=self.device).expand(tokens, -1).contiguous()
            weights = scores.gather(1, idx).detach().requires_grad_()
            probs = torch.zeros_like(scores).scatter(1, idx, weights)
            y, counts, p = dispatcher.token_dispatch(x, probs, indices=idx)
            self.assertEqual(counts.device.type, "cpu")
            self.assertEqual(counts.dtype, torch.int64)
            ref_counts = idx.flatten().bincount(minlength=experts)
            dist.all_reduce(ref_counts)
            self.assertEqual(counts, ref_counts.chunk(n)[rank].cpu())
            e = torch.repeat_interleave(
                torch.arange(experts // n, device=self.device), counts.cuda()
            ) + rank * (experts // n)
            out = dispatcher.token_combine((y.float() * (p * (1 + e.float() / experts))[:, None]).bfloat16())
            out.backward(dy)
            coeff = 1 + idx.float() / experts
            scale = (coeff * weights.detach()).sum(1, keepdim=True)
            grad_p = (dy.float() * x.detach().float()).sum(1, keepdim=True) * coeff
            for result, ref in (
                (out, x.detach().float() * scale),
                (x.grad, dy.float() * scale),
                (weights.grad, grad_p),
            ):
                self.assertLess(((result.float() - ref).norm() / ref.norm().clamp_min(1e-10)).item(), 0.01)
            self.assertEqual(dispatcher._v2_layout.phase, "idle")
        # A single invalid rank must fail the call on every peer before posting.
        for error in ("length", "duplicate", "range"):
            t = limit + int(rank == 0 and error == "length")
            idx = torch.arange(k, device=self.device).repeat(t, 1)
            if rank == 0 and error == "duplicate":
                idx[:, 0] = 1
            if rank == 0 and error == "range":
                idx[:, 0] = experts
            with self.assertRaisesRegex(ValueError, "deepep_v2_max_tokens"):
                dispatcher.token_dispatch(
                    torch.empty(t, hidden, device=self.device, dtype=torch.bfloat16),
                    torch.rand(t, experts, device=self.device),
                    indices=idx,
                )
        # Failed requests must not consume a dispatch epoch.
        with torch.no_grad():
            x = torch.ones(17, hidden, dtype=torch.bfloat16, device=self.device)
            probs = torch.full((17, experts), 1.0 / k, device=self.device)
            y, _, p = dispatcher.token_dispatch(
                x, probs, indices=torch.arange(k, device=self.device).expand(17, -1)
            )
            out = dispatcher.token_combine((y * p[:, None]).bfloat16())
            self.assertEqual(out, x)
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_v2_sdma_needs_v2(self):
        """``v2_sdma`` on a buffer that does not run v2 raises instead of being ignored."""
        buffer = self._init_process(None)
        with self.assertRaisesRegex(ValueError, "v2_sdma takes the intranode backend 'v2'"):
            pt.deep_ep.Buffer(
                dist.group.WORLD, int(1e9), intranode_backend="v1", v2_sdma=pt.deep_ep.V2SdmaConfig()
            )
        self._check_round_trip(buffer)
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_default_backend(self):
        """A Buffer with no backend takes this GPU's default and runs a dispatch + combine."""
        expected = "v2" if IS_GFX1250 else "v1"
        buffer = self._init_process(None)
        assert buffer.intranode_backend == expected, (buffer.intranode_backend, expected)
        torch.manual_seed(42 + self.rank)
        self._check_round_trip(buffer)
        dist.barrier()

    @needs_v2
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

    @needs_v2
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

    @needs_v2
    @skip_if_lt_x_gpu(2)
    def test_moe_ops_size_the_v2_buffer(self):
        """moe_dispatch / moe_combine on v2 through init_buffer: the buffer is sized from the
        dispatched tokens and grows for a larger dispatch."""
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        group = dist.group.WORLD
        num_ranks = group.size()
        clear_backend_instances()
        # v2 on every GPU: the default on gfx1250, selected by the argument on gfx942 / gfx950
        set_buffer_global_config(num_use_cu=24, intranode_backend="v2")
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
            hint = pt.deep_ep.Buffer.get_token_buffer_size_hint(
                num_tokens, 2 * hidden, num_ranks, num_topk, backend="v2"
            )
            assert buffer.num_nvl_bytes >= hint, (buffer.num_nvl_bytes, hint)
            sizes.append(buffer.num_nvl_bytes)
        assert sizes[1] > sizes[0], sizes
        dist.barrier()

    @needs_v2
    @skip_if_lt_x_gpu(2)
    def test_moe_ops_v2_buffer_with_uneven_tokens(self):
        """moe_dispatch / moe_combine on v2 with a different number of tokens on every rank: the
        buffers are sized from the group's largest dispatch, so later dispatches up to it do not grow them."""
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        group = dist.group.WORLD
        num_ranks = group.size()
        clear_backend_instances()
        # v2 on every GPU: the default on gfx1250, selected by the argument on gfx942 / gfx950
        set_buffer_global_config(num_use_cu=24, intranode_backend="v2")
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
            hint = pt.deep_ep.Buffer.get_token_buffer_size_hint(
                max_tokens, 2 * hidden, num_ranks, num_topk, backend="v2"
            )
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
