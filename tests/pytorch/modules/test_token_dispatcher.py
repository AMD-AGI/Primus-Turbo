###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import primus_turbo.common.envs as envs
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.deep_ep.utils import DeferredRecvCounts
from primus_turbo.pytorch.kernels.moe.moe_dispatch_combine_impl import (
    set_buffer_global_config,
)


@contextmanager
def _patch_env(values):
    """``patch.dict(os.environ, values)`` that also drops the cached ``envs`` reads of ``values``.

    The test bodies run in the persistent worker processes of ``MultiProcContinuousTest``, outside
    the pytest fixture that resets the ``envs`` cache around each test.
    """
    with patch.dict(os.environ, values):
        envs.reset_cache(*values)
        try:
            yield
        finally:
            envs.reset_cache(*values)


NUM_TOKENS = 4096
HIDDEN_SIZE = 4096
NUM_EXPERTS = 256
ROUTER_TOPK = 8


def _get_backends():
    """Return available backend names."""
    try:
        import deep_ep  # noqa: F401

        # TODO: add backend deepep, temporal disable it since rocm7.2 deepep bug.
        # return ["TURBO", "DEEP_EP"]
        return ["TURBO"]
    except ImportError:
        return ["TURBO"]


def _build_tp_groups(tp_size):
    """Build (ep_group, tp_group, tp_ep_group) for the calling rank.

    Layout for ``world_size = W`` and ``tp_size = T`` (with ``ep_size = W // T``):
      - ``tp_ep_group``: ``dist.group.WORLD`` (size W).
      - ``ep_group``:    world split into ``T`` contiguous slabs of size ``ep_size``.
                         Slab ``s`` holds ranks ``[s*ep_size, (s+1)*ep_size)``.
      - ``tp_group``:    world split into ``ep_size`` slabs of size ``T``;
                         slab ``i`` holds ``[i, i+ep_size, i+2*ep_size, ...]``.

    Returns the groups the calling rank belongs to.
    """
    world_size = dist.get_world_size()
    assert world_size % tp_size == 0, f"world_size ({world_size}) must be divisible by tp_size ({tp_size})"
    ep_size = world_size // tp_size
    my_rank = dist.get_rank()

    ep_group = None
    for s in range(tp_size):
        ranks = list(range(s * ep_size, (s + 1) * ep_size))
        group = dist.new_group(ranks)
        if my_rank in ranks:
            ep_group = group

    tp_group = None
    for i in range(ep_size):
        ranks = [i + s * ep_size for s in range(tp_size)]
        group = dist.new_group(ranks)
        if my_rank in ranks:
            tp_group = group

    tp_ep_group = dist.group.WORLD
    return ep_group, tp_group, tp_ep_group


def _fail_on_all_ranks(errors):
    """Vote before raising: a one-rank assert would hang the others in the next collective."""
    flag = torch.tensor([1 if errors else 0], dtype=torch.int32, device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    if flag.item():
        raise AssertionError("; ".join(errors) if errors else f"rank {dist.get_rank()}: another rank failed")


def _run_dispatch_combine(
    rank,
    ep_group,
    num_tokens=NUM_TOKENS,
    hidden_size=HIDDEN_SIZE,
    num_experts=NUM_EXPERTS,
    router_topk=ROUTER_TOPK,
    dtype=torch.bfloat16,
    permute_fusion=None,
    deepep_use_cuda_num_tokens_per_expert=False,
    deepep_num_worst_tokens=0,
    permute_max_token_num=0,
    pad_multiple=0,
    expert_capacity_factor=None,
    deepep_use_comm_stream=False,
    tp_size=1,
    routing_map=None,
    token_indices=None,
    permute_backend=BackendType.TURBO,
):
    """Core dispatch-combine logic shared by all test variants."""
    if tp_size > 1:
        ep_group, tp_group, tp_ep_group = _build_tp_groups(tp_size)
    else:
        tp_group = None
        tp_ep_group = None

    dispatcher = turbo.modules.DeepEPTokenDispatcher(
        num_experts,
        router_topk,
        ep_group,
        tp_group=tp_group,
        tp_ep_group=tp_ep_group,
        permute_fusion=permute_fusion,
        deepep_use_cuda_num_tokens_per_expert=deepep_use_cuda_num_tokens_per_expert,
        deepep_num_worst_tokens=deepep_num_worst_tokens,
        permute_max_token_num=permute_max_token_num,
        pad_multiple=pad_multiple,
        expert_capacity_factor=expert_capacity_factor,
        deepep_use_comm_stream=deepep_use_comm_stream,
        permute_backend=permute_backend,
    )

    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    ans = hidden_states.clone()
    hidden_states.requires_grad = True

    # Per-token probs must sum to 1 across routes for the roundtrip identity.
    # With TP, probs are replicated to tp_size slots, so divide by tp_size too.
    probs = torch.ones((num_tokens, num_experts), dtype=torch.float32, device="cuda") / (
        router_topk * tp_size
    )

    permuted_local_hidden_states, tokens_per_expert, permuted_probs = dispatcher.token_dispatch(
        hidden_states, probs, routing_map=routing_map, indices=token_indices
    )
    num_permuted_rows = permuted_local_hidden_states.shape[0]

    permuted_local_hidden_states = permuted_local_hidden_states * permuted_probs.unsqueeze(-1)
    permuted_local_hidden_states = permuted_local_hidden_states.to(ans.dtype)

    restored_hidden_states = dispatcher.token_combine(permuted_local_hidden_states)

    errors = []
    if not torch.allclose(restored_hidden_states, ans):
        errors.append(f"rank {rank}: restored hidden states do not match original hidden states")

    torch.autograd.backward(restored_hidden_states, hidden_states)
    if not torch.allclose(hidden_states.grad, ans):
        errors.append(f"rank {rank}: gradient does not match original hidden states")

    expected_device = "cuda" if deepep_use_cuda_num_tokens_per_expert else "cpu"
    if tokens_per_expert.device.type != expected_device:
        errors.append(
            f"rank {rank}: expected tokens_per_expert on {expected_device}, "
            f"got {tokens_per_expert.device.type}"
        )

    if pad_multiple > 0 and not (tokens_per_expert % pad_multiple == 0).all():
        errors.append(
            f"rank {rank}: tokens_per_expert not aligned to pad_multiple={pad_multiple}: "
            f"{tokens_per_expert.tolist()}"
        )
    # Counts must describe the permuted layout; capacity modes size by the cap.
    if deepep_num_worst_tokens == 0 and permute_max_token_num == 0:
        if int(tokens_per_expert.sum()) != num_permuted_rows:
            errors.append(
                f"rank {rank}: tokens_per_expert sums to {int(tokens_per_expert.sum())} but "
                f"permute produced {num_permuted_rows} rows"
            )

    _fail_on_all_ranks(errors)
    return tokens_per_expert


class _StubExpert(torch.autograd.Function):
    """Records its input and output gradient untouched; emits a fixed output."""

    @staticmethod
    def forward(ctx, x, out, record):
        ctx.record = record
        record["input"] = x
        return out.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.record["grad"] = grad
        return torch.zeros(grad.shape, dtype=torch.bfloat16, device=grad.device), None, None


def _run_fp8_permute(rank, ep_group, pad_multiple, deepep_num_worst_tokens):
    """FP8 permute / un-permute grad through the dispatcher match quantizing the bf16 ones."""
    from primus_turbo.pytorch.core.low_precision import (
        ScalingGranularity,
        float8_e4m3,
        float8_e5m2,
    )
    from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor

    dispatcher = turbo.modules.DeepEPTokenDispatcher(
        NUM_EXPERTS,
        ROUTER_TOPK,
        ep_group,
        pad_multiple=pad_multiple,
        deepep_num_worst_tokens=deepep_num_worst_tokens,
        deepep_use_cuda_num_tokens_per_expert=True,
    )
    gen = torch.Generator(device="cuda").manual_seed(1234 + rank)
    hidden_states = torch.randn((NUM_TOKENS, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen)
    probs = torch.rand((NUM_TOKENS, NUM_EXPERTS), dtype=torch.float32, device="cuda", generator=gen)
    grad_out = torch.randn((NUM_TOKENS, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda", generator=gen)

    def run(fp8):
        record = {}
        h = hidden_states.clone().requires_grad_(True)
        x, token_probs = dispatcher._pre_dispatch(h, probs)
        x, dispatched_probs = dispatcher._exec_dispatch(x, token_probs)
        permuted, tokens_per_expert, _ = dispatcher._post_dispatch(
            x, dispatched_probs, quantize_dtype=float8_e4m3 if fp8 else None
        )
        out = torch.ones(permuted.shape, dtype=torch.bfloat16, device="cuda")
        y = _StubExpert.apply(permuted, out, record)
        y = dispatcher._pre_combine(y, grad_quantize_dtype=float8_e5m2 if fp8 else None)
        dispatcher._post_combine(dispatcher._exec_combine(y)).backward(grad_out)
        return record, tokens_per_expert

    ref, ref_tpe = run(False)
    got, tpe = run(True)

    errors = []

    def same(q, ref_tensor, dtype, group_lens):
        want = QuantizedTensor.quantize(
            ref_tensor.detach(),
            dtype,
            ScalingGranularity.TENSORWISE,
            axis=-1,
            group_lens=group_lens,
            pad_align_last=128,
        )
        return (
            isinstance(q, QuantizedTensor)
            and q.shape == want.shape
            and torch.equal(q.qdata.view(torch.uint8), want.qdata.view(torch.uint8))
            and torch.equal(q.scale_inv, want.scale_inv)
        )

    if not torch.equal(tpe, ref_tpe):
        errors.append(f"rank {rank}: tokens_per_expert differs")
    elif not same(got["input"], ref["input"], float8_e4m3, ref_tpe):
        errors.append(f"rank {rank}: FP8 permuted tokens differ from quantized bf16 permute")
    if not same(got["grad"], ref["grad"], float8_e5m2, None):
        errors.append(f"rank {rank}: FP8 expert-output grad differs from quantized bf16 grad")
    _fail_on_all_ranks(errors)


@instantiate_parametrized_tests
class TestTokenDispatcher(MultiProcContinuousTest):
    # -2 tells MultiProcContinuousTest to use torch.cuda.device_count()
    world_size = -2

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _bind_device(self) -> None:
        """Bind the current worker process to its own GPU.

        ``MultiProcContinuousTest._init_pg`` only sets ``LOCAL_RANK`` but does
        not call ``torch.cuda.set_device``.  Without this call every rank would
        default to ``cuda:0``, causing NCCL to raise
        ``Duplicate GPU detected: rank 0 and rank 1 both on CUDA device ...``
        inside ``Buffer.__init__``'s ``all_gather_object`` and ultimately a
        GPU memory-access fault in the ``intranode::barrier`` kernel during
        buffer teardown.
        """
        torch.cuda.set_device(self.device)

    # ------------------------------------------------------------------
    # Basic dispatch/combine correctness
    # ------------------------------------------------------------------

    @parametrize("backend", _get_backends())
    @parametrize("deepep_use_cuda_num_tokens_per_expert", [False, True])
    @parametrize("expert_capacity_factor", [None, 0.5])
    @parametrize("permute_backend", ["TURBO", "TRITON"])
    def test_basic(
        self, backend, deepep_use_cuda_num_tokens_per_expert, expert_capacity_factor, permute_backend
    ):
        self._bind_device()
        with _patch_env({"PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend}):
            _run_dispatch_combine(
                self.rank,
                dist.group.WORLD,
                deepep_use_cuda_num_tokens_per_expert=deepep_use_cuda_num_tokens_per_expert,
                expert_capacity_factor=expert_capacity_factor,
                permute_backend=BackendType[permute_backend],
            )

    # ------------------------------------------------------------------
    # num_worst_tokens > 0 (requires deepep_use_cuda_num_tokens_per_expert)
    # ------------------------------------------------------------------

    @parametrize("backend", _get_backends())
    @parametrize("permute_max_token_num", [0, NUM_TOKENS * 8 * ROUTER_TOPK])
    @parametrize("permute_backend", ["TURBO", "TRITON"])
    def test_worst_tokens(self, backend, permute_max_token_num, permute_backend):
        self._bind_device()
        with _patch_env({"PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend}):
            _run_dispatch_combine(
                self.rank,
                dist.group.WORLD,
                deepep_use_cuda_num_tokens_per_expert=True,
                deepep_num_worst_tokens=NUM_TOKENS * 8,
                permute_max_token_num=permute_max_token_num,
                permute_backend=BackendType[permute_backend],
            )

    # ------------------------------------------------------------------
    # Tensorwise-FP8 permute output / un-permute grad
    # ------------------------------------------------------------------

    @parametrize("backend", _get_backends())
    @parametrize("pad_multiple", [0, 16])
    @parametrize("deepep_num_worst_tokens", [0, NUM_TOKENS * 8])
    def test_fp8_permute(self, backend, pad_multiple, deepep_num_worst_tokens):
        self._bind_device()
        with _patch_env({"PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend}):
            _run_fp8_permute(self.rank, dist.group.WORLD, pad_multiple, deepep_num_worst_tokens)

    # ------------------------------------------------------------------
    # pad_multiple > 0
    # ------------------------------------------------------------------

    @parametrize("backend", _get_backends())
    @parametrize("pad_multiple", [128, 256])
    @parametrize("deepep_use_cuda_num_tokens_per_expert", [False, True])
    def test_pad_multiple(self, backend, pad_multiple, deepep_use_cuda_num_tokens_per_expert):
        self._bind_device()
        with _patch_env({"PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend}):
            _run_dispatch_combine(
                self.rank,
                dist.group.WORLD,
                deepep_use_cuda_num_tokens_per_expert=deepep_use_cuda_num_tokens_per_expert,
                pad_multiple=pad_multiple,
            )

    # ------------------------------------------------------------------
    # Autotune env var (PRIMUS_TURBO_AUTO_TUNE=1)
    # ------------------------------------------------------------------

    @parametrize("backend", _get_backends())
    def test_autotune(self, backend):
        self._bind_device()
        with _patch_env(
            {
                "PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend,
                "PRIMUS_TURBO_AUTO_TUNE": "1",
            },
        ):
            _run_dispatch_combine(
                self.rank,
                dist.group.WORLD,
            )

    # ------------------------------------------------------------------
    # tp_size > 1 coverage
    # ------------------------------------------------------------------

    @parametrize("backend", _get_backends())
    def test_tp_size_2(self, backend):
        if dist.get_world_size() < 2:
            self.skipTest("requires world_size >= 2")
        self._bind_device()
        with _patch_env({"PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend}):
            _run_dispatch_combine(
                self.rank,
                None,
                num_tokens=512,
                hidden_size=512,
                num_experts=32,
                router_topk=2,
                tp_size=2,
            )

    @parametrize("backend", _get_backends())
    def test_tp_size_2_with_routing_map(self, backend):
        if dist.get_world_size() < 2:
            self.skipTest("requires world_size >= 2")
        self._bind_device()
        num_tokens = 512
        num_experts = 32
        router_topk = 2
        # Deterministic routing_map: mark the first `router_topk` experts True
        # for every token (pre-TP-expansion expert id space).
        routing_map = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device="cuda")
        routing_map[:, :router_topk] = True
        with _patch_env({"PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend}):
            _run_dispatch_combine(
                self.rank,
                None,
                num_tokens=num_tokens,
                hidden_size=512,
                num_experts=num_experts,
                router_topk=router_topk,
                tp_size=2,
                routing_map=routing_map,
            )

    @parametrize("backend", _get_backends())
    def test_tp_size_2_with_token_indices(self, backend):
        if dist.get_world_size() < 2:
            self.skipTest("requires world_size >= 2")
        self._bind_device()
        num_tokens = 512
        num_experts = 32
        router_topk = 2
        # token_indices in the pre-expansion expert id space; the dispatcher
        # is expected to TP-expand them internally.
        probs = torch.ones((num_tokens, num_experts), dtype=torch.float32, device="cuda") / router_topk
        _, token_indices = torch.topk(probs, router_topk, dim=-1)
        with _patch_env({"PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend}):
            _run_dispatch_combine(
                self.rank,
                None,
                num_tokens=num_tokens,
                hidden_size=512,
                num_experts=num_experts,
                router_topk=router_topk,
                tp_size=2,
                token_indices=token_indices,
            )


# ----------------------------------------------------------------------
# CUDA graph compatibility tests
#
# The C++ helper ``is_ep_force_current_stream()`` caches the value of
# ``PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM`` in a ``static`` local on first
# call, so toggling the env var inside a worker process after the first
# ``Buffer`` has been constructed is a no-op.  Because
# ``MultiProcContinuousTest`` reuses the same worker processes across every
# test method in a class, we cannot rely on ``patch.dict(os.environ, ...)``
# inside a test body to enable current-stream mode.
#
# Instead we put the CUDA-graph tests in a dedicated ``MultiProcContinuousTest``
# subclass.  Each subclass spawns its own worker pool via
# ``torch.multiprocessing.Process`` with the ``spawn`` start method, which
# copies the parent's ``os.environ`` at ``process.start()`` time.  By setting
# the env var in ``setUpClass`` and eagerly spawning the workers before
# restoring ``os.environ``, the workers for this class inherit the flag and
# their static cache is initialized to ``1`` on the very first Buffer
# construction, while other test classes' worker pools remain unaffected.
# ----------------------------------------------------------------------


@instantiate_parametrized_tests
class TestTokenDispatcherCudaGraph(MultiProcContinuousTest):
    world_size = -2

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _bind_device(self) -> None:
        torch.cuda.set_device(self.device)

    @classmethod
    def setUpClass(cls):
        os.environ["PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM"] = "1"
        super().setUpClass()

    @parametrize("backend", _get_backends())
    def test_cuda_graph(self, backend):
        from primus_turbo.pytorch.kernels.moe import moe_dispatch_combine_impl

        self._bind_device()
        with _patch_env(
            {"PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND": backend},
        ):
            num_worst_tokens = NUM_TOKENS * 8
            permute_max_token_num = NUM_TOKENS * 8 * ROUTER_TOPK

            # clear buffer for reset
            # a trick to reset the backend instance
            moe_dispatch_combine_impl._backend_instances.clear()

            set_buffer_global_config(num_use_cu=32)

            dispatcher = turbo.modules.DeepEPTokenDispatcher(
                NUM_EXPERTS,
                ROUTER_TOPK,
                dist.group.WORLD,
                deepep_use_cuda_num_tokens_per_expert=True,
                deepep_num_worst_tokens=num_worst_tokens,
                permute_max_token_num=permute_max_token_num,
            )

            hidden_states = torch.randn((NUM_TOKENS, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")
            probs = torch.ones((NUM_TOKENS, NUM_EXPERTS), dtype=torch.float32, device="cuda") / ROUTER_TOPK

            # Warmup (eager)
            permuted, tokens_per_expert, permuted_probs = dispatcher.token_dispatch(hidden_states, probs)
            permuted = permuted * permuted_probs.unsqueeze(-1)
            permuted = permuted.to(hidden_states.dtype)
            restored = dispatcher.token_combine(permuted)

            # Capture CUDA graph
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                permuted, tokens_per_expert, permuted_probs = dispatcher.token_dispatch(hidden_states, probs)
                permuted = permuted * permuted_probs.unsqueeze(-1)
                permuted = permuted.to(hidden_states.dtype)
                restored = dispatcher.token_combine(permuted)

            # Replay and verify
            g.replay()
            torch.cuda.synchronize()
            assert restored is not None, "CUDA graph replay should produce output"


@pytest.mark.gfx1250
@pytest.mark.parametrize("pad_multiple", [0, 32])
@pytest.mark.parametrize("deepep_use_cuda_num_tokens_per_expert", [False, True])
def test_post_dispatch_waited_counts(monkeypatch, pad_multiple, deepep_use_cuda_num_tokens_per_expert):
    """A worst-case dispatch's waited per-expert counts (``DeferredRecvCounts``): each rounded up to ``pad_multiple``,
    their sum the permute's row count, and with host counts they are the returned ``tokens_per_expert``."""
    counts = [3, 0, 40, 32, 65]
    permute_kwargs = {}
    device_counts = torch.zeros(len(counts), dtype=torch.int64)

    def moe_permute(tokens, **kwargs):
        permute_kwargs.update(kwargs)
        return tokens, None, device_counts, None, None, kwargs["probs"]

    monkeypatch.setattr(turbo.ops, "moe_permute", moe_permute)
    dispatcher = object.__new__(turbo.modules.DeepEPTokenDispatcher)
    dispatcher.tokens_per_expert = DeferredRecvCounts(
        torch.tensor(counts), SimpleNamespace(synchronize=lambda: None)
    )
    dispatcher.dispatched_indices = None
    dispatcher.num_local_experts, dispatcher.router_topk = len(counts), 2
    dispatcher.pad_multiple, dispatcher.permute_max_token_num = pad_multiple, 0
    dispatcher.permute_backend = BackendType.TURBO
    dispatcher.deepep_use_cuda_num_tokens_per_expert = deepep_use_cuda_num_tokens_per_expert

    _, tokens_per_expert, _ = dispatcher._post_dispatch(torch.zeros(8, 4), torch.zeros(8, 2))

    m = max(pad_multiple, 1)
    padded = [(c + m - 1) // m * m for c in counts]
    assert permute_kwargs["num_permuted_tokens"] == sum(padded)
    if deepep_use_cuda_num_tokens_per_expert:
        assert tokens_per_expert is device_counts
    else:
        assert tokens_per_expert.dtype == torch.int64 and tokens_per_expert.tolist() == padded


if __name__ == "__main__":
    run_tests()
