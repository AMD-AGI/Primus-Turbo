###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``flash_attn_usp_func(..., ulysses_copy_light=True)`` against the default Ulysses exchange."""

import itertools
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal import common_distributed
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

import primus_turbo.pytorch as pt
from primus_turbo.pytorch.core.attention_config import AttentionConfig, attention_config_override
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig
from primus_turbo.pytorch.modules import TurboAttention
from primus_turbo.pytorch.ops.attention import flash_attn_usp_interface as usp_interface
from primus_turbo.pytorch.ops.attention.usp import relay_a2a
from tests.pytorch.ops.test_ulysses_relay_a2a import (
    _FUNCTIONAL_ALL_TO_ALL,
    _AllToAllCounter,
    _graph_all_to_alls,
)
from tests.pytorch.test_utils import compute_snr

common_distributed.TIMEOUT_DEFAULT = 600

QKV_FORMATS = ("bshd", "sbhd", "bhsd")


def test_turbo_attention_rejects_copy_light_with_fp8():
    with pytest.raises(ValueError):
        TurboAttention(fp8_config=Float8QuantConfig(), ulysses_copy_light=True)


class UlyssesCopyLightTestCase(MultiProcessTestCase):
    """The copy-light exchange only changes how the data moves: with the deterministic backward, its
    outputs, LSE and gradients are bitwise equal to the default exchange's, in the same layouts."""

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return torch.cuda.device_count()

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _init_process(self):
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        # different data on every rank, so a block delivered to the wrong rank shows
        torch.manual_seed(1000 + self.rank)
        # the shapes here are small; the relay's own tests check its threshold
        relay_a2a.MIN_RELAY_BYTES = 0

    def _groups(self, ulysses_degree, ring_degree=1):
        mesh = init_device_mesh(
            "cuda",
            (self.world_size // (ulysses_degree * ring_degree), ring_degree, ulysses_degree),
            mesh_dim_names=("dp", "ring", "ulysses"),
        )
        return mesh["ulysses"].get_group(), mesh["ring"].get_group()

    def _inputs(self, qkv_format, b=2, s=256, h_q=16, h_kv=8, d_qk=128, d_v=128):
        """Local q / k / v in [b, s, h, d] with the layout encoded in strides, and the output gradient."""
        perm = {"bshd": (0, 1, 2, 3), "sbhd": (1, 0, 2, 3), "bhsd": (0, 2, 1, 3)}[qkv_format]
        tensors = []
        for h, d in ((h_q, d_qk), (h_kv, d_qk), (h_kv, d_v), (h_q, d_v)):
            shape = [(b, s, h, d)[i] for i in perm]
            tensors.append(torch.randn(shape, device=self.device, dtype=torch.bfloat16).permute(perm))
        return tensors[:3], tensors[3]

    def _call(
        self,
        inputs,
        grad,
        groups,
        copy_light,
        causal=False,
        relay_group=None,
        chunk_bytes=None,
        deterministic=True,
    ):
        """Forward and backward of one call: (out, lse, dq, dk, dv)."""
        leaves = [t.detach().clone().requires_grad_() for t in inputs]
        o, lse = pt.ops.flash_attn_usp_func(
            *leaves,
            dropout_p=0.0,
            softmax_scale=inputs[0].shape[-1] ** (-0.5),
            causal=causal,
            window_size=(-1, -1),
            bias=None,
            alibi_slopes=None,
            deterministic=deterministic,
            return_lse=True,
            return_attn_probs=False,
            ulysses_group=groups[0],
            ring_group=groups[1],
            ulysses_relay_group=relay_group,
            ulysses_relay_chunk_bytes=chunk_bytes,
            ulysses_copy_light=copy_light,
        )
        o.backward(grad)
        return [o.detach(), lse] + [t.grad for t in leaves]

    @staticmethod
    def _assert_fallback_logged(warning, reason):
        """Among the warnings (the attention kernels log through the same logger), those of the copy-light
        fallback are logged once and name ``reason``."""
        ours = [call for call in warning.call_args_list if "ulysses_copy_light" in call.args[0]]
        assert ours, f"{reason}: no fallback warning among {warning.call_args_list}"
        for call in ours:
            assert reason in call.args[0] and call.kwargs == {"once": True}, f"{reason}: {call}"

    @staticmethod
    def _assert_equal(case, ref, got):
        for name, r, g in zip(("out", "lse", "dq", "dk", "dv"), ref, got):
            assert r.stride() == g.stride(), f"{case} {name}: layout {g.stride()} != {r.stride()}"
            assert torch.equal(r, g), f"{case} {name}: copy-light differs from the default exchange"

    @skip_if_lt_x_gpu(2)
    def test_copy_light_equals_default(self):
        """Every Ulysses size, layout, causal and GQA: bitwise equal to the default exchange, with four
        all-to-alls on the Ulysses group in the forward and four in the backward."""
        self._init_process()
        for ulysses_degree in (2, 4, 8):
            if ulysses_degree > self.world_size or self.world_size % ulysses_degree:
                continue
            groups = self._groups(ulysses_degree)
            for qkv_format, causal, h_kv in itertools.product(QKV_FORMATS, (False, True), (16, 8)):
                case = (ulysses_degree, qkv_format, causal, h_kv)
                inputs, grad = self._inputs(qkv_format, h_kv=h_kv)
                ref = self._call(inputs, grad, groups, False, causal)
                with _AllToAllCounter() as counter:
                    got = self._call(inputs, grad, groups, True, causal)
                assert counter.on(groups[0], "in_place") == 8, f"{case}: {counter.calls}"
                assert sum(counter.calls.values()) == 8, f"{case}: {counter.calls}"
                self._assert_equal(case, ref, got)
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_copy_light_with_the_non_deterministic_backward(self):
        """``deterministic=False``, whose backward is not bitwise reproducible: the output and LSE equal the
        default exchange's bitwise, and the gradients agree with its deterministic ones as closely as
        test_attention_with_cp.py asks of context parallelism."""
        self._init_process()
        groups = self._groups(2)
        for qkv_format, h_kv in itertools.product(QKV_FORMATS, (16, 8)):
            case = (qkv_format, h_kv)
            inputs, grad = self._inputs(qkv_format, h_kv=h_kv)
            ref = self._call(inputs, grad, groups, False)
            got = self._call(inputs, grad, groups, True, deterministic=False)
            self._assert_equal(case, ref[:2], got[:2])
            for name, r, g in zip(("dq", "dk", "dv"), ref[2:], got[2:]):
                assert r.stride() == g.stride(), f"{case} {name}: layout {g.stride()} != {r.stride()}"
                snr = compute_snr(r, g)
                assert snr > 15, f"{case} {name}: snr {snr}"
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(4)
    def test_copy_light_falls_back_to_the_default_exchange(self):
        """Calls the copy-light exchange does not handle (a ring group, different q / k and v head sizes, a
        call the v4 forward may take) run the default exchange: two all-to-alls per direction, the same
        results, and one warning that names the reason."""
        self._init_process()
        plain, v4 = AttentionConfig(), AttentionConfig(v4_bf16_fwd=True)
        everyone = self._groups(self.world_size)
        mha = {"h_kv": 16}
        cases = {
            "ring": (self._groups(self.world_size // 2, ring_degree=2), {}, plain, "the ring group"),
            "d_qk != d_v": (everyone, {"d_qk": 192, "d_v": 128}, plain, "head sizes differ"),
            "v4": (everyone, mha, v4, "the v4 forward is on"),
        }
        for name, (groups, shape, config, reason) in cases.items():
            inputs, grad = self._inputs("bshd", **shape)
            with attention_config_override(config):
                # The ring path merges its steps' outputs with a TorchScript function, which is fused after its
                # first calls and then rounds differently in the last bit: warm it up before comparing.
                for _ in range(3):
                    self._call(inputs, grad, groups, False)
                ref = self._call(inputs, grad, groups, False)
                with (
                    mock.patch.object(usp_interface.logger, "warning") as warning,
                    _AllToAllCounter() as counter,
                ):
                    got = self._call(inputs, grad, groups, True)
            assert counter.on(groups[0], "in_place") == 4, f"{name}: {counter.calls}"
            self._assert_fallback_logged(warning, reason)
            self._assert_equal(name, ref, got)

        # with the v4 forward on, a call it never takes (causal, or not BSHD) still runs copy-light
        with attention_config_override(v4):
            for qkv_format, causal in (("bshd", True), ("sbhd", False), ("bhsd", False)):
                inputs, grad = self._inputs(qkv_format, **mha)
                ref = self._call(inputs, grad, everyone, False, causal)
                with _AllToAllCounter() as counter:
                    got = self._call(inputs, grad, everyone, True, causal)
                assert counter.on(everyone[0], "in_place") == 8, f"{qkv_format} {causal}: {counter.calls}"
                self._assert_equal(("v4 on", qkv_format, causal), ref, got)
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(4)
    def test_copy_light_with_relay(self):
        """With a relay group, each of the eight exchanges goes through it (two calls each, more with a
        small chunk), none through the pair, and the results are bitwise equal to the pair's exchange."""
        self._init_process()
        groups = self._groups(2)
        relay_group = dist.new_group(ranks=list(range(self.world_size)))
        for qkv_format, chunk_bytes in itertools.product(QKV_FORMATS, (None, 64 << 10)):
            case = (qkv_format, chunk_bytes)
            inputs, grad = self._inputs(qkv_format)
            ref = self._call(inputs, grad, groups, True)
            with _AllToAllCounter() as counter:
                got = self._call(inputs, grad, groups, True, relay_group=relay_group, chunk_bytes=chunk_bytes)
            relayed = counter.on(relay_group, "in_place")
            assert relayed == sum(counter.calls.values()), f"{case}: {counter.calls}"
            assert relayed == 16 if chunk_bytes is None else relayed > 16, f"{case}: {counter.calls}"
            self._assert_equal(case, ref, got)
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_selective_checkpoint_keeps_the_copy_light_exchanges(self):
        """Under a policy that saves the functional all-to-all, the recompute reuses the four forward
        exchanges: four functional all-to-alls in the forward, only the backward's four in-place ones after
        it, bitwise equal results."""
        self._init_process()
        groups = self._groups(self.world_size)
        saved = {torch.ops._c10d_functional.all_to_all_single.default}

        def policy(ctx, func, *args, **kwargs):
            return CheckpointPolicy.MUST_SAVE if func in saved else CheckpointPolicy.PREFER_RECOMPUTE

        def attn(q, k, v):
            return pt.ops.flash_attn_usp_func(
                q,
                k,
                v,
                deterministic=True,
                ulysses_group=groups[0],
                ring_group=groups[1],
                ulysses_copy_light=True,
            )

        inputs, grad = self._inputs("bshd")
        plain = [t.detach().clone().requires_grad_() for t in inputs]
        o_plain = attn(*plain)
        o_plain.backward(grad)

        leaves = [t.detach().clone().requires_grad_() for t in inputs]
        with _AllToAllCounter() as counter:
            o = checkpoint(
                attn,
                *leaves,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(policy),
            )
            forward = dict(counter.calls)
            o.backward(grad)
        name = groups[0].group_name
        assert forward == {(name, "functional"): 4}, f"forward ran {forward}"
        assert counter.calls == {(name, "functional"): 4, (name, "in_place"): 4}, (
            f"forward and backward ran {counter.calls}"
        )
        assert torch.equal(o_plain, o), "checkpointed output differs"
        for name, ref, got in zip("qkv", plain, leaves):
            assert torch.equal(ref.grad, got.grad), f"checkpointed d{name} differs"
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(4)
    def test_compiled_turbo_attention_copy_light(self):
        """TurboAttention passes ``ulysses_copy_light`` through, and the copy-light call compiles as one
        graph, with and without the relay: bitwise equal to the eager call. Traced with Inductor's
        partitioner, the forward and the backward graph each run the four exchanges as functional
        all-to-alls (two per exchange with the relay), the op a selective checkpoint policy can save. A call
        that falls back to the default exchange compiles too."""
        self._init_process()
        groups = self._groups(2)
        relay_group = dist.new_group(ranks=list(range(self.world_size)))
        inputs, grad = self._inputs("bshd")

        def make(relay):
            return TurboAttention(
                softmax_scale=inputs[0].shape[-1] ** (-0.5),
                deterministic=True,
                ulysses_group=groups[0],
                ring_group=groups[1],
                ulysses_relay_group=relay,
                ulysses_copy_light=True,
            )

        def run(module):
            leaves = [t.detach().clone().requires_grad_() for t in inputs]
            o = module(*leaves)
            o.backward(grad)
            return [o.detach()] + [t.grad for t in leaves]

        def traced(module):
            graphs = []

            def record(gm, _):
                graphs.append(
                    [
                        (node.target, node.args[3] if node.target is _FUNCTIONAL_ALL_TO_ALL else None)
                        for node in gm.graph.nodes
                        if node.op == "call_function"
                    ]
                )
                return make_boxed_func(gm.forward)

            torch._dynamo.reset()
            backend = aot_autograd(
                fw_compiler=record, bw_compiler=record, partition_fn=min_cut_rematerialization_partition
            )
            return run(torch.compile(module, backend=backend, fullgraph=True)), graphs

        for relay in (None, relay_group):
            case = f"relay={relay is not None}"
            eager = run(make(relay))
            compiled = run(torch.compile(make(relay), fullgraph=True))
            got, graphs = traced(make(relay))
            for name, e, c, t in zip(("out", "dq", "dk", "dv"), eager, compiled, got):
                assert torch.equal(e, c), f"{case} {name}: compiled differs from eager"
                assert torch.equal(e, t), f"{case} {name}: traced differs from eager"
            assert len(graphs) == 2, f"{case}: {len(graphs)} graphs, expected a forward and a backward"
            for label, ops in zip(("forward", "backward"), graphs):
                counts = (_graph_all_to_alls(ops, groups[0]), _graph_all_to_alls(ops, relay_group))
                assert counts == ((4, 0) if relay is None else (0, 8)), (
                    f"{case} {label}: (pair, relay) {counts}"
                )

        with (
            attention_config_override(AttentionConfig(v4_bf16_fwd=True)),
            mock.patch.object(usp_interface.logger, "warning") as warning,
        ):
            _, graphs = traced(make(None))
        self._assert_fallback_logged(warning, "the v4 forward is on")
        assert [_graph_all_to_alls(ops, groups[0]) for ops in graphs] == [2, 2], (
            "expected the default exchange"
        )
        torch._dynamo.reset()
        dist.destroy_process_group()
