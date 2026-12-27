###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The one-pass all-gather copy-out of the A6W4 pre-quantized gather through real FSDP2, on 2 GPUs (FSDP2) and 4 GPUs (HSDP, a 2 replicate x 2 shard
mesh), each eager and with the wrap units compiled the way the in-tree diffusion backend does it (``block.compile(backend="inductor",
fullgraph=True, dynamic=False)`` after ``fully_shard``).

The model: wrap units of three linears (N = 12288, 3072 and 3328 = 256 x 13) whose weights are a framework's A6W4 shard weight (a tensor subclass whose
``fsdp_pre_all_gather`` returns ``A6W4ShardPacker``'s payloads, the dgrad slabs as ``AllGatherInput(dim=1)`` records, and whose
``fsdp_post_all_gather`` builds ``MXFP6A6W4PrequantizedWeight.gather``), run through ``gemm_fp6`` with the A6W4 recipe, 3 iterations, the masters moved
between iterations. Every linear has a bias, which FSDP2 gathers as a bf16 piece of the unit's group: with uint8 payloads the group is mixed-dtype
(a uint8 buffer with byte split sizes and bf16 outputs, as in the real in-tree units), with bf16 payloads it is a bf16 buffer. At 2 ranks the shards
are 6144, 1536 and 1664 rows, whose dgrad scale rows are 192, 48 and 52 bytes: the 8-byte word class, and the 4-byte class of the 3328 weight. A
shard of 32 rows that is not a multiple of 64 needs 8 or more ranks (N is a multiple of 256), so these 2- and 4-GPU tests cannot cover the case
that motivates uint8 payloads; the gather tests and the contract tests (``test_mxfp6_a6w4_copy_out.py``, worlds up to 64) do. Variants:

* ``hook``: uint8 payloads, ``install_a6w4_copy_out`` (the one-pass function);
* ``default``: the same uint8 payloads, torch's default function (counted);
* ``bf16``: today's bf16 payloads (the 64-row rule), torch's default function (counted).

Asserted per case: the function ran on every gather (its counter equals the number of gathers FSDP2 must make, 2 blocks x 3 iterations x (2 with
``reshard_after_forward``, 1 without), equal to the default variants' counters) and took the one-pass path every time; the forward output and every
weight gradient are bitwise equal between the variants and, eager, to the unsharded model computing from the bf16 weights; a group that holds no A6W4
weight keeps torch's function; for HSDP the weight sees the shard mesh (the shard degree is the shard dim, 2), and the replicas agree (the forward
output and the weight gradients of every iteration, compared across the replicate group, eager and compiled). The hook's own self-check ran on its layouts
and found no difference, and the plans used both word classes.
Compiled: the variants are bitwise equal to each other, the hook and the uint8 payloads add no graph and no recompile after the warm-up iteration
(dynamo's ``unique_graphs`` counter is unchanged and ``error_on_recompile`` holds), because FSDP2's hooks run eagerly outside the compiled region.

gfx950 with 2 (4) GPUs; run with ``pytest --dist-only`` (the tests carry the ``multigpu`` marker).
"""

import os
import socket

import pytest
import torch
from torch import nn
from torch.utils import _pytree as pytree

from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_prequant_impl import (
    MXFP6A6W4PrequantizedWeight,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_copy_out import (
    A6W4CopyOut,
    a6w4_copy_out_route,
    install_a6w4_copy_out,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_prequant import (
    A6W4ShardPacker,
    mxfp6_a6w4_shard_unsupported,
)
from tests.pytorch.ops.test_mxfp6_a6w4_planes import A6W4, requires_gfx950

try:
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
        _default_all_gather_output_fn as TORCH_DEFAULT,
    )
    from torch.distributed.fsdp.experimental import AllGatherInput
except ImportError:
    TORCH_DEFAULT = AllGatherInput = None

needs_fsdp2_records = pytest.mark.skipif(
    TORCH_DEFAULT is None or AllGatherInput is None,
    reason="needs FSDP2's AllGatherInput records and its default all-gather output function",
)

M = 1024  # tokens
ITERS = 3
N_BLOCKS = 2
WIDTH, HIDDEN = 3072, 12288
# N = 256 x 13: at 2 ranks a shard of 1664 rows, whose dgrad scale rows are 52 bytes (4-byte words)
SIDE = 3328


# ---------------------------------------------------------------------------------------------------------------------
# the model: a framework's shard weight (the wrapper subclass FSDP2 shards) and linears that run gemm_fp6 on it
# ---------------------------------------------------------------------------------------------------------------------

#: the ops that keep the wrapper: FSDP2 builds the sharded parameter and its flat storage from the full one with them
_KEEP_WRAPPER = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}


class ShardWeight(torch.Tensor):
    """The sharded weight of one linear: FSDP2 all-gathers its A6W4 packs (K-major dgrad slabs) instead of the bf16 weight."""

    __torch_function__ = torch._C._disabled_torch_function_impl
    one_pass_copy_out = True
    #: the shard degrees ``fsdp_pre_all_gather`` saw (its ``mesh`` is the shard mesh)
    shard_degrees = set()

    @staticmethod
    def __new__(cls, tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )

    def __init__(self, tensor):
        self._tensor = tensor
        self._packer = None

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return cls(args[0]._tensor)
        args, kwargs = pytree.tree_map_only(cls, lambda t: t._tensor, (args, kwargs or {}))
        out = func(*args, **kwargs)
        return pytree.tree_map_only(torch.Tensor, cls, out) if func in _KEEP_WRAPPER else out

    def __tensor_flatten__(self):
        return ["_tensor"], None

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, ctx, outer_size, outer_stride):
        return cls(inner_tensors["_tensor"])

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        n, k = outer_size
        world = mesh.size()
        type(self).shard_degrees.add(world)
        if self._packer is None or self._packer.world != world:
            self._packer = A6W4ShardPacker(
                n, k, world, self._tensor.dtype, self._tensor.device, one_pass_copy_out=self.one_pass_copy_out
            )
        row_q, row_s, col_q, col_s = self._packer(self._tensor)
        return [row_q, row_s, AllGatherInput(col_q, dim=1), AllGatherInput(col_s, dim=1)], (n, k, world)

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        if (
            out is not None
        ):  # FSDP2 allocated the gathered buffers again: a K-major weight reads them in place
            out.refill(all_gather_outputs[2], all_gather_outputs[3])
            return None
        n, k, world = metadata
        weight = MXFP6A6W4PrequantizedWeight.gather(
            *all_gather_outputs, n, k, world, param_dtype, col_layout="k_major"
        )
        return weight, tuple(weight.owned_buffers)


class ShardWeightBF16(ShardWeight):
    """The same weight with today's bf16 payloads (a shard of a multiple of 64 rows), for torch's default function."""

    one_pass_copy_out = False


class Linear(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * 0.05)
        # a plain bf16 piece of the group (mixed-precision policy) next to the weight's A6W4 payloads
        self.bias = nn.Parameter(torch.randn(n_out) * 0.05)

    def forward(self, x):
        from primus_turbo.pytorch.ops import gemm_fp6

        return gemm_fp6(x, self.weight, trans_a=False, trans_b=True, config=A6W4) + self.bias


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = Linear(WIDTH, HIDDEN)
        self.down = Linear(HIDDEN, WIDTH)
        self.side = Linear(WIDTH, SIDE)

    def forward(self, x):
        # every one of the side linear's 3328 outputs reaches the loss: the first 3072 elementwise, the last 256 summed
        s = self.side(x)
        return (
            x
            + self.down(torch.nn.functional.gelu(self.up(x)))
            + 0.1 * s[:, :WIDTH]
            + 0.01 * s[:, WIDTH:].sum(-1, keepdim=True)
        )


class Head(nn.Module):
    """A parameter that is not an A6W4 weight, in the root group."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(WIDTH, WIDTH) * 0.01)

    def forward(self, x):
        return torch.matmul(x, self.w.t().to(x.dtype))


class Net(nn.Module):
    def __init__(self, with_head):
        super().__init__()
        self.blocks = nn.ModuleList([Block() for _ in range(N_BLOCKS)])
        self.head = Head() if with_head else None

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x if self.head is None else self.head(x)


def build(shard_cls, with_head):
    torch.manual_seed(0)
    net = Net(with_head).cuda()
    if shard_cls is not None:
        for b in net.blocks:
            for m in (b.up, b.down, b.side):
                m.weight = nn.Parameter(shard_cls(m.weight.detach()))
    return net


def data(i):
    g = torch.Generator(device="cuda").manual_seed(100 + i)
    return torch.randn(M, WIDTH, device="cuda", generator=g).to(torch.bfloat16)


class Counting:
    """torch's default function that counts its calls: the control variants' count of the gathers FSDP2 made."""

    def __init__(self):
        self.calls = 0
        # the dtypes of the groups' all-gather buffers and outputs
        self.buffer_dtypes = set()
        self.output_dtypes = set()

    def __call__(self, all_gather_output, outputs, *, split_sizes, outer_sizes, world_size):
        self.calls += 1
        self.buffer_dtypes.add(all_gather_output.dtype)
        self.output_dtypes.update(o.dtype for o in outputs)
        TORCH_DEFAULT(
            all_gather_output,
            outputs,
            split_sizes=split_sizes,
            outer_sizes=outer_sizes,
            world_size=world_size,
        )


_WORD_OF_CLASS = {0: 8, 1: 4, 2: 1}  # the plan table's class column (flags >> 1) -> the word size in bytes


def word_sizes(fn):
    """The word sizes (bytes) the plans of a one-pass function copy with."""
    return {
        _WORD_OF_CLASS[c]
        for plan in fn._plans.values()
        for chunk in plan.chunks
        for c in (chunk.table[:, 4] >> 1).tolist()
    }


def assert_replicas_agree(group, rec):
    """The replicas of an HSDP mesh hold the same results: every iteration's forward output and weight gradients, gathered across the replicate
    group, equal this rank's."""
    import torch.distributed as dist

    world = dist.get_world_size(group)
    tensors = list(rec["outs"]) + [g[k] for g in rec["grads"] for k in sorted(g)]
    for t in tensors:
        t = t.contiguous()
        gathered = [torch.empty_like(t) for _ in range(world)]
        dist.all_gather(gathered, t, group=group)
        assert all(torch.equal(t, other) for other in gathered), f"{rec['variant']}: the replicas disagree"


# ---------------------------------------------------------------------------------------------------------------------
# one run of one variant
# ---------------------------------------------------------------------------------------------------------------------


def run_variant(variant, mesh, reshard, compiled, with_head=False):
    """Build, shard, install, train 3 iterations; return what the checks compare."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    shard_cls = ShardWeightBF16 if variant == "bf16" else ShardWeight
    net = build(shard_cls, with_head)
    ref = None if (with_head or compiled) else build(None, False)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    for b in net.blocks:
        fully_shard(b, mesh=mesh, reshard_after_forward=reshard, mp_policy=mp)
    fully_shard(net, mesh=mesh, reshard_after_forward=reshard, mp_policy=mp)
    counting = Counting() if variant != "hook" else None
    if variant == "hook":
        report = install_a6w4_copy_out(net, lambda w: type(w) is ShardWeight)
        fn = report.copy_out
    else:
        report = install_a6w4_copy_out(net, lambda w: isinstance(w, ShardWeight), copy_out=counting)
        fn = counting
    rec = {"variant": variant, "report": report, "fn": fn, "iters": [], "reshard": reshard}
    if compiled:
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        for b in net.blocks:
            b.compile(backend="inductor", fullgraph=True, dynamic=False)
    outs, grads = [], []
    graphs_after_warmup = None
    for it in range(ITERS):
        if it:  # the masters move: the shards and the reference's replicas, the same way
            with torch.no_grad():
                for p in net.parameters():
                    local = p.to_local()
                    (local._tensor if hasattr(local, "_tensor") else local).mul_(1.0 + 0.01 * it)
                for p in ref.parameters() if ref is not None else ():
                    p.mul_(1.0 + 0.01 * it)
        x = data(it)
        net.zero_grad(set_to_none=True)
        if compiled and it:  # the warm-up iteration compiled everything: nothing may compile again
            with torch._dynamo.config.patch(error_on_recompile=True):
                out = net(x)
                out.float().pow(2).mean().backward()
        else:
            out = net(x)
            out.float().pow(2).mean().backward()
        if compiled and it == 0:
            graphs_after_warmup = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        grads.append(
            {n: p.grad.full_tensor().clone() for n, p in net.named_parameters() if p.grad is not None}
        )
        outs.append(out.detach().clone())
        if ref is not None:
            for p in ref.parameters():
                p.grad = None
            params = {k: v.to(torch.bfloat16) for k, v in ref.named_parameters()}
            out_ref = torch.func.functional_call(ref, params, (x,))
            out_ref.float().pow(2).mean().backward()
            ref_grads = {k: p.grad for k, p in ref.named_parameters()}
            rec["iters"].append(
                {
                    "forward_equal_ref": bool(torch.equal(out, out_ref)),
                    "grads_unequal_ref": [n for n, t in grads[-1].items() if not torch.equal(t, ref_grads[n])]
                    + [n for n in ref_grads if n not in grads[-1]],
                }
            )
    torch.cuda.synchronize()
    if compiled:
        rec["unique_graphs"] = (graphs_after_warmup, torch._dynamo.utils.counters["stats"]["unique_graphs"])
    rec["calls"] = fn.calls
    rec["fallback_calls"] = getattr(fn, "fallback_calls", None)
    rec["last_fallback"] = getattr(fn, "last_fallback", None)
    # the hook's self-check and word classes; the control variants' buffer and output dtypes (what the groups were)
    rec["checked"] = getattr(fn, "layouts_checked", None)
    rec["distrusted"] = getattr(fn, "layouts_distrusted", None)
    rec["words"] = word_sizes(fn) if variant == "hook" else None
    rec["buffer_dtypes"] = getattr(fn, "buffer_dtypes", None)
    rec["output_dtypes"] = getattr(fn, "output_dtypes", None)
    rec["expected_gathers"] = N_BLOCKS * ITERS * (2 if reshard else 1)
    if with_head:
        rec["root_slot_is_default"] = [
            getattr(g, "_all_gather_output_fn", TORCH_DEFAULT) is TORCH_DEFAULT
            for g in net._get_fsdp_state()._fsdp_param_groups
        ]
    rec["outs"], rec["grads"] = outs, grads
    del net, ref
    torch.cuda.empty_cache()
    return rec


def check_case(hook, default, bf16, *, expect_groups, compiled, with_head=False, replicate_group=None):
    """The assertions of one (reshard, compile) case. ``bf16`` may be ``None``; ``replicate_group`` is the replicate dim of an HSDP mesh."""
    variants = [default] + ([bf16] if bf16 is not None else [])
    rep = hook["report"]
    assert rep.groups == expect_groups and rep.hooked == expect_groups, rep
    assert rep.route == a6w4_copy_out_route() != "none", rep
    assert isinstance(hook["fn"], A6W4CopyOut)
    # the hook ran on every gather and took the one-pass path every time
    assert hook["calls"] == hook["expected_gathers"], (hook["calls"], hook["expected_gathers"])
    assert hook["fallback_calls"] == 0, hook["last_fallback"]
    # the hook compared its layouts with torch's default function on their first gather and found no difference
    assert hook["checked"] >= 1 and hook["distrusted"] == 0, (hook["checked"], hook["distrusted"])
    # the plans copied with 8-byte words (the large weights) and 4-byte words (the 3328 weight's 52-byte scale rows)
    assert {4, 8} <= hook["words"], hook["words"]
    # the uint8 payloads and the bf16 biases make a mixed-dtype group; the bf16 payloads a bf16 buffer
    assert (
        default["buffer_dtypes"] == {torch.uint8}
        and {torch.uint8, torch.bfloat16} <= default["output_dtypes"]
    )
    if bf16 is not None:
        assert bf16["buffer_dtypes"] == {torch.bfloat16}, bf16["buffer_dtypes"]
    for variant in variants:
        assert variant["calls"] == variant["expected_gathers"] == hook["calls"], (
            variant["variant"],
            variant["calls"],
        )
    # bitwise equal between the variants
    for variant in variants:
        assert all(torch.equal(a, b) for a, b in zip(hook["outs"], variant["outs"])), (
            f"forward differs: hook vs {variant['variant']}"
        )
        for it, (a, b) in enumerate(zip(hook["grads"], variant["grads"])):
            assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a), (
                f"gradients differ at iteration {it}: hook vs {variant['variant']}"
            )
    assert hook["grads"][-1], "no gradients"
    if not compiled and not with_head:  # and to the unsharded model on the bf16 weights
        for variant in [hook] + variants:
            for it, rec in enumerate(variant["iters"]):
                assert rec["forward_equal_ref"] and not rec["grads_unequal_ref"], (
                    variant["variant"],
                    it,
                    rec["grads_unequal_ref"][:3],
                )
    if compiled:  # no graph and no recompile after the warm-up
        for variant in [hook] + variants:
            before, after = variant["unique_graphs"]
            assert before == after and before >= 1, (variant["variant"], variant["unique_graphs"])
    if with_head:
        if (
            hook["report"].route == "all_gather_output_fn"
        ):  # the slot route: the root group still has torch's function
            assert hook["root_slot_is_default"] and all(hook["root_slot_is_default"])
    if replicate_group is not None:  # HSDP: the replicas agree, eager and compiled
        for variant in [hook] + variants:
            assert_replicas_agree(replicate_group, variant)


# ---------------------------------------------------------------------------------------------------------------------
# the workers
# ---------------------------------------------------------------------------------------------------------------------


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, mesh_shape, compiled, cases):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    try:
        replicate_group = None
        if len(mesh_shape) == 1:
            mesh, shard_degree = init_device_mesh("cuda", mesh_shape), mesh_shape[0]
        else:
            mesh = init_device_mesh("cuda", mesh_shape, mesh_dim_names=("replicate", "shard"))
            shard_degree = mesh_shape[1]
            replicate_group = mesh["replicate"].get_group()
        for reshard, with_head, with_bf16 in cases:
            ShardWeight.shard_degrees.clear()
            hook = run_variant("hook", mesh, reshard, compiled, with_head)
            default = run_variant("default", mesh, reshard, compiled, with_head)
            bf16 = run_variant("bf16", mesh, reshard, compiled, with_head) if with_bf16 else None
            check_case(
                hook,
                default,
                bf16,
                expect_groups=N_BLOCKS,
                compiled=compiled,
                with_head=with_head,
                replicate_group=replicate_group,
            )
            assert ShardWeight.shard_degrees == {shard_degree}, ShardWeight.shard_degrees
            if rank == 0:
                print(
                    f"COPYOUT_CASE mesh={mesh_shape} compiled={compiled} reshard={reshard} head={with_head} route={hook['report'].route} "
                    f"hook_calls={hook['calls']} default_calls={default['calls']} expected={hook['expected_gathers']} "
                    f"fallbacks={hook['fallback_calls']} graphs={hook.get('unique_graphs')} checked={hook['checked']} "
                    f"distrusted={hook['distrusted']} words={','.join(map(str, sorted(hook['words'])))} "
                    f"replicas={'agree' if replicate_group is not None else 'none'}",
                    flush=True,
                )
            del hook, default, bf16
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn(world, mesh_shape, compiled, cases):
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(world, _free_port(), mesh_shape, compiled, cases), nprocs=world, join=True)


def _rule_holds(world_shard):
    for n, k in ((HIDDEN, WIDTH), (WIDTH, HIDDEN), (SIDE, WIDTH)):
        assert mxfp6_a6w4_shard_unsupported(n, k, world_shard) is None  # the bf16 variant's 64-row rule too


# (reshard_after_forward, a model with a non-A6W4 root parameter, the bf16 variant too)
EAGER_CASES = [(True, False, True), (False, False, True), (True, True, False)]
COMPILED_CASES = [(True, False, False), (False, False, False)]


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_hook_runs_on_every_gather_and_is_bitwise_the_default_route():
    _rule_holds(2)
    _spawn(2, (2,), False, EAGER_CASES)


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_with_compiled_blocks_adds_no_graph_and_no_recompile():
    _spawn(2, (2,), True, COMPILED_CASES)


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="needs four GPUs")
def test_gpu_hsdp_2x2_hook_runs_on_every_gather_and_is_bitwise_the_default_route():
    """Mesh 2 replicate x 2 shard: the shard degree of the pre-quantized gather is the shard mesh dim (2), the gather runs inside the shard group."""
    _rule_holds(2)
    _spawn(4, (2, 2), False, EAGER_CASES)


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="needs four GPUs")
def test_gpu_hsdp_2x2_with_compiled_blocks_adds_no_graph_and_no_recompile():
    _spawn(4, (2, 2), True, COMPILED_CASES)
