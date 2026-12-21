###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The fused A6W4 MLP ops (``mlp_fp6``, ``mlp_proj_fp6``) on the weights of a real FSDP2 pre-quantized gather, on 2 GPUs.

Each wrap unit is one fused MLP: ``mlp_fp6`` (``w1 [12288, 3072]``, ``b1``, ``w2 [3072, 12288]``) or ``mlp_proj_fp6`` (``w1``, ``b1`` and
the whole out-projection ``w_o [3072, 15360]``), the shapes of a FLUX.1 double and single block, two units per model. Three variants of
the same masters:

* ``plain``: the weights are plain parameters, FSDP2 gathers them as bf16 (``MixedPrecisionPolicy(param_dtype=bf16)``) and the op packs them;
* ``bf16``: the weights are a framework's A6W4 shard weight (the wrapper subclass of ``test_mxfp6_a6w4_copy_out_fsdp2.py``), FSDP2 gathers
  the packs as bf16 payloads (shards of 64 rows) with torch's own all-gather output function, and the unsharded weight is a
  ``MXFP6A6W4PrequantizedWeight`` over the gathered bytes;
* ``onepass``: the same with uint8 payloads (shards of 32 rows) and ``install_a6w4_copy_out``.

Asserted per case: the forward output and every weight gradient of the two pre-quantized variants are bitwise the plain variant's (``b1``'s
gradient, the dGELU pack's f32 atomics, to one bf16 place), over 2 iterations with the masters moved in between; the plain-Python body of the
plain op ran on the plain variant only and the planes body on the pre-quantized variants only, once per unit per forward and per backward
(so no weight was packed in the op). Compiled units (``block.compile(backend="inductor", fullgraph=True, dynamic=False)`` after
``fully_shard``, as the in-tree diffusion backend does): the same body counts (the compiled graphs call the same custom ops, whose bodies run at
run time), the pre-quantized variants bitwise the plain variant compiled, and the compiled plain variant and a pre-quantized variant bitwise
their own eager runs.

gfx950 with 2 GPUs; run with ``pytest --dist-only`` (the tests carry the ``multigpu`` marker).
"""

import contextlib
import os
import socket

import pytest
import torch
from torch import nn

import primus_turbo.pytorch.kernels.gemm.mlp_fp6_a6w4_impl as fc_impl
import primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_a6w4_impl as proj_impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_copy_out import (
    install_a6w4_copy_out,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_prequant import (
    mxfp6_a6w4_shard_unsupported,
)
from tests.pytorch.ops.test_mxfp6_a6w4_copy_out_fsdp2 import (
    ShardWeight,
    ShardWeightBF16,
    needs_fsdp2_records,
)
from tests.pytorch.ops.test_mxfp6_a6w4_planes import A6W4, requires_gfx950

M = 1024  # tokens
ITERS = 2
N_BLOCKS = 2
K, F, H, KO = 3072, 12288, 3072, 3072
# one bf16 place: what the f32 atomics of the dGELU pack move fc1's bias gradient by
BIAS_GRAD_BOUND = 2.0**-8


class FcBlock(nn.Module):
    """``x + mlp_fp6(x)``: ``w1 [F, K]``, ``b1 [F]``, ``w2 [H, F]``."""

    weight_names = ("w1", "w2")

    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(F, K) * 0.05)
        self.b1 = nn.Parameter(torch.randn(F) * 0.05)
        self.w2 = nn.Parameter(torch.randn(H, F) * 0.05)

    def forward(self, x):
        from primus_turbo.pytorch.ops import mlp_fp6

        return x + mlp_fp6(x, self.w1, self.b1, self.w2, config=A6W4)


class ProjBlock(nn.Module):
    """``mlp_proj_fp6(x, o)`` with ``o = x / 2`` and the unsplit out-projection ``w_o [H, Ko + F]``.

    No residual: ``x`` has two consumers (the op and ``o = x / 2``), so its gradient is one bf16 sum of two terms, which eager and compiled
    round the same way. A third consumer (``x + op(x, x / 2)``) makes the compiled graph add the three terms in one fused kernel with no bf16
    rounding in between, as Inductor does, and the eager autograd engine round after each add: the two then differ in the last bit of the
    input gradient and so of the previous block's weight gradients, whatever the weights are.
    """

    weight_names = ("w1", "w_o")

    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(F, K) * 0.05)
        self.b1 = nn.Parameter(torch.randn(F) * 0.05)
        self.w_o = nn.Parameter(torch.randn(H, KO + F) * 0.05)

    def forward(self, x):
        from primus_turbo.pytorch.ops import mlp_proj_fp6

        o = x * 0.5
        return mlp_proj_fp6(x, self.w1, self.b1, o, self.w_o, None, None, A6W4, merged_act_pack=True)


BLOCKS = {"fc": FcBlock, "proj": ProjBlock}


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.blocks = nn.ModuleList([BLOCKS[kind]() for _ in range(N_BLOCKS)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def build(kind, shard_cls):
    torch.manual_seed(0)
    net = Net(kind).cuda()
    if shard_cls is not None:
        for b in net.blocks:
            for name in b.weight_names:
                setattr(b, name, nn.Parameter(shard_cls(getattr(b, name).detach())))
    return net


def data(i):
    g = torch.Generator(device="cuda").manual_seed(100 + i)
    return torch.randn(M, K, device="cuda", generator=g).to(torch.bfloat16)


@contextlib.contextmanager
def counting_bodies():
    """Count the calls of the four bodies the custom ops run: the plain ones (they pack the weights) and the planes ones (they do not)."""
    counts = {"plain_fwd": 0, "plain_bwd": 0, "planes_fwd": 0, "planes_bwd": 0}
    patched = []

    def wrap(module, attr, name):
        real = getattr(module, attr)

        def counted(*args, **kwargs):
            counts[name] += 1
            return real(*args, **kwargs)

        patched.append((module, attr, real))
        setattr(module, attr, counted)

    try:
        for module, prefix in ((fc_impl, "_mlp_fp6_a6w4"), (proj_impl, "_mlp_proj_fp6_a6w4")):
            wrap(module, f"{prefix}_fwd", "plain_fwd")
            wrap(module, f"{prefix}_bwd", "plain_bwd")
            wrap(module, f"{prefix}_fwd_planes", "planes_fwd")
            wrap(module, f"{prefix}_bwd_planes", "planes_bwd")
        yield counts
    finally:
        for module, attr, real in patched:
            setattr(module, attr, real)


def run_variant(kind, variant, mesh, compiled):
    """Build, shard, install, train ``ITERS`` iterations; return the outputs, the gradients and the body counts."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    shard_cls = {"plain": None, "bf16": ShardWeightBF16, "onepass": ShardWeight}[variant]
    net = build(kind, shard_cls)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    for b in net.blocks:
        fully_shard(b, mesh=mesh, reshard_after_forward=True, mp_policy=mp)
    fully_shard(net, mesh=mesh, reshard_after_forward=True, mp_policy=mp)
    if variant == "onepass":
        report = install_a6w4_copy_out(net, lambda w: type(w) is ShardWeight)
        assert report.hooked == N_BLOCKS and report.route != "none", report
    if compiled:
        torch._dynamo.reset()
        for b in net.blocks:
            b.compile(backend="inductor", fullgraph=True, dynamic=False)
    outs, grads = [], []
    with (
        counting_bodies() as counts
    ):  # the compiled graphs call the same custom ops, whose bodies run at run time: counted the same
        for it in range(ITERS):
            if it:  # the masters move: the shards of every variant, the same way
                with torch.no_grad():
                    for p in net.parameters():
                        local = p.to_local()
                        (local._tensor if hasattr(local, "_tensor") else local).mul_(1.0 + 0.01 * it)
            net.zero_grad(set_to_none=True)
            out = net(data(it))
            out.float().pow(2).mean().backward()
            outs.append(out.detach().clone())
            grads.append(
                {n: p.grad.full_tensor().clone() for n, p in net.named_parameters() if p.grad is not None}
            )
        torch.cuda.synchronize()
    rec = {"variant": variant, "outs": outs, "grads": grads, "counts": dict(counts)}
    del net
    torch.cuda.empty_cache()
    return rec


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def assert_same(got, want, what):
    """Output and every gradient bitwise, but ``b1``'s gradient (the dGELU pack's atomics): one bf16 place."""
    assert all(torch.equal(a, b) for a, b in zip(got["outs"], want["outs"])), f"{what}: the forward differs"
    for it, (a, b) in enumerate(zip(got["grads"], want["grads"])):
        assert set(a) == set(b) and a, f"{what}: the gradients differ in name at iteration {it}"
        for name in a:
            if name.endswith("b1"):
                assert rel_l2(a[name], b[name]) <= BIAS_GRAD_BOUND, f"{what}: {name} at iteration {it}"
            else:
                assert torch.equal(a[name], b[name]), f"{what}: {name} differs at iteration {it}"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, kinds, compiled):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    try:
        mesh = init_device_mesh("cuda", (world,))
        for kind in kinds:
            plain = run_variant(kind, "plain", mesh, compiled)
            bf16 = run_variant(kind, "bf16", mesh, compiled)
            onepass = run_variant(kind, "onepass", mesh, compiled)
            for rec in (bf16, onepass):
                assert_same(rec, plain, f"{kind} {rec['variant']} vs plain (compiled={compiled})")
            # no weight was packed in the op, compiled or not: the planes bodies ran on the pre-quantized variants, the plain ones on the plain
            n = N_BLOCKS * ITERS
            assert plain["counts"] == dict(plain_fwd=n, plain_bwd=n, planes_fwd=0, planes_bwd=0), (
                kind,
                compiled,
                plain["counts"],
            )
            for rec in (bf16, onepass):
                assert rec["counts"] == dict(plain_fwd=0, plain_bwd=0, planes_fwd=n, planes_bwd=n), (
                    kind,
                    compiled,
                    rec["variant"],
                    rec["counts"],
                )
            if compiled:  # against the eager run of the same units: the plain variant first, so a difference of the graph itself is not read as the weights'
                assert_same(
                    plain,
                    run_variant(kind, "plain", mesh, False),
                    f"{kind} compiled vs eager (plain weights)",
                )
                assert_same(
                    bf16, run_variant(kind, "bf16", mesh, False), f"{kind} compiled vs eager (pre-quantized)"
                )
            if rank == 0:
                print(
                    f"FUSED_PREQUANT_CASE kind={kind} compiled={compiled} variants=plain,bf16,onepass counts={bf16['counts']}",
                    flush=True,
                )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn(kinds, compiled):
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(2, _free_port(), kinds, compiled), nprocs=2, join=True)


def test_the_fused_shapes_can_be_gathered_as_packs_at_two_ranks():
    """Host: the FLUX.1 fused weights split over 2 ranks under the bf16 payloads' 64-row rule and the uint8 payloads' 32-row one."""
    for n, k in ((F, K), (H, F), (H, KO + F)):
        assert mxfp6_a6w4_shard_unsupported(n, k, 2) is None
        assert mxfp6_a6w4_shard_unsupported(n, k, 2, one_pass_copy_out=True) is None


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_gather_feeds_the_fused_ops_bitwise_the_bf16_gather():
    _spawn(("fc", "proj"), False)


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_gather_feeds_compiled_fused_units():
    _spawn(("fc", "proj"), True)
