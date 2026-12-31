###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of flex_attention/gfx950/bf16_flydsl: the shapes and the baselines, and a driver.

    python primus_turbo/kernels/flex_attention/gfx950/bf16_flydsl/benchmark/bench.py [shape name ...]

The operator flex_attention has no contract yet, so ``python -m primus_turbo.kernels bench`` cannot
time this Cell and it has no records. This script times the Cell's forward and backward beside the
baselines on the current GPU (median of CUDA-event timings after a warm-up, which holds the
compilation and the autotuning), and checks the Cell's output against the baselines':

  triton       the Cell flex_attention/generic/bf16_triton (main's TRITON backend), same mask context
  torch_sdpa   torch.nn.functional.scaled_dot_product_attention, for the masks SDPA has (none, causal)
"""

import statistics
import sys

import torch

from primus_turbo.kernels.flex_attention.gfx950.bf16_flydsl.src import entry as cell
from primus_turbo.kernels.flex_attention.generic.bf16_triton.src import entry as triton_cell

# (name, b, sq, sk, hq, hk, d, mask): training shapes of the flex-attention users
SHAPES = [
    ("llama8b_causal_4k", 1, 4096, 4096, 32, 8, 128, ("causal",)),
    ("llama8b_causal_8k", 1, 8192, 8192, 32, 8, 128, ("causal",)),
    ("gqa_full_4k", 2, 4096, 4096, 16, 2, 128, None),
    ("swa_1024_8k", 1, 8192, 8192, 16, 2, 128, ("sliding_window", 1024, 0)),
    ("mha_d64_causal_4k", 4, 4096, 4096, 16, 16, 64, ("causal",)),
    ("document_4k", 2, 4096, 4096, 16, 4, 128, "document"),
    ("short_q_16x16k", 1, 16, 16384, 32, 8, 128, None),
]
PRECISION = torch.bfloat16


def _time(fn, warmup=5, reps=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _doc_ids(b, s):
    lengths = [s // 4, s // 2, s - s // 4 - s // 2]
    row = torch.repeat_interleave(torch.arange(3), torch.tensor(lengths))
    return row.expand(b, s).to("cuda", torch.int32).contiguous()


def run_shape(name, b, sq, sk, hq, hk, d, mask):
    gen = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(b, hq, sq, d, device="cuda", dtype=PRECISION, generator=gen)
    k = torch.randn(b, hk, sk, d, device="cuda", dtype=PRECISION, generator=gen)
    v = torch.randn(b, hk, sk, d, device="cuda", dtype=PRECISION, generator=gen)
    dout = torch.randn(b, hq, sq, d, device="cuda", dtype=PRECISION, generator=gen)
    if mask == "document":
        mask = ("document", _doc_ids(b, sq))
    ctx = None if mask is None else cell.prepare(mask, batch=b, heads=hq, seqlen_q=sq, seqlen_k=sk)
    out = torch.empty(b, hq, sq, d, device="cuda", dtype=PRECISION)
    lse = torch.empty(b, hq, sq, device="cuda")
    grads = [torch.empty_like(x) for x in (q, k, v)]
    t = lambda x: x.transpose(1, 2)  # noqa: E731  the [b, h, s, d] tensors as the kernels' bshd views
    scale = d**-0.5
    splits = 8 if sq <= 64 and mask is None else 1

    def fwd():
        cell.forward(t(q), t(k), t(v), t(out), lse, scale=scale, mask=ctx, num_splits=splits)

    def bwd():
        cell.backward(t(dout), t(q), t(k), t(v), t(out), lse, *(t(g) for g in grads), scale=scale, mask=ctx)

    times = {"cell fwd": _time(fwd), "cell bwd": _time(bwd)}
    tctx = None if mask is None else triton_cell.prepare(mask, batch=b, heads=hq, seqlen_q=sq, seqlen_k=sk)
    tout = torch.empty_like(out)
    tlse = torch.empty_like(lse)

    def tfwd():
        triton_cell.forward(t(q), t(k), t(v), t(tout), tlse, scale=scale, mask=tctx, num_splits=splits)

    def tbwd():
        triton_cell.backward(t(dout), t(q), t(k), t(v), t(tout), tlse, *(t(g) for g in grads), scale=scale, mask=tctx)

    times["triton fwd"], times["triton bwd"] = _time(tfwd), _time(tbwd)
    print(f"{name}: max |cell - triton| {(tout.float() - out.float()).abs().max().item():.3e}")
    if mask is None or mask == ("causal",):
        qr, kr, vr = (x.detach().requires_grad_() for x in (q, k, v))

        def ref_fwd():
            return torch.nn.functional.scaled_dot_product_attention(
                qr, kr, vr, is_causal=mask is not None, scale=scale, enable_gqa=hq != hk
            )

        err = (ref_fwd().float() - out.float()).abs().max().item()
        times["torch_sdpa fwd"] = _time(ref_fwd)
        times["torch_sdpa fwd+bwd"] = _time(lambda: torch.autograd.grad(ref_fwd(), (qr, kr, vr), dout))
        print(f"{name}: max |cell - torch_sdpa| {err:.3e}")
    print(f"{name}: " + "  ".join(f"{key} {ms * 1e3:9.1f} us" for key, ms in times.items()), flush=True)


def main(argv):
    names = set(argv)
    for shape in SHAPES:
        if not names or shape[0] in names:
            run_shape(*shape)


if __name__ == "__main__":
    main(sys.argv[1:])
