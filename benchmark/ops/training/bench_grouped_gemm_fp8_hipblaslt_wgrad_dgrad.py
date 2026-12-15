###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One-GPU check of the per-expert hipBLASLt wgrad and dgrad of the FP8 tensorwise grouped GEMM
(``grouped_gemm_fp8_scaled_mm_impl``; PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_WGRAD / _DGRAD) at the
GPT-OSS-20B expert shapes: fc1 (N 5760) and fc2 (N 2880, pitch 2944), K 2880 (pitch 2944), four
experts with ragged rows around 32768 and 40960, HYBRID and E4M3.

- wgrad: the Triton variable-K kernel at beta=0 against the path (with its host read of the group
  sizes) and its parts (transposes, ``torch._scaled_mm``), outputs against Triton and FP32, the extra
  bytes; a sweep of the row chunk and the transpose tile.
- dgrad: the Triton kernel against the path (with its host read) with the transposed weight cached,
  and the cost of making the copy.
- public op: forward and backward through ``grouped_gemm_fp8`` with both switches off and on, one
  pre-quantized weight over five micro-batches: outputs, gradients, weight copies, peak memory, time.

It reports numbers and asserts nothing. Writes a JSON to --out.
"""

import argparse
import itertools
import json
import os

import torch

import primus_turbo.common.envs as envs
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
)
from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor
from primus_turbo.pytorch.kernels.grouped_gemm import grouped_gemm_fp8_impl as impl
from primus_turbo.pytorch.kernels.grouped_gemm import (
    grouped_gemm_fp8_scaled_mm_impl as sm,
)
from primus_turbo.pytorch.ops.utils import _get_fp8_dtype
from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_kernel as kernel
from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_transpose_kernel as tk

TW = ScalingGranularity.TENSORWISE
K, KP = 2880, 2944
SHAPES = {"fc1": (5760, 5760), "fc2": (2880, 2944)}  # N, N pitch
LENS = {"32k": [33768, 29768, 34268, 33268], "40k": [41960, 37960, 42460, 41460]}
SWITCHES = ("PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_WGRAD", "PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_DGRAD")


def time_ms(fn, iters=10, warmup=3, rounds=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    meds = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(iters):
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort()
        meds.append(ts[len(ts) // 2])
    meds.sort()
    return meds[len(meds) // 2]


def rel(u, v):
    u, v = u.float(), v.float()
    return ((u - v).norm() / v.norm()).item()


def offsets(lens):
    return torch.tensor([0] + list(itertools.accumulate(lens)), device="cuda", dtype=torch.int64)


def wgrad(args):
    """Turbo's Triton variable-K wgrad at beta=0 against the per-expert hipBLASLt path."""
    res = {}
    gen = torch.Generator(device="cuda").manual_seed(0)
    for ln, lens in LENS.items():
        lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
        offs = offsets(lens)
        T, G = sum(lens), len(lens)
        for name, (N, _) in SHAPES.items():
            x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16, generator=gen)
            dy = torch.randn(T, N, device="cuda", dtype=torch.bfloat16, generator=gen) * 1e-3
            for fmt in (Format.HYBRID, Format.E4M3):
                # The operands as the backward holds them.
                qa = QuantizedTensor.quantize(
                    x, _get_fp8_dtype(fmt, True), TW, axis=-1, group_lens=lens_t, pad_align_last=128
                )
                qg = QuantizedTensor.quantize(
                    dy, _get_fp8_dtype(fmt, False), TW, axis=-1, group_lens=lens_t, pad_align_last=128
                )
                a8, as_, g8, gs = qa.qdata, qa.scale_inv, qg.qdata, qg.scale_inv
                for out_dtype in (torch.bfloat16, torch.float32):
                    key = f"{ln}/{name}/{fmt.name}/{str(out_dtype)[6:]}"
                    kw = dict(
                        a=a8,
                        b=g8,
                        a_scales=as_,
                        b_scales=gs,
                        group_lens=lens_t,
                        group_offs=offs,
                        trans_a=True,
                        trans_b=False,
                        trans_c=True,
                        out_dtype=out_dtype,
                        granularity=TW,
                        num_cu=None,
                        maybe_pre_sync=False,
                        m_real=(N if N != g8.shape[-1] else None),
                        n_real=(K if K != a8.shape[-1] else None),
                    )
                    poffs = sm.padded_offsets(lens)
                    pd = torch.tensor(poffs, device="cuda", dtype=torch.int64)

                    def triton_call(kw=kw):
                        return impl.GroupedGEMMFP8VariableKTritonBackend.execute(**kw)

                    def path_call(
                        out_dtype=out_dtype, N=N, g8=g8, a8=a8, gs=gs, as_=as_, lens_t=lens_t, offs=offs
                    ):
                        # with the host read of the group sizes the op pays
                        host_lens = sm.host_group_lens(lens_t, offs)
                        return sm.grouped_gemm_fp8_wgrad_scaled_mm(
                            g8, a8, gs, as_, host_lens, offs, N, K, out_dtype
                        )

                    def transposes(N=N, poffs=poffs, pd=pd, g8=g8, a8=a8, offs=offs):
                        return (
                            tk.grouped_transpose_fp8(g8, offs, pd, poffs[-1], N),
                            tk.grouped_transpose_fp8(a8, offs, pd, poffs[-1], K),
                        )

                    go_t, a_t = transposes()
                    o = torch.empty(len(lens), N, K, device="cuda", dtype=out_dtype)

                    def mm_call(
                        go_t=go_t, a_t=a_t, o=o, poffs=poffs, out_dtype=out_dtype, gs=gs, as_=as_, G=G
                    ):
                        for g in range(G):
                            s, e = poffs[g], poffs[g + 1]
                            torch._scaled_mm(
                                go_t[:, s:e],
                                a_t[:, s:e].t(),
                                scale_a=gs,
                                scale_b=as_,
                                out_dtype=out_dtype,
                                out=o[g],
                            )

                    arms = {
                        "triton": triton_call,
                        "path": path_call,
                        "transposes": transposes,
                        "scaled_mm": mm_call,
                    }
                    ms = {k: time_ms(f, rounds=args.rounds) for k, f in arms.items()}
                    ref_t, out_p = triton_call().float(), path_call().float()
                    g0 = lens[0]
                    ref32 = (g8[:g0, :N].float().t() @ a8[:g0, :K].float()) * gs * as_
                    case = {
                        "ms": ms,
                        "ratio_path_vs_triton": ms["path"] / ms["triton"],
                        "tflops_triton": 2 * N * K * T / ms["triton"] / 1e9,
                        "tflops_scaled_mm": 2 * N * K * T / ms["scaled_mm"] / 1e9,
                        "rel_path_vs_triton": rel(out_p, ref_t),
                        "rel_triton_vs_fp32_g0": rel(ref_t[0], ref32),
                        "rel_path_vs_fp32_g0": rel(out_p[0], ref32),
                        "extra_bytes": (N + K) * poffs[-1],
                    }
                    res[key] = case
                    print("wgrad", key, json.dumps(case), flush=True)
                    del go_t, a_t, o
            del x, dy
    return res


def wgrad_sweep(args):
    """Row chunk and transpose tile against Triton: HYBRID, bf16 out."""
    out = {}
    gen = torch.Generator(device="cuda").manual_seed(1)
    default = (sm.ROW_CHUNK, tk.TRANSPOSE_TILE)
    chunks = [0, 2880, 1920, 1440]
    tiles = [(64, 64, 4), (128, 64, 4), (128, 128, 8), (256, 64, 8)]
    for ln, lens in LENS.items():
        lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
        offs = offsets(lens)
        T = sum(lens)
        for name, (N, _) in SHAPES.items():
            x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16, generator=gen)
            dy = torch.randn(T, N, device="cuda", dtype=torch.bfloat16, generator=gen) * 1e-3
            qa = QuantizedTensor.quantize(
                x, _get_fp8_dtype(Format.HYBRID, True), TW, axis=-1, group_lens=lens_t, pad_align_last=128
            )
            qg = QuantizedTensor.quantize(
                dy, _get_fp8_dtype(Format.HYBRID, False), TW, axis=-1, group_lens=lens_t, pad_align_last=128
            )
            a8, as_, g8, gs = qa.qdata, qa.scale_inv, qg.qdata, qg.scale_inv
            kw = dict(
                a=a8,
                b=g8,
                a_scales=as_,
                b_scales=gs,
                group_lens=lens_t,
                group_offs=offs,
                trans_a=True,
                trans_b=False,
                trans_c=True,
                out_dtype=torch.bfloat16,
                granularity=TW,
                num_cu=None,
                maybe_pre_sync=False,
                m_real=(N if N != g8.shape[-1] else None),
                n_real=(K if K != a8.shape[-1] else None),
            )
            ref = impl.GroupedGEMMFP8VariableKTritonBackend.execute(**kw).float()
            arms = {"triton": lambda kw=kw: impl.GroupedGEMMFP8VariableKTritonBackend.execute(**kw)}
            confs = {f"chunk{c}": (c, default[1]) for c in chunks}
            confs.update({"tile" + "x".join(map(str, t)): (default[0], t) for t in tiles})
            for k, (c, t) in confs.items():

                def run(c=c, t=t, N=N, g8=g8, a8=a8, gs=gs, as_=as_, lens=lens, offs=offs):
                    sm.ROW_CHUNK, tk.TRANSPOSE_TILE = c, t
                    return sm.grouped_gemm_fp8_wgrad_scaled_mm(
                        g8, a8, gs, as_, lens, offs, N, K, torch.bfloat16
                    )

                arms[k] = run
            try:
                rels = {k: rel(f(), ref) for k, f in arms.items()}
                ms = {k: time_ms(f, rounds=args.rounds) for k, f in arms.items()}
            finally:
                sm.ROW_CHUNK, tk.TRANSPOSE_TILE = default
            out[f"{ln}/{name}"] = {
                "ms": ms,
                "ratio": {k: v / ms["triton"] for k, v in ms.items()},
                "rel_vs_triton": rels,
            }
            print("sweep", ln, name, json.dumps(out[f"{ln}/{name}"]), flush=True)
            del x, dy, qa, qg
    return out


def dgrad(args):
    """Turbo's Triton dgrad against the per-expert hipBLASLt path, weight copy cached and per call."""
    e4, e5 = _get_fp8_dtype(Format.E4M3, True), _get_fp8_dtype(Format.HYBRID, False)
    gen = torch.Generator(device="cuda").manual_seed(0)
    sa, sb = torch.tensor(0.01, device="cuda"), torch.tensor(0.02, device="cuda")
    out = {}
    for ln, lens in LENS.items():
        offs = offsets(lens)
        lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
        T, G = sum(lens), len(lens)
        for name, (N, NP) in SHAPES.items():
            r = {"measured_shape": (NP, K) in sm.DGRAD_SHAPES}
            w = torch.zeros(G, NP, KP, device="cuda")
            w[:, :N, :K] = torch.randn(G, N, K, device="cuda", generator=gen)
            w = w.to(e4)
            for gname, gdt in (("e5m2", e5), ("e4m3", e4)):
                go = torch.zeros(T, NP, device="cuda")
                go[:, :N] = torch.randn(T, N, device="cuda", generator=gen)
                go = go.to(gdt)

                def tri(go=go, w=w, offs=offs):
                    return kernel.grouped_gemm_fp8_tensorwise_triton_kernel(
                        go, w, sa, sb, offs, trans_b=False, n_real=K
                    )

                ref = tri()
                r[f"{gname}_triton_ms"] = time_ms(tri, rounds=args.rounds)
                r["wT_copy_ms"] = time_ms(
                    lambda w=w: w[:, :, :K].transpose(1, 2).contiguous(), rounds=args.rounds
                )

                def path(go=go, w=w, lens_t=lens_t, offs=offs):
                    # with the host read of the group sizes the op pays
                    host_lens = sm.host_group_lens(lens_t, offs)
                    return sm.grouped_gemm_fp8_dgrad_scaled_mm(go, w, sa, sb, host_lens, K, torch.bfloat16)

                o = path()  # makes the copy once
                r[f"{gname}_path_cached_ms"] = time_ms(path, rounds=args.rounds)
                r[f"{gname}_rel_vs_triton"] = rel(o, ref)
                r[f"{gname}_max_abs_vs_triton"] = (o.float() - ref.float()).abs().max().item()
                r[f"{gname}_ratio_cached"] = r[f"{gname}_path_cached_ms"] / r[f"{gname}_triton_ms"]
                # five micro-batches share one copy
                r[f"{gname}_ratio_5mb"] = (r[f"{gname}_path_cached_ms"] + r["wT_copy_ms"] / 5) / r[
                    f"{gname}_triton_ms"
                ]
                del go, ref, o
            out[f"{ln}/{name}"] = r
            print("dgrad", ln, name, json.dumps(r), flush=True)
            del w
    return out


def set_switches(on):
    for name in SWITCHES:
        envs.set_env(name, "1" if on else "0")


def public_op(args):
    """Forward + backward through grouped_gemm_fp8 with one pre-quantized weight used by five
    micro-batches, switches off and on: forward bitwise, gradients within FP32 accumulation order,
    the transposed weight made once."""
    res = {}
    gen = torch.Generator(device="cuda").manual_seed(2)
    lens = LENS["32k"]
    lens_t = torch.tensor(lens, device="cuda", dtype=torch.int64)
    copies = []
    transposed_weight = sm.transposed_weight

    def counted(b, n_out):
        wt = transposed_weight(b, n_out)
        if not any(c is wt for c in copies):
            copies.append(wt)
        return wt

    sm.transposed_weight = counted
    try:
        for fmt in (Format.HYBRID, Format.E4M3):
            cfg = Float8QuantConfig(format=fmt, granularity=TW)
            for name, (N, _) in SHAPES.items():
                x = torch.randn(sum(lens), K, device="cuda", dtype=torch.bfloat16, generator=gen)
                w = torch.randn(len(lens), N, K, device="cuda", dtype=torch.bfloat16, generator=gen) / K**0.5
                dy = torch.randn(sum(lens), N, device="cuda", dtype=torch.bfloat16, generator=gen)
                qw = QuantizedTensor.quantize(
                    w, _get_fp8_dtype(fmt, True), TW, axis=-1, pad_align_last=128, pad_align_penultimate=128
                )
                runs, ms, peaks = [], [], []
                for on in (False, True):
                    set_switches(on)
                    copies.clear()

                    def step(x=x, qw=qw, cfg=cfg, dy=dy):
                        xg = x.clone().requires_grad_(True)
                        y = turbo.ops.grouped_gemm_fp8(xg, qw, lens_t, trans_b=True, config=cfg)
                        y.backward(dy)
                        return y.detach(), xg.grad

                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    outs = [step() for _ in range(5)]
                    torch.cuda.synchronize()
                    peaks.append(torch.cuda.max_memory_allocated() - before)
                    runs.append((outs, len(copies)))
                    ms.append(time_ms(step, iters=5, warmup=1, rounds=3))
                    # the wgrad, with a bf16 weight (the pre-quantized one has no gradient here)
                    wg = w.clone().requires_grad_(True)
                    turbo.ops.grouped_gemm_fp8(x, wg, lens_t, trans_b=True, config=cfg).backward(dy)
                    runs[-1] += (wg.grad,)
                set_switches(False)
                (o0, _, dw0), (o1, n_copies, dw1) = runs
                res[f"{fmt.name}/{name}"] = {
                    "fwd_bitwise": all(torch.equal(a[0], b[0]) for a, b in zip(o0, o1)),
                    "dgrad_rel": max(rel(b[1], a[1]) for a, b in zip(o0, o1)),
                    "wgrad_rel": rel(dw1, dw0),
                    "weight_copies_in_5_steps": n_copies,
                    "peak_extra_bytes": peaks,
                    "fwd_bwd_ms": ms,
                }
                print("public_op", fmt.name, name, res[f"{fmt.name}/{name}"], flush=True)
                del x, w, dy, qw
    finally:
        sm.transposed_weight = transposed_weight
        set_switches(False)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="grouped_gemm_fp8_hipblaslt_wgrad_dgrad.json")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--public-op-only", action="store_true")
    args = p.parse_args()

    res = {"device": torch.cuda.get_device_properties(0).gcnArchName, "torch": torch.__version__}
    if not args.public_op_only:
        res["wgrad"] = wgrad(args)
        res["wgrad_sweep"] = wgrad_sweep(args)
        res["dgrad"] = dgrad(args)
    res["public_op"] = public_op(args)
    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
