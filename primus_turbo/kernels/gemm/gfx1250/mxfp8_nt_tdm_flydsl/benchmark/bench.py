###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx1250/mxfp8_nt_tdm_flydsl with its harness (protocol gemm-latency-v1).

    python -m primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.benchmark.bench [--record]

One GPU (gfx1250). For each shape and precision the Cell is checked against the reference, then
timed in one interleaved run with a GEMM of the same shape and values in another precision, as no
other MXFP8 GEMM runs on gfx1250:

  hipblaslt_bf16      the production hipBLASLt GEMM on the dequantized operands, which bfloat16
                      holds exactly

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides hipblaslt_gemm
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.gemm._harness import gemm_mxfp8_blocked as harness
from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.entry import gemm_nt

KERNEL = "gemm/gfx1250/mxfp8_nt_tdm_flydsl"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUT = "NT"
PRECISIONS = ("mxfp8_e4m3",)  # the Cell's, not every precision of the harness
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 7168, 16384),  # DeepSeek-V3 at 8192 tokens: the attention output's forward
    (8192, 24576, 1536),  # and q_up's
    (7168, 2048, 8192),  # and the weight gradient of the shared expert's fc2
    (8192, 8192, 8192),
    (16384, 16384, 16384),  # the top of the claimed range
    (2048, 5120, 8192),  # Llama-3 70B at 2048 tokens, tensor parallel 4: qkv
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3008, 512),  # m and n not multiples of a tile
]


_bf16 = {}  # the operands of the last call: (their address, a and b in bfloat16)


def _unblock(x, scale):
    """The bfloat16 values of an operand in blocks with its packed scales."""
    rows, k = x.shape
    full = -(-rows // 16) * 16
    storage = torch.empty(0, dtype=torch.uint8, device=x.device).set_(x.untyped_storage())[: full * k]
    codes = storage.view(full // 16, k // 16, 16, 16).transpose(1, 2).reshape(full, k)[:rows]
    bits = scale.view(torch.uint8).transpose(1, 2).reshape(-1, k // 32)[:rows]
    factor = torch.exp2(bits.float() - 127).repeat_interleave(32, dim=1)
    return (codes.contiguous().view(torch.float8_e4m3fn).float() * factor).to(torch.bfloat16)


def hipblaslt_bf16(a, a_scale, b, b_scale, out):
    if _bf16.get("of") != (a.data_ptr(), a.shape, b.data_ptr(), b.shape):
        _bf16.update(
            of=(a.data_ptr(), a.shape, b.data_ptr(), b.shape), ab=(_unblock(a, a_scale), _unblock(b, b_scale))
        )
    x, y = _bf16["ab"]
    torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(x, y, out.dtype, False, True, False, 0.0, out)


BASELINES = {"hipblaslt_bf16": hipblaslt_bf16}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    parser.add_argument("--precision", choices=PRECISIONS, action="append")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (12, 5):
        sys.exit("this Cell is written and validated for gfx1250")
    environment = records.environment(libraries=("flydsl",))
    command = " ".join(
        ["python -m primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.benchmark.bench", *sys.argv[1:]]
    )
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    for precision in args.precision or PRECISIONS:
        for m, n, k in SHAPES:
            shape = {"m": m, "n": n, "k": k}
            verdict = harness.check(gemm_nt, shape, LAYOUT, precision)
            if args.record:
                records.append(
                    CELL_DIR,
                    "validate",
                    KERNEL,
                    shape,
                    verdict,
                    environment,
                    command=command,
                    layout=LAYOUT,
                    precision=precision,
                )
            if verdict["status"] != "pass":
                failed = True
                print(f"{precision} {m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}")
                continue
            _bf16.clear()  # (new operands may be at an old address)
            for name, fn in BASELINES.items():  # a baseline that is wrong is not a baseline
                if harness.check(fn, shape, LAYOUT, precision)["status"] != "pass":
                    sys.exit(f"baseline {name} failed the correctness check on {precision} {shape}")
            _bf16.clear()
            stats = harness.bench({"cell": gemm_nt, **BASELINES}, shape, LAYOUT, precision)
            if args.record:
                records.append(
                    CELL_DIR,
                    "bench",
                    KERNEL,
                    shape,
                    stats,
                    environment,
                    command=command,
                    layout=LAYOUT,
                    precision=precision,
                    protocol=harness.PROTOCOL["name"],
                )
            cells = "  ".join(
                f"{name} {s['median_ns']:>10d} ns {harness.flops(shape) / s['median_ns'] / 1e3:7.1f}"
                for name, s in stats.items()
            )
            print(
                f"{precision} {m:>5d}x{n:>5d}x{k:>5d}  snr {float(verdict['metrics']['snr_db']):5.1f} dB  {cells}"
            )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
