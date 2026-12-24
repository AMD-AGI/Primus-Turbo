###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl [--record]

One GPU (gfx1250), groups of random lengths. For each shape the Cell is checked against the reference, then timed in
one interleaved run with the same product in another precision and form, as no other MXFP8 grouped GEMM runs on
gfx1250:

  torch_bf16      one torch.matmul per group on the dequantized operands, which bfloat16 holds exactly;
                  it is given the lengths on the host, for free

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import torch

from primus_turbo.kernels import _bench

PRECISIONS = ("mxfp8_e4m3",)
SHAPES = [  # (g, m, n, k)
    (32, 6144, 6144, 32 * 512),  # 32 experts at 16384 routed tokens: fc1 of a 6144-wide MLP
    (32, 6144, 3072, 32 * 1024),  # fc2
    (32, 6144, 6144, 32 * 2048),
    (224, 3584, 6144, 224 * 384),  # 224 experts, DeepSeek-V3 class
    (224, 3072, 3584, 224 * 640),
    (64, 2048, 4096, 8192),
    (32, 1024, 2048, 32 * 128),
    (8, 300, 528, 2560),  # small: launch overhead dominates; rows and columns not multiples of a tile
    (1, 256, 256, 256),
]

_bf16 = (
    {}
)  # the operands of the last call: (their address, their bfloat16 values and the offsets on the host)


def _unblock(x, scale):
    """The bfloat16 values of an operand in blocks with its packed scales."""
    rows, k = x.shape
    full = -(-rows // 16) * 16
    storage = torch.empty(0, dtype=torch.uint8, device=x.device).set_(x.untyped_storage())[: full * k]
    codes = storage.view(full // 16, k // 16, 16, 16).transpose(1, 2).reshape(full, k)[:rows]
    bits = scale.view(torch.uint8).transpose(1, 2).reshape(-1, k // 32)[:rows]
    factor = torch.exp2(bits.float() - 127).repeat_interleave(32, dim=1)
    return (codes.contiguous().view(torch.float8_e4m3fn).float() * factor).to(torch.bfloat16)


def _operands_bf16(a, a_scale, b, b_scale, offs):
    of = (a.data_ptr(), a.shape, b.data_ptr(), b.shape, offs.data_ptr())
    if _bf16.get("of") != of:
        _bf16.update(of=of, ab=(_unblock(a, a_scale), _unblock(b, b_scale), offs.tolist()))
    return _bf16["ab"]


def torch_bf16(a, a_scale, b, b_scale, offs, out):
    x, y, bounds = _operands_bf16(a, a_scale, b, b_scale, offs)
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        torch.matmul(x[:, lo:hi], y[:, lo:hi].T, out=out[i])


BASELINES = {"torch_bf16": torch_bf16}

CHECK_BASELINES = False


def reset():
    _bf16.clear()  # new operands may be at an old address


if __name__ == "__main__":
    _bench.main(__file__)
