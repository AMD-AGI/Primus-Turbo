###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One-pass sums of the PRIMUS_TURBO_MXQ_SHRINK_FIX rescale (ops/mxq_knobs.py): for an MX copy q8 [R, K] (E4M3, 1x32
blocks along K, dsv4up-packed E8M0 scales) of x, S = sum(x^2) and D = sum(x * (x - q)) with q dequantized. Reads x
(bf16, any strides: the transposed copies pass x.t()), the fp8 bytes and the scale bytes once (~3 B per element, vs ~60 B
for the eager torch expression); per-program fp32 partials, summed in fp64 by the caller. Reference: mxq_knobs.shrink_c."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mxq_shrink_sums_kernel(X, Q, SC, OUT, R, K, sxr, sxk, NPROG, BR: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    nkb = K // BK
    ntiles = (R // BR) * nkb
    acc_s = tl.zeros([BR, BK], dtype=tl.float32)
    acc_d = tl.zeros([BR, BK], dtype=tl.float32)
    for t in range(pid, ntiles, NPROG):
        r = (t // nkb) * BR + tl.arange(0, BR)
        k = (t % nkb) * BK + tl.arange(0, BK)
        r64 = r.to(tl.int64)
        x = tl.load(X + r64[:, None] * sxr + k.to(tl.int64)[None, :] * sxk).to(tl.float32)
        b = tl.load(Q + r64[:, None] * K + k[None, :]).to(tl.int32)  # E4M3 bytes
        mag = b & 0x7F
        ex = mag >> 3
        nrm = (((ex + 120) << 23) | ((mag & 7) << 20)).to(tl.float32, bitcast=True)  # (1 + m / 8) * 2^(ex - 7)
        sub = (mag & 7).to(tl.float32) * 0.001953125  # m * 2^-9
        qv = tl.where(ex == 0, sub, nrm)
        qv = tl.where((b & 0x80) != 0, -qv, qv)
        k32 = k // 32
        soff = ((r64 // 128) * (K * 4) + (r % 32) * 16 + ((r % 128) // 32) * 4)[:, None] + ((k32 // 4) * 512 + k32 % 4)[None, :]
        e = tl.load(SC + soff).to(tl.int32)  # E8M0 byte: scale 2^(e - 127)
        p = (e << 23).to(tl.float32, bitcast=True)
        dq = qv * p
        acc_s += x * x
        acc_d += x * (x - dq)
    tl.store(OUT + pid * 2, tl.sum(tl.sum(acc_s, axis=1), axis=0))
    tl.store(OUT + pid * 2 + 1, tl.sum(tl.sum(acc_d, axis=1), axis=0))


_NPROG = {}


def shrink_sums(x, q8, packed):
    """(S, D) fp64 0-dim device tensors of the MX copy q8 [R, K] (packed scales [R/128, K*4]) of x ([R, K] tensor or view,
    bf16)."""
    R, K = q8.shape
    assert tuple(x.shape) == (R, K) and R % 128 == 0 and K % 128 == 0
    assert packed.shape == (R // 128, K * 4) and packed.is_contiguous() and q8.is_contiguous()
    dev = q8.device
    n = _NPROG.get(dev)
    if n is None:
        n = _NPROG[dev] = 4 * torch.cuda.get_device_properties(dev).multi_processor_count
    BR, BK = 32, 128
    nprog = max(1, min(n, (R // BR) * (K // BK)))
    out = torch.empty((nprog, 2), dtype=torch.float32, device=dev)
    _mxq_shrink_sums_kernel[(nprog,)](x, q8.view(torch.uint8), packed, out, R, K, x.stride(0), x.stride(1), nprog,
                                      BR=BR, BK=BK, num_warps=4)
    sd = out.sum(0, dtype=torch.float64)
    return sd[0], sd[1]
