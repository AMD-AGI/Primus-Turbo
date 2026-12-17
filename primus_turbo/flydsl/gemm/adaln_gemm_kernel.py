###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""bf16 GEMMs of a DiT's AdaLN modulation linear on gfx950 (FlyDSL): skinny M (the micro-batch), wide N:

* ``adaln_fwd(x, w, bias, out)``: ``out[M, N] = x[M, K] @ w[N, K]^T + bias``
* ``adaln_dgrad(dy, w, out)``:    ``out[M, K] = dy[M, N] @ w[N, K]``
* ``adaln_wgrad(dy, x, out)``:    ``out[N, K] = dy[M, N]^T @ x[M, K]`` (``out`` may be a main_grad)

Shapes (``adaln_gemm_supported``, per pass): K a multiple of 128, N a multiple of 256, and M, K, N within the pass's
bounds (``ENVELOPE``) -- the modulation tables of Flux, SD3 / SD3.5, Wan and similar DiTs at micro-batches up to 64.
The bounds are where the kernels measured at least as fast as hipBLASLt on the DiT workload shapes (MI355X): the
dgrad only up to M 32 and for K 1536-3072; the forward up to K 3072; the wgrad over all of them. Elsewhere a caller
uses its general GEMM.
All three are deterministic; the kernel configurations follow from (M, N, K) and the CU count by a rule (see
:mod:`primus_turbo.flydsl.gemm.adaln_gemm_native`). At M 32, K 3072, N 9216 / 18432 (Flux) they keep the summation
order of hipBLASLt's kernels (the order parameters are checked against the argument blocks hipBLASLt launches them
with, see the tests). The wgrad sums the micro-batch in MFMA K steps of 32 rows, fp32 denormals flushed.

This module is the entry point: it checks the operands and runs the kernels, plain FlyDSL kernels with no
inline asm (:mod:`primus_turbo.flydsl.gemm.adaln_gemm_native`).
"""

import torch

M_MAX = 64  # rows of the micro-batch operand the kernels take, at most
# per pass: (M max, K min, K max, N min, N max)
ENVELOPE = {
    "fwd": (64, 512, 3072, 3072, 18432),
    "dgrad": (32, 1536, 3072, 3072, 18432),
    "wgrad": (64, 512, 5120, 3072, 30720),
}


def adaln_gemm_supported(pass_: str, M: int, N: int, K: int) -> bool:
    """Whether the kernels serve ``pass_`` ("fwd" / "dgrad" / "wgrad") at (M, N, K) (pure Python on ints, safe
    inside compiled regions)."""
    if pass_ not in ENVELOPE:
        return False
    m_max, k_min, k_max, n_min, n_max = ENVELOPE[pass_]
    return 1 <= M <= m_max and K % 128 == 0 and k_min <= K <= k_max and N % 256 == 0 and n_min <= N <= n_max


# ── entries ──────────────────────────────────────────────────────────────────


def _native():
    from primus_turbo.flydsl.gemm import adaln_gemm_native

    return adaln_gemm_native


def _check(pass_, a, b, out, bias=None):
    """The kernels' operand contract: bf16, contiguous, 2-D, one GPU, 16-byte aligned (the kernels read every
    tensor through a flat buffer resource), and (M, N, K) in the supported family. Returns (M, N, K)."""
    tensors = (("a", a), ("b", b), ("out", out)) + ((("bias", bias),) if pass_ == "fwd" else ())
    for nm, t in tensors:
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"adaln_{pass_}: {nm} must be a torch.Tensor, got {type(t).__name__}")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"adaln_{pass_}: {nm} must be bfloat16, got {t.dtype}")
        if not t.is_contiguous():
            raise ValueError(f"adaln_{pass_}: {nm} must be contiguous")
        if t.device != a.device or t.device.type != "cuda":
            raise ValueError(f"adaln_{pass_}: {nm} is on {t.device}; all tensors must be on one GPU")
        if t.data_ptr() % 16:
            raise ValueError(f"adaln_{pass_}: {nm} must be 16-byte aligned, got 0x{t.data_ptr():x}")
        if nm != "bias" and t.dim() != 2:
            raise ValueError(f"adaln_{pass_}: {nm} must be 2-D, got {tuple(t.shape)}")
    M = a.size(0)
    if not 1 <= M <= M_MAX:
        raise ValueError(
            f"adaln_{pass_}: the micro-batch (rows of the first operand) must be 1..{M_MAX}, got {M}"
        )
    if pass_ == "fwd":
        K, N = a.size(1), b.size(0)
        ok = b.size(1) == K and tuple(out.shape) == (M, N) and bias.numel() == N
        want = "x [M, K], w [N, K], bias [N], out [M, N]"
    elif pass_ == "dgrad":
        N, K = a.size(1), b.size(1)
        ok = b.size(0) == N and tuple(out.shape) == (M, K)
        want = "dy [M, N], w [N, K], out [M, K]"
    else:
        N, K = a.size(1), b.size(1)
        ok = b.size(0) == M and tuple(out.shape) == (N, K)
        want = "dy [M, N], x [M, K], out [N, K]"
    if not ok:
        raise ValueError(f"adaln_{pass_}: shapes must be {want}")
    if not adaln_gemm_supported(pass_, M, N, K):
        m_max, k_min, k_max, n_min, n_max = ENVELOPE[pass_]
        raise ValueError(
            f"adaln_{pass_}: no AdaLN GEMM kernel for M={M}, N={N}, K={K} (M <= {m_max}, K a multiple of 128 in "
            f"[{k_min}, {k_max}], N a multiple of 256 in [{n_min}, {n_max}])"
        )
    arch = torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
    if arch != "gfx950":
        raise RuntimeError(f"the FlyDSL AdaLN GEMMs need gfx950 (MI350 / MI355), got {arch}")
    return M, N, K


def adaln_fwd(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[M, N] = x[M, K] @ w[N, K]^T + bias`` (bf16; fp32 accumulate, bias added in fp32, one
    rounding)."""
    _check("fwd", x, w, out, bias)
    with torch.cuda.device(x.device):
        return _native().fwd(x, w, bias, out, _checked=True)


def adaln_dgrad(dy: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[M, K] = dy[M, N] @ w[N, K]`` (bf16): K-split fp32 partials into a workspace, then a second
    launch sums them in split order and rounds once (optionally the last slice of each tile in the same
    launch)."""
    _check("dgrad", dy, w, out)
    with torch.cuda.device(dy.device):
        return _native().dgrad(dy, w, out, _checked=True)


def adaln_wgrad(dy: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[N, K] = dy[M, N]^T @ x[M, K]`` (bf16, written, not accumulated)."""
    _check("wgrad", dy, x, out)
    with torch.cuda.device(dy.device):
        return _native().wgrad(dy, x, out, _checked=True)
