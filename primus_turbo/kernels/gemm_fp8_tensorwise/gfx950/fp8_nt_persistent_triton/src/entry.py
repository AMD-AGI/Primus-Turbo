###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell: checks the operands against the contract, then launches."""

import torch

from .gemm_kernel import launch_nt

FP8 = torch.float8_e4m3fn
MAX_DIM = 16384  # the upper end of every range in the manifest's shapes
MIN_K = 2  # with k = 1 the device kernel faults (as its original does); refused, not launched


def gemm_fp8_nt(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[m, n] = (a[m, k] @ b[n, k].T) * a_scale_inv * b_scale_inv`` on torch's current stream.
    See ``contract`` in the manifest.

    Raises ValueError for operands outside the contract; nothing is written then."""
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
        if not t.is_cuda or t.device != a.device:
            raise ValueError(f"{name} must be on the same GPU as a (it is on {t.device})")
    for name, t in (("a_scale_inv", a_scale_inv), ("b_scale_inv", b_scale_inv)):
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != (1,) or t.dtype != torch.float32:
            raise ValueError(f"{name} must be a float32 torch tensor of shape (1,)")
        if t.device != a.device:
            raise ValueError(f"{name} must be on the same GPU as a (it is on {t.device})")
    if a.dtype != FP8 or b.dtype != FP8:
        raise ValueError(f"a and b must be {FP8}, not {a.dtype} and {b.dtype}")
    if out.dtype != torch.bfloat16:
        raise ValueError(f"out must be bfloat16, not {out.dtype}")
    (m, k), n = a.shape, b.shape[0]
    if b.shape[1] != k or tuple(out.shape) != (m, n):
        raise ValueError(
            f"shapes must be a [m, k], b [n, k], out [m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)}"
        )
    if not (1 <= m <= MAX_DIM and 1 <= n <= MAX_DIM and MIN_K <= k <= MAX_DIM):
        raise ValueError(
            f"m and n must be in [1, {MAX_DIM}] and k in [{MIN_K}, {MAX_DIM}]; got m={m}, n={n}, k={k}"
        )
    if out.stride(0) <= 0 or out.stride(1) <= 0:
        raise ValueError("out must not be an expanded tensor: every element is written")
    launch_nt(a, a_scale_inv, b, b_scale_inv, out)
