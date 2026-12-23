###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell: checks the operands against the contract, then launches."""

import torch

from .gemm_kernel import launch_nt

DTYPES = (torch.bfloat16, torch.float16)
MAX_DIM = 16384  # the upper end of every range in the manifest's shapes


def gemm_nt(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``out[m, n] = a[m, k] @ b[n, k].T`` on torch's current stream. See ``contract`` in the manifest.

    Raises ValueError for operands outside the contract; nothing is written then."""
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
        if not t.is_cuda or t.device != a.device:
            raise ValueError(f"{name} must be on the same GPU as a (it is on {t.device})")
        if t.dtype != a.dtype:
            raise ValueError(f"{name} is {t.dtype} but a is {a.dtype}: one dtype for a, b and out")
    if a.dtype not in DTYPES:
        raise ValueError(f"dtype must be bfloat16 or float16, not {a.dtype}")
    (m, k), n = a.shape, b.shape[0]
    if b.shape[1] != k or tuple(out.shape) != (m, n):
        raise ValueError(
            f"shapes must be a [m, k], b [n, k], out [m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)}"
        )
    if not all(1 <= d <= MAX_DIM for d in (m, n, k)):
        raise ValueError(f"m, n and k must be in [1, {MAX_DIM}]; got m={m}, n={n}, k={k}")
    if out.stride(0) <= 0 or out.stride(1) <= 0:
        raise ValueError("out must not be an expanded tensor: every element is written")
    launch_nt(a, b, out)
