###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of gemm/gfx950/fp8_tensorwise_autotune_flydsl, ``run``: check the call against the contract, then
launch the kernel of ``kernel.py`` into the caller's ``out``. See ``contract`` in the manifest."""

import functools

import torch

from .kernel import gemm_fp8_tensorwise_flydsl_kernel

DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
OUT_DTYPES = (torch.bfloat16, torch.float16)
MAX_MN = 65536  # the upper end of m and n in the manifest's shapes
K_MIN, MAX_K = 129, 65536  # the software pipeline needs two K blocks of 128
# The loads into LDS move 4-byte words: a row of a or b of another length is read shifted (wrong results).
ROW_MULTIPLE = 4
TRANSPOSED = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}  # a, b; TT: no kernel
WRITES = {"overwrite": 0.0, "add": 1.0}  # write -> beta of the kernel


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def run(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
    *,
    layout: str,
    write: str = "overwrite",
) -> None:
    """``out[m, n] = a_scale_inv * b_scale_inv * (op(a) @ op(b))`` on torch's current stream, ``op`` a transposition
    where ``layout`` has a T, or with ``write="add"`` that product added to ``out``.

    Raises ValueError for a call outside the contract, RuntimeError on a GPU that is not gfx950; nothing is written
    then."""
    flags, beta = TRANSPOSED.get(layout), WRITES.get(write)
    if flags is None or beta is None:
        raise ValueError(
            f"layout must be one of {list(TRANSPOSED)} and write one of {list(WRITES)}, not {layout!r} and {write!r}"
        )
    if not _taken(a, a_scale_inv, b, b_scale_inv, out, *flags):
        _check(a, a_scale_inv, b, b_scale_inv, out, *flags)
        raise ValueError("a call outside the contract")  # not reached: _check names what is wrong
    gemm_fp8_tensorwise_flydsl_kernel(a, a_scale_inv, b, b_scale_inv, *flags, out.dtype, False, beta, out)


def _taken(a, sa, b, sb, out, trans_a, trans_b):
    """Whether the call is one the Cell runs: ``_check``'s conditions, with as few tensor queries as each takes (the
    host time of every call). False for a call that ``_check`` refuses; RuntimeError on a GPU that is not gfx950."""
    tensor = torch.Tensor
    if not (
        isinstance(a, tensor)
        and isinstance(b, tensor)
        and isinstance(out, tensor)
        and isinstance(sa, tensor)
        and isinstance(sb, tensor)
        and a.ndim == 2
        and b.ndim == 2
        and out.ndim == 2
        and a.dtype in DTYPES
        and b.dtype in DTYPES
        and out.dtype in OUT_DTYPES
        and sa.dtype == torch.float32
        and sb.dtype == torch.float32
        and sa.numel() == 1
        and sb.numel() == 1
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    ):
        return False
    gpu = a.get_device()
    if (
        gpu < 0
        or b.get_device() != gpu
        or out.get_device() != gpu
        or sa.get_device() != gpu
        or sb.get_device() != gpu
    ):
        return False
    (a0, a1), (b0, b1) = a.shape, b.shape
    k, m = (a0, a1) if trans_a else (a1, a0)
    n, b_k = (b0, b1) if trans_b else (b1, b0)
    if not (
        b_k == k
        and out.shape == (m, n)
        and 1 <= m <= MAX_MN
        and 1 <= n <= MAX_MN
        and K_MIN <= k <= MAX_K
        and not (a1 | b1) % ROW_MULTIPLE
    ):
        return False
    if not _is_gfx950(gpu):
        raise RuntimeError("gemm/gfx950/fp8_tensorwise_autotune_flydsl runs on gfx950 only")
    return True


def _check(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b):
    """Raise ValueError naming what puts a call outside the contract."""
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    device = a.device
    if device.type != "cuda" or b.device != device or out.device != device:
        raise ValueError(f"a, b and out must be on one GPU, not on {device}, {b.device} and {out.device}")
    if a.dtype not in DTYPES or b.dtype not in DTYPES:
        raise ValueError(f"a and b must be FP8 ({DTYPES}), not {a.dtype} and {b.dtype}")
    if out.dtype not in OUT_DTYPES:
        raise ValueError(f"out must be one of {OUT_DTYPES}, not {out.dtype}")
    k, m = a.shape if trans_a else a.shape[::-1]
    n, b_k = b.shape if trans_b else b.shape[::-1]
    if b_k != k or tuple(out.shape) != (m, n):
        raise ValueError(
            f"shapes must be op(a) [m, k], op(b) [k, n], out [m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)} with trans_a={trans_a}, trans_b={trans_b}"
        )
    if not (1 <= m <= MAX_MN and 1 <= n <= MAX_MN and K_MIN <= k <= MAX_K):
        raise ValueError(
            f"m and n must be in [1, {MAX_MN}] and k in [{K_MIN}, {MAX_K}]; got m={m}, n={n}, k={k}"
        )
    if (a.shape[1] | b.shape[1]) % ROW_MULTIPLE:
        raise ValueError(
            f"the rows of a and b must hold a multiple of {ROW_MULTIPLE} elements (k in NT; k and n in NN; m and n "
            f"in TN), the 4-byte words its loads into LDS move; got a {tuple(a.shape)}, b {tuple(b.shape)}"
        )
    for name, t in (("a_scale_inv", a_scale_inv), ("b_scale_inv", b_scale_inv)):
        if not isinstance(t, torch.Tensor) or t.numel() != 1 or t.dtype != torch.float32:
            raise ValueError(f"{name} must be a float32 torch tensor with one element")
        if t.device != device:
            raise ValueError(f"{name} must be on the same GPU as a (it is on {t.device})")
    if not _is_gfx950(device.index):
        raise RuntimeError("gemm/gfx950/fp8_tensorwise_autotune_flydsl runs on gfx950 only")
