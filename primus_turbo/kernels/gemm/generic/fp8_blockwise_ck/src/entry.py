###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Composable Kernel's FP8 GEMM with blockwise scales, with the calling convention of
dispatch/gemm/contracts/gemm_fp8_blockwise.py. The kernels are CK's: this calls the launcher the package builds at install with CK, which
the PyTorch extension registers, and copies its result into ``out``."""

import functools

import torch

_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}
_FP8 = {torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz}
# The tile configuration of the component gemm/_common/ck (ck_gemm_kernel_instance_factory.cu) per architecture: one
# for every shape.
_TILE = {"gfx942": "128x128x128_32x32x32_2x2x1", "gfx950": "128x128x128_16x16x128_1x4x1"}


def _mnk(a, b, layout):
    trans_a, trans_b = _TRANS[layout]
    m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    n, b_k = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
    if b_k != k:
        raise ValueError(f"the operands do not agree on k: a {tuple(a.shape)}, b {tuple(b.shape)} ({layout})")
    if min(m, n, k) < 1:
        raise ValueError(f"m, n and k are at least 1, not {m}, {n} and {k}")
    return m, n, k


def _common(a, b, out, scales, layout, outs):
    if layout not in _TRANS:
        raise ValueError(f"layout {layout!r} is not one of {list(_TRANS)}")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError(f"a, b and out are 2-D, not {a.ndim}-D, {b.ndim}-D and {out.ndim}-D")
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are FP8, not {a.dtype} and {b.dtype}")
    if out.dtype not in outs:
        raise ValueError(f"out is one of {sorted(map(str, outs))}, not {out.dtype}")
    tensors = (a, b, out, *scales)
    if not a.is_cuda or any(t.device != a.device for t in tensors):
        raise ValueError("a, b, their scales and out are on one GPU")
    if not all(t.is_contiguous() for t in (a, b, out)):
        raise ValueError("a, b and out are contiguous")
    return _mnk(a, b, layout)


@functools.lru_cache(maxsize=None)
def _arch(index):
    return torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]


def _scale_shapes(m, n, k, layout):
    """The shapes of a_scale_inv and b_scale_inv, as dispatch/gemm/contracts/gemm_fp8_blockwise.py has them."""
    kb, nb = -(-k // 128), -(-n // 128)
    return {"NT": ((m, kb), (nb, kb)), "NN": ((m, kb), (kb, nb)), "TN": ((kb, m), (kb, n))}[layout]


def run(a, a_scale_inv, b, b_scale_inv, out, *, layout, trans_c=False):
    """``out`` = the product of the scaled ``op(a)`` and ``op(b)``, transposed for ``trans_c``."""
    m, n, k = _common(a, b, out, (a_scale_inv, b_scale_inv), layout, {torch.bfloat16, torch.float16})
    if a.dtype != b.dtype:
        raise ValueError(
            f"a and b are of one FP8 format, not {a.dtype} and {b.dtype}: CK computes one of each wrong"
        )
    scales = (("a_scale_inv", a_scale_inv), ("b_scale_inv", b_scale_inv))
    for (name, scale), want in zip(scales, _scale_shapes(m, n, k, layout)):
        if scale.dtype != torch.float32 or tuple(scale.shape) != want:
            raise ValueError(
                f"{name} is a float32 tensor of block scales {list(want)}, not {scale.dtype} {tuple(scale.shape)}"
            )
    want = (n, m) if trans_c else (m, n)
    if tuple(out.shape) != want:
        raise ValueError(f"out is {list(want)}, not {list(out.shape)}")
    trans_a, trans_b = _TRANS[layout]
    lhs, rhs, lhs_scale, rhs_scale, trans_lhs, trans_rhs = a, b, a_scale_inv, b_scale_inv, trans_a, trans_b
    # (a.T b).T = b.T a, with a scale per block of k on both sides; NT and NN would pair the 128 x 128 blocks of b with
    # the rows of out, so their product is transposed instead
    exchanged = trans_c and layout == "TN"
    if exchanged:
        lhs, rhs, lhs_scale, rhs_scale = b, a, b_scale_inv, a_scale_inv
    transposed = trans_c and not exchanged
    product = torch.ops.primus_turbo_cpp_extension.ck_gemm_fp8(
        lhs,
        rhs,
        lhs_scale,
        rhs_scale,
        trans_lhs,
        trans_rhs,
        out.dtype,
        "BLOCKWISE",
        _TILE[_arch(a.device.index)],
        out=None if transposed else out,
    )
    if transposed:
        out.copy_(product.T)
