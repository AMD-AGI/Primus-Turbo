###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the FP8 GEMM harnesses share: the FP8 formats of the operands and quantization against a given scale. Not a
harness itself: the contracts are ``gemm_fp8_tensorwise.py``, ``gemm_fp8_rowwise.py`` and ``gemm_fp8_blockwise.py``.

The precision names the formats of ``a`` and ``b``: ``fp8_e4m3``, ``fp8_e5m2``, ``fp8_e5m2xe4m3`` for an E5M2 ``a``
with an E4M3 ``b``, which the hybrid format gives the backward, and ``fp8_e4m3xe5m2``. The reference is computed in fp64
from the FP8 operands and their scales, so the quantization error is not in it and the bounds are those of the output,
with an absolute bound that grows with the square root of k above k = 262144 (``_dense.for_k``).
"""


def formats(precision, precisions):
    """``(format of a, format of b)`` of ``<prefix>_<a>`` or ``<prefix>_<a>x<b>``."""
    if precision not in precisions:
        raise ValueError(f"precision must be one of {list(precisions)}, not {precision!r}")
    names = precision.split("_")[-1].split("x")
    return names[0], names[-1]


def seeded(shape, seed, device=None):
    """A generator on the device, seeded from the shape and ``seed``."""
    import torch

    device = torch.device("cuda" if device is None else device)
    g = torch.Generator(device=device)
    g.manual_seed(seed * 1000003 + shape["m"] * 10007 + shape["n"] * 101 + shape["k"])
    return g, device


def dtype(fmt, device):
    """An FP8 format as the matrix instructions of the GPU read it: ``fnuz`` on gfx942, OCP from gfx950 on."""
    import torch

    fnuz = torch.cuda.get_device_capability(device) == (9, 4)
    if fmt == "e4m3":
        return torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn
    return torch.float8_e5m2fnuz if fnuz else torch.float8_e5m2


def scale_of(amax, fmt="e4m3"):
    """The float32 factor that maps the range of the format onto magnitudes up to ``amax``."""
    import torch

    return (amax.clamp_min(1e-12) / torch.finfo(dtype(fmt, amax.device)).max).to(torch.float32)


def to_fp8(x, scale_inv, fmt="e4m3"):
    """``x / scale_inv`` rounded to the format; ``scale_inv`` broadcasts against ``x``."""
    return (x / scale_inv).to(dtype(fmt, x.device))
