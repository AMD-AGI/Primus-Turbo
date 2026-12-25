###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the FP8 GEMM harnesses share: the FP8 formats of the operands, quantization against a given scale, and the
binding of a native entry. Not a harness itself: the contracts are ``gemm_fp8_tensorwise.py``, ``gemm_fp8_rowwise.py``
and ``gemm_fp8_blockwise.py``.

The precision names the formats of ``a`` and ``b``: ``fp8_e4m3``, ``fp8_e5m2``, ``fp8_e5m2xe4m3`` for an E5M2 ``a``
with an E4M3 ``b``, which the hybrid format gives the backward, and ``fp8_e4m3xe5m2``. The reference is computed in fp64
from the FP8 operands and their scales, so the quantization error is not in it and the bounds are those of the output.
"""

from primus_turbo.kernels.gemm._harness import _dense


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


# The C signature of a native entry (``abi: c``) with a scale per tensor or per row, one function per layout: ``a`` and
# ``b`` are dense row-major FP8 E4M3 device buffers, ``a_scale_inv`` and ``b_scale_inv`` fp32 device buffers, ``out`` a
# preallocated bfloat16 ``[m, n]``. The work is enqueued on ``stream`` and not synchronized. Returns 0, 1 (an argument is
# wrong) or 2 (outside the contract), nothing written in either case, or another value for a failure at run time;
# ``error`` gets a message.
NATIVE_SIGNATURE = (
    "int32_t f(const void *a, const void *b, void *out, const void *a_scale_inv, "
    "const void *b_scale_inv, int64_t m, int64_t n, int64_t k, void *stream, char *error, "
    "int64_t error_size)"
)


def bind_native(function, cell, name, layouts, per_row):
    """``fn(a, a_scale_inv, b, b_scale_inv, out)`` for the C function of a Cell's native entry. The binding takes the
    layout from the entry name, checks the tensors (``ValueError``, nothing written) and passes their addresses and
    torch's current stream (``_dense.native_call``). ``per_row``: the scales have ``m`` and ``n`` elements, else one."""
    import ctypes

    import torch

    layout = _dense.native_layout(cell, name, layouts)
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
    function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
    label, fp8 = f"{cell.kernel_id} ({layout})", torch.float8_e4m3fn
    dims_of = _dense.native_dims(label, layouts[layout]["a"], layouts[layout]["b"])
    call = _dense.native_call(label, function)

    def fn(a, a_scale_inv, b, b_scale_inv, out):
        tensors, factors = (a, b, out), (a_scale_inv, b_scale_inv)
        if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
            raise ValueError(f"{label}: a, b and out are 2-D torch tensors")
        if not all(isinstance(s, torch.Tensor) and s.dtype == torch.float32 for s in factors):
            raise ValueError(f"{label}: a_scale_inv and b_scale_inv are float32 tensors")
        device = a.device
        if not a.is_cuda or any(t.device != device for t in (b, out, a_scale_inv, b_scale_inv)):
            raise ValueError(f"{label}: the operands, the scales and out are on one GPU")
        if a.dtype != fp8 or b.dtype != fp8 or out.dtype != torch.bfloat16:
            raise ValueError(f"{label}: a and b are float8_e4m3fn and out is bfloat16")
        if not all(t.is_contiguous() for t in (a, b, out, a_scale_inv, b_scale_inv)):
            raise ValueError(f"{label}: a, b, out and the scales are contiguous")
        m, n, k = dims_of(a, b, out)
        of_a, of_b = (m, n) if per_row else (1, 1)
        if a_scale_inv.numel() != of_a or b_scale_inv.numel() != of_b:
            raise ValueError(f"{label}: a_scale_inv and b_scale_inv have {of_a} and {of_b} elements")
        scales = a_scale_inv.data_ptr(), b_scale_inv.data_ptr()
        call(device, a.data_ptr(), b.data_ptr(), out.data_ptr(), *scales, m, n, k)

    fn.__name__ = f"gemm_fp8_{layout.lower()}"
    return fn
