###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: ``fn(a, a_scale_inv, b, b_scale_inv, out)``, the entry of the tensorwise FP8 GEMM harness in
its default form, for the C function of the entry ``name`` (``nt``, ``nn`` or ``tn``) of ``gemm.cpp``::

    int32_t f(const void *a, const void *b, void *out, const void *a_scale_inv, const void *b_scale_inv,
              int64_t m, int64_t n, int64_t k, void *stream, char *error, int64_t error_size);

``a`` and ``b`` are dense row-major FP8 E4M3 device buffers with the dimensions of the layout, ``a_scale_inv`` and
``b_scale_inv`` one fp32 each on the device, ``out`` a preallocated bf16 ``[m, n]``; ``stream`` is the hipStream_t to
enqueue on, on the calling thread's current device. It returns 0 after enqueueing the work, or, with a message in
``error`` and nothing written, 1 for an invalid argument and 2 for a call outside the contract (both become
``ValueError``, as a Python entry raises), any other value for a failure at run time (``RuntimeError``).

The binding checks the tensors (``ValueError``, nothing written) and passes their addresses and torch's current stream.
"""

import ctypes

import torch

KERNEL = "gemm/gfx950/fp8_tensorwise_hipblaslt"
DIMS = {"nt": (("m", "k"), ("n", "k")), "nn": (("m", "k"), ("k", "n")), "tn": (("k", "m"), ("k", "n"))}
PER_ROW = False  # the scales have m and n elements, else one each
BAD_ARGUMENT, OUT_OF_CONTRACT = 1, 2
ERROR_SIZE = 512


def _dims(label, fields_a, fields_b):
    """``dims(a, b, out) -> (m, n, k)``; ValueError when the shapes do not agree. What does not change from call to call
    is worked out here, once: a small GEMM takes 10 us."""
    a_m, a_k = fields_a.index("m"), fields_a.index("k")
    b_n, b_k = fields_b.index("n"), fields_b.index("k")

    def dims(a, b, out):
        of_a, of_b = a.shape, b.shape
        m, n, k = of_a[a_m], of_b[b_n], of_a[a_k]
        if of_b[b_k] != k:
            raise ValueError(f"{label}: the shapes of a {tuple(of_a)} and b {tuple(of_b)} do not agree")
        if out.shape != (m, n) or min(m, n, k) < 1:
            raise ValueError(f"{label}: out is [m, n] = [{m}, {n}], not {tuple(out.shape)}")
        return m, n, k

    return dims


def _call(label, function):
    """``call(device, *arguments)``: the C function with these arguments, torch's current stream on the device and an
    error buffer, on the GPU of the operands."""
    current_device, current_stream = torch.cuda.current_device, torch.cuda.current_stream

    def call(device, *arguments):
        error = ctypes.create_string_buffer(ERROR_SIZE)
        if current_device() == device.index:
            status = function(*arguments, current_stream(device).cuda_stream, error, ERROR_SIZE)
        else:  # the C function works on the calling thread's current device
            with torch.cuda.device(device):
                status = function(*arguments, current_stream(device).cuda_stream, error, ERROR_SIZE)
        if status:
            message = f"{label}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if status in (BAD_ARGUMENT, OUT_OF_CONTRACT) else RuntimeError(message)

    return call


def bind(function, name):
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
    function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
    label, fp8 = f"{KERNEL} ({name.upper()})", torch.float8_e4m3fn
    dims_of, call = _dims(label, *DIMS[name]), _call(label, function)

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
        of_a, of_b = (m, n) if PER_ROW else (1, 1)
        if a_scale_inv.numel() != of_a or b_scale_inv.numel() != of_b:
            raise ValueError(f"{label}: a_scale_inv and b_scale_inv have {of_a} and {of_b} elements")
        scales = a_scale_inv.data_ptr(), b_scale_inv.data_ptr()
        call(device, a.data_ptr(), b.data_ptr(), out.data_ptr(), *scales, m, n, k)

    fn.__name__ = f"gemm_fp8_{name}"
    return fn
