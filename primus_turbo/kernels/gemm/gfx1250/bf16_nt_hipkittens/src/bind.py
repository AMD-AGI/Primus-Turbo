###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: ``fn(a, b, out)``, the entry of the GEMM harness in its default form, for ``gemm_nt`` of
``gemm.cu``::

    int32_t gemm_nt(const void *a, const void *b, void *out, int64_t m, int64_t n, int64_t k,
                    int32_t precision, void *stream, char *error, int64_t error_size);

``a`` ``[m, k]``, ``b`` ``[n, k]`` and ``out`` ``[m, n]`` are dense row-major bf16 device buffers; ``precision`` is 0
(bf16); ``stream`` is the hipStream_t to enqueue on, on the calling thread's current device. It returns 0 after
enqueueing the work, or, with a message in ``error`` and nothing written, 1 for an invalid argument and 2 for a call
outside the contract (both become ``ValueError``, as a Python entry raises), any other value for a failure at run time
(``RuntimeError``).

The binding does what a C function cannot ask a framework: it checks that the operands are dense 2-D bf16 tensors on
one GPU with agreeing shapes (``ValueError``, nothing written), and passes their addresses and torch's current stream.
"""

import ctypes

import torch

KERNEL = "gemm/gfx1250/bf16_nt_hipkittens"
BF16 = 0
BAD_ARGUMENT, OUT_OF_CONTRACT = 1, 2
ERROR_SIZE = 512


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
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_int32, ctypes.c_void_p]
    function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
    label = f"{KERNEL} (NT)"
    call = _call(label, function)

    def fn(a, b, out):
        tensors = (a, b, out)
        if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
            raise ValueError(f"{label}: a, b and out are 2-D torch tensors")
        if not a.is_cuda or a.device != b.device or a.device != out.device:
            raise ValueError(f"{label}: a, b and out are on one GPU")
        if not all(t.dtype == torch.bfloat16 for t in tensors):
            raise ValueError(f"{label}: a, b and out are bf16")
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(f"{label}: a, b and out are contiguous")
        (m, k), n = a.shape, b.shape[0]
        if b.shape[1] != k:
            raise ValueError(f"{label}: the shapes of a {tuple(a.shape)} and b {tuple(b.shape)} do not agree")
        if out.shape != (m, n) or min(m, n, k) < 1:
            raise ValueError(f"{label}: out is [m, n] = [{m}, {n}], not {tuple(out.shape)}")
        call(a.device, a.data_ptr(), b.data_ptr(), out.data_ptr(), m, n, k, BF16)

    fn.__name__ = "gemm_nt"
    return fn
