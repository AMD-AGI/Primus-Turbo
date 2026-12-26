###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: ``fn(a, a_scale, b, b_scale, out)``, the entry of the MXFP8 GEMM harness for row-major
operands and an ``out`` that is overwritten, for ``gemm_nt`` of ``gemm.cu``::

    int32_t gemm_nt(const void *a, const void *b, void *out, const void *a_scale, const void *b_scale,
                    int64_t m, int64_t n, int64_t k, int32_t a_format, int32_t b_format,
                    int32_t out_precision, void *workspace, int64_t workspace_bytes, void *stream,
                    char *error, int64_t error_size);

``a`` ``[m, k]`` and ``b`` ``[n, k]`` are dense row-major FP8 device buffers, ``a_scale`` ``[m, k / 32]`` and
``b_scale`` ``[n, k / 32]`` dense row-major E8M0 device buffers, ``out`` a preallocated ``[m, n]``. ``a_format`` and
``b_format`` are 0 (E4M3) or 1 (E5M2), ``out_precision`` 0 (bf16) or 1 (fp16). ``workspace`` holds the preshuffled
scales, ``4 * (m + n) * k / 32`` bytes. The work is enqueued on ``stream``, on the calling thread's current device, and
not synchronized. It returns 0, or, with a message in ``error`` and nothing written, 1 for an invalid argument and 2
for a call outside the contract (both become ``ValueError``, as a Python entry raises), any other value for a failure
at run time (``RuntimeError``).

The binding checks the tensors (``ValueError``, nothing written) and passes their addresses, a workspace allocated for
the call by torch on its current stream, and that stream; so a call captured into a CUDA graph keeps its own.
"""

import ctypes

import torch

KERNEL = "gemm/gfx950/mxfp8_nt_4wave_hip"
BLOCK = 32  # elements along k that share one scale
FORMATS = {torch.float8_e4m3fn: 0, torch.float8_e5m2: 1}
OUT = {torch.bfloat16: 0, torch.float16: 1}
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
    function.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3 + [ctypes.c_int32] * 3
    function.argtypes += [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]
    label, e8m0 = f"{KERNEL} (NT)", torch.float8_e8m0fnu
    call = _call(label, function)

    def fn(a, a_scale, b, b_scale, out):
        tensors = (a, b, out, a_scale, b_scale)
        if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
            raise ValueError(f"{label}: a, b, out and the two scales are 2-D torch tensors")
        if not a.is_cuda or any(t.device != a.device for t in tensors):
            raise ValueError(f"{label}: the operands, the scales and out are on one GPU")
        if a.dtype not in FORMATS or b.dtype not in FORMATS or out.dtype not in OUT:
            raise ValueError(f"{label}: a and b are float8_e4m3fn or float8_e5m2, out bfloat16 or float16")
        if a_scale.dtype != e8m0 or b_scale.dtype != e8m0:
            raise ValueError(f"{label}: a_scale and b_scale are float8_e8m0fnu")
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(f"{label}: a, b, out and the two scales are contiguous")
        (m, k), n = a.shape, b.shape[0]
        if b.shape[1] != k:
            raise ValueError(f"{label}: the shapes of a {tuple(a.shape)} and b {tuple(b.shape)} do not agree")
        if out.shape != (m, n) or min(m, n, k) < 1:
            raise ValueError(f"{label}: out is [m, n] = [{m}, {n}], not {tuple(out.shape)}")
        if k % BLOCK or a_scale.shape != (m, k // BLOCK) or b_scale.shape != (n, k // BLOCK):
            raise ValueError(
                f"{label}: k is a multiple of {BLOCK}, a_scale is [m, k / {BLOCK}] and b_scale [n, k / {BLOCK}]"
            )
        scales = a_scale.data_ptr(), b_scale.data_ptr()
        formats = FORMATS[a.dtype], FORMATS[b.dtype]
        workspace = torch.empty(4 * (m + n) * (k // BLOCK), dtype=torch.uint8, device=a.device)
        call(
            a.device,
            *(a.data_ptr(), b.data_ptr(), out.data_ptr(), *scales, m, n, k, *formats, OUT[out.dtype]),
            *(workspace.data_ptr(), workspace.numel()),
        )

    fn.__name__ = "gemm_mxfp8_nt"
    return fn
