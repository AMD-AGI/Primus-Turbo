###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: ``fn(a, b, out)``, the entry of the GEMM harness in its default form and layout TN, for
``gemm_tn`` of ``wgrad.cu``::

    int32_t gemm_tn(const void *a, const void *b, void *out, int64_t m, int64_t n, int64_t k,
                    int64_t lda, int64_t ldb, int64_t ldo, int32_t split, void *workspace, void *counters,
                    int32_t precision, void *stream, char *error, int64_t error_size);

``a`` ``[k, m]``, ``b`` ``[k, n]`` and ``out`` ``[m, n]`` are bf16 device buffers with rows ``lda`` / ``ldb`` / ``ldo``
elements apart; ``out = a^T @ b``. ``split`` K slices; above 1 the call needs ``workspace`` (fp32 partials) and
``counters`` (one zeroed uint64 per 256 x 256 output tile, left zero). ``precision`` is 0 (bf16); ``stream`` is the
hipStream_t to enqueue on, on the calling thread's current device. It returns 0 after enqueueing the work, or, with a
message in ``error`` and nothing written, 1 for an invalid argument and 2 for a call outside the contract (both become
``ValueError``, as a Python entry raises), any other value for a failure at run time (``RuntimeError``).

The binding checks that the operands are 2-D bf16 tensors on one GPU with agreeing shapes, unit column stride, rows a
multiple of 8 elements apart and 16-byte aligned starts (``ValueError``, nothing written); picks the K slices
(``split.default_split``, production's rule, on the GPU's compute units); and allocates the workspace and the zeroed
counters of the call from torch's caching allocator on the current stream, so that no state outlives a call. It passes
torch's current stream.
"""

import ctypes
import functools

import torch

from .split import default_split, workspace_values

KERNEL = "gemm/gfx950/bf16_tn_split_k_hipkittens"
BF16 = 0
BAD_ARGUMENT, OUT_OF_CONTRACT = 1, 2
ERROR_SIZE = 512


@functools.lru_cache(maxsize=None)
def _cus(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


_split = functools.lru_cache(maxsize=4096)(default_split)  # a pure function of the shape and the GPU


def _call(label, function):
    """``call(device, *arguments)``: the C function with these arguments, torch's current stream on the device and an
    error buffer, on the GPU of the operands."""
    current_device, raw_stream = torch.cuda.current_device, torch._C._cuda_getCurrentRawStream

    def call(device, *arguments):
        error = ctypes.create_string_buffer(ERROR_SIZE)
        index = device.index
        if current_device() == index:
            status = function(*arguments, raw_stream(index), error, ERROR_SIZE)
        else:  # the C function works on the calling thread's current device
            with torch.cuda.device(device):
                status = function(*arguments, raw_stream(index), error, ERROR_SIZE)
        if status:
            message = f"{label}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if status in (BAD_ARGUMENT, OUT_OF_CONTRACT) else RuntimeError(message)

    return call


def bind(function, name):
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 6 + [ctypes.c_int32]
    function.argtypes += [ctypes.c_void_p] * 2 + [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int64,
    ]
    label = f"{KERNEL} (TN)"
    call = _call(label, function)

    def fn(a, b, out):
        tensors = (a, b, out)
        if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
            raise ValueError(f"{label}: a, b and out are 2-D torch tensors")
        device = a.device
        if not a.is_cuda or device != b.device or device != out.device:
            raise ValueError(f"{label}: a, b and out are on one GPU")
        if not (a.dtype == b.dtype == out.dtype == torch.bfloat16):
            raise ValueError(f"{label}: a, b and out are bf16")
        (lda, a1), (ldb, b1), (ldo, o1) = a.stride(), b.stride(), out.stride()
        pa, pb, po = a.data_ptr(), b.data_ptr(), out.data_ptr()
        if a1 != 1 or b1 != 1 or o1 != 1 or (lda | ldb | ldo) % 8 or (pa | pb | po) % 16:
            raise ValueError(
                f"{label}: a, b and out have unit column stride, rows a multiple of 8 elements apart and "
                "16-byte aligned starts"
            )
        (k, m), (kb, n) = a.shape, b.shape
        if kb != k:
            raise ValueError(f"{label}: the shapes of a {tuple(a.shape)} and b {tuple(b.shape)} do not agree")
        if out.shape != (m, n) or min(m, n, k) < 1:
            raise ValueError(f"{label}: out is [m, n] = [{m}, {n}], not {tuple(out.shape)}")
        if m % 256 or n % 256 or k % 64:
            raise ValueError(f"{label}: m and n are multiples of 256, k of 64 (m={m}, n={n}, k={k})")
        split = _split(m, n, k, _cus(device.index))
        workspace = counters = None
        if split > 1:
            workspace = torch.empty(workspace_values(m, n, split), dtype=torch.float32, device=device)
            counters = torch.zeros((m // 256) * (n // 256), dtype=torch.int64, device=device)
        call(
            device,
            pa,
            pb,
            po,
            m,
            n,
            k,
            lda,
            ldb,
            ldo,
            split,
            None if workspace is None else workspace.data_ptr(),
            None if counters is None else counters.data_ptr(),
            BF16,
        )

    fn.__name__ = "gemm_tn"
    return fn
