###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MI355X V2 expert-major receive layout. One outstanding route per dispatcher."""

import weakref

import torch
import torch.distributed as dist

from primus_turbo.flydsl.deep_ep.intranode_v2_kernel import combine_v2_layout, dispatch_v2_layout
from primus_turbo.pytorch.core.symm_mem import SymmetricMemory
from primus_turbo.pytorch.deep_ep import Buffer, V2SdmaConfig


def _check(status):
    if status:
        raise RuntimeError(f"DeepEP V2 expert layout failed with status {status}")


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, layout, x, idx, probs):
        ctx.layout = layout
        return layout._dispatch(x, idx, probs)

    @staticmethod
    def backward(ctx, grad_x, grad_probs):
        layout = ctx.layout
        if layout.phase != "replayed":
            raise RuntimeError("V2 expects combine backward before dispatch backward")
        gx = grad_x.contiguous()
        gp = grad_probs.float().contiguous()
        dx = gx.new_empty(layout.dims)
        dp = gp.new_empty((layout.dims[0], 8))
        _check(
            layout.pipe.combine(layout.order(), gx.data_ptr(), dx.data_ptr(), gp.data_ptr(), dp.data_ptr())
        )
        layout.phase = "idle"
        return None, dx, None, dp


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, layout, y):
        ctx.layout, ctx.shape = layout, y.shape
        return layout._combine(y)

    @staticmethod
    def backward(ctx, grad_output):
        layout = ctx.layout
        if layout.phase != "backward":
            raise RuntimeError("V2 expects one backward per route")
        dy = grad_output.contiguous()
        gy = dy.new_empty(ctx.shape)
        _check(
            layout.pipe.replay(
                layout.order(), dy.data_ptr(), gy.data_ptr(), layout.lens.data_ptr(), layout.offs.data_ptr()
            )
        )
        layout.phase = "replayed"
        return None, gy


class _ExpertLayout:
    """The group agrees on capacity and row width. Each dispatch publishes its actual local length."""

    def __init__(self, group, experts, max_tokens):
        self.group = group
        self.experts = experts
        self.max_tokens = max_tokens
        self.pipe = None
        self.phase = "idle"

    def _native_module(self, x):
        from primus_turbo.pytorch.deep_ep.v2_sdma import _require_module

        native = _require_module()
        if not hasattr(native, "ExpertLayout") or not torch.cuda.get_device_properties(
            x.device
        ).gcnArchName.startswith("gfx950"):
            raise RuntimeError("V2 expert layout requires a gfx950 build with the SDMA queue backend")

        return native

    def _open(self, x):
        native = self._native_module(x)
        n, e, t, k = self.group.size(), self.experts, self.max_tokens, 8
        h = x.size(1)
        shape = (n, e, t, k)

        if h < 64 or h > 16384 or h % 64:
            raise ValueError("V2 expert layout requires a multiple of 64 hidden units up to 16384")
        row = h * 2
        size = Buffer.get_token_buffer_size_hint(t, row, n, k, backend="v2")
        self.buffer = Buffer(self.group, size, intranode_backend="v2", v2_sdma=V2SdmaConfig(1024, 512))
        self.rt = self.buffer.intranode_runtime
        if not self.rt.force_current_stream or self.rt.sdma.num_queues != n - 1:
            raise RuntimeError("V2 expert layout needs the current stream and one queue per peer")
        dl, dcap = dispatch_v2_layout(size, row, k, 8, 0)
        cl, ccap = combine_v2_layout(size, row, k, True)
        partial_bytes = n * t * (row + k * 4)
        if (
            min(dcap, ccap) < n * t
            or dl["stride"] != row + 128
            or dl["x"] + n * t * dl["stride"] > cl["x"]
            or cl["x"] + partial_bytes > size
        ):
            raise RuntimeError("V2 expert layout exceeds the symmetric heap")
        self.control = SymmetricMemory(
            self.group, native.expert_control_bytes(*shape), 0, uncached_buffer=True
        )
        self.scratch = torch.zeros(native.expert_local_bytes(*shape), dtype=torch.uint8, device=x.device)
        lib = self.rt.symm.lib
        partial = lib.hipMallocUncached(partial_bytes)
        weakref.finalize(self, lib.hipFree, partial).atexit = False
        self.lens = torch.empty(e // n, dtype=torch.int64, device=x.device)
        self.offs = torch.empty(e // n + 1, dtype=torch.int64, device=x.device)
        ptr = SymmetricMemory._c_void_p_to_int
        self.pipe = native.ExpertLayout(
            self.group.rank(),
            n,
            e,
            t,
            k,
            row,
            self.rt.symm.buffer_ptrs,
            dl["x"],
            cl["x"],
            self.control.buffer_ptrs,
            self.rt.sdma.device_queues,
            self.scratch.data_ptr(),
            ptr(partial),
        )
        self.stream = torch.cuda.current_stream()
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        torch.cuda.synchronize()

    def order(self):
        if torch.cuda.current_stream() != self.stream or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("V2 expert layout requires a single stream without graph capture")
        self.rt.sdma.order(self.stream)
        return self.stream.cuda_stream

    def dispatch(self, x, idx, probs):
        if self.phase != "idle":
            raise RuntimeError("Complete the previous V2 combine and backward before reusing this dispatcher")
        if x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 CUDA rows within deepep_v2_max_tokens")
        if (
            idx.device != x.device
            or probs.device != x.device
            or idx.shape != (x.size(0), 8)
            or probs.shape != idx.shape
            or idx.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("V2 expert layout requires eight local indices and weights per token")
        if x.device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("V2 expert layout requires the current device without graph capture")
        self.training = torch.is_grad_enabled() and (x.requires_grad or probs.requires_grad)
        if self.pipe is None:
            self._open(x)
        elif x.size(1) != self.dims[1]:
            raise ValueError("V2 hidden size changed")
        self.dims = x.shape
        run = _Dispatch.apply if self.training else _ExpertLayout._dispatch
        return run(self, x.contiguous(), idx.long().contiguous(), probs.float().contiguous())

    def _dispatch(self, x, idx, probs):
        counts = torch.empty_like(self.lens, device="cpu")
        stream = self.order()
        self.phase = "dispatch"
        rows = self.pipe.post(
            stream, x.data_ptr(), idx.data_ptr(), probs.data_ptr(), x.size(0), counts.data_ptr()
        )
        if rows == -8:
            # Every rank rejected this call before posting any rows.
            self.phase = "idle"
            raise ValueError(
                "V2 dispatch exceeds deepep_v2_max_tokens or contains invalid or repeated expert indices"
            )
        if rows < 0 or rows != int(counts.sum()):
            raise RuntimeError(f"Invalid V2 receive count or dispatch error: {rows}")
        out = x.new_empty((rows, x.size(1)))
        weights = probs.new_empty((rows,))
        _check(
            self.pipe.receive(
                stream, out.data_ptr(), weights.data_ptr(), self.lens.data_ptr(), self.offs.data_ptr()
            )
        )
        self.counts = counts
        self.expert_shape = out.shape
        self.phase = "combine"
        return out, weights

    def combine(self, y):
        if self.phase != "combine":
            raise RuntimeError("V2 requires a fresh dispatch before combine")
        if (
            y.shape != self.expert_shape
            or y.dtype != torch.bfloat16
            or y.device != self.lens.device
            or (torch.is_grad_enabled() and y.requires_grad) != self.training
        ):
            raise ValueError("V2 expert output must preserve shape, BF16 dtype, device and training mode")
        return _Combine.apply(self, y.contiguous()) if self.training else self._combine(y.contiguous())

    def _combine(self, y):
        out = y.new_empty(self.dims)
        _check(self.pipe.combine(self.order(), y.data_ptr(), out.data_ptr(), 0, 0))
        self.phase = "backward" if self.training else "idle"
        return out
