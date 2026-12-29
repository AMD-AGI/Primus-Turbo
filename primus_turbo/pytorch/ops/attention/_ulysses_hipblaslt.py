###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hipBLASLt GEMM_A2A backend of the fused Ulysses projections (``backend=BackendType.HIPBLASLT``).

The four projections map onto hipBLASLt's experimental GEMM_A2A (revision 3,
``primus_turbo.pytorch._hipblaslt_a2a``, built only when ``PRIMUS_TURBO_HIPBLASLT_A2A_PREFIX`` is set
at build time):

=====================  ======================================  =====================================
call site              hipBLASLt                               output
=====================  ======================================  =====================================
forward QKV            GemmA2A (epilogue), TN                  q / k / v copied out of the receive
                                                               buffer
forward o_proj         A2AGemm (prologue), TN, residual as C   y; with ``save_o`` the kept staging
                       with beta 1, keep when ``save_o``       buffer is ``o_gathered``
backward o_proj        GemmA2A (epilogue), NN                  dO: a view of the receive buffer
                                                               (sbhd) or a copy (bshd)
backward QKV           A2AGemm (prologue), NN, keep when dW    dx; the kept staging buffer is the
                       is needed                               rank-major ``dqkv`` for dW
=====================  ======================================  =====================================

Token order. Each rank holds the r-th contiguous chunk of the sequence and flattens its tokens as
``m = t * b + i`` (sbhd) or ``m = i * s_local + t`` (bshd). A receive buffer or a B buffer is
``[rank, m, features]``: block j holds rank j's tokens in rank j's own order, so in sbhd it is the
full-sequence ``[seq, b, features]`` tensor and in bshd a transpose of it.

Ordering rules (header ``hipblaslt-experimental-gemm-a2a.h``; all launches of a group are issued
in the same order on every rank, on one stream at a time):

* The kernels complete in-kernel (``A2A_COMPLETION_IN_KERNEL_FULL``): a GemmA2A retires once this
  rank's receive buffer is full, an A2AGemm once every peer has read this rank's B. So no rank
  starts launch i + 1 before every rank has started launch i.
* Flag channels: the launch counter of the group modulo ``CHANNELS`` (2). Reusing a channel needs
  every rank's previous launch on it retired, which the rule above gives for launch i + 2.
* Receive buffers: two slots per call site, alternating, for the same reason; this also keeps a
  returned dO view valid until the next-but-one backward o_proj of the group.
* B: one buffer per call site. Before every A2AGemm a device-side epoch barrier (all ranks have
  written their B) runs on the stream; B may be overwritten once this rank's A2AGemm has retired,
  which stream order gives.
* Staging: a fresh tensor on every A2AGemm (128-byte aligned by the caching allocator).
"""

import importlib
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

__all__ = [
    "O_WGRAD_MODES",
    "load_extension",
    "qkv_forward",
    "qkv_backward",
    "o_forward",
    "o_backward",
]

CHANNELS = 2
RECV_SLOTS = 2
O_WGRAD_MODES = ("serial", "concurrent")
_ALIGN = 256

_EXT_NAME = "primus_turbo.pytorch._hipblaslt_a2a"
_ext = None


def load_extension():
    """Import ``_hipblaslt_a2a`` with ``RTLD_DEEPBIND`` (its hipblasLt* symbols bind to the renamed
    libhipblaslt-a2a.so, not to the hipBLASLt PyTorch loaded). Raises if it was not built."""
    global _ext
    if _ext is None:
        flags = sys.getdlopenflags()
        sys.setdlopenflags(flags | os.RTLD_DEEPBIND)
        try:
            _ext = importlib.import_module(_EXT_NAME)
        except ImportError as e:
            raise RuntimeError(
                "backend=BackendType.HIPBLASLT needs primus_turbo.pytorch._hipblaslt_a2a, which is built "
                "only when PRIMUS_TURBO_HIPBLASLT_A2A_PREFIX names a hipBLASLt install with GEMM_A2A "
                f"revision 3 at build time ({e})"
            ) from e
        finally:
            sys.setdlopenflags(flags)
    return _ext


def _align(value: int) -> int:
    return (value + _ALIGN - 1) // _ALIGN * _ALIGN


class _Context:
    """One rank's state for one process group: the hipBLASLt communicator (copy-engine queues, flag
    regions, barrier slots, a handle per stream), receive / B buffers and the prepared GEMMs."""

    def __init__(self, group: dist.ProcessGroup):
        ext = load_extension()
        self.group = group
        self.rank = group.rank()
        self.world = group.size()
        if not 2 <= self.world <= ext.MAX_WORLD:
            raise ValueError(f"backend HIPBLASLT supports 2 to {ext.MAX_WORLD} ranks, got {self.world}")
        self.device = torch.cuda.current_device()
        buses: List[Optional[str]] = [None] * self.world
        dist.all_gather_object(buses, ext.pci_bus_id(self.device), group=group)
        devices = [ext.device_by_pci_bus_id(bus) for bus in buses]
        # peers write these while the owner polls: uncached, zero-filled before any rank uses them
        self._flags = SymmetricMemory(
            group, ext.flag_bytes(CHANNELS), signal_pad_size=0, uncached_buffer=True
        )
        self._barrier = SymmetricMemory(
            group, ext.BARRIER_SLOT_BYTES, signal_pad_size=0, uncached_buffer=True
        )
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[self.device])
        self.comm = ext.Comm(
            self.rank, self.world, devices, CHANNELS, self._flags.buffer_ptrs, self._barrier.buffer_ptrs
        )
        self._launches = 0
        self._epoch = 0
        self._recv: Dict[tuple, list] = {}
        self._b: Dict[tuple, SymmetricMemory] = {}
        self._gemms: Dict[tuple, object] = {}
        self._side_stream: Optional[torch.cuda.Stream] = None

    # Buffers are created on first use with SymmetricMemory, whose setup runs blocking collectives on
    # the group. The forward ops reserve the buffers of the matching backward ops (reserve_recv /
    # reserve_b), so those collectives never run on the autograd thread, where another thread's
    # collectives on the same group could interleave with them in a different order on each rank.
    # Buffers are keyed by (call site, size) and kept for the life of the process, like the prepared
    # GEMMs and the contexts themselves: a model calls each site with one or a few shapes.

    def reserve_recv(self, site: str, numel: int) -> list:
        nbytes = _align(numel * 2)
        entry = self._recv.get((site, nbytes))
        if entry is None:
            entry = [SymmetricMemory(self.group, RECV_SLOTS * nbytes, signal_pad_size=0), 0]
            self._recv[(site, nbytes)] = entry
        return entry

    def reserve_b(self, site: str, numel: int) -> SymmetricMemory:
        nbytes = _align(numel * 2)
        mem = self._b.get((site, nbytes))
        if mem is None:
            mem = SymmetricMemory(self.group, nbytes, signal_pad_size=0)
            self._b[(site, nbytes)] = mem
        return mem

    def recv_slot(self, site: str, numel: int) -> Tuple[List[int], torch.Tensor]:
        """This call's receive slot of ``site``: (every rank's address of it, local bf16 view)."""
        entry = self.reserve_recv(site, numel)
        nbytes = _align(numel * 2)
        mem, count = entry
        entry[1] = count + 1
        offset = (count % RECV_SLOTS) * nbytes
        ptrs = [p + offset for p in mem.buffer_ptrs]
        return ptrs, mem.get_buffer(self.rank, (numel,), torch.bfloat16, storage_offset=offset // 2)

    def b_buffer(self, site: str, numel: int) -> Tuple[List[int], torch.Tensor]:
        """The B buffer of ``site``: (every rank's address of it, local bf16 view)."""
        mem = self.reserve_b(site, numel)
        return list(mem.buffer_ptrs), mem.get_buffer(self.rank, (numel,), torch.bfloat16)

    def gemm(self, site, stream, prologue, trans_a, m, n, k, keep, peers, staging):
        key = (site, stream, prologue, trans_a, m, n, k, keep)
        g = self._gemms.get(key)
        if g is None:
            ext = load_extension()
            g = ext.FusedGemm(self.comm, stream, prologue, trans_a, m, n, k, keep, peers, staging)
            self._gemms[key] = g
        return g

    def barrier(self, stream: int) -> None:
        self._epoch += 1
        self.comm.barrier(self._epoch, stream)

    def launch(self, gemm, a, b_ptr, c, d, beta, peers, staging, stream) -> None:
        ws_bytes = gemm.workspace_bytes
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=d.device) if ws_bytes else None
        channel = self._launches % CHANNELS
        self._launches += 1
        gemm.launch(
            channel,
            a.data_ptr(),
            b_ptr,
            0 if c is None else c.data_ptr(),
            d.data_ptr(),
            beta,
            peers,
            0 if staging is None else staging.data_ptr(),
            0 if ws is None else ws.data_ptr(),
            ws_bytes,
            stream,
        )

    def side_stream(self) -> torch.cuda.Stream:
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(device=self.device)
        return self._side_stream


_CONTEXTS: Dict[tuple, _Context] = {}


def _context(group: dist.ProcessGroup) -> _Context:
    key = (group, torch.cuda.current_device())
    ctx = _CONTEXTS.get(key)
    if ctx is None:
        ctx = _Context(group)
        _CONTEXTS[key] = ctx
    return ctx


def _prepare(*tensors) -> int:
    """Checks every call makes; returns the current stream's handle."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("backend HIPBLASLT cannot be captured in a CUDA graph")
    for t in tensors:
        if t is not None and t.dtype != torch.bfloat16:
            raise ValueError(f"backend HIPBLASLT supports torch.bfloat16 only, got {t.dtype}")
    return torch.cuda.current_stream().cuda_stream


def _blocks(buf, n, s_local, b, rest, qkv_format):
    """A ``[n, M, *rest]`` receive / B buffer in full-sequence order: ``[n, s_local, b, *rest]``
    (sbhd) or ``[b, n, s_local, *rest]`` (bshd, a transposed view)."""
    if qkv_format == "sbhd":
        return buf.view(n, s_local, b, *rest)
    return buf.view(n, b, s_local, *rest).transpose(0, 1)


def _split_seq(t, n, s_local, qkv_format):
    """A full-sequence ``[seq, b, ...]`` / ``[b, seq, ...]`` tensor as ``[n, s_local, b, ...]`` /
    ``[b, n, s_local, ...]``."""
    if qkv_format == "sbhd":
        return t.view(n, s_local, *t.shape[1:])
    return t.view(t.shape[0], n, s_local, *t.shape[2:])


def qkv_forward(x2d, w, block, d, group, qkv_format, s_local, b, backward):
    """GemmA2A: ``x2d @ w^T`` ([M, Kq], w in rank-major row order) with column block j sent to rank
    j; returns q, k, v over the full sequence, ``[seq, b, h/n, d]`` / ``[b, seq, h/n, d]``.
    ``backward``: a qkv_backward will follow; reserve its B buffer now."""
    stream = _prepare(x2d, w)
    ctx = _context(group)
    n = ctx.world
    M, hidden = x2d.shape
    Kq = w.shape[0]
    G, nq, nk, nv = block
    F = nq + nk + nv
    peers, recv = ctx.recv_slot("qkv_fwd", M * Kq)
    if backward:
        ctx.reserve_b("qkv_bwd", M * Kq)
    gemm = ctx.gemm("qkv_fwd", stream, False, True, Kq, M, hidden, False, peers, 0)
    scratch = torch.empty(M, Kq, dtype=x2d.dtype, device=x2d.device)
    ctx.launch(gemm, w, x2d.data_ptr(), None, scratch, 0.0, peers, None, stream)

    src = _blocks(recv.view(n, M, G, F, d), n, s_local, b, (G, F, d), qkv_format)
    shape = (s_local * n, b) if qkv_format == "sbhd" else (b, s_local * n)
    out = []
    for lo, cnt in ((0, nq), (nq, nk), (nq + nk, nv)):
        t = torch.empty(*shape, G * cnt, d, dtype=x2d.dtype, device=x2d.device)
        _split_seq(t.view(*shape, G, cnt, d), n, s_local, qkv_format).copy_(src[..., lo : lo + cnt, :])
        out.append(t)
    return tuple(out)


def qkv_backward(dq, dk, dv, w, block, d, group, qkv_format, s_local, b, need_dw):
    """A2AGemm: the local heads' grads over the full sequence go to the sequence owners;
    ``dx = dqkv @ w`` ([M, hidden]). Returns ``(dx, dqkv)``, ``dqkv`` the gathered rank-major
    ``[M, Kq]`` (kept staging) when ``need_dw``, else None."""
    stream = _prepare(dq, dk, dv, w)
    ctx = _context(group)
    n = ctx.world
    M = s_local * b
    Kq, hidden = w.shape
    G, nq, nk, nv = block
    F = nq + nk + nv
    peers, buf = ctx.b_buffer("qkv_bwd", M * Kq)
    dst = _blocks(buf.view(n, M, G, F, d), n, s_local, b, (G, F, d), qkv_format)
    for t, lo, cnt in ((dq, 0, nq), (dk, nq, nk), (dv, nq + nk, nv)):
        src = _split_seq(t.reshape(*t.shape[:2], G, cnt, d), n, s_local, qkv_format)
        dst[..., lo : lo + cnt, :].copy_(src)
    staging = torch.empty(M, Kq, dtype=dq.dtype, device=dq.device)
    dx = torch.empty(M, hidden, dtype=dq.dtype, device=dq.device)
    gemm = ctx.gemm("qkv_bwd", stream, True, False, hidden, M, Kq, need_dw, peers, staging.data_ptr())
    ctx.barrier(stream)
    ctx.launch(gemm, w, peers[ctx.rank], None, dx, 0.0, peers, staging, stream)
    return dx, (staging if need_dw else None)


def o_forward(o, w_o, residual2d, group, qkv_format, save_o, need_do):
    """A2AGemm: ``y = o_gathered @ w_o^T (+ residual)``, ``[M, hidden]``; returns
    ``(y, o_gathered)``, ``o_gathered`` the kept staging ``[M, K]`` when ``save_o``, else None.
    ``need_do``: an o_backward computing dO will follow; reserve its receive slots now."""
    stream = _prepare(o, w_o, residual2d)
    ctx = _context(group)
    n = ctx.world
    if qkv_format == "sbhd":
        seq, b, heads, d = o.shape
    else:
        b, seq, heads, d = o.shape
    s_local, Kr = seq // n, heads * d
    M = s_local * b
    hidden, K = w_o.shape
    peers, buf = ctx.b_buffer("o_fwd", n * M * Kr)
    if need_do:
        ctx.reserve_recv("o_bwd", M * K)
    dst = _blocks(buf.view(n, M, Kr), n, s_local, b, (Kr,), qkv_format)
    dst.copy_(_split_seq(o.reshape(*o.shape[:2], Kr), n, s_local, qkv_format))
    staging = torch.empty(M, K, dtype=o.dtype, device=o.device)
    y = torch.empty(M, hidden, dtype=o.dtype, device=o.device)
    gemm = ctx.gemm("o_fwd", stream, True, True, hidden, M, K, save_o, peers, staging.data_ptr())
    ctx.barrier(stream)
    beta = 0.0 if residual2d is None else 1.0
    ctx.launch(gemm, w_o, peers[ctx.rank], residual2d, y, beta, peers, staging, stream)
    return y, (staging if save_o else None)


def _o_dgrad(ctx, dy2d, w_o, heads, d, s_local, b, qkv_format, stream):
    n = ctx.world
    M, hidden = dy2d.shape
    K = w_o.shape[1]
    peers, recv = ctx.recv_slot("o_bwd", M * K)
    gemm = ctx.gemm("o_bwd", stream, False, False, K, M, hidden, False, peers, 0)
    scratch = torch.empty(M, K, dtype=dy2d.dtype, device=dy2d.device)
    ctx.launch(gemm, w_o, dy2d.data_ptr(), None, scratch, 0.0, peers, None, stream)
    seq = s_local * n
    if qkv_format == "sbhd":
        # consumed right away by the attention backward; the slot is not reused before the
        # next-but-one backward o_proj of the group
        return recv.view(seq, b, heads, d)
    do = torch.empty(b, seq, heads, d, dtype=dy2d.dtype, device=dy2d.device)
    _split_seq(do, n, s_local, qkv_format).copy_(
        _blocks(recv.view(n, M, heads, d), n, s_local, b, (heads, d), qkv_format)
    )
    return do


def o_backward(dy2d, w_o, o_gathered, group, heads, d, s_local, b, qkv_format, need_do, need_dw, o_wgrad):
    """GemmA2A ``dO = dY @ w_o`` back to the local heads over the full sequence, and
    ``dW_o = dY^T @ o_gathered``: after it (``serial``) or on a side stream while it runs
    (``concurrent``). Returns ``(dO, dW_o)``."""
    if o_wgrad not in O_WGRAD_MODES:
        raise ValueError(f"o_wgrad must be one of {O_WGRAD_MODES}, got {o_wgrad!r}")
    stream = _prepare(dy2d, w_o, o_gathered)
    ctx = _context(group)
    do = dw = None
    if need_do and need_dw and o_wgrad == "concurrent":
        cur = torch.cuda.current_stream()
        side = ctx.side_stream()
        side.wait_stream(cur)
        dw = torch.empty_like(w_o)
        with torch.cuda.stream(side):
            torch.mm(dy2d.t(), o_gathered, out=dw)
        for t in (dy2d, o_gathered, dw):
            t.record_stream(side)
        do = _o_dgrad(ctx, dy2d, w_o, heads, d, s_local, b, qkv_format, stream)
        cur.wait_stream(side)
    else:
        if need_do:
            do = _o_dgrad(ctx, dy2d, w_o, heads, d, s_local, b, qkv_format, stream)
        if need_dw:
            dw = dy2d.t() @ o_gathered
    return do, dw
