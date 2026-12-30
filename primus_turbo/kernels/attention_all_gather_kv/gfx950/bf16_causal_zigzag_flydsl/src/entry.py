###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""All-gather-KV context-parallel causal attention (the Llama 3 scheme), fused: main's two persistent
FlyDSL kernels, each with the K / V exchange inside it.

The sequence of ``s`` tokens is cut into ``2n`` chunks of ``c`` tokens and rank ``r`` of the ``n`` ranks
of the group holds chunk ``r`` then chunk ``2n-1-r`` (the zigzag order of Megatron's
``get_batch_on_this_cp_rank``) with every head. Only K and V cross ranks: the forward pushes this
rank's K / V halves over XGMI into the peers' symmetric buffers and attends while they arrive; the
backward stores the remote-key gradients into their owners' buffers and sums what it received.

Entries (every rank of the group calls each one, in the same order):

    create_context(group, nbytes) -> AgkvContext      collective: the symmetric buffers and flags
    context_bytes(ranks, chunk, batch, heads_k, head_dim) -> int   what a call of that shape needs
    forward(q, k, v, *, ctx, save=True) -> (out, lse, saved_k, saved_v)
    backward(dout, q, saved_k, saved_v, out, lse, *, ctx) -> (dq, dk, dv)
    AgkvContext.destroy()                             collective: releases the buffers

q / out ``[2c, B, Hq, D]``, k / v / dk / dv ``[2c, B, Hk, D]`` (sbhd, contiguous, bfloat16), lse fp32
``[2, B * c, Hq]`` (q0 then q1), saved K / V ``[(2n-2-r)c + 2c, B, Hk, D]`` (remote keys, then this
rank's two chunks); the softmax scale is ``D ** -0.5``. The context counts the calls of each direction
on the host (they pick its double-buffered banks), so every rank must issue the same sequence of
calls, on one stream, and no call can be graph captured. The kernels wait on their peers' kernels:
collectives of the same processes must run on other hardware queues (``GPU_MAX_HW_QUEUES >= 8``).
"""

import functools
import math

import torch
import torch.distributed as dist

WORLD_SIZES = (2, 4)  # the group sizes the tests cover (main's take up to 8 ranks of one node)
MAX_BATCH = 2
MAX_SEQLEN = 32768  # the global sequence s = 2 * ranks * chunk
# (heads of q, heads of k, head dim) the tests cover
HEADS = ((32, 4, 128), (32, 8, 128), (64, 8, 64))

# blocks of the forward's push: (per peer link, at least, at most in all), main's
_FWD_PUSH_BLOCKS = (8, 1, 28)
# flag arrays in the signal pad, n int64 each, indexed by sender
_FWD_FIRST, _FWD_SECOND, _BWD_FIRST, _BWD_SECOND = range(4)
_NUM_FLAG_ARRAYS = 4


def _fail(message):
    raise ValueError(f"attention_all_gather_kv/gfx950/bf16_causal_zigzag_flydsl: {message}")


def _kernels():
    from . import bwd, comm, fwd, symm_mem

    return fwd, bwd, comm, symm_mem


def _push_grid(n, blocks):
    per_peer, least, most = blocks
    return (n - 1) * max(min(per_peer, most // (n - 1)), -(-least // (n - 1)), 1)


def _exchange_sizes(n, c, tok):
    fwd = 2 * (2 * n + 1) * c * tok
    bwd = 2 * 2 * n * c * tok
    return fwd, bwd


def context_bytes(ranks, chunk, batch, heads_k, head_dim):
    """Bytes of symmetric buffer a call of this shape uses (both directions, both banks)."""
    tok = batch * heads_k * head_dim * 2  # one bf16 token of K or V
    fwd, bwd = _exchange_sizes(ranks, chunk, tok)
    return 2 * (fwd + bwd)


class AgkvContext:
    """One rank's symmetric buffers and flags for a process group (main's ``_Exchange``).

    Buffer, per bank (two, used alternately by consecutive calls of each direction): forward K, V
    remote halves, ``(2n-2-r)c`` tokens each; backward K, V partial-gradient slots. Each direction
    counts its calls (epochs, from 1) and uses bank ``epoch & 1``; a sender raises its flag to the
    epoch once its data is in, a receiver waits until the flag reaches it."""

    def __init__(self, group, nbytes):
        symm_mem = _kernels()[3]
        self.group = group
        self.n, self.r = group.size(), group.rank()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.symm = symm_mem.SymmetricMemory(
            group, nbytes, signal_pad_size=_NUM_FLAG_ARRAYS * self.n * 8, uncached_signal_pad=True
        )
        self.nbytes = nbytes
        self.epoch = {"fwd": 0, "bwd": 0}
        self.heaps = torch.tensor(self.symm.buffer_ptrs, dtype=torch.int64, device="cuda")
        self.flag_ptrs = torch.tensor(self.symm.signal_pad_ptrs, dtype=torch.int64, device="cuda")
        # forward push group counters, one per (destination, half)
        self.counters = torch.zeros(2 * self.n, dtype=torch.int64, device="cuda")

    def begin(self, direction):
        if torch.cuda.is_current_stream_capturing():
            _fail("the context counts its calls on the host: a call cannot be graph captured")
        self.epoch[direction] += 1
        return self.epoch[direction]

    def view(self, rank, byte_offset, shape, dtype):
        return self.symm.get_buffer(rank, shape, dtype, storage_offset=byte_offset // dtype.itemsize)

    def destroy(self):
        """Collective: wait until every rank is past its last call on the buffers, then free them."""
        if self.symm is None:
            return
        fwd = _kernels()[0]
        torch.cuda.synchronize()
        dist.barrier(group=self.group, device_ids=[torch.cuda.current_device()])
        # the forward keeps per-exchange device state keyed by the flags' address (main's
        # _XCD_EPOCHS / _STATES); a later context may get that address again
        key = self.flag_ptrs.data_ptr()
        fwd._XCD_EPOCHS.pop(key, None)
        fwd._STATES.pop(key, None)
        self.symm.destroy()
        self.symm = None


def create_context(group, nbytes):
    """Collective over ``group`` (every rank calls it with the same ``nbytes``): the symmetric buffers
    of the calls this context runs. ``nbytes`` at least ``context_bytes`` of the largest call."""
    if not dist.is_initialized() or group is None:
        _fail("needs an initialized torch.distributed process group")
    if group.size() not in WORLD_SIZES:
        _fail(f"a group of {group.size()} ranks is outside the claim {WORLD_SIZES}")
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes <= 0:
        _fail(f"nbytes must be a positive int, got {nbytes!r}")
    if torch.cuda.is_current_stream_capturing():
        _fail("a context cannot be created during graph capture")
    return AgkvContext(group, nbytes)


# ---------------------------------------------------------------- copy unit tables (main's)


def _units_table(units, device):
    t = torch.tensor(units, dtype=torch.int64, device=device)
    return t, len(units)


def _phase(pieces, items):
    rows = []
    for piece in range(max(len(seg) for seg in items) if items else 0):
        for seg in items:
            if piece < len(seg):
                rows.append(seg[piece])
    return rows


def _segment(sel, src_off, dst, dst_off, nbytes, group, group_size, flag):
    step = _kernels()[2].UNIT_BYTES
    return [
        [sel, src_off + o, dst, dst_off + o, min(step, nbytes - o), group, group_size, flag]
        for o in range(0, nbytes, step)
    ]


def _remote_layout(n, p):
    first = {s: (n - 1 - p) + (s - p - 1) if s > p else 2 * (n - 1 - p) + s for s in range(n) if s != p}
    second = {s: s - p - 1 for s in range(p + 1, n)}
    return first, second


@functools.lru_cache(maxsize=64)
def _push_plan(n, r, c, tok, fwd_bytes, device):
    half = c * tok
    pieces = -(-half // _kernels()[2].UNIT_BYTES)

    def segments(dst, h):
        first, second = _remote_layout(n, dst)
        dst_off = (first if h == 0 else second)[r] * half
        group, flag = 2 * dst + h, (_FWD_FIRST if h == 0 else _FWD_SECOND) * n + r
        return [
            _segment(t, h * half, dst, t * (fwd_bytes // 2) + dst_off, half, group, 2 * pieces, flag)
            for t in range(2)
        ]

    peers = list(range(r + 1, n)) + list(range(r))
    firsts = [sg for p in peers for sg in segments(p, 0)]
    seconds = [sg for p in peers if p < r for sg in segments(p, 1)]
    rows = _phase(pieces, firsts) + _phase(pieces, seconds)
    return _units_table(rows, device) if rows else (None, 0)


@functools.lru_cache(maxsize=64)
def _save_plan(n, r, c, tok, device):
    fwd = _kernels()[0]
    rem = (2 * n - 2 - r) * c
    rows = []
    for t in range(2):
        rows += _segment(fwd.SAVE_SRC_K + t, 0, t, rem * tok, 2 * c * tok, 0, 0, -1)
    chunks = sorted(range(rem // c), key=lambda k: (fwd.bank_chunk_flag(n, r, k) >= n, k))
    for k in chunks:
        flag = fwd.bank_chunk_flag(n, r, k)
        for t in range(2):
            rows += _segment(fwd.SAVE_SRC_BANK_K + t, k * c * tok, t, k * c * tok, c * tok, 0, 0, flag)
    return _units_table(rows, device)


# ---------------------------------------------------------------- checks


def _check_ctx(ctx):
    if not isinstance(ctx, AgkvContext) or getattr(ctx, "symm", None) is None:
        _fail("ctx must be a live AgkvContext from create_context")
    if ctx.device.index != torch.cuda.current_device():
        _fail("the context belongs to another GPU")


def _check_bf16(name, t, device):
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16:
        _fail(f"{name} must be a bfloat16 tensor")
    if t.device != device:
        _fail(f"{name} must be on {device}")
    if t.dim() != 4 or not t.is_contiguous():
        _fail(f"{name} must be a contiguous 4-D (sbhd) tensor")


def _geometry(q, k, v, ctx):
    for name, t in (("q", q), ("k", k), ("v", v)):
        _check_bf16(name, t, ctx.device)
    if k.shape != v.shape or q.shape[:2] != k.shape[:2]:
        _fail(f"q {tuple(q.shape)}, k {tuple(k.shape)} and v {tuple(v.shape)} do not agree (sbhd)")
    s_local, B, Hq, D = q.shape
    Hk, n = k.shape[2], ctx.n
    if s_local % 2:
        _fail(f"the local sequence {s_local} must hold two zigzag chunks")
    c = s_local // 2
    if (Hq, Hk, D) not in HEADS:
        _fail(f"(hq, hk, d) = {(Hq, Hk, D)} is outside the claim {HEADS}")
    if not 1 <= B <= MAX_BATCH:
        _fail(f"batch {B} is outside [1, {MAX_BATCH}]")
    if c % 128 or c < 256 or 2 * n * c > MAX_SEQLEN:
        _fail(f"chunks of {c} tokens: a multiple of 128, at least 256, the sequence at most {MAX_SEQLEN}")
    if D == 64 and c % 256:
        # the backward's plan for head dim 64 takes key blocks of 256 (main's supported() turns the rest down)
        _fail(f"chunks of {c} tokens with head dim 64: a multiple of 256")
    if context_bytes(n, c, B, Hk, D) > ctx.nbytes:
        _fail(f"the context holds {ctx.nbytes} bytes, this call needs {context_bytes(n, c, B, Hk, D)}")
    return n, ctx.r, c, B, Hq, Hk, D


# ---------------------------------------------------------------- the entries


def forward(q, k, v, *, ctx, save=True):
    """``(out, lse, saved_k, saved_v)``: the causal attention of this rank's two chunks against the whole
    sequence, ``lse`` fp32 ``[2, B * c, Hq]`` (natural log, q0 then q1) and, with ``save``, K / V laid
    out ``[remote | own first | own second]`` for the backward (else None)."""
    _check_ctx(ctx)
    n, r, c, B, Hq, Hk, D = _geometry(q, k, v, ctx)
    fwd_kernel, bwd_kernel, _, _ = _kernels()
    if not fwd_kernel.supported(Hq, Hk, D, c):
        _fail(f"the fused forward does not take hq {Hq}, hk {Hk}, d {D}, chunk {c}")
    # a forward that saves for a backward takes only what the backward takes too (main's op checks it
    # when an input needs a gradient)
    if save and not bwd_kernel.supported(B, c, n, Hq, Hk, D, 1.0 / math.sqrt(D)):
        _fail(f"the fused backward does not take b {B}, chunk {c}, ranks {n}, hq {Hq}, hk {Hk}, d {D}")
    # attention_agkv._forward of main
    tail_shape, dtype = k.shape[1:], k.dtype
    tok = k[0].numel() * k.element_size()
    fwd_bytes, _ = _exchange_sizes(n, c, tok)
    epoch = ctx.begin("fwd")
    bank_off = (epoch & 1) * fwd_bytes
    units, num_units = _push_plan(n, r, c, tok, fwd_bytes, k.device)
    rem = (2 * n - 2 - r) * c
    kr, vr = (ctx.view(r, bank_off + i * fwd_bytes // 2, (rem,) + tail_shape, dtype) for i in range(2))
    out = torch.empty_like(q)
    lse = torch.empty((2, B * c, Hq), device=q.device, dtype=torch.float32)
    if save:
        saved = [torch.empty((rem + 2 * c,) + tail_shape, device=k.device, dtype=dtype) for _ in range(2)]
        save_units, num_save = _save_plan(n, r, c, tok, k.device)
    else:
        saved, save_units, num_save = None, units, 0
    sk, sv = saved if save else (k, v)
    fwd_kernel.forward(
        q, k, v, kr, vr, out, lse, sk, sv, ctx.heaps, ctx.flag_ptrs, units, num_units, ctx.counters,
        save_units, num_save, n, r, bank_off, epoch, _push_grid(n, _FWD_PUSH_BLOCKS),
        torch.cuda.current_stream(),
    )  # fmt: skip
    return out, lse, *(saved if save else (None, None))


def backward(dout, q, saved_k, saved_v, out, lse, *, ctx):
    """``(dq, dk, dv)`` of the forward of the same call (its ``out``, ``lse``, ``saved_k`` /
    ``saved_v``); dk / dv are this rank's ``[2c, B, Hk, D]`` with every rank's contributions summed."""
    _check_ctx(ctx)
    for name, t in (("dout", dout), ("out", out)):
        _check_bf16(name, t, ctx.device)
    _check_bf16("q", q, ctx.device)
    if dout.shape != q.shape or out.shape != q.shape:
        _fail("dout and out must have the shape of q")
    s_local, B, Hq, D = q.shape
    c, n, r = s_local // 2, ctx.n, ctx.r
    if not isinstance(saved_k, torch.Tensor) or saved_k.dim() != 4:
        _fail("saved_k / saved_v must be what forward(..., save=True) returned")
    Hk = saved_k.shape[2]
    want = ((2 * n - 2 - r) * c + 2 * c, B, Hk, D)
    for name, t in (("saved_k", saved_k), ("saved_v", saved_v)):
        _check_bf16(name, t, ctx.device)
        if tuple(t.shape) != want:
            _fail(f"{name} must be {want}, what forward(..., save=True) returned")
    _geometry(q, saved_k[: 2 * c], saved_v[: 2 * c], ctx)
    if not isinstance(lse, torch.Tensor) or lse.dtype != torch.float32 or tuple(lse.shape) != (2, B * c, Hq):
        _fail(f"lse must be the float32 [2, {B * c}, {Hq}] tensor forward returned")
    if not lse.is_contiguous() or lse.device != ctx.device:
        _fail("lse must be contiguous and on the device of q")
    _, bwd_kernel, _, _ = _kernels()
    scale = 1.0 / math.sqrt(D)
    if not bwd_kernel.supported(B, c, n, Hq, Hk, D, scale):
        _fail(f"the fused backward does not take b {B}, chunk {c}, ranks {n}, hq {Hq}, hk {Hk}, d {D}")
    # attention_agkv._backward of main
    kb, vb, lse0, lse1 = saved_k, saved_v, lse[0], lse[1]
    tail_shape, dtype = kb.shape[1:], kb.dtype
    tok = kb[0].numel() * kb.element_size()
    fwd_bytes, bwd_bytes = _exchange_sizes(n, c, tok)
    epoch = ctx.begin("bwd")
    bank_off = 2 * fwd_bytes + (epoch & 1) * bwd_bytes
    own = torch.empty((2, 2 * c) + tail_shape, device=kb.device, dtype=dtype)
    first, second = _remote_layout(n, r)
    owner = {k: (s, 0) for s, k in first.items()} | {k: (s, 1) for s, k in second.items()}
    table = [epoch]
    for k in range(2 * n - 2 - r):
        o, h = owner[k]
        slot = ctx.symm.buffer_ptrs[o] + bank_off + (h * n + r) * c * tok
        flag = ctx.symm.signal_pad_ptrs[o] + ((_BWD_FIRST if h == 0 else _BWD_SECOND) * n + r) * 8
        table += [slot, slot + bwd_bytes // 2, flag]
    for j in range(2):
        flag = ctx.symm.signal_pad_ptrs[r] + ((_BWD_FIRST if j == 0 else _BWD_SECOND) * n + r) * 8
        table += [own[0, j * c].data_ptr(), own[1, j * c].data_ptr(), flag]
    dkv = torch.empty((2, 2 * c) + tail_shape, device=kb.device, dtype=dtype)
    table += [
        ctx.symm.buffer_ptrs[r] + bank_off,
        ctx.symm.signal_pad_ptrs[r],
        dkv[0].data_ptr(),
        dkv[1].data_ptr(),
    ]
    table += [own[0].data_ptr(), own[1].data_ptr()]
    dq = torch.empty_like(q)
    bwd_kernel.backward(
        dout, q, kb, vb, out, lse0, lse1, scale, n, r, table, dq, bwd_bytes // 2, (_BWD_FIRST * n, _BWD_SECOND * n)
    )
    return dq, dkv[0], dkv[1]
