###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: the entries of this Cell for PyTorch, from ``zero_ep_api`` of ``libzero_ep.so``
(src/c_api.cu), which returns the table of ZeroEP's C functions (src/engine.py ``ZeroEpApi``). Every entry is
bound from that one symbol:

``context(group, *, experts, topk, hidden, max_tokens, capacity=None, num_queues=None) -> ZeroEPContext``
    Collective over ``group`` (every rank, same order, same arguments): one rank's engine, its SDMA queues and the
    symmetric combine buffers; routing and staging buffers grow on use. ``experts`` global (rank r owns
    ``[r * E / R, (r + 1) * E / R)``), ``max_tokens`` the most tokens one dispatch of a rank has, ``capacity`` the
    rows of a staging buffer (default 1.5x ``max_tokens * topk``, at most the worst case). Released with
    ``ctx.release()`` (collective). The context's methods are the whole protocol (src/context.py).
``dispatch(ctx, x, topk_idx, probs) -> (recv_x, permuted_probs, group_lens, group_offs, transfer)``
``combine(ctx, y, transfer, weighted=True, grad_permuted_probs=None) -> out | (out, grad_probs)``

A configuration outside what this Cell was tested on (src/supports.py) is refused with ValueError before anything
is allocated.
"""

import ctypes

from .context import ZeroEPContext, combine, dispatch
from .engine import Native, ZeroEpApi
from .supports import refusal

KERNEL = "ep_dispatch_combine/gfx950/bf16_zero_sdma_hip"


def _context(native):
    def context(group, *, experts, topk, hidden, max_tokens, capacity=None, num_queues=None) -> ZeroEPContext:
        why = refusal(max_tokens, hidden, experts, topk, group.size())
        if why is not None:
            raise ValueError(f"{KERNEL}: {why}")
        if capacity is not None and not (isinstance(capacity, int) and capacity >= 1):
            raise ValueError(f"{KERNEL}: capacity {capacity!r} is not a positive number of rows")
        if num_queues is not None and not (isinstance(num_queues, int) and num_queues == 1):
            raise ValueError(f"{KERNEL}: num_queues {num_queues!r}: one queue per peer link is what was tested")
        return ZeroEPContext(native, group, experts, topk, hidden, max_tokens, capacity=capacity, num_queues=num_queues)

    return context


def bind(function, name):
    function.restype = ctypes.POINTER(ZeroEpApi)
    function.argtypes = []
    native = Native(function().contents, KERNEL)
    if name == "context":
        return _context(native)
    if name == "dispatch":
        return dispatch
    if name == "combine":
        return combine
    raise ValueError(f"{KERNEL}: no entry {name!r}")
