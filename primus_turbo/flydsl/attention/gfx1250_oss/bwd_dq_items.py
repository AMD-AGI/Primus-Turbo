###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Host side of the persistent k_oss_bwd_dq (bwd_dq_kernel): its work items and the table the kernel reads.

An item is one q block of NW * KV_W query rows of one (batch, q head). Its tiles are the kv pairs (32 kv rows of the
q head's kv head) from the block's last row's diagonal down to kv pair 0; the first n_mask straddle the diagonal (the
causal mask on). The lists per workgroup come from the same greedy dispatch simulation as k_dkdv's
(bwd_dkdv_items.item_lists, its cost model per tile and per item), the table rows are bwd_dq_sched.ROW (the k_dkdv row
layout, with the roles of queries and keys swapped).
"""

import numpy as np
import torch

from . import NUM_XCD, bwd_dkdv_items, bwd_dq_sched

ROW_DW = bwd_dq_sched.ROW_DW
NW = 4
KV_W = bwd_dq_sched.KV_ROWS  # query rows per wave
ROWS_B = NW * KV_W  # query rows per item
D = 64
_TABLES = bwd_dkdv_items._TableCache(bwd_dkdv_items.MAX_TABLE_BYTES)


def nblk_q(sq):
    return -(-sq // ROWS_B)


def _tiles(qb, sq, skv):
    """(kv-pair tiles, masked ones, the first (highest) kv pair) of q block qb (an array)."""
    cshift = skv - sq
    q0 = qb * ROWS_B
    qend = np.minimum(q0 + ROWS_B, sq) - 1  # the block's last query
    last = np.minimum((qend + cshift) // 32, skv // 32 - 1)
    n = last + 1
    pu = (q0 + cshift - 31) // 32  # kv pairs <= pu need no mask (floor division: negative when none)
    nm = np.minimum(last - pu, n)
    return n, nm, last


def item_lists(b, sq, skv, h, num_cus, g=1):
    """[[(hb, qb)]] per workgroup (hb = bat * h + q head): k_dkdv's dispatch simulation on this kernel's tile counts."""
    nbh, nblk = b * h, nblk_q(sq)
    n, nm, _ = _tiles(np.arange(nblk), sq, skv)
    cost = ((n - nm) * bwd_dkdv_items.TILE_CYC + nm * bwd_dkdv_items.MTILE_CYC + bwd_dkdv_items.ITEM_CYC).tolist()
    nwg = min(num_cus, nbh * nblk)
    # XCD x takes the heads with (hb / g) % 8 == x: the q heads of one kv head share its K / V tiles in that XCD's L2;
    # longest blocks first, greedy onto the first free workgroup
    import heapq

    queues = []
    for x in range(NUM_XCD):
        heads = [hb for hb in range(nbh) if (hb // g) % NUM_XCD == x]
        its = sorted(((hb, qb) for hb in heads for qb in range(nblk)), key=lambda it: (-cost[it[1]], it[0]))
        queues.append(its)
    pos = [0] * NUM_XCD
    left = [sum(cost[qb] for _, qb in q) for q in queues]
    lists = [[] for _ in range(nwg)]
    free = [(0, g) for g in range(nwg)]
    for _ in range(sum(len(q) for q in queues)):
        t, g = heapq.heappop(free)
        x = g % NUM_XCD
        if pos[x] == len(queues[x]):
            x = max(range(NUM_XCD), key=lambda y: left[y])
        hb, qb = queues[x][pos[x]]
        pos[x] += 1
        left[x] -= cost[qb]
        lists[g].append((hb, qb))
        heapq.heappush(free, (t + cost[qb], g))
    return [x for x in lists if x] or [[]]


def item_rows(hb, qb, sq, skv, h, g):
    """int32 [len(hb), NW, ROW_DW]: the table rows of the items (hb, qb)."""
    hb, qb = np.asarray(hb, np.int64)[:, None], np.asarray(qb, np.int64)[:, None]
    wv = np.arange(NW, dtype=np.int64)[None, :]
    cshift = skv - sq
    hk = h // g
    bat = hb // h
    hq = hb - bat * h
    hkv = hq // g
    qw0 = qb * ROWS_B + wv * KV_W
    n, nm, last = _tiles(qb, sq, skv)
    row = np.zeros((hb.shape[0], NW, ROW_DW), np.int64)
    R = bwd_dq_sched.ROW
    row[..., R["n"]] = n
    row[..., R["nmask"]] = nm
    row[..., R["qps"]] = last
    row[..., R["nl0"]] = ((bat * h + hq) * sq + qw0) * 4
    row[..., R["thr0"]] = -(qw0 + cshift)
    row[..., R["ext"]] = np.clip(sq - qw0, 0, KV_W)
    nq_b = sq * h * 2 * D  # one batch of q / dq / dO
    for name in ("rdv", "rdk"):
        off, nr = bat * nq_b, nq_b
        row[..., R[name]] = off & 0xFFFFFFFF
        row[..., R[name] + 1] = (off >> 32) | ((nr << 25) & 0xFFFFFFFF)
        row[..., R[name] + 2] = nr >> 7
    # ring: the wave's 8 rows of the first (diagonal) kv pair, byte offsets from V (op 0) / K (op 1)
    kv_row = (bat * skv + 8 * wv + 32 * last) * hk + hkv
    row[..., R["ga0l"]] = kv_row * 2 * D
    row[..., R["ga1l"]] = kv_row * 2 * D
    # dQ row voffset of the wave's first row inside its batch
    row[..., R["gko"]] = (qw0 * h + hq) * 2 * D
    # the wave's resident Q / dO rows (byte offsets from Q / dO), in word 3 of the dK / dV resources
    qd = ((bat * sq + qw0) * h + hq) * 2 * D
    row[..., R["rdk"] + 3] = qd
    row[..., R["rdv"] + 3] = qd
    row[..., R["rsk"]] = h * 4 * 2 * D
    row[..., R["rsv"]] = h * 4 * 2 * D
    return (row & 0xFFFFFFFF).astype(np.uint32).view(np.int32)


def item_table(b, sq, skv, h, num_cus, device, g):
    """(table int32 [workgroups, slots, NW, ROW_DW] on ``device``, workgroups, slots); cached per shape."""
    key = ("dq", b, sq, skv, h, num_cus, str(device), g)
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    hit = _TABLES.get(key, capturing)
    if hit is not None:
        return hit
    lists = item_lists(b, sq, skv, h, num_cus, g)
    nslot = max(len(x) for x in lists) + 1
    tbl = np.zeros((len(lists), nslot, NW, ROW_DW), np.int32)
    g_ = np.array([w for w, x in enumerate(lists) for _ in x], np.int64)
    s = np.array([s for x in lists for s in range(len(x))], np.int64)
    hb = np.array([hb for x in lists for hb, _ in x], np.int64)
    qb = np.array([qb for x in lists for _, qb in x], np.int64)
    if len(hb):
        tbl[g_, s] = item_rows(hb, qb, sq, skv, h, g)
    return _TABLES.put(key, (torch.from_numpy(tbl).to(device), len(lists), nslot), capturing)
