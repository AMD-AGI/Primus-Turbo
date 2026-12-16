###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import sys
import time

import torch

sys.path.insert(0, "tests/collective")
import test_zero_collective_poster as t  # noqa: E402

chunk = 8 << 20
poster = t._Poster("chain_signal_dbg", 3)


def pieces(peers, chunks, seed, value, **kw):
    src = t._bytes(peers, chunks * chunk, seed=seed)
    want = src.clone()
    dst = torch.zeros_like(src)
    flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
    poster.poster.post_pieces(
        chunks,
        chunk,
        [s.data_ptr() for s in src],
        [d.data_ptr() for d in dst],
        [f.data_ptr() for f in flags],
        [0] * peers,
        0,
        False,
        value,
        **kw,
    )
    poster.posts += 1
    return src, want, dst


def bad(src, want, dst):
    d = (dst != want).view(dst.shape[0], -1, chunk).sum(-1).tolist()
    s = int((src != want).sum())
    return d, s


for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
    landed = [pieces(3, 4, 400 + 2 * i, 5 + i, chain=False, signal=False)]
    landed.append(pieces(1, 1, 401 + 2 * i, 9 + i, chain=True))
    poster.poster.join()
    a = [bad(*x) for x in landed]
    torch.cuda.synchronize()
    b = [bad(*x) for x in landed]
    time.sleep(1)
    c = [bad(*x) for x in landed]
    print(i, "join", a, "sync", b, "1s", c, flush=True)
