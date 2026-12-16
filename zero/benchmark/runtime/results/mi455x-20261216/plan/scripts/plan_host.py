###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""plan_host.py <python tree> [rounds]: the host time per call of the Zero* ops' Python up to the pusher (a
pusher whose posts, joins and kernels do nothing; bank and epoch logic ZeroPusher's own), 4 ranks, gfx1250,
eager. Median of rounds of 20000 calls, in microseconds."""

import statistics
import sys
import time

tree = sys.argv[1]
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 7
sys.path.insert(0, tree)

import torch  # noqa: E402
from primus_zero.collective import collectives as C  # noqa: E402
from primus_zero.collective import pusher as PU  # noqa: E402
from primus_zero.collective import workspace as WS  # noqa: E402
from primus_zero.collective_gemm import ops as O  # noqa: E402

try:
    from primus_zero.collective import plan as PL
except ImportError:
    PL = None
for m in (C, O, PU, PL):
    if m is not None and hasattr(m, "_arch"):
        m._arch = lambda: "gfx1250"
PU._capturing = lambda: False
REAL = PU.ZeroPusher
R, RANK = 4, 1


class FakeWS:
    bank_bytes = 1 << 30
    heaps = [(r + 1) << 50 for r in range(R)]
    rank = RANK

    def bank_addr(self, rank, epoch):
        return self.heaps[rank] + WS.FLAG_BYTES + (epoch & 1) * self.bank_bytes

    def flag_addr(self, rank, region):
        return self.heaps[rank] + region * WS.FLAGS_PER_REGION * 8

    def bank(self, epoch, rows, cols):
        return BANK


class Counter:
    def data_ptr(self):
        return 1 << 40


class Fake:
    ws = FakeWS()
    rank, num_ranks, heaps = RANK, R, FakeWS.heaps
    peers = [(RANK + i) % R for i in range(1, R)]
    device_epoch, _replayable, num_queues = True, False, 8
    _epoch = _floor = 1
    for name in ("bank_addr", "flag_addr", "call_bank", "call_epoch", "epoch_args", "gemm_args", "start"):
        locals()[name] = getattr(REAL, name)
    del name
    device = REAL.device
    bank_variant = getattr(REAL, "bank_variant", None)

    def __init__(self):
        self.plans = {}

    @property
    def epoch(self):
        return self._epoch

    def counters(self, chunks, slot=0):
        return COUNTER

    def push(self, *a, **k):
        pass

    notify = pull = xfers = push

    def join(self):
        pass


class Mod:
    def __getattr__(self, name):
        return lambda *a, **k: None


class Group:
    group_name = "g"

    def size(self):
        return R

    def rank(self):
        return RANK


P, G, COUNTER, MOD = Fake(), Group(), Counter(), Mod()
C.get_zero_pusher = O.get_zero_pusher = lambda *a, **k: P
C._require_module = O._require_module = lambda *a: MOD
bf = torch.bfloat16
TILE = (256, 256, 64, 2, 2)
BANK = torch.empty(3 * 1024, 384, dtype=bf)
x64k, out64k, outa2a = (
    torch.empty(32768, dtype=bf),
    torch.empty(R * 32768, dtype=bf),
    torch.empty(R * 32768, dtype=bf),
)
a, b, outag = (
    torch.empty(1024, 512, dtype=bf),
    torch.empty(256, 512, dtype=bf),
    torch.empty(R * 1024, 256, dtype=bf),
)
ars, outrs = torch.empty(R * 1024, 512, dtype=bf), torch.empty(1024, 256, dtype=bf)
aa, ba, outa = (
    torch.empty(R * 1024, 512, dtype=bf),
    torch.empty(256, R * 512, dtype=bf),
    torch.empty(1024, 256, dtype=bf),
)
ga, gb, outg = (
    torch.empty(1024, 512, dtype=bf),
    torch.empty(R * 384, 512, dtype=bf),
    torch.empty(R * 1024, 384, dtype=bf),
)
ops = {
    "ag push 64K": lambda: C.zero_all_gather(x64k, G, out=out64k),
    "a2a pull 64K": lambda: C.zero_all_to_all(out64k, G, out=outa2a, mode="pull"),
    "rs 64K": lambda: C.zero_reduce_scatter(out64k, G, out=x64k),
    "ag_gemm": lambda: O.zero_ag_gemm(a, b, G, out=outag, chunks=2, tile=TILE),
    "gemm_rs": lambda: O.zero_gemm_rs(ars, b, G, out=outrs, chunks=2, tile=TILE),
    "a2a_gemm": lambda: O.zero_a2a_gemm(aa, ba, G, out=outa, chunks=4, tile=TILE, stagger=False),
    "gemm_a2a": lambda: O.zero_gemm_a2a(ga, gb, G, out=outg, chunks=4, tile=TILE),
}
N = 20000
for name, fn in ops.items():
    fn()
    ts = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        for _ in range(N):
            P._epoch += 1
            fn()
        ts.append((time.perf_counter() - t0) / N * 1e6)
    print(f"{name:14s} {statistics.median(ts):6.2f} us")
