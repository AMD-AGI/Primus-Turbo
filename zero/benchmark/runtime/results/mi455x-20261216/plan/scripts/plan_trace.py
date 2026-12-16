###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

# ruff: noqa: B023  (every case runs its closure at once, inside the loop iteration that defines it)

"""plan_trace.py <python tree> <arch> <out.json>: every ZeroPusher post, join and kernel call (GEMM, reduce)
the Zero* collectives and collective GEMMs of <python tree> make, for a matrix of rank counts, ranks,
shapes, chunks, paths, parts and epoch modes, on the host only (a recording pusher whose bank, epoch and
GEMM arguments are ZeroPusher's own methods; CPU tensors, pointers numbered by allocation). Two trees'
traces equal: the same packets and kernel arguments. python3 plan_trace.py <tree> gfx1250 a.json"""

import inspect
import json
import sys

tree, ARCH, OUT = sys.argv[1:4]
sys.path.insert(0, tree)

import torch  # noqa: E402

_ALLOCS = []  # (ptr, end, id)
_empty = torch.empty


def _tracked_empty(*a, **k):
    k.pop("device", None)
    t = _empty(*a, **k)
    _ALLOCS.append((t.data_ptr(), t.data_ptr() + max(1, t.numel() * t.element_size()), len(_ALLOCS)))
    return t


torch.empty = _tracked_empty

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
        m._arch = lambda: ARCH
PU._capturing = lambda: False
O._num_cus = lambda: 256
O._max_copy_bytes = lambda: (64 if ARCH == "gfx1250" else 4) << 20
REAL = PU.ZeroPusher


def norm(v):
    if isinstance(v, torch.Tensor):
        v = v.data_ptr()
    if isinstance(v, bool) or v is None or isinstance(v, (str, float)):
        return v
    if isinstance(v, int):
        for lo, hi, i in _ALLOCS:
            if lo <= v < hi:
                return f"T{i}+{v - lo}"
        return v
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in sorted(v.items())}
    return repr(v)


class FakeWS:
    def __init__(self, rank, R, bank_bytes):
        self.rank, self.num_ranks, self.bank_bytes = rank, R, bank_bytes
        self.heaps = [(r + 1) << 50 for r in range(R)]  # above any CPU pointer

    def bank_addr(self, rank, epoch):
        return self.heaps[rank] + WS.FLAG_BYTES + (epoch & 1) * self.bank_bytes

    def flag_addr(self, rank, region):
        return self.heaps[rank] + region * WS.FLAGS_PER_REGION * 8

    def epoch_addr(self):
        return self.flag_addr(self.rank, WS.COLLECTIVES_FLAG_REGION) + WS.EPOCH_FLAG * 8

    def bank(self, epoch, rows, cols):
        t = _tracked_empty(rows, cols, dtype=torch.bfloat16)
        TRACE.append(("ws.bank", norm(t), epoch & 1))
        return t


class FakeCounter:
    def __init__(self, ptr, n):
        self.ptr, self.n = ptr, n

    def data_ptr(self):
        return self.ptr

    def numel(self):
        return self.n


class Rec:
    def __init__(self, R, rank, nq, epoch, device):
        self.ws = FakeWS(rank, R, 1 << 30)
        self.rank, self.num_ranks, self.heaps = rank, R, self.ws.heaps
        self.peers = [(rank + i) % R for i in range(1, R)]
        self.device_epoch = ARCH != "gfx950"
        self._epoch, self._floor, self._replayable = epoch, epoch, device
        self.num_queues, self.plans = nq, {}

    for name in ("bank_addr", "flag_addr", "call_bank", "call_epoch", "epoch_args", "gemm_args", "start"):
        locals()[name] = getattr(REAL, name)
    del name
    device = REAL.device
    bank_variant = getattr(REAL, "bank_variant", None)

    @property
    def epoch(self):
        return self._epoch

    def counters(self, chunks, slot=0):
        return FakeCounter((9 << 50) + (chunks * 16 + slot) * 4096, chunks)

    def _rec(self, name, a, k):
        b = inspect.signature(getattr(REAL, name)).bind(self, *a, **k)
        b.apply_defaults()
        args = dict(b.arguments)
        args.pop("self")
        TRACE.append((name, norm(args)))

    def push(self, *a, **k):
        self._rec("push", a, k)

    def notify(self, *a, **k):
        self._rec("notify", a, k)

    def pull(self, *a, **k):
        self._rec("pull", a, k)

    def xfers(self, *a, **k):
        self._rec("xfers", a, k)

    def join(self):
        TRACE.append(("join",))


class FakeModule:
    def __getattr__(self, name):
        return lambda *a, **k: TRACE.append((f"kernel {name}", norm(list(a)), norm(k)))


class Group:
    def __init__(self, R, rank):
        self.R, self.r, self.group_name = R, rank, f"g{R}"

    def size(self):
        return self.R

    def rank(self):
        return self.r


TRACE: list = []
CUR: list = [None]


def get_pusher(group, bank_bytes, num_queues=None):
    TRACE.append(("get_zero_pusher", bank_bytes, num_queues))
    return CUR[0]


C.get_zero_pusher = O.get_zero_pusher = get_pusher
C._require_module = O._require_module = lambda *a: FakeModule()
C._bank_cap = lambda: 1 << 20  # segments from 1 MiB per slot
TILE = (256, 256, 64, 2, 2)
bf = torch.bfloat16


def scenarios():
    for R in (2, 3, 4, 8):
        for rank in sorted({0, R - 1}):
            for device in (False, True) if ARCH == "gfx1250" else (False,):
                for epoch in (1, 2):
                    yield R, rank, device, epoch


def run():
    results = {}
    for R, rank, device, epoch in scenarios():
        g = Group(R, rank)
        nq = 8 if ARCH == "gfx1250" else R - 1

        def case(name, fn):
            TRACE.clear()
            _ALLOCS.clear()
            CUR[0] = Rec(R, rank, nq, epoch, device)
            fn()
            results[f"R{R} rank{rank} dev{int(device)} e{epoch} {name}"] = list(TRACE)

        if ARCH == "gfx1250":
            for mode in ("push", "pull"):
                for nbytes, chunks in ((4096, None), (300_000, 3), (3 << 20, None)):
                    n = nbytes // 2
                    case(
                        f"ag {mode} {nbytes} {chunks}",
                        lambda: C.zero_all_gather(
                            _tracked_empty(n, dtype=bf),
                            g,
                            out=_tracked_empty(R * n, dtype=bf),
                            chunks=chunks,
                            mode=mode,
                        ),
                    )
                    case(
                        f"a2a {mode} {nbytes} {chunks}",
                        lambda: C.zero_all_to_all(
                            _tracked_empty(R * n, dtype=bf),
                            g,
                            out=_tracked_empty(R * n, dtype=bf),
                            chunks=chunks,
                            mode=mode,
                        ),
                    )

                def own_alias():
                    out = _tracked_empty(R * 4096, dtype=bf)
                    C.zero_all_gather(out[rank * 4096 : (rank + 1) * 4096], g, out=out, mode=mode)

                case(f"ag {mode} in place", own_alias)
            for nbytes, chunks in ((4096, None), (3 << 20, 2)):
                n = nbytes // 2
                case(
                    f"rs {nbytes} {chunks}",
                    lambda: C.zero_reduce_scatter(
                        _tracked_empty(R * n, dtype=bf), g, out=_tracked_empty(n, dtype=bf), chunks=chunks
                    ),
                )
            for blocks_in in (False, True):
                n = 3 << 20  # bf16 elements per block: 6 MiB, the one-hop path

                def one_hop():
                    C._SYMMETRIC.clear()
                    out = _tracked_empty(R * n, dtype=bf)
                    base = out.data_ptr()
                    heaps = [base if r == rank else (r + 40) << 50 for r in range(R)]
                    C._SYMMETRIC[g.group_name] = [(base, base + R * n * 2, heaps, None)]
                    x = _tracked_empty((R if blocks_in else 1) * n, dtype=bf)
                    (C.zero_all_to_all if blocks_in else C.zero_all_gather)(
                        x, g, out=out, chunks=2 if blocks_in else None
                    )

                case(f"one-hop blocks_in={blocks_in}", one_hop)
                C._SYMMETRIC.clear()

        for parts in ("all", "comm", "gemm"):
            case(
                f"ag_gemm {parts}",
                lambda: O.zero_ag_gemm(
                    _tracked_empty(1024, 512, dtype=bf),
                    _tracked_empty(256, 512, dtype=bf),
                    g,
                    out=_tracked_empty(R * 1024, 256, dtype=bf),
                    chunks=2,
                    tile=TILE,
                    parts=parts,
                ),
            )
            case(
                f"ag_gemm_group {parts}",
                lambda: O.zero_ag_gemm_group(
                    [
                        (_tracked_empty(1024, 512, dtype=bf), _tracked_empty(256, 512, dtype=bf)),
                        (_tracked_empty(512, 256, dtype=bf), _tracked_empty(384, 256, dtype=bf)),
                    ],
                    g,
                    chunks=2,
                    tile=TILE,
                    parts=parts,
                ),
            )
            case(
                f"gemm_rs {parts}",
                lambda: O.zero_gemm_rs(
                    _tracked_empty(R * 1024, 512, dtype=bf),
                    _tracked_empty(384, 512, dtype=bf),
                    g,
                    out=_tracked_empty(1024, 384, dtype=bf),
                    chunks=2,
                    tile=TILE,
                    parts=parts,
                ),
            )
            case(
                f"gemm_rs_group {parts}",
                lambda: O.zero_gemm_rs_group(
                    [
                        (_tracked_empty(R * 1024, 512, dtype=bf), _tracked_empty(384, 512, dtype=bf)),
                        (_tracked_empty(R * 512, 512, dtype=bf), _tracked_empty(256, 512, dtype=bf)),
                    ],
                    g,
                    chunks=2,
                    tile=TILE,
                    parts=parts,
                ),
            )
        for parts in ("all", "comm", "gemm", "nowait"):
            for M, chunks, stagger in (
                (1024, 4, False),
                (1792, 5, False),
                (256 * 2 * (R - 1), 2 * (R - 1), R > 2),
            ):
                case(
                    f"a2a_gemm {parts} {M} {chunks} {stagger}",
                    lambda: O.zero_a2a_gemm(
                        _tracked_empty(R * M, 512, dtype=bf),
                        _tracked_empty(256, R * 512, dtype=bf),
                        g,
                        out=_tracked_empty(M, 256, dtype=bf),
                        chunks=chunks,
                        tile=TILE,
                        stagger=stagger,
                        parts=parts,
                    ),
                )
            case(
                f"gemm_a2a {parts}",
                lambda: O.zero_gemm_a2a(
                    _tracked_empty(1024, 512, dtype=bf),
                    _tracked_empty(R * 384, 512, dtype=bf),
                    g,
                    out=_tracked_empty(R * 1024, 384, dtype=bf),
                    chunks=4,
                    tile=TILE,
                    parts=parts,
                ),
            )
    return results


res = run()
with open(OUT, "w") as f:
    json.dump(res, f, indent=0, sort_keys=True)
print(f"{ARCH}: {len(res)} cases, {sum(len(v) for v in res.values())} calls -> {OUT}")
