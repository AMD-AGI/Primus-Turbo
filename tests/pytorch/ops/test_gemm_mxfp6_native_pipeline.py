###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The native FlyDSL MXFP6 GEMM's LDS pipeline has no read of in-flight LDS-DMA data (CPU only).

A / B reach LDS through direct-to-LDS buffer loads that retire on vmcnt, and only the kernel's
own ``s_waitcnt vmcnt(n)`` drains them; ``s_barrier`` orders the waves without draining
anything. A wave's vmcnt covers only its own loads and every K128 stage is filled by all eight
waves, so a read is safe only once every wave has drained its share of the stage in an earlier
barrier interval. The kernel has one barrier per K128 step, at its top, preceded by the wait that
lands the step's own fill and the previous step's reads; the steady-state steps run in an
``scf.for`` whose body is emitted once.

The tests run the kernel body itself, with every FlyDSL op replaced by a recorder, once per
wave group (wave_m 0 = threads 0..255, wave_m 1 = 256..511), and check on the recorded
schedule (the loop is run in Python, one body per iteration with its static wait counts, so
the trace sees every iteration as the GPU runs it):

* every LDS read finds the stage's fill retired by both groups in an earlier interval
  (read-after-write; per whole stage of an operand, not per 1 KiB chunk, so stricter than the
  hardware needs);
* no fill overwrites a stage in an interval where a group still reads its previous K step
  (write-after-read);
* every MFMA multiplies A and B of one K step with that step's scales, and every stored
  accumulator holds each K step exactly once;
* the structure: exactly one barrier per K128 step, no ``s_setprio``, a loop of ``nstage`` steps
  per iteration over the steady-state steps, a sched_barrier after every fragment read, and each
  fill step landing in its operand's C0 or C1 plane.

Mutations of the schedule (a weakened wait, a dropped barrier, a missing first wait) are flagged,
so the checker is not vacuous. The K = 128 case matters most: a wave that reads step 0 before
another wave's share of it landed left 4656 of 65536 elements wrong in an earlier schedule, and
only short K shows it.
"""

import types

import pytest

pytest.importorskip("flydsl")

from primus_turbo.flydsl.gemm import gemm_mxfp6_native_kernel as G  # noqa: E402


class _Any:
    """Stands in for any device value: every operation yields another one. A Python branch on
    it raises, so a data-dependent branch in the body cannot silently pick one side."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any()

    def __call__(self, *a, **k):
        return _Any()

    def __getitem__(self, i):
        return _Any()

    def __bool__(self):
        raise TypeError("data-dependent branch in the traced kernel body")


def _binop(self, *other):
    return _Any()


for _op in (
    "add radd sub rsub mul rmul floordiv rfloordiv truediv rtruediv mod rmod xor rxor and rand "
    "or ror lshift rlshift rshift rrshift lt le gt ge neg"
).split():
    setattr(_Any, f"__{_op}__", _binop)
_Any.__eq__ = _binop
_Any.__ne__ = _binop
_Any.__hash__ = object.__hash__


class _Trace:
    def __init__(self, k_iters):
        self.k_iters = k_iters
        self.bar = 0  # barriers this wave group has executed = its current interval
        self.setprio = 0  # s_setprio calls
        self.fences = 0  # sched_barrier calls
        self.vm = 0  # LDS-DMA instructions issued so far (scale loads left out, see _retired)
        self.fills = []  # dict(op, k, stage, interval, ops=(first, last + 1))
        self.waits = []  # (interval, vm ops issued at the wait, n left in flight)
        self.reads = []  # (interval, op, stage, k read)
        self.stores = 0
        self.errors = []


_T = None  # the trace being recorded
_TID = 0  # thread id of the traced wave group


class _Lds:
    def __init__(self, op):
        self.op = op


class _G2S:
    def __init__(self, *a, **k):
        pass

    def load_steps(self, lds_dst, k_offset, base_off, steps):
        assert isinstance(k_offset, int) and isinstance(base_off, int), "fill offsets must be static"
        k, stage = k_offset // G._UNIT, base_off // G._UNIT
        n = len(steps)
        rec = dict(
            op=lds_dst.op, k=k, stage=stage, steps=tuple(steps), interval=_T.bar, ops=(_T.vm, _T.vm + n)
        )
        _T.fills.append(rec)
        _T.vm += n


class _S2R:
    def __init__(self, lds, frag0, n_tiles):
        self.op, self.n = lds.op, n_tiles

    def load(self, stage, region):
        fills = [f for f in _T.fills if f["op"] == self.op and f["stage"] == stage]
        if not fills:
            _T.errors.append(f"read of {self.op} stage {stage} before any fill wrote it")
            return [None] * self.n
        k = fills[-1]["k"]
        steps = {s for f in fills if f["k"] == k for s in f["steps"]}
        if steps != set(range(G._G2S_STEPS)):
            _T.errors.append(f"read of {self.op} K step {k} whose fill issued only steps {sorted(steps)}")
        _T.reads.append((_T.bar, self.op, stage, k))
        return [(self.op, k, region)] * self.n


class _Scale:
    def __init__(self, blob, nbytes, tile, nk_pad, frag0, is_b):
        self.op = "B" if is_b else "A"

    def load(self, k, region):
        return (self.op, k, region)


def _mfma_quadrant(a, b, c, sa, sb):
    (oa, ka, ra), (ob, kb, rb) = a[0], b[0]
    if (oa, ob) != ("A", "B"):
        _T.errors.append(f"MFMA operands {oa} x {ob}")
    if ka != kb:
        _T.errors.append(f"MFMA multiplies A of K step {ka} with B of K step {kb}")
    if sa != ("A", ka, ra) or sb != ("B", kb, rb):
        _T.errors.append(f"K step {ka} regions {ra}/{rb}: scales {sa} / {sb}")
    acc = c[0]
    ks = [] if acc is _ZERO else acc[1]
    regions = {(ra, rb)} if acc is _ZERO else acc[0] | {(ra, rb)}
    return [(regions, ks + [ka])] * len(c)


_ZERO = object()


class _Store:
    def __init__(self, *a, **k):
        pass

    def store(self, frag, base_row, base_col, prev=None, bias=None):
        _T.stores += 1
        acc = frag[0]
        if acc is _ZERO or sorted(acc[1]) != list(range(_T.k_iters)):
            _T.errors.append(f"stored an accumulator holding K steps {None if acc is _ZERO else acc[1]}")
        elif len(acc[0]) != 1:
            _T.errors.append(f"accumulator mixes quadrants {acc[0]}")


def _barrier():
    _T.bar += 1


def _waitcnt(vmcnt=None, lgkmcnt=None):
    _T.waits.append((_T.bar, _T.vm, vmcnt))


def _setprio(p):
    _T.setprio += 1


def _fence(mask):
    _T.fences += 1


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Fx(_Any):
    def __init__(self, tid):
        self.thread_idx = _NS(x=tid)
        self.block_idx = _NS(x=0)

    @staticmethod
    def struct(cls):
        return cls

    @staticmethod
    def SharedAllocator():
        a, b = _Lds("A"), _Lds("B")  # the split planes of an operand trace as that operand
        return _NS(allocate=lambda s: _NS(peek=lambda: _NS(A0=a, A1=a, B0=b, B1=b)))

    @staticmethod
    def Int32(v):
        return v


class _Vec:
    """``Vec``: ``filled`` makes the zero accumulator, ``Vec(x)`` (re-wrapping a loop result) is x."""

    filled = staticmethod(lambda *a: _ZERO)

    def __new__(cls, v):
        return v


def _scf_loop(n_iter, init, body):
    """The scf.for, run in Python: the body is the one the kernel emits once, run per iteration
    with the same static wait counts."""
    carried = list(init)
    for iv in range(n_iter):
        carried = body(iv, carried)
    return carried


class _Bias:
    def __init__(self, *a, **k):
        pass

    def region(self, r):
        return None


def _traced_kernel(k_iters, nstage, tid, has_bias=False):
    """The kernel body of _build_mxfp6_nt_kernel(k_iters, nstage=nstage), FlyDSL swapped for recorders."""
    mocks = dict(
        flyc=_NS(kernel=lambda **k: lambda f: f),
        fx=_Fx(tid),
        arith=_Any(),
        T=_Any(),
        Vec=_Vec,
        _scf_loop=_scf_loop,
        _loop_k=lambda iv, period, j: iv * period + j,
        rocdl=_NS(s_barrier=_barrier, s_waitcnt=_waitcnt, s_setprio=_setprio, sched_barrier=_fence),
        buffer_ops=_Any(),
        _raw=lambda v: v,
        const_expr=bool,
        range_constexpr=range,
        _G2SFp6=_G2S,
        _Planes=lambda c0, c1: c0,
        _S2RFp6=_S2R,
        _ScaleFp6=_Scale,
        _BiasFp6=_Bias,
        _StoreCRowNNative=_Store,
        _StoreCBias=_Store,
        _mfma_quadrant=_mfma_quadrant,
        ceildiv=lambda a, b: _Any(),
        xcd_remap_pid=lambda *a: _Any(),
        block_mn=lambda *a: (_Any(), _Any()),
        make_fp8_buffer_tensor_rebased=lambda *a, **k: _Any(),
    )
    g = dict(vars(G))
    g.update(mocks)
    src = G._build_mxfp6_nt_kernel
    build = types.FunctionType(src.__code__, g, src.__name__, src.__defaults__, src.__closure__)
    return build(k_iters, nstage=nstage, has_bias=has_bias)


def _trace(k_iters, nstage, has_bias=False):
    global _T, _TID
    traces = []
    for tid in (0, 256):
        _TID = tid
        kern = _traced_kernel(k_iters, nstage, tid, has_bias)
        _T = _Trace(k_iters)
        kern(_Any(), _Any(), _Any(), _Any(), _Any(), _Any(), 4096, 4096)
        traces.append(_T)
    _T = None
    return traces


def _retired(t, fill):
    """Interval of the first wait in trace t that retires ``fill``, or None. vmcnt(n) leaves the
    n newest ops in flight; the scale loads are left out of the count, which can only make a
    wait look weaker than it is."""
    for interval, issued, n in t.waits:
        if issued - n >= fill["ops"][1]:
            return interval
    return None


def _hazards(traces):
    out = [e for t in traces for e in t.errors]
    for g, t in enumerate(traces):
        # read-after-write: both groups drained every piece of the stage's fill in an earlier interval
        for interval, op, stage, k in t.reads:
            for h, u in enumerate(traces):
                for f in u.fills:
                    if (f["op"], f["stage"], f["k"]) != (op, stage, k):
                        continue
                    r = _retired(u, f)
                    if r is None or r >= interval:
                        out.append(
                            f"group {g} reads {op} K step {k} (stage {stage}) in interval {interval}, but group "
                            f"{h}'s fill steps {f['steps']} are {'never' if r is None else 'only'} drained"
                            + ("" if r is None else f" in interval {r}")
                        )
        # write-after-read: no group still reads the stage's previous K step in the fill's interval or later
        for f in t.fills:
            for h, u in enumerate(traces):
                for interval, op, stage, k in u.reads:
                    if (op, stage) == (f["op"], f["stage"]) and k < f["k"] and interval >= f["interval"]:
                        out.append(
                            f"group {g} fills {op} stage {stage} with K step {f['k']} in interval {f['interval']} "
                            f"while group {h} reads its K step {k} in interval {interval}"
                        )
    return out


_K_ITERS = list(range(1, 31)) + [48, 96]


def _loop_iters(k_iters, nstage):
    """Iterations of the scf.for: the steps that refill and are not the last, nstage per iteration."""
    n = (k_iters - (nstage - 1)) // nstage
    return n if n >= 2 else 0


@pytest.mark.parametrize("has_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("nstage", [3, 2])
@pytest.mark.parametrize("k_iters", _K_ITERS)
def test_pipeline_has_no_lds_hazard(k_iters, nstage, has_bias):
    traces = _trace(k_iters, nstage, has_bias)
    assert all(t.stores == 4 for t in traces)
    assert all(len(t.reads) == 4 * k_iters for t in traces)  # A and B, two regions each, per step
    assert not _hazards(traces)


@pytest.mark.parametrize("nstage", [3, 2])
@pytest.mark.parametrize("k_iters", [1, 2, 5, 24, 96])
def test_one_barrier_per_k128_and_no_setprio(k_iters, nstage):
    for t in _trace(k_iters, nstage):
        assert t.bar == k_iters  # one barrier per K128 step, nothing else
        assert len(t.waits) == k_iters  # each preceded by its own wait
        assert [w[0] for w in t.waits] == list(range(k_iters))  # at the top of each step
        assert t.setprio == 0


@pytest.mark.parametrize("nstage", [3, 2])
def test_every_fill_lands_a_whole_step_and_the_wait_counts_match(nstage):
    """Fills: 6 LDS-DMA instructions per step (3 A + 3 B) in step order, the last D steps' fills
    absent; the top-of-step wait of step k leaves exactly the fills of steps k + 1 .. k + D - 1."""
    k_iters, d = 24, nstage - 1
    for t in _trace(k_iters, nstage):
        steps = [f["k"] for f in t.fills for _ in f["steps"]]
        assert steps == sorted(steps)
        assert all(steps.count(k) == 2 * G._G2S_STEPS for k in range(k_iters))
        for k, (interval, issued, n) in enumerate(t.waits):
            assert interval == k
            assert n == 2 * G._G2S_STEPS * max(0, min(k + d - 1, k_iters - 1) - k)


@pytest.mark.parametrize("nstage", [3, 2])
def test_steady_state_steps_run_in_a_loop(nstage, monkeypatch):
    """K 3072 (24 steps): the loop covers (24 - D) // nstage iterations of nstage steps."""
    calls = []
    real = _scf_loop

    def spy(n_iter, init, body):
        calls.append(n_iter)
        return real(n_iter, init, body)

    monkeypatch.setitem(_traced_kernel.__globals__, "_scf_loop", spy)
    _trace(24, nstage)
    assert calls == [_loop_iters(24, nstage)] * 2  # once per traced wave group
    calls.clear()
    _trace(3, 3)  # too short for two iterations: fully unrolled
    assert calls == []


@pytest.mark.parametrize("k_iters", [1, 8, 24])
def test_tracer_sees_a_weakened_wait(k_iters, monkeypatch):
    """The checker is not vacuous: every top-of-step wait weakened by one LDS-DMA is a read of
    in-flight data (at K = 128 too, where the first wait is the only drain)."""
    assert not _hazards(_trace(k_iters, 3))
    real_wait = _waitcnt

    def weak(vmcnt=None, lgkmcnt=None):
        real_wait(vmcnt + 1 if vmcnt is not None else vmcnt, lgkmcnt)

    monkeypatch.setitem(_traced_kernel.__globals__, "_waitcnt", weak)
    assert any(" reads " in h for h in _hazards(_trace(k_iters, 3)))


def test_tracer_sees_a_missing_first_wait(monkeypatch):
    """K = 128 (one step): without the wait before the first barrier nothing drains step 0."""
    assert not _hazards(_trace(1, 3))
    monkeypatch.setitem(_traced_kernel.__globals__, "_waitcnt", lambda vmcnt=None, lgkmcnt=None: None)
    assert any(" reads " in h for h in _hazards(_trace(1, 3)))


@pytest.mark.parametrize("nstage", [3, 2])
def test_tracer_sees_a_dropped_barrier(nstage, monkeypatch):
    """A dropped barrier lets a refill overwrite a stage another wave group still reads, or a read
    run ahead of a fill."""
    assert not _hazards(_trace(24, nstage))
    real_bar = _barrier

    def skip_some(state={"n": 0}):  # noqa: B006
        state["n"] += 1
        if state["n"] % 7 != 3:
            real_bar()

    monkeypatch.setitem(_traced_kernel.__globals__, "_barrier", skip_some)
    assert any(" fills " in h or " reads " in h for h in _hazards(_trace(24, nstage)))


def test_every_fragment_read_is_fenced(monkeypatch):
    """The real ``_S2RFp6.load``: a sched_barrier follows each fragment's C0 + C1 reads, so the
    C1 reads of two fragments are never adjacent for LLVM to merge into a ds_read2."""
    events = []

    class _Joined:
        def shuffle(self, other, idx):
            events.append("join")
            return self

    monkeypatch.setattr(
        G._S2RFp6, "_ld", staticmethod(lambda p, off, n: events.append(("ld", n)) or _Joined())
    )
    monkeypatch.setattr(G, "rocdl", _NS(sched_barrier=lambda m: events.append("fence")))
    monkeypatch.setattr(G, "fx", _Fx(0))
    s2r = G._S2RFp6(_NS(c0=_NS(ptr=None), c1=_NS(ptr=None)), 0, G._NTA)
    assert len(s2r.load(1, 0)) == G._NTA
    assert events == [("ld", 16), ("ld", 8), "join", "fence"] * G._NTA


class _Addr:
    """A byte address in one LDS plane, as the fill computes it (ptrtoint + offsets)."""

    def __init__(self, plane, off=0):
        self.plane, self.off = plane, off

    def __add__(self, v):
        return _Addr(self.plane, self.off + v)


@pytest.mark.parametrize("stage", [0, 1, 2])
@pytest.mark.parametrize("wave", [0, 3, 7])
def test_fill_steps_land_in_their_plane(stage, wave, monkeypatch):
    """Step s of wave w moves KiB s * 8 + w of the unit: steps 0 and 1 are C0 (16 KiB per stage),
    step 2 is C1 (8 KiB per stage); the plane arrays are laid out stage after stage."""
    dsts = []
    fake = _Fx(0)
    fake.ptrtoint = staticmethod(lambda ptr: ptr)
    fake.inttoptr = staticmethod(lambda ty, addr: addr)
    fake.make_view = staticmethod(lambda addr, layout: addr)
    fake.copy = staticmethod(lambda atom, src, dst, soffset=None: dsts.append(dst))
    fake.slice = staticmethod(lambda *a: None)
    fake.make_layout = staticmethod(lambda *a: None)
    monkeypatch.setattr(G, "fx", fake)
    g2s = object.__new__(G._G2SFp6)
    g2s.wave_id, g2s.gl_offsets, g2s.g2lds_atom, g2s.LdsPtr_t = wave, [0, 0, 0], None, None
    g2s._src_div = lambda k_offset: (None, 0)
    planes = G._Planes(_NS(ptr=_Addr("c0")), _NS(ptr=_Addr("c1")))
    g2s.load_steps(planes, 0, stage * G._UNIT, (0, 1, 2))
    got = [(d.plane, d.off) for d in dsts]
    assert got == [
        ("c0", stage * 16384 + wave * 1024),
        ("c0", stage * 16384 + 8192 + wave * 1024),
        ("c1", stage * 8192 + wave * 1024),
    ]


# --------------------------------------------------------------------------------------
# gfx950: short K (where the prologue race showed), both stage counts, cold repeats bitwise
# --------------------------------------------------------------------------------------

import torch  # noqa: E402

_GPU = torch.cuda.is_available() and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


@pytest.mark.skipif(not _GPU, reason="needs gfx950")
@pytest.mark.parametrize("nstage", [3, 2])
@pytest.mark.parametrize("M,N,K", [(256, 256, 128), (2048, 2048, 128), (2048, 2048, 256), (2048, 2048, 384)])
def test_short_k_is_bitwise_reproducible_cold(M, N, K, nstage):
    g = torch.Generator().manual_seed(M + N + K + nstage)
    codes = lambda r: torch.randint(0, 64, (r, K), dtype=torch.uint8, generator=g)  # noqa: E731
    scales = lambda r: torch.randint(120, 135, (r, K // 32), dtype=torch.uint8, generator=g)  # noqa: E731
    a, sa = (t.cuda() for t in G.pack_mxfp6_c0c1_ref(codes(M), scales(M)))
    b, sb = (t.cuda() for t in G.pack_mxfp6_c0c1_ref(codes(N), scales(N)))
    c = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    k_iters = -(-K // 128)
    launch = G._get_launch(k_iters, 4, 8, 0, N % 256 == 0, nstage=nstage)
    n_tiles = -(-M // 256) * -(-N // 256)
    args = (
        a.view(torch.int8).view(-1, G._UNIT),
        b.view(torch.int8).view(-1, G._UNIT),
        c,
        sa.view(-1, G._SC_UNIT),
        sb.view(-1, G._SC_UNIT),
        sb.view(-1, G._SC_UNIT),  # the bias argument, unread without a bias
        M,
        N,
        n_tiles,
        torch.cuda.current_stream(),
    )
    launch(*args)
    torch.cuda.synchronize()
    first = c.clone()
    flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    bad = 0
    for _ in range(32):
        flush.zero_()
        c.fill_(float("nan"))
        launch(*args)
        torch.cuda.synchronize()
        bad += not torch.equal(c.view(torch.int16), first.view(torch.int16))
    assert bad == 0, f"{bad}/32 cold calls differ from the first"
