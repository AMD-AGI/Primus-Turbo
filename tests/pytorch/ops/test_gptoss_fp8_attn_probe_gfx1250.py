###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""numbug instrumentation of the GPT-OSS FP8 attention: the in-situ bias probe (fp8_attn_probe) and the census
(scheme2.record_attn / check_attn).
  * the probe dump (DBG_OPS 2 = DBGM 3) leaves every output bit unchanged, for every scheme and both layer kinds;
  * dump layout: each chained product's dumped fp32 result matches the fp64 product of its dumped operands, and each
    single product's value (probe WMMA + sigma map) matches fp64 (a wrong offset / sign gives O(1) errors);
  * end to end through GptOssSinkAttnFp8Func on a probe step (B 2, 16 heads, 2 KV heads, S 4096 -> sub-problem b 0,
    KV head 0, S_p 2048): a record per product, the replay equals the training call bit for bit (repro gate), the
    plain replay shows the negative floor bias (z_tile <= -5) and Scheme 4 none (|z_tile| <= 3);
  * census: one record per call and pass with the scheme label; check_attn flags a missing layer; a plain call in a
    Scheme 4 arm raises at the call.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="gfx1250 FP8 attention kernels",
)

if torch.cuda.is_available():
    from primus_turbo.pytorch.ops import scheme2
    from primus_turbo.triton.attention import fp8_attn_probe as fp
    from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as fa

NAMES = ("o", "lse", "dq", "dk", "dv", "dsink")
D = 64


@pytest.fixture
def env():
    keys = ("SCH", "DS_ROW", "QK_SIG", "CAP", "DBG", "DBG_FS", "DBG_NODPS", "DBG_OPS", "LSUM_FULL")
    old = {k: getattr(fa, k) for k in keys}
    s2 = dict(PROBE=dict(scheme2.PROBE), LOG=dict(scheme2.LOG), ATTN_EXPECT=dict(scheme2.ATTN_EXPECT))
    s2v = dict(SCHEME=scheme2.SCHEME, COUNT=scheme2.COUNT)
    fpv = dict(STRICT=fp.STRICT, PROBE_S=fp.PROBE_S)
    yield
    for k, v in old.items():
        setattr(fa, k, v)
    for k, v in s2.items():
        getattr(scheme2, k).clear()
        getattr(scheme2, k).update(v)
    for k, v in s2v.items():
        setattr(scheme2, k, v)
    for k, v in fpv.items():
        setattr(fp, k, v)


def _inputs(B, S, H, HK, seed=0, grad=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((B, S, H, D), device="cuda", generator=g) * torch.linspace(0.25, 3.0, H, device="cuda")[None, None, :, None]
    k = torch.randn((B, S, HK, D), device="cuda", generator=g)
    v = torch.randn((B, S, HK, D), device="cuda", generator=g)
    do = torch.randn((B, S, H, D), device="cuda", generator=g) * 1e-3
    sink = torch.randn((H,), device="cuda", generator=g)
    q, k, v, do = (x.bfloat16() for x in (q, k, v, do))
    if grad:
        q, k, v, sink = (x.requires_grad_(True) for x in (q, k, v, sink))
    return q, k, v, do, sink


def _step(q, k, v, do, sink, win, st):
    sm = D ** -0.5
    o, lse, q8, k8, v8, sc, _ = fa.fp8_attn_fwd(q, k, v, sink, sm, (win, 0), st)
    dq, dk, dv, dsink = fa.fp8_attn_bwd(do, q8, k8, v8, o, lse, sc, sink, sm, (win, 0), st)
    torch.cuda.synchronize()
    return dict(o=o, lse=lse, dq=dq, dk=dk, dv=dv, dsink=dsink)


def _clone_state(st):
    s2 = fa.Fp8AttnState(layer=st.seed.layer)
    s2.deq = st.deq.clone()
    s2.seed.ctr, s2.seed.word = st.seed.ctr.clone(), st.seed.word.clone()
    s2.q_init, s2.do_init, s2.kv_init = st.q_init, st.do_init, st.kv_init
    return s2


def _bad(a, b):
    return int((a.float().contiguous().view(torch.int32) != b.float().contiguous().view(torch.int32)).sum())


def _warm(q, k, v, do, sink, win, sch):
    if sch:
        fa.install_hooks()
    fa.SCH = sch
    st = fa.Fp8AttnState(layer=0)
    _step(q, k, v, do, sink, win, st)   # call 1: current scaling; afterwards the delayed scales of the steady state
    return st


@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("sch", [0, 1, 4])
def test_probe_dump_leaves_outputs_unchanged(env, win, sch):
    q, k, v, do, sink = _inputs(1, 1024, 8, 1)
    st = _warm(q, k, v, do, sink, win, sch)
    a, b = _clone_state(st), _clone_state(st)
    ref = _step(q, k, v, do, sink, win, a)
    fa.DBG, fa.DBG_OPS = {}, 2
    out = _step(q, k, v, do, sink, win, b)
    assert set(fa.DBG) == {"fwd", "dkdv", "dq"}
    assert {n: _bad(out[n], ref[n]) for n in NAMES} == {n: 0 for n in NAMES}


@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("sch", [0, 1, 4])
@pytest.mark.parametrize("lsum", [2, 1])
def test_probe_dump_layout(env, win, sch, lsum):
    """relative rms error of every product vs fp64 of its dumped operands: ~1e-5 .. 1e-3 (WMMA rounding; the plain
    arm's floor bias accumulates over the dK / dV query steps); a misplaced or mis-signed dump block gives O(1)."""
    if win >= 0 and lsum != 2:
        pytest.skip("the window layer does not read A4_LSUM_FULL")
    fa.LSUM_FULL = lsum   # 2: p8 (default), 1: dot (the P8 x ones product, probed as Psum)
    q, k, v, do, sink = _inputs(1, 1024, 8, 1)
    st = _warm(q, k, v, do, sink, win, sch)
    scheme2.PROBE.update(on=True, layers={0}, done=set(), out=[])
    fp.PROBE_S = 1024
    nb = fp.begin(q, k, v, sink, D ** -0.5, (win, 0), st)
    assert nb is not None
    fa.NB_QUIET[0] += 1
    try:
        r = fp._replay(nb, do.contiguous(), sch, 0)
        ch = fp._chained(nb, r)
        single = fp._single(nb, r)
    finally:
        fa.NB_QUIET[0] -= 1
    want = {"PV", "dV", "dK", "dQ"} | ({"Psum"} if win < 0 and fa.LSUM_FULL == 1 else set())
    assert {p for p in ch if "@" not in p} == want
    for p, (e, ref, tile, _) in ch.items():
        rel = float(e.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        assert rel < 1e-2, (p, rel)
    assert set(single) == {"QK", "QK_dkdv", "QK_dq", "dP_dkdv", "dP_dq"}
    for p, (ks, ps, kap) in single.items():
        assert ks["rms"] < 1e-3 and ps["rms"] < 1e-3, (p, ks, ps)


def _megatron_qkv(mixed, H, HK):
    """q / k / v as Megatron + PrimusTurboAttention hand them over: the fused QKV projection [S, B, HK, (G + 2) D]
    (sbhd), q reshaped (a copy), K a fresh tensor (RoPE), V a view of the projection; bshd views. K and V then have
    unequal strides, so fp8_attn_fwd quantizes them with current scales on every call (kv_init stays off)."""
    S, B = mixed.shape[:2]
    G = H // HK
    q = mixed[..., : G * D].reshape(S, B, H, D)
    k = mixed[..., G * D:(G + 1) * D] * 1.0
    v = mixed[..., (G + 1) * D:]
    return tuple(t.permute(1, 0, 2, 3) for t in (q, k, v))


@pytest.mark.parametrize("layout", ["bshd", "megatron"])
@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("sch", [0, 4])
@pytest.mark.parametrize("lsum", [2, 1])
def test_probe_end_to_end(env, win, sch, layout, lsum):
    if win >= 0 and lsum != 2:
        pytest.skip("the window layer does not read A4_LSUM_FULL")
    fa.LSUM_FULL = lsum   # 2: p8 (default), 1: dot (the P8 x ones product, probed as Psum)
    B, S, H, HK = 2, 4096, 16, 2
    q, k, v, do, sink = _inputs(B, S, H, HK, grad=True)
    if layout == "megatron":
        mixed = torch.cat([q.detach().view(B, S, HK, H // HK * D), k.detach(), v.detach()], -1)
        mixed = mixed.transpose(0, 1).contiguous().requires_grad_(True)
    if sch:
        fa.install_hooks()
    fa.SCH = sch
    fp.STRICT, fp.PROBE_S = True, 2048
    st = fa.Fp8AttnState(layer=0)

    def call():
        qkv = (q, k, v) if layout == "bshd" else _megatron_qkv(mixed, H, HK)
        o = fa.gptoss_sink_attn_fp8(*qkv, sink, None, (win, 0), out_sbhd=layout == "megatron", state=st)
        o.backward(do)
        torch.cuda.synchronize()

    call()   # first call of the layer: current scales, not probed
    assert st.kv_init == (layout == "bshd")   # Megatron's K / V: current scales on every call
    scheme2.PROBE.update(on=True, layers={0}, done=set(), out=[])
    call()
    recs = [r for r in scheme2.PROBE["out"] if r["kind"] == "attn"]
    assert not [r for r in recs if "error" in r], recs
    want = {"QK", "PV", "QK_dkdv", "dP_dkdv", "dV", "dK", "QK_dq", "dP_dq", "dQ"}
    if win < 0 and fa.LSUM_FULL == 1:
        want.add("Psum")
    assert {r["gemm"] for r in recs} == want
    assert all(r["repro"]["ok"] for r in recs), recs[0]["repro"]
    for r in recs:
        if r["gemm"] != "Psum":
            assert r["plain_rerun"]["z_tile"] <= fp.Z_CTRL, (r["gemm"], r["plain_rerun"])
        if sch == 4 and r["gemm"] == "Psum":
            # measured gap (10 seeds): Scheme 4 leaves kappa ~ -2e-9 relative on the P8 x ones row sum (plain ~ -1e-7),
            # pooled kappa z ~ -12, also against the correctly rounded fp32 chain; A4_LSUM_FULL=p8 has no such product
            assert abs(r["kappa"]["bias"]) < 0.1 * abs(r["plain_rerun"]["bias"]), (r["kappa"], r["plain_rerun"])
        elif sch == 4:
            assert r["verdict"] in ("pass", "weak-control"), (r["gemm"], r["kernel"], r.get("kappa"))
    # probe once per layer and step
    scheme2.PROBE["out"] = []
    call()
    assert scheme2.PROBE["out"] == []


def test_census(env):
    fa.install_hooks()
    fa.SCH = 4
    scheme2.SCHEME, scheme2.COUNT = "s4", True
    scheme2.LOG["on"], scheme2.LOG["attn"] = True, []
    scheme2.ATTN_EXPECT["layers"] = {0: -1, 1: 128}
    q, k, v, do, sink = _inputs(1, 1024, 8, 1)
    sts = {0: fa.Fp8AttnState(layer=0), 1: fa.Fp8AttnState(layer=1)}
    for layer, win in ((0, -1), (1, 128)):
        _step(q, k, v, do, sink, win, sts[layer])
    calls = scheme2.LOG["attn"]
    errs, summ = scheme2.check_attn(calls)
    assert errs == [] and summ["per_call_scheme"] == {"s4": 4} and summ["counts"] == {"fwd": 2, "bwd": 2}, (errs, summ)
    scheme2.ATTN_EXPECT["layers"] = {0: -1, 1: 128, 2: -1}
    errs, _ = scheme2.check_attn(calls)
    assert any("no FP8 attention call in layers [2]" in e for e in errs), errs
    fa.SCH = 0
    with pytest.raises(RuntimeError, match="ran plain"):
        _step(q, k, v, do, sink, -1, fa.Fp8AttnState(layer=0))
