###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""GPT-OSS FP8 sink attention (primus_turbo/triton/attention/gptoss_sink_attn_fp8.py) under the sign schemes and the
per-row dS scale (fp8_attn_signs):
  * plain: the default launches (the _s4 kernels at SCH 0) equal the original plain kernels bit for bit, with the
    per-row dS scale off; with it on, dQ / dK move closer to an fp64 reference;
  * Scheme 4 = sigma F(sigma .) per program tile: every output tile of a Scheme 4 call equals, bit for bit, the same
    tile of the call with every sigma forced to the tile's sigma (+1: Scheme 1, -1), sigma from a torch replica of
    the kernel hash and the call's seed word;
  * Scheme 1 / 4 stay as accurate as plain (fp64 reference);
  * the seed word: derived from scheme2's device seed and advanced once per call; a CUDA-graph replay draws new
    signs and equals an eager call from the same state;
  * strictness: every launch of a Scheme 1 / 4 call is a signed kernel (supported() refuses the rest), and the
    attention scheme follows the GEMM scheme.
"""
import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="gfx1250 FP8 attention kernels",
)

if torch.cuda.is_available():
    from primus_turbo.pytorch.ops import scheme2
    from primus_turbo.triton.attention import fp8_attn_signs as signs
    from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as fa

M32 = 0xFFFFFFFF
NAMES = ("o", "lse", "dq", "dk", "dv", "dsink")
H, HK, D = 8, 1, 64


@pytest.fixture
def mod_state():
    """module settings a test changes (scheme, dS scale, debug hooks), restored afterwards."""
    keys = ("SCH", "DS_ROW", "QK_SIG", "LEGACY", "CAP", "DBG", "DBG_FS", "DBG_NODPS", "DBG_OPS", "DELTA_DO8",
            "DO_CURRENT", "LSUM_FULL")
    old = {k: getattr(fa, k) for k in keys}
    yield fa
    for k, v in old.items():
        setattr(fa, k, v)


def _inputs(S, seed=0, spread=False):
    """heads from diffuse to sharp attention; spread: instead, the same attention sharpness on every head and dO
    magnitudes 1 .. 1e-4 across the heads, so the dS rows of most heads sit far below the tensor amax (the per-tensor
    dS scale's weak point)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((1, S, H, D), device="cuda", generator=g)
    if not spread:
        q = q * torch.linspace(0.25, 3.0, H, device="cuda")[None, None, :, None]
    k = torch.randn((1, S, HK, D), device="cuda", generator=g)
    v = torch.randn((1, S, HK, D), device="cuda", generator=g)
    do = torch.randn((1, S, H, D), device="cuda", generator=g) * 1e-3
    if spread:
        do = do * torch.logspace(0, -4, H, device="cuda")[None, None, :, None]
    sink = torch.randn((H,), device="cuda", generator=g)
    return [x.bfloat16() for x in (q, k, v, do)] + [sink.float()]


def _step(q, k, v, do, sink, win, st):
    sm = D ** -0.5
    o, lse, q8, k8, v8, sc, _ = fa.fp8_attn_fwd(q, k, v, sink, sm, (win, 0), st)
    dq, dk, dv, dsink = fa.fp8_attn_bwd(do, q8, k8, v8, o, lse, sc, sink, sm, (win, 0), st)
    return dict(o=o, lse=lse, dq=dq, dk=dk, dv=dv, dsink=dsink, sc=sc, q8=q8, k8=k8, v8=v8)


def _run(q, k, v, do, sink, win, ncalls=2, st=None):
    st = st or fa.Fp8AttnState(layer=0)
    for _ in range(ncalls):   # call 1: current scaling; call 2: the delayed scales of the training steady state
        r = _step(q, k, v, do, sink, win, st)
    torch.cuda.synchronize()
    return r


def _bad(a, b):
    return int((a.float().contiguous().view(torch.int32) != b.float().contiguous().view(torch.int32)).sum())


def _ref(q, k, v, do, sink, win):
    """fp64 sink attention and its gradients."""
    S = q.shape[1]
    qq, kk, vv = (x[0].double().requires_grad_(True) for x in (q, k, v))
    ss = sink.double().requires_grad_(True)
    kr, vr = kk.repeat_interleave(H // HK, 1), vv.repeat_interleave(H // HK, 1)
    s = torch.einsum("qhd,khd->hqk", qq, kr) * D ** -0.5
    i = torch.arange(S, device="cuda")
    m = i[None, :] <= i[:, None]
    if win >= 0:
        m &= i[None, :] >= i[:, None] - win
    s = s.masked_fill(~m[None], float("-inf"))
    s = torch.cat([s, ss[:, None, None].expand(H, S, 1)], dim=2)
    o = torch.einsum("hqk,khd->qhd", torch.softmax(s, dim=2)[:, :, :S], vr)
    o.backward(do[0].double())
    return dict(o=o.detach(), dq=qq.grad, dk=kk.grad, dv=vv.grad, dsink=ss.grad)


def _rel(x, y):
    x = x[0] if x.dim() == 4 else x
    return float((x.double() - y).norm() / y.norm())


# ------------------------------------------------------------------ plain
@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("dq8", [False, True])
def test_plain_equals_original_kernels(mod_state, win, dq8):
    q, k, v, do, sink = _inputs(512)
    fa.SCH, fa.DS_ROW, fa.DELTA_DO8 = 0, False, dq8
    fa.LSUM_FULL = 1   # the original kernels' row sum: P8 x ones
    fa.LEGACY = True
    ref = _run(q, k, v, do, sink, win)
    fa.LEGACY = False
    out = _run(q, k, v, do, sink, win)
    assert {n: _bad(out[n], ref[n]) for n in NAMES} == {n: 0 for n in NAMES}


@pytest.mark.parametrize("win", [-1, 128])
def test_ds_row_scale_accuracy(mod_state, win):
    """per-row dS scale vs the per-tensor one, fp64 reference: O / dV / dsink unchanged (no dS in their path), dQ of
    every head and dK at least as accurate, and dQ of the small-dO heads (dS far below the tensor amax) much better."""
    q, k, v, do, sink = _inputs(1024, spread=True)
    r64 = _ref(q, k, v, do, sink, win)
    fa.SCH, fa.DELTA_DO8 = 0, False   # the bars were set on the bf16 dO's delta
    err, dqh = {}, {}
    for ds_row in (False, True):
        fa.DS_ROW = ds_row
        out = _run(q, k, v, do, sink, win)
        err[ds_row] = {n: _rel(out[n], r64[n]) for n in ("o", "dq", "dk", "dv", "dsink")}
        dqh[ds_row] = [_rel(out["dq"][0][:, h], r64["dq"][:, h]) for h in range(H)]
    for n in ("o", "dv", "dsink"):
        assert err[True][n] == err[False][n], (n, err)
    assert err[True]["dk"] <= err[False]["dk"] * 1.02, err
    for h in range(H):
        assert dqh[True][h] <= dqh[False][h] * 1.02, (h, dqh)
    assert dqh[True][-1] < 0.5 * dqh[False][-1], dqh


# ------------------------------------------------------------------ Scheme 1 / 4 accuracy
@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("sch", [1, 4])
def test_scheme_accuracy_vs_plain(mod_state, win, sch):
    q, k, v, do, sink = _inputs(1024)
    r64 = _ref(q, k, v, do, sink, win)
    fa.install_hooks()
    fa.SCH = 0
    p = _run(q, k, v, do, sink, win)
    fa.SCH = sch
    s = _run(q, k, v, do, sink, win)
    for n in ("o", "dq", "dk", "dv", "dsink"):
        assert torch.isfinite(s[n]).all(), n
        assert _rel(s[n], r64[n]) <= _rel(p[n], r64[n]) * 1.1 + 1e-4, n


# ------------------------------------------------------------------ delta of the dequantized dO8 (A4_DELTA_DO8)
def _sharp_inputs(S, means, seed=0):
    """one dominant key per 128-key window (spike logit 16 over N(0, 1) logits: max P ~ 0.998 in the window layer),
    optionally V / dO channel means: dS = P (dP - delta) cancels to (1 - max P) |dO| |V|."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((1, S, H, D), device="cuda", generator=g)
    k = torch.randn((1, S, HK, D), device="cuda", generator=g)
    a = (16.0 * D ** 0.5) ** 0.5
    q[..., 3] = a
    k[..., 3] = a * (torch.arange(S, device="cuda") % 128 == 0).float()[None, :, None]
    v = torch.randn((1, S, HK, D), device="cuda", generator=g)
    do = torch.randn((1, S, H, D), device="cuda", generator=g)
    if means:
        v = v + 2.0 * torch.randn((1, 1, 1, D), device="cuda", generator=g)
        do = do + 2.0 * torch.randn((1, 1, 1, D), device="cuda", generator=g)
    sink = torch.randn((H,), device="cuda", generator=g)
    return [x.bfloat16() for x in (q, k, v, do * 1e-3)] + [sink.float()]


@pytest.mark.parametrize("env,want", [(None, True), ("1", True), ("0", False)])
def test_delta_do8_default_on(env, want):
    """dS's delta of dO8 is the default; A4_DELTA_DO8=0 restores the bf16 dO's delta."""
    e = {k: v for k, v in os.environ.items() if k != "A4_DELTA_DO8"}
    if env is not None:
        e["A4_DELTA_DO8"] = env
    code = "from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as fa; print(fa.DELTA_DO8)"
    p = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip().splitlines()[-1] == str(want)


@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("sch", [0, 4])
def test_delta_do8_scope(mod_state, win, sch):
    """A4_DELTA_DO8 changes dS's delta only: O, lse, dV and the sink gradient (bf16 delta) are bit-equal, dQ / dK move."""
    q, k, v, do, sink = _inputs(512, seed=3)
    fa.install_hooks()
    fa.SCH = sch
    out = {}
    for dq8 in (False, True):
        fa.DELTA_DO8 = dq8
        out[dq8] = _run(q, k, v, do, sink, win)
    for n in ("o", "lse", "dv", "dsink"):
        assert _bad(out[True][n], out[False][n]) == 0, n
    for n in ("dq", "dk"):
        assert _bad(out[True][n], out[False][n]) > 0, n


@pytest.mark.parametrize("means", [False, True])
@pytest.mark.parametrize("sch", [0, 4])
def test_delta_do8_sharp_heads(mod_state, sch, means):
    """near one-hot window rows (fp64 reference): with delta of the bf16 dO, dQ / dK carry the dO cast error that
    dP - delta no longer cancels (error above the gradient); delta of dO8 removes it. With V / dO channel means dK keeps
    a part that scales with the flushed non-top P8 mass (sum_rest P_j V_j missing from O): as small as the gradient."""
    q, k, v, do, sink = _sharp_inputs(1024, means)
    r64 = _ref(q, k, v, do, sink, 128)
    fa.install_hooks()
    fa.SCH = sch
    err = {}
    for dq8 in (False, True):
        fa.DELTA_DO8 = dq8
        out = _run(q, k, v, do, sink, 128)
        err[dq8] = {n: _rel(out[n], r64[n]) for n in ("o", "dq", "dk", "dv")}
    assert err[False]["dq"] > 1.0, err
    assert err[True]["dq"] < 0.15 * err[False]["dq"], err
    assert err[True]["dk"] < (0.9 if means else 0.2) * err[False]["dk"], err
    assert err[True]["o"] == err[False]["o"] and err[True]["dv"] == err[False]["dv"], err


@pytest.mark.parametrize("win", [-1, 128])
def test_delta_do8_diffuse_accuracy(mod_state, win):
    """diffuse heads (the default inputs): delta of dO8 is as accurate as of the bf16 dO (fp64 reference)."""
    q, k, v, do, sink = _inputs(1024)
    r64 = _ref(q, k, v, do, sink, win)
    fa.install_hooks()
    fa.SCH = 4
    err = {}
    for dq8 in (False, True):
        fa.DELTA_DO8 = dq8
        out = _run(q, k, v, do, sink, win)
        err[dq8] = {n: _rel(out[n], r64[n]) for n in ("dq", "dk", "dsink")}
    for n in ("dq", "dk", "dsink"):
        assert err[True][n] <= err[False][n] * 1.05 + 1e-4, (n, err)


# ------------------------------------------------------------------ full-causal row sum (A4_LSUM_FULL)
@pytest.mark.parametrize("env,want", [
    (dict(), 2), (dict(A4_LSUM_FULL="dot"), 1), (dict(A4_LSUM_FULL="p"), 0), (dict(A4_LSUM_FULL="p8"), 2),
    (dict(GPTOSS_FP8_ATTN_SUM_DOT="0"), 0),
])
def test_lsum_full_default(env, want):
    """the exact p8 row sum by default; dot and p stay selectable."""
    e = {k: v for k, v in os.environ.items() if k not in ("A4_LSUM_FULL", "GPTOSS_FP8_ATTN_SUM_DOT")}
    e.update(env)
    code = "from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as f; print(f.LSUM_FULL)"
    p = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    assert int(p.stdout.strip().splitlines()[-1]) == want


@pytest.mark.parametrize("sch", [0, 4])
def test_lsum_full_modes_accuracy(mod_state, sch):
    """p8 / dot / p on a full-causal layer: same accuracy within 10% (fp64); the window layer does not read the knob."""
    q, k, v, do, sink = _inputs(1024, seed=6)
    r64 = _ref(q, k, v, do, sink, -1)
    fa.install_hooks()
    fa.SCH = sch
    err, win = {}, {}
    for m in (0, 1, 2):
        fa.LSUM_FULL = m
        out = _run(q, k, v, do, sink, -1)
        err[m] = {n: _rel(out[n], r64[n]) for n in ("o", "dq", "dk", "dv")}
        win[m] = _run(q, k, v, do, sink, 128)
    for n in ("o", "dq", "dk", "dv"):
        e = [err[m][n] for m in (0, 1, 2)]
        assert max(e) <= 1.1 * min(e) + 1e-4, (n, err)
    for n in NAMES:
        assert _bad(win[1][n], win[2][n]) == 0 and _bad(win[0][n], win[2][n]) == 0, n


# ------------------------------------------------------------------ current dO scale (A4_DO_CURRENT)
def _burst_do(do, f=40.0, ntok=4, seed=7):
    """a heavy-tailed gradient burst: ntok tokens' dO times f (most of dO's energy)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    idx = torch.randperm(do.shape[1], device="cuda", generator=g)[:ntok]
    out = do.float().clone()
    out[:, idx] *= f
    return out.bfloat16()


@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("sch", [0, 4])
def test_do_current_steady_bit_equal(mod_state, win, sch):
    """A4_DO_CURRENT with the same inputs twice (dO amax unchanged): the current scale equals the delayed one, every
    output is bit-equal to the knob off; the call's dO scale is its own amax / 448."""
    q, k, v, do, sink = _inputs(512, seed=4)
    fa.install_hooks()
    fa.SCH = sch
    out = {}
    for cur in (False, True):
        fa.DO_CURRENT = cur
        out[cur] = _run(q, k, v, do, sink, win)
    for n in NAMES:
        assert _bad(out[True][n], out[False][n]) == 0, n
    assert out[True]["sc"][3].item() == (do.float().abs().max() / 448.0).item()


@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("sch", [0, 4])
def test_do_current_burst_accuracy(mod_state, win, sch):
    """a dO burst after a steady call (4 tokens x 40): the delayed dO scale clamps the burst at 448, so dV and, through
    dS, dQ / dK lose most of the gradient; the current scale keeps them at the steady call's accuracy (fp64)."""
    q, k, v, do, sink = _inputs(1024, seed=5)
    dob = _burst_do(do)
    r64, r64s = _ref(q, k, v, dob, sink, win), _ref(q, k, v, do, sink, win)
    fa.install_hooks()
    fa.SCH = sch
    err = {}
    for cur in (False, True):
        fa.DO_CURRENT = cur
        st = fa.Fp8AttnState(layer=0)
        _step(q, k, v, do, sink, win, st)
        out = _step(q, k, v, dob, sink, win, st)
        torch.cuda.synchronize()
        err[cur] = {n: _rel(out[n], r64[n]) for n in ("dq", "dk", "dv", "dsink")}
    steady = {n: _rel(_run(q, k, v, do, sink, win)[n], r64s[n]) for n in ("dq", "dk", "dv")}
    assert err[False]["dv"] > 0.3, err
    for n in ("dq", "dk", "dv"):
        assert err[True][n] <= 1.5 * steady[n] + 1e-3, (n, err, steady)
    assert err[True]["dsink"] == err[False]["dsink"], err


# ------------------------------------------------------------------ Scheme 4 definition
def _fmix(x):
    return scheme2._fmix_t(x)


def _sigma(word, salt, tkey):
    """torch replica of the kernel tile sign: +1 / -1 per tile key (int64 tensor)."""
    ps = _fmix(torch.tensor(_fmix(torch.tensor(word & M32)).item() ^ salt))
    h = _fmix(ps ^ _fmix(tkey))
    return 1 - 2 * (h & 1)


def _bwd(r, do, sink, win, st, fs):
    fa.DBG_FS = fs
    sm = D ** -0.5
    out = fa.fp8_attn_bwd(do, r["q8"], r["k8"], r["v8"], r["o"], r["lse"], r["sc"].clone(), sink, sm, (win, 0), st)
    torch.cuda.synchronize()
    return dict(zip(("dq", "dk", "dv", "dsink"), out))


def _clone_state(st):
    s2 = fa.Fp8AttnState(layer=st.seed.layer)
    s2.deq = st.deq.clone()
    s2.seed.ctr, s2.seed.word = st.seed.ctr.clone(), st.seed.word.clone()
    s2.q_init, s2.do_init, s2.kv_init = st.q_init, st.do_init, st.kv_init
    return s2


@pytest.mark.parametrize("qk", [False, True])
@pytest.mark.parametrize("ds_row", [False, True])
@pytest.mark.parametrize("win", [-1, 128])
def test_scheme4_is_sigma_scheme1_per_tile(mod_state, win, ds_row, qk):
    """Scheme 4 = sigma F(sigma .) per program tile: with random sigma, every output tile equals the same tile of the
    run with every sigma forced to +1 (DBG_FS 1) or -1 (DBG_FS 2), picked by the replica of the tile hash. An output
    depends on the sigma of every product in its chain, each from its own salt (same tile key), so the check covers
    the tiles whose sigmas agree (qk: Q K^T carries sigma too, the default)."""
    S = 1024
    q, k, v, do, sink = _inputs(S, seed=1)
    fa.install_hooks()
    fa.SCH, fa.DS_ROW, fa.QK_SIG = 4, ds_row, qk
    assert signs.SGRAN == 1, "the test covers the default tile granularity"
    st = fa.Fp8AttnState(layer=3)
    _run(q, k, v, do, sink, win, ncalls=1, st=st)   # steady delayed scales
    word = None
    fwd = {}
    for fs in (0, 1, 2):
        fa.DBG_FS = fs
        s2 = _clone_state(st)
        fwd[fs] = _step(q, k, v, do, sink, win, s2)
        torch.cuda.synchronize()
        w = int(fwd[fs]["sc"].view(torch.int32)[4])
        word = w if fs == 0 else word
    fa.DBG_FS = 0

    def sig(salts, tk):   # the common sigma of the salts per tile, 0 where they disagree
        s_ = [_sigma(word, signs.SALTS[x], tk) for x in salts]
        return torch.where(torch.stack(s_).eq(s_[0]).all(0), s_[0], 0)

    fsalts = ("PV", "QKF") if qk else ("PV",)
    nmbf = S // (fa.CFG["fwd_full"][0] if win < 0 else fa.CFG["fwd_win_packed"][0])
    if win < 0:   # per-head forward: tile = BLOCK_M query rows of one head
        tk = torch.arange(H)[:, None] * nmbf + torch.arange(nmbf)[None, :]      # [H, tiles]
        sg = sig(fsalts, tk).repeat_interleave(S // nmbf, 1).T                 # [S, H]
    else:         # GQA-packed window forward: tile = BR query rows of the G heads of one kv head
        sg = sig(fsalts, torch.arange(nmbf)).repeat_interleave(S // nmbf)[:, None].expand(S, H)
    assert (sg > 0).any() and (sg < 0).any()
    sg = sg.cuda()
    for fs, sel in ((1, sg > 0), (2, sg < 0)):
        assert _bad(fwd[0]["o"][0][sel], fwd[fs]["o"][0][sel]) == 0, fs
        assert _bad(fwd[0]["lse"][0][sel.T], fwd[fs]["lse"][0][sel.T]) == 0, fs
    # backward, all from the Scheme 4 forward of fs 0
    r = fwd[0]
    b = {fs: _bwd(r, do, sink, win, _clone_state(st), fs) for fs in (0, 1, 2)}
    dkv = fa.CFG["dkdv_packed_win" if win >= 0 else "dkdv_packed_full"]
    dqc = fa.CFG["dq_packed_win" if win >= 0 else "dq_packed_full"]
    nnb, nmb = S // dkv[1], S // dqc[0]
    qkb, qkq = (("QKB",), ("QKQ",)) if qk else ((), ())
    checks = (("dv", sig(("DKV",) + qkb, torch.arange(nnb)).repeat_interleave(dkv[1])),
              ("dk", sig(("DKV", "DPB") + qkb, torch.arange(nnb)).repeat_interleave(dkv[1])),
              ("dq", sig(("DQ",) + qkq, torch.arange(nmb)).repeat_interleave(dqc[0])))
    for n, s_ in checks:
        assert (s_ != 0).any(), n
        s_ = s_.cuda()
        for fs, sel in ((1, s_ > 0), (2, s_ < 0)):
            assert _bad(b[0][n][0][sel], b[fs][n][0][sel]) == 0, (n, fs)


# ------------------------------------------------------------------ seed word, graphs
def test_seed_word_derivation(mod_state):
    scheme2.set_dseed(0x1234567)
    cs = signs.CallSeed(layer=5)
    cs.ensure(torch.device("cuda", torch.cuda.current_device()))
    key = signs.layer_key(5)
    words = [int(cs.next(torch.device("cuda", torch.cuda.current_device())).item()) for _ in range(3)]
    assert words == [signs.seed_word_ref(0x1234567, key, c) for c in range(3)]
    assert int(cs.ctr.item()) == 3
    scheme2.set_dseed(0x7654321)
    w = int(cs.next(torch.device("cuda", torch.cuda.current_device())).item())
    assert w == signs.seed_word_ref(0x7654321, key, 3)
    assert signs.layer_key(5) != signs.layer_key(6)


@pytest.mark.parametrize("win", [-1, 128])
@pytest.mark.parametrize("dq8,cur", [(False, False), (True, False), (True, True)])
def test_graph_replay_matches_eager(mod_state, win, dq8, cur):
    q, k, v, do, sink = _inputs(512, seed=2)
    fa.install_hooks()
    fa.SCH = 4
    fa.DELTA_DO8 = dq8
    fa.DO_CURRENT = cur
    scheme2.set_dseed(11)
    st = fa.Fp8AttnState(layer=1)
    for _ in range(2):
        _step(q, k, v, do, sink, win, st)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _step(q, k, v, do, sink, win, st)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    sq, sk, sv, sdo = (x.clone() for x in (q, k, v, do))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _step(sq, sk, sv, sdo, sink, win, st)
    prev = None
    for r in range(3):
        nq, nk, nv, ndo, _ = _inputs(512, seed=10 + r)
        for dst, src in ((sq, nq), (sk, nk), (sv, nv), (sdo, ndo)):
            dst.copy_(src)
        scheme2.set_dseed(100 + r)
        pre = _clone_state(st)
        c0 = int(st.seed.ctr.item())
        g.replay()
        torch.cuda.synchronize()
        assert int(st.seed.ctr.item()) == c0 + 1
        gr = {n: out[n].clone() for n in NAMES}
        word = int(out["sc"].view(torch.int32)[4])
        ea = _step(nq, nk, nv, ndo, sink, win, pre)
        torch.cuda.synchronize()
        assert {n: _bad(gr[n], ea[n]) for n in NAMES} == {n: 0 for n in NAMES}
        assert word == signs.seed_word_ref(100 + r, signs.layer_key(1), c0)
        if prev is not None:   # new inputs and new signs: every output moves
            assert all(_bad(gr[n], prev[n]) > 0 for n in ("o", "dq", "dk", "dv"))
        prev = gr


# ------------------------------------------------------------------ strictness
def test_scheme4_refuses_plain_only_launches(mod_state):
    q, k, v, do, sink = _inputs(512)
    fa.SCH = 4
    assert fa.supported(q, k, v, True, (-1, 0)) is None
    q3 = q[:, :, :6]   # GQA group 6: no packed kernel
    k3 = k
    assert "Scheme 4" in (fa.supported(q3, k3, k3, True, (-1, 0)) or "")
    fa.LEGACY = True
    assert "Scheme 4" in (fa.supported(q, k, v, True, (-1, 0)) or "")
    with pytest.raises(RuntimeError, match="Scheme 4"):
        _step(q, k, v, do, sink, -1, fa.Fp8AttnState())


@pytest.mark.parametrize("env,ok", [
    (dict(NUMBUG_SCHEME="s4"), "s4"), (dict(NUMBUG_SCHEME="s1"), "s1"), (dict(), "plain"),
    (dict(NUMBUG_SCHEME="s1", A4_SCHEME="s4"), None), (dict(NUMBUG_SCHEME="s3"), None),
    (dict(NUMBUG_SCHEME="s1", A4_SCHEME="s4", A4_SCHEME_MIXED="1"), "s4"),
])
def test_scheme_follows_gemm_scheme(env, ok):
    e = {k: v for k, v in os.environ.items() if k not in ("NUMBUG_SCHEME", "A4_SCHEME", "A4_SCHEME_MIXED")}
    e.update(env)
    code = "from primus_turbo.triton.attention import fp8_attn_signs as s; print(s.SCHEME)"
    p = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=600)
    if ok is None:
        assert p.returncode != 0 and "FP8 attention" in p.stderr
    else:
        assert p.returncode == 0, p.stderr
        assert p.stdout.strip().splitlines()[-1] == ok


_HOOK_PROBE = """
import json, torch
from primus_turbo.triton.attention import fp8_attn_signs as s, gptoss_sink_attn_fp8 as fa
q = torch.randn((1, 512, 8, 64), device="cuda").bfloat16()
k, v = (torch.randn((1, 512, 1, 64), device="cuda").bfloat16() for _ in range(2))
st = fa.Fp8AttnState()
o, lse, q8, k8, v8, sc, _ = fa.fp8_attn_fwd(q, k, v, None, 0.125, (-1, 0), st)
fa.fp8_attn_bwd(torch.randn_like(q) * 1e-3, q8, k8, v8, o, lse, sc, None, 0.125, (-1, 0), st)
torch.cuda.synchronize()
print(json.dumps(dict(fold=s.FOLD_STATS, p8=s.P8_STATS)))
"""


def test_hooks_rewrite_the_scheme_kernels(tmp_path):
    """a fresh compile (empty Triton cache) of a Scheme 4 call: the C-negate fold rewrote every WMMA chain of the dK /
    dV and dQ kernels, and dQ's dS8 casts took the XBR branch."""
    import json

    e = dict(os.environ, A4_SCHEME="s4", A4_SCHEME_MIXED="1", TRITON_CACHE_DIR=str(tmp_path))
    e.pop("NUMBUG_SCHEME", None)
    p = subprocess.run([sys.executable, "-c", _HOOK_PROBE], env=e, capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0, p.stderr[-4000:]
    st = json.loads(p.stdout.strip().splitlines()[-1])
    for kn in ("_s4_bwd_dkdv_packed_kernel", "_s4_bwd_dq_packed_kernel"):
        assert st["fold"].get(kn, {}).get("folded", 0) > 0, st
    assert st["p8"].get("_s4_bwd_dq_packed_kernel", {}).get("xbr", 0) > 0, st
