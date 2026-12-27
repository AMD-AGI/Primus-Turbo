###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``adaln_modulate_bsh_rows_alias`` / ``adaln_modulate_bsh_rows_split``: the row-chunked backward vs the plain expression (fp32
autograd) and an fp64 truth."""

import pytest
import torch

pytest.importorskip("triton")
import primus_turbo.pytorch.ops.adaln_bsh as M  # noqa: E402
from primus_turbo.pytorch.core.utils import is_gfx950  # noqa: E402

# supported on gfx950 only (docs/supported_ops.md): the gfx942 CI job builds the package but does not run these
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()),
    reason="the row-chunked adaLN backward is supported on gfx950 only",
)
EPS = 1e-6


def _plain(x, scale_p1, shift, eps=EPS, rows=None):
    """The operator without a residual alias or a second consumer (the public variants are the alias and split ones)."""
    return M.AdaLNModulateRows.apply(
        x, M._as_b1h(scale_p1, x), M._as_b1h(shift, x), eps, M._chunk_rows(x, rows), False, False, None
    )


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _stock(x, scale_p1, shift):
    out = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), None, None, EPS)
    return (out * scale_p1 + shift).to(x.dtype)


def _data(B, S, H, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s, dt=torch.bfloat16: torch.randn(*s, device="cuda", dtype=dt, generator=g)
    x = (r(B, S, H) * 2 + 0.3).requires_grad_()
    sc = r(B, 1, H, dt=torch.float32).mul(0.3).add(1.0).requires_grad_()
    sh = r(B, 1, H, dt=torch.float32).mul(0.3).requires_grad_()
    return x, sc, sh, r


# S = 37 / 5 leave the last chunk partly filled, H = 96 / 5120 are not powers of two, 3072 x 256 / 512 are the Flux
# double / single stream shapes
@pytest.mark.parametrize(
    "B,S,H,rows",
    [
        (2, 37, 256, 8),
        (2, 64, 5120, 16),
        (1, 5, 5120, 32),
        (3, 20, 96, 2),
        (4, 256, 3072, 32),
        (2, 512, 3072, 32),
    ],
)
@pytest.mark.parametrize("alias", [False, True])
def test_backward_matches_stock(B, S, H, rows, alias):
    x, sc, sh, r = _data(B, S, H)
    gy, gres = r(B, S, H), r(B, S, H)
    # stock: separate autograd expression; the residual gradient reaches x through the engine's accumulation
    xs, scs, shs = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    ys = _stock(xs, scs, shs)
    if alias:
        (ys * gy).sum().backward(retain_graph=True)  # d y
        (xs.float() * gres.float()).sum().backward()  # residual-path gradient
    else:
        ys.backward(gy)
    if alias:
        y, xa = M.adaln_modulate_bsh_rows_alias(x, sc, sh, EPS, rows)
        torch.autograd.backward([y, xa], [gy, gres])
    else:
        y = _plain(x, sc, sh, EPS, rows)
        y.backward(gy)
    assert torch.equal(y, ys)
    # fp64 truth of the same math (no intermediate rounding)
    xt, sct, sht = (t.detach().double().requires_grad_() for t in (x, sc, sh))
    yt = torch.nn.functional.layer_norm(xt, (H,), None, None, EPS) * sct + sht
    (yt * gy.double()).sum().backward()
    dx_true = xt.grad + (gres.double() if alias else 0)
    for name, got, stock, true in (
        ("dx", x.grad, xs.grad, dx_true),
        ("dscale", sc.grad, scs.grad, sct.grad),
        ("dshift", sh.grad, shs.grad, sht.grad),
    ):
        assert _rel(got, true) <= 1.5 * _rel(stock, true) + 1e-4, (name, _rel(got, true), _rel(stock, true))


def test_the_chunk_size_changes_only_the_summation_order():
    B, S, H = 2, 128, 256
    x, sc, sh, r = _data(B, S, H)
    gy = r(B, S, H)
    got = {}
    for rows in (2, 8, 32, 128):
        xi, sci, shi = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
        _plain(xi, sci, shi, EPS, rows).backward(gy)
        got[rows] = (xi.grad, sci.grad, shi.grad)
    for rows in (2, 8, 32):
        assert (
            _rel(got[rows][0], got[128][0]) < 1e-3
        )  # dx has no cross-row reduction (a bf16 store flip at most)
        assert _rel(got[rows][1], got[128][1]) < 1e-5 and _rel(got[rows][2], got[128][2]) < 1e-5


@pytest.mark.deterministic
def test_the_backward_is_deterministic():
    x, sc, sh, r = _data(2, 256, 3072)
    gy = r(2, 256, 3072)
    runs = []
    for _ in range(3):
        xi, sci, shi = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
        _plain(xi, sci, shi, EPS).backward(gy)
        runs.append((xi.grad, sci.grad, shi.grad))
    for run in runs[1:]:
        assert all(torch.equal(a, b) for a, b in zip(run, runs[0]))


def test_inputs_are_checked():
    x, sc, sh, _ = _data(1, 4, 256)
    with pytest.raises(ValueError):
        _plain(x.detach().float(), sc, sh)
    with pytest.raises(ValueError):
        _plain(x, sc.detach().bfloat16(), sh)
    with pytest.raises(ValueError):
        _plain(x.detach().transpose(0, 1), sc, sh)
    with pytest.raises(ValueError, match="rows"):
        _plain(x, sc, sh, rows=3)


def test_bh_modulation_matches_b1h_and_keeps_its_gradient_shape():
    B, S, H = 2, 37, 256
    x, sc, sh, r = _data(B, S, H)
    gy, gres = r(B, S, H), r(B, S, H)
    ref = _plain(x, sc, sh, EPS)
    ref.backward(gy)
    want = [t.grad.clone() for t in (x, sc, sh)]
    x2, sc2, sh2 = (t.detach().clone().requires_grad_() for t in (x, sc.reshape(B, H), sh.reshape(B, H)))
    y = _plain(x2, sc2, sh2, EPS)
    y.backward(gy)
    assert torch.equal(y, ref)
    assert sc2.grad.shape == (B, H) and sh2.grad.shape == (B, H)
    assert torch.equal(x2.grad, want[0])
    assert torch.equal(sc2.grad, want[1].reshape(B, H)) and torch.equal(sh2.grad, want[2].reshape(B, H))
    x3, sc3, sh3 = (t.detach().clone().requires_grad_() for t in (x, sc.reshape(B, H), sh.reshape(B, H)))
    y3, xa = M.adaln_modulate_bsh_rows_alias(x3, sc3, sh3, EPS)
    torch.autograd.backward([y3, xa], [gy, gres])
    assert sc3.grad.shape == (B, H) and torch.equal(sc3.grad, want[1].reshape(B, H))


def test_agrees_with_the_slice_backward_of_adaln_modulate_bsh():
    """Same forward, same operand contract: ``adaln_modulate_bsh_alias`` and ``adaln_modulate_bsh_rows_alias`` differ only in how
    the backward groups its sums, so the outputs are equal and dx equal up to the bf16 rounding of the store."""
    B, S, H = 2, 256, 3072
    x, sc, sh, r = _data(B, S, H)
    gy, gres = r(B, S, H), r(B, S, H)
    outs = []
    for fn in (M.adaln_modulate_bsh_alias, M.adaln_modulate_bsh_rows_alias):
        xi, sci, shi = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
        y, xa = fn(xi, sci, shi, EPS)
        torch.autograd.backward([y, xa], [gy, gres])
        outs.append((y, xi.grad, sci.grad, shi.grad))
    assert torch.equal(outs[0][0], outs[1][0])
    assert _rel(outs[1][1], outs[0][1]) < 1e-2
    assert _rel(outs[1][2], outs[0][2]) < 1e-4 and _rel(outs[1][3], outs[0][3]) < 1e-4


def _compile_check(fn, inputs, grads):
    def run(f):
        ins = [t.detach().clone().requires_grad_() if t.is_floating_point() else t for t in inputs]
        outs = f(*ins)
        outs = outs if isinstance(outs, tuple) else (outs,)
        torch.autograd.backward(list(outs), grads[: len(outs)])
        return list(outs), [t.grad for t in ins]

    torch._dynamo.reset()
    eager_out, eager_grads = run(fn)
    comp_out, comp_grads = run(torch.compile(fn, fullgraph=True))
    for got, want in zip(comp_out, eager_out):
        assert _rel(got, want) < 1e-2
    for got, want in zip(comp_grads, eager_grads):
        assert _rel(got, want) < 1e-2


@pytest.mark.parametrize("alias", [False, True])
def test_compiles_fullgraph_forward_and_backward(alias):
    B, S, H = 2, 64, 256
    x, sc, sh, r = _data(B, S, H)
    grads = [r(B, S, H), r(B, S, H)]
    if alias:

        def fn(x, sc, sh):
            y, xa = M.adaln_modulate_bsh_rows_alias(x, sc, sh, EPS)
            return y * 2, xa * 3

    else:

        def fn(x, sc, sh):
            return _plain(x, sc, sh, EPS) * 2

    _compile_check(fn, [x, sc, sh], grads)


@pytest.mark.parametrize(
    "B,S,H,rows", [(2, 37, 256, 8), (2, 64, 5120, 16), (4, 256, 3072, 32), (2, 512, 3072, 32)]
)
def test_split_sums_the_two_consumers_gradients_in_the_kernel(B, S, H, rows):
    """``adaln_modulate_bsh_rows_split``: two consumers of the stream, one alias each, equal ``adaln_modulate_bsh_rows_alias`` with the consumers'
    gradients summed in fp32 by the caller; the second output is an alias of the first."""
    x, sc, sh, r = _data(B, S, H)
    ga, gb, gres = r(B, S, H), r(B, S, H), r(B, S, H)
    xs, scs, shs = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    ya, yb, xa = M.adaln_modulate_bsh_rows_split(xs, scs, shs, EPS, rows)
    assert ya.data_ptr() == yb.data_ptr() and torch.equal(ya, yb)
    torch.autograd.backward([ya, yb, xa], [ga, gb, gres])
    # reference: the same operator with one consumer and the summed gradient (fp32 sum, one bf16 rounding of the sum)
    xr, scr, shr = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    y, xra = M.adaln_modulate_bsh_rows_alias(xr, scr, shr, EPS, rows)
    torch.autograd.backward([y, xra], [(ga.float() + gb.float()).to(ga.dtype), gres])
    assert torch.equal(ya, y)
    xt, sct, sht = (t.detach().double().requires_grad_() for t in (x, sc, sh))
    yt = torch.nn.functional.layer_norm(xt, (H,), None, None, EPS) * sct + sht
    (yt * (ga.double() + gb.double())).sum().backward()
    dx_true = xt.grad + gres.double()
    for name, got, ref, true in (
        ("dx", xs.grad, xr.grad, dx_true),
        ("dscale", scs.grad, scr.grad, sct.grad),
        ("dshift", shs.grad, shr.grad, sht.grad),
    ):
        # the kernel's fp32 sum is at least as close to the truth as the bf16-rounded sum
        assert _rel(got, true) <= _rel(ref, true) * 1.05 + 1e-4, (name, _rel(got, true), _rel(ref, true))


def test_split_with_one_consumer_unused_gives_the_other_gradient():
    B, S, H = 2, 37, 256
    x, sc, sh, r = _data(B, S, H)
    ga, gres = r(B, S, H), r(B, S, H)
    xs, scs, shs = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    ya, _unused, xa = M.adaln_modulate_bsh_rows_split(xs, scs, shs, EPS, 8)
    torch.autograd.backward([ya, xa], [ga, gres])
    xr, scr, shr = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    y, xra = M.adaln_modulate_bsh_rows_alias(xr, scr, shr, EPS, 8)
    torch.autograd.backward([y, xra], [ga, gres])
    for a, b in ((xs.grad, xr.grad), (scs.grad, scr.grad), (shs.grad, shr.grad)):
        assert torch.equal(a, b)


def test_split_compiles_fullgraph_forward_and_backward():
    B, S, H = 2, 64, 256
    x, sc, sh, r = _data(B, S, H)
    grads = [r(B, S, H), r(B, S, H), r(B, S, H)]

    def fn(x, sc, sh):
        ya, yb, xa = M.adaln_modulate_bsh_rows_split(x, sc, sh, EPS)
        return ya * 2, yb * 3, xa * 5

    _compile_check(fn, [x, sc, sh], grads)


@pytest.mark.parametrize(
    "B,S,H,rows,T,split",
    [
        (2, 37, 256, 8, 10, True),  # the boundary falls inside a chunk
        (2, 64, 5120, 16, 32, False),
        (4, 256, 3072, 32, 100, True),
        (2, 512, 3072, 64, 256, True),  # the Flux single block: 256 text + 256 image tokens
    ],
)
def test_two_residual_parts_equal_the_joined_residual(B, S, H, rows, T, split):
    """``res_rows=T``: the residual alias is ``x[:, :T]`` and ``x[:, T:]``; their gradients, given separately (as views of
    one larger buffer, so with a batch stride), give the backward of the joined residual gradient."""
    x, sc, sh, r = _data(B, S, H)
    ga, gb = r(B, S, H), r(B, S, H)
    big = r(B, S + 16, H)  # the two parts are batch-strided views of one buffer
    ra, rb = big[:, :T], big[:, 8 + T : 8 + S]
    xs, scs, shs = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    if split:
        ya, yb, xa, xb = M.adaln_modulate_bsh_rows_split(xs, scs, shs, EPS, rows, res_rows=T)
        outs, cots = [ya, yb, xa, xb], [ga, gb, ra, rb]
    else:
        ya, xa, xb = M.adaln_modulate_bsh_rows_alias(xs, scs, shs, EPS, rows, res_rows=T)
        outs, cots = [ya, xa, xb], [ga, ra, rb]
    assert xa.data_ptr() == xs.data_ptr() and xa.shape == (B, T, H) and xb.shape == (B, S - T, H)
    torch.autograd.backward(outs, cots)
    xr, scr, shr = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    if split:
        y, y2, xra = M.adaln_modulate_bsh_rows_split(xr, scr, shr, EPS, rows)
        outs, cots = [y, y2, xra], [ga, gb, torch.cat([ra, rb], dim=1)]
    else:
        y, xra = M.adaln_modulate_bsh_rows_alias(xr, scr, shr, EPS, rows)
        outs, cots = [y, xra], [ga, torch.cat([ra, rb], dim=1)]
    torch.autograd.backward(outs, cots)
    for a, b in ((xs.grad, xr.grad), (scs.grad, scr.grad), (shs.grad, shr.grad)):
        assert torch.equal(a, b)


def test_one_residual_part_unused_gives_zero_for_its_rows():
    B, S, H, T = 2, 64, 256, 24
    x, sc, sh, r = _data(B, S, H)
    ga, ra = r(B, S, H), r(B, T, H)
    xs, scs, shs = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    ya, _yb, xa, _xb = M.adaln_modulate_bsh_rows_split(xs, scs, shs, EPS, 8, res_rows=T)
    torch.autograd.backward([ya, xa], [ga, ra])
    xr, scr, shr = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    y, xra = M.adaln_modulate_bsh_rows_alias(xr, scr, shr, EPS, 8)
    full = torch.zeros(B, S, H, device="cuda", dtype=torch.bfloat16)
    full[:, :T] = ra
    torch.autograd.backward([y, xra], [ga, full])
    for a, b in ((xs.grad, xr.grad), (scs.grad, scr.grad), (shs.grad, shr.grad)):
        assert torch.equal(a, b)


def test_two_residual_parts_compile_fullgraph_forward_and_backward():
    B, S, H, T = 2, 64, 256, 32
    x, sc, sh, r = _data(B, S, H)
    grads = [r(B, S, H), r(B, S, H), r(B, T, H), r(B, S - T, H)]

    def fn(x, sc, sh):
        ya, yb, xa, xb = M.adaln_modulate_bsh_rows_split(x, sc, sh, EPS, res_rows=T)
        return ya * 2, yb * 3, xa * 5 + 1, xb * 7 + 2

    _compile_check(fn, [x, sc, sh], grads)
