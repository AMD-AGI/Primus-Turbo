###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only checks of ``adaln_modulate_bsh_rows_alias`` / ``adaln_modulate_bsh_rows_split`` and the operator behind them: input
guards, the registered fake (meta) implementation, and the Triton backward kernels themselves, run by Triton's interpreter on CPU
tensors (a subprocess: the interpreter is selected when ``triton`` is imported)."""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

pytest.importorskip("triton")
from primus_turbo.pytorch.ops import adaln_bsh as M  # noqa: E402

B, S, H = 2, 4, 64


def _plain(x, scale_p1, shift, eps=1e-6, rows=None):
    """The operator without a residual alias or a second consumer (the public variants are the alias and split ones)."""
    return M.AdaLNModulateRows.apply(
        x, M._as_b1h(scale_p1, x), M._as_b1h(shift, x), eps, M._chunk_rows(x, rows), False, False, None
    )


def _t(dtype=torch.bfloat16, shape=(B, S, H)):
    return torch.zeros(*shape, dtype=dtype)


def test_guards_raise_value_error():
    x, sc, sh = _t(), _t(torch.float32, (B, 1, H)), _t(torch.float32, (B, 1, H))
    with pytest.raises(ValueError):
        _plain(x.float(), sc, sh)  # activations must be bf16
    with pytest.raises(ValueError):
        _plain(x, sc.bfloat16(), sh)  # modulation must be fp32
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh_rows_alias(x, sc, sh.bfloat16())
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh_rows_split(x, sc, sh.bfloat16())
    with pytest.raises(ValueError):
        _plain(x.transpose(0, 1), sc, sh)  # activations must be a contiguous [B, S, H]
    with pytest.raises(ValueError):
        _plain(x[0], sc, sh)  # [S, H]


def test_res_rows_is_checked():
    x, sc, sh = _t(), _t(torch.float32, (B, 1, H)), _t(torch.float32, (B, 1, H))
    for bad in (-1, 0, S, S + 1, 2.0, True, False):
        with pytest.raises(ValueError, match="res_rows"):
            M.adaln_modulate_bsh_rows_alias(x, sc, sh, res_rows=bad)
        with pytest.raises(ValueError, match="res_rows"):
            M.adaln_modulate_bsh_rows_split(x, sc, sh, res_rows=bad)


def test_the_operands_are_checked_before_res_rows():
    """An ``x`` that is not [B, S, H] is a ValueError of the operand check, not an IndexError of the ``res_rows`` one."""
    sc = _t(torch.float32, (B, 1, H))
    with pytest.raises(ValueError, match="x"):
        M.adaln_modulate_bsh_rows_alias(torch.zeros(S, dtype=torch.bfloat16), sc, sc, res_rows=2)


def test_rejects_wide_rows_bad_modulation_shapes_and_rows():
    sc, sh = _t(torch.float32, (B, 1, H)), _t(torch.float32, (B, 1, H))
    wide = _t(shape=(B, S, 8192 + 64))
    wide_mod = _t(torch.float32, (B, 1, 8192 + 64))
    with pytest.raises(ValueError, match="exceeds"):
        _plain(wide, wide_mod, wide_mod)
    with pytest.raises(ValueError, match="modulation"):
        _plain(_t(), _t(torch.float32, (B, S, H)), sh)
    with pytest.raises(ValueError, match="modulation"):
        _plain(_t(), _t(torch.float32, (1, 1, H)), sh)
    for rows in (0, -2, 3, 2.0, True):
        with pytest.raises(ValueError, match="rows"):
            _plain(_t(), sc, sh, rows=rows)


@pytest.mark.parametrize(
    "b,s,rows",
    [(32, 256, 32), (32, 512, 64), (32, 4096, 64), (1, 5, 16), (64, 100, 32), (4, 1024, 16), (2, 64, 16)],
)
def test_default_rows_fills_one_wave_with_the_longest_chunks(b, s, rows):
    from primus_turbo.pytorch.kernels.normalization.adaln_ln_modulate_bwd_bsh_rows_impl import (
        RB,
        TARGET_PROGRAMS,
        default_rows,
    )

    got = default_rows(b, s)  # no device: the 256 compute units of MI355X
    assert got == rows and got % RB == 0
    if got != 16:  # the smallest choice is the floor; any other is the largest that still fills the wave
        assert b * -(-s // got) >= TARGET_PROGRAMS


@pytest.mark.parametrize(
    "cus,b,s,rows",
    [
        (256, 32, 512, 64),
        (304, 32, 512, 32),
        (304, 32, 256, 16),
        (80, 4, 256, 16),
        (80, 8, 1024, 64),
        (120, 32, 128, 32),
    ],
)
def test_default_rows_follows_the_compute_units_of_the_device(monkeypatch, cus, b, s, rows):
    from primus_turbo.pytorch.kernels.normalization import adaln_ln_modulate_bwd_bsh_rows_impl as impl

    seen = []
    monkeypatch.setattr(impl, "_cu_count", lambda index: seen.append(index) or cus)
    device = torch.device("cuda", 3)
    assert impl.target_programs(device) == cus and seen == [3]
    got = impl.default_rows(b, s, device)
    assert set(seen) == {3}  # the queried index is the device's own
    assert got == rows
    if got != 16:
        assert b * -(-s // got) >= cus
    assert (
        impl.target_programs(None) == impl.TARGET_PROGRAMS == 256
    )  # no device (and a CPU tensor): the MI355X default
    assert impl.target_programs(torch.device("cpu")) == 256
    assert set(seen) == {3}  # neither of the last two asked the device


def test_the_default_rows_trace_without_a_graph_break(monkeypatch):
    """``torch.compile(fullgraph=True)`` takes the compute-unit count of the device once, while tracing: the same rows as eager."""
    from primus_turbo.pytorch.kernels.normalization import adaln_ln_modulate_bwd_bsh_rows_impl as impl

    monkeypatch.setattr(impl, "_cu_count", lambda index: 304)
    device = torch.device("cuda", 0)

    def rows(b, s):
        return impl.default_rows(b, s, device)

    torch._dynamo.reset()
    try:
        compiled = torch.compile(rows, backend="eager", fullgraph=True)
        assert compiled(32, 512) == rows(32, 512) == 32  # 64 would give 256 programs, below 304
        assert compiled(64, 512) == rows(64, 512) == 64
    finally:
        torch._dynamo.reset()


def test_target_programs_falls_back_when_the_device_query_fails(monkeypatch):
    from primus_turbo.pytorch.kernels.normalization import adaln_ln_modulate_bwd_bsh_rows_impl as impl

    def fail(index):
        raise RuntimeError("no device")

    monkeypatch.setattr(impl, "_cu_count", fail)
    assert impl.target_programs(torch.device("cuda", 0)) == impl.TARGET_PROGRAMS


def test_cpu_tensors_are_rejected():
    sc = _t(torch.float32, (B, 1, H))
    with pytest.raises(ValueError, match="CUDA"):
        _plain(_t(), sc, sc)
    with pytest.raises(ValueError, match="CUDA"):
        M.adaln_modulate_bsh_rows_alias(
            _t(), sc[:, 0], sc[:, 0]
        )  # [B, H] modulation is accepted, then rejected for CPU
    with pytest.raises(ValueError, match="CUDA"):
        M.adaln_modulate_bsh_rows_split(_t(), sc, sc)


def _bwd_operands(rows=32):
    g, x = _t(), _t()
    mean, rstd = torch.zeros(B, S, 1), torch.zeros(B, S, 1)
    return dict(g=g, x=x, r=None, mean=mean, rstd=rstd, scale_p1=torch.ones(B, 1, H), rows=rows)


@pytest.mark.parametrize(
    "change,match",
    [
        (
            dict(rows=3),
            "rows",
        ),  # not a multiple of RB: the kernel would read the next chunk's rows and count them twice
        (dict(rows=0), "rows"),
        (dict(rows=-2), "rows"),
        (dict(mean=torch.zeros(B, S - 1, 1)), "mean"),
        (dict(rstd=torch.zeros(B * S + 1)), "rstd"),
        (dict(mean=torch.zeros(B, S, 1, dtype=torch.bfloat16)), "mean"),
        (dict(rstd=torch.zeros(S, B, 1).transpose(0, 1)), "rstd"),
        (dict(g=_t(shape=(B, S - 1, H))), "g must"),
        (dict(g2=_t(shape=(B, S, H + 1))), "g2 must"),
        (dict(r=_t(shape=(B, S - 1, H))), "r must"),  # a smaller residual gradient would be read past its end
        (dict(r=_t(shape=(1, S, H))), "r must"),
        (dict(r2=_t(shape=(B, S // 2, H))), "needs r"),
        (dict(r=_t(shape=(B, S // 2, H)), r2=_t(shape=(B, S // 2 + 1, H))), "residual gradient parts"),
        (dict(r=_t(shape=(B, S, H)), r2=_t(shape=(B, 0, H))), "residual gradient parts"),
        (dict(scale_p1=torch.ones(B, 1, H, dtype=torch.bfloat16)), "scale_p1"),
        (dict(scale_p1=torch.ones(B, 1, H + 1)), "scale_p1"),
    ],
)
def test_the_registered_op_validates_its_operands(change, match):
    """The operator is registered: a caller that skips the autograd wrapper reaches the same checks, in the real body
    (here its launch helper, before any kernel launch) and in the fake."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from primus_turbo.pytorch.kernels.normalization.adaln_ln_modulate_bwd_bsh_rows_impl import (
        adaln_rows_bwd_launch,
    )

    args = {**_bwd_operands(), **change}
    with pytest.raises(ValueError, match=match):
        adaln_rows_bwd_launch(
            args["g"],
            args["x"],
            args["r"],
            args["mean"],
            args["rstd"],
            args["scale_p1"],
            args["rows"],
            g2=args.get("g2"),
            r2=args.get("r2"),
        )
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            torch.ops.primus_turbo.adaln_ln_bwd_bsh_rows(
                args["g"],
                args["x"],
                args["r"],
                args["mean"],
                args["rstd"],
                args["scale_p1"],
                args["rows"],
                args.get("g2"),
                args.get("r2"),
            )


def test_the_launch_refuses_a_loop_step_that_does_not_divide_the_chunk():
    """``rb`` rows per loop step must divide ``rows``: a step past the chunk's end would read the next chunk's rows."""
    from primus_turbo.pytorch.kernels.normalization.adaln_ln_modulate_bwd_bsh_rows_impl import (
        adaln_rows_bwd_launch,
    )

    a = _bwd_operands(rows=6)
    for rb in (4, 0, -2):
        with pytest.raises(ValueError, match="rb"):
            adaln_rows_bwd_launch(
                a["g"], a["x"], a["r"], a["mean"], a["rstd"], a["scale_p1"], a["rows"], rb=rb
            )


def test_fake_implementation_has_the_registered_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        g, x = _t(), _t()
        mean, rstd = torch.empty(B, S, 1), torch.empty(B, S, 1)
        scale = torch.empty(B, 1, H)
        half = S // 2
        for r, g2, r2 in (
            (None, None, None),
            (_t(), None, None),
            (_t(), _t(), None),
            (_t(shape=(B, half, H)), _t(), _t(shape=(B, S - half, H))),
        ):
            dx, dscale, dshift = torch.ops.primus_turbo.adaln_ln_bwd_bsh_rows(
                g, x, r, mean, rstd, scale, 32, g2, r2
            )
            assert dx.shape == x.shape and dx.dtype == x.dtype
            assert dscale.shape == dshift.shape == (B, 1, H)
            assert dscale.dtype == dshift.dtype == torch.float32


_INTERPRETED = textwrap.dedent(
    """
    import types

    import torch

    if not torch.cuda.is_available():  # importing primus_turbo reads the device's compute capability
        torch.cuda.current_device = lambda: 0
        torch.cuda.get_device_properties = lambda d=0: types.SimpleNamespace(
            major=9, minor=5, multi_processor_count=256, name="gfx950-shim"
        )
    from primus_turbo.pytorch.kernels.normalization.adaln_ln_modulate_bwd_bsh_rows_impl import adaln_rows_bwd_launch

    torch.manual_seed(0)
    torch.set_num_threads(1)
    worst = 0.0
    # (B, S, H, rows, rb, residual, second gradient of y): a chunk that is only partly filled, a non-power-of-two width, one row
    # per step, one chunk
    # (the last field: rows of the first residual part, 0 = one residual tensor; 10 falls inside a chunk of 8 rows)
    for b, s, h, rows, rb, res, two, t in [(2, 37, 96, 8, 2, False, False, 0), (2, 37, 96, 8, 2, True, False, 0),
                                           (1, 5, 64, 4, 2, True, False, 0), (3, 20, 100, 16, 4, True, False, 0),
                                           (2, 9, 32, 2, 1, False, False, 0), (2, 37, 96, 8, 2, True, True, 0),
                                           (3, 20, 100, 16, 4, False, True, 0), (2, 37, 96, 8, 2, True, True, 10),
                                           (3, 20, 100, 16, 4, True, False, 16)]:
        x = (torch.randn(b, s, h) * 2 + 0.3).to(torch.bfloat16)
        g = torch.randn(b, s, h).to(torch.bfloat16)
        r = torch.randn(b, s, h).to(torch.bfloat16) if res else None
        g2 = torch.randn(b, s, h).to(torch.bfloat16) if two else None
        r1, r2 = (None, None) if not t else (r[:, :t], r[:, t:])  # the two parts are views of r (batch-strided)
        sp1 = (torch.randn(b, 1, h) * 0.3 + 1.0)
        xf = x.float()
        mean = xf.mean(-1, keepdim=True)
        rstd = torch.rsqrt(xf.var(-1, unbiased=False, keepdim=True) + 1e-6)
        if t:
            dx, dscale, dshift = adaln_rows_bwd_launch(g, x, r1, mean, rstd, sp1, rows, rb, 4, 2, g2, r2)
        else:
            dx, dscale, dshift = adaln_rows_bwd_launch(g, x, r, mean, rstd, sp1, rows, rb, 4, 2, g2)
        xr, sr, shr = xf.clone().requires_grad_(), sp1.clone().requires_grad_(), torch.zeros(b, 1, h, requires_grad=True)
        y = torch.nn.functional.layer_norm(xr, (h,), None, None, 1e-6) * sr + shr
        y.backward(g.float() + (g2.float() if two else 0))
        want_dx = xr.grad + (r.float() if res else 0)
        err = lambda a, c: ((a.float() - c.float()).norm() / c.float().norm()).item()
        # dx is rounded to bf16 at the store (1 ulp = 2**-8 relative); the column sums are fp32
        assert err(dx, want_dx) < 8e-3, (b, s, h, rows, rb, res, two, t, err(dx, want_dx))
        assert err(dscale, sr.grad) < 1e-5 and err(dshift, shr.grad) < 1e-6, (b, s, h, rows, rb, res, two, t)
    print("INTERPRETED_OK")
    """
)


def test_backward_kernels_in_the_triton_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    try:
        done = subprocess.run(
            [sys.executable, "-c", _INTERPRETED], env=env, capture_output=True, text=True, timeout=600
        )
    except subprocess.TimeoutExpired:
        pytest.skip("the Triton interpreter did not finish in time")
    if "INTERPRETED_OK" not in done.stdout:
        pytest.fail(done.stdout[-1500:] + done.stderr[-3000:])
