###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host side of the tilescale FlyDSL kernels (``ts_gemm_hybrid_kernel``): the launch arguments and the compile-once path.
Host only (CPU tensors, FlyDSL's compile replaced by a recorder): no GPU is needed.

The kernels take each operand as its device address. The addresses must be those of the operand views the kernels
were written against (an FP6 operand's C0 plane [rows, K/2] then its C1 plane [rows, K/4], the scale slabs, the
gate from its row 0), and the kernel arguments must keep the kernarg layout of tensor arguments
(each address followed by the by-value block a layout-dynamic tensor carries) so the compiled code is unchanged.
"""

import contextlib
import inspect

import pytest
import torch

from primus_turbo.flydsl.gemm.tilescale import ts_gemm_hybrid_kernel as K


def _u8(n):
    return torch.empty(n, dtype=torch.uint8)


def _planes(buf, rows, k):
    """The plane views of a packed operand, as the tensor-argument launcher built them."""
    flat = buf.reshape(-1).view(torch.int8)
    c0 = flat[: rows * k // 2].view(rows, k // 2)
    return c0, flat[rows * k // 2 : rows * k * 3 // 4].view(rows, k // 4)


@pytest.mark.parametrize("bias", [False, True])
def test_generic_args_are_the_plane_addresses(bias):
    m, n, k = 512, 768, 3072
    a, b = _u8(m * k * 3 // 4), _u8(n * k * 3 // 4)
    sa, sb = _u8(m * k // 32), _u8(n * k // 32)
    out = torch.empty(m, n, dtype=torch.bfloat16)
    bi = torch.empty(n, dtype=torch.bfloat16) if bias else None
    args = K.generic_args(a, sa, b, sb, out, k, bi)
    a0, a1 = _planes(a, m, k)
    b0, b1 = _planes(b, n, k)
    want = (a0.data_ptr(), a1.data_ptr(), b0.data_ptr(), b1.data_ptr(), out.data_ptr(), sa.data_ptr(), sb.data_ptr(),
            m, n, k) + ((bi.data_ptr(),) if bias else ()) + ((m // 256) * (n // 256),)  # fmt: skip
    assert args == want
    assert all(type(x) is int for x in args)


def test_cat_args_are_the_operand_addresses():
    m, n, k, k2 = 512, 768, 3072, 12288
    a, b, a2, b2 = _u8(m * k * 3 // 4), _u8(n * k * 3 // 4), _u8(m * k2 * 3 // 4), _u8(n * k2 * 3 // 4)
    sa, sb, sa2, sb2 = _u8(m * k // 32), _u8(n * k // 32), _u8(m * k2 // 32), _u8(n * k2 // 32)
    bf = lambda *s: torch.empty(*s, dtype=torch.bfloat16)  # noqa: E731
    bias, x, out, h = bf(n), bf(m, n), bf(m, n), bf(m, n)
    gate = bf(32, 3 * n)[:, 2 * n :]  # a chunk of a modulation table: row stride 3 N
    args = K.cat_args(a, sa, b, sb, a2, sa2, b2, sb2, bias, x, gate, out, h, k, k2)
    a0, a1 = _planes(a, m, k)
    b0, b1 = _planes(b, n, k)
    b20, b21 = _planes(b2, n, k2)
    gate_flat = gate.as_strided(((gate.shape[0] - 1) * gate.stride(0) + n,), (1,))
    want = (a0.data_ptr(), a1.data_ptr(), b0.data_ptr(), b1.data_ptr(), out.data_ptr(), sa.data_ptr(), sb.data_ptr(),
            m, n, a2.data_ptr(), b20.data_ptr(), b21.data_ptr(), sa2.data_ptr(), sb2.data_ptr(), x.data_ptr(),
            gate_flat.data_ptr(), bias.data_ptr(), h.data_ptr(), 3 * n)  # fmt: skip
    assert args == want


def test_cat_launcher_cache_is_consulted_once_per_compiled_kernel(monkeypatch):
    """M is compiled into the two-segment kernel. ``_run`` asks ``_cat_launch`` for a launcher only when it compiles,
    so on one device the launcher cache never hits; the growth a variable M causes is in ``_COMPILED``, one compiled
    kernel per device and shape, which nothing evicts. A second device compiling a shape builds no launcher again."""
    monkeypatch.setattr(K, "_COMPILED", {})
    monkeypatch.setattr(K.flyc, "compile", lambda launch, *args: lambda *a: None)
    monkeypatch.setattr(torch.cuda, "device", lambda idx: contextlib.nullcontext())
    K._cat_launch.cache_clear()
    n, k, k2, batch = 768, 3072, 12288, 32

    def call(device, m):
        K._run((device, "cat", m, n, k, k2, batch), lambda: K._cat_launch(m, n, k, k2, batch), ())

    for m in (512, 768, 1024):
        for _ in range(3):
            call(0, m)
    info = K._cat_launch.cache_info()
    assert (info.hits, info.misses) == (0, 3)
    assert len(K._COMPILED) == 3
    call(1, 512)
    info = K._cat_launch.cache_info()
    assert (info.hits, info.misses) == (1, 3)
    assert len(K._COMPILED) == 4


def _launch_params(launch):
    return list(inspect.signature(launch.func).parameters)


@pytest.mark.parametrize("bias", [False, True])
def test_generic_launch_signature_matches_the_args(bias):
    names = _launch_params(K._generic_launch(0, bias))
    want = [nm for nm, _ in K._GENERIC_OPERANDS] + (["Bias"] if bias else []) + ["grid", "stream"]
    assert names == want


def test_cat_launch_signature_matches_the_args():
    assert _launch_params(K._cat_launch(16384, 3072, 3072, 12288, 32)) == [
        nm for nm, _ in K._CAT_OPERANDS
    ] + ["stream"]


def test_cat_entry_keys_the_gate_rows_and_refuses_others(monkeypatch):
    runs = []
    monkeypatch.setattr(K, "_run", lambda key, build, args: runs.append(key))
    monkeypatch.setattr(K, "current_stream", lambda dev: 0)
    m, n, k, k2 = 512, 768, 3072, 12288
    seg = lambda kk: (_u8(m * kk * 3 // 4), _u8(m * kk // 32), _u8(n * kk * 3 // 4), _u8(n * kk // 32))  # noqa: E731
    bf = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)  # noqa: E731
    ops = [*seg(k), *seg(k2), bf(n), bf(m, n)]
    K.ts_gemm_a6w6_cat(*ops, bf(32, n), bf(m, n), bf(m, n), k, k2)
    assert runs == [(None, "cat", m, n, k, k2, 32)]
    K.ts_gemm_a6w6_cat(*ops, bf(64, n), bf(m, n), bf(m, n), k, k2)
    assert runs[-1] == (None, "cat", m, n, k, k2, 64)
    with pytest.raises(ValueError, match="power-of-two gate table"):
        K.ts_gemm_a6w6_cat(*ops, bf(24, n), bf(m, n), bf(m, n), k, k2)


def _kernarg_layout(params):
    """(offset, size) of each kernel parameter, natural alignment."""
    off, out = 0, []
    for p in params:
        size = 8 if p.annotation is K.fx.Int64 else 4
        off = (off + size - 1) // size * size
        out.append((off, size))
        off += size
    return out


def test_kernel_keeps_the_tensor_kernarg_layout(monkeypatch):
    """Each address is followed by the by-value block of a layout-dynamic tensor of its rank: 16 bytes for 2-D,
    4 for 1-D; the kernel's addresses then sit where the tensor build's pointers did."""
    seen = {}

    def fake_kernel(**kw):
        def deco(fn):
            seen["sig"] = inspect.signature(fn)
            return fn

        return deco

    monkeypatch.setattr(K.flyc, "kernel", fake_kernel)
    K._kernel("probe", K._GENERIC_OPERANDS + [("Bias", 1)], lambda *v: None)
    params = list(seen["sig"].parameters.values())
    layout = dict(zip([p.name for p in params], _kernarg_layout(params)))
    # the tensor build: 5 x (ptr + 16 B), 2 x (ptr + 4 B), M, N, K, then the bias (ptr + 4 B)
    assert [layout[nm][0] for nm in ("A0", "A1", "B0", "B1", "C", "A_scale", "B_scale", "c_m", "c_n", "c_k", "Bias")] == [
        0, 24, 48, 72, 96, 120, 136, 148, 152, 156, 160]  # fmt: skip
    assert sum(1 for p in params if "_pad" in p.name) == 5 * 2 + 3


def test_run_compiles_once_then_calls(monkeypatch):
    calls = []

    class Compiled:
        def __call__(self, *args):
            calls.append(("call", args))

    def fake_compile(launch, *args):
        calls.append(("compile", launch, args))
        return Compiled()

    monkeypatch.setattr(K, "_COMPILED", {})
    monkeypatch.setattr(K.flyc, "compile", fake_compile)
    monkeypatch.setattr(K.torch.cuda, "device", lambda i: __import__("contextlib").nullcontext())
    built = []
    K._run((3, "probe"), lambda: built.append(1) or "launch", (1, 2))
    K._run((3, "probe"), lambda: built.append(1) or "launch", (4, 5))
    assert built == [1]  # the launch is built (and compiled, which runs it) only on the first call
    assert calls == [("compile", "launch", (1, 2)), ("call", (4, 5))]


def test_entries_pass_the_args_and_the_raw_stream(monkeypatch):
    runs = []
    monkeypatch.setattr(K, "_run", lambda key, build, args: runs.append((key, args)))
    monkeypatch.setattr(K, "current_stream", lambda dev: 0xABC)
    m, n, k = 512, 768, 3072
    a, b, sa, sb = _u8(m * k * 3 // 4), _u8(n * k * 3 // 4), _u8(m * k // 32), _u8(n * k // 32)
    out = torch.empty(m, n, dtype=torch.bfloat16)
    K.ts_gemm_a6_generic(a, sa, b, sb, out, k, kcls=0)
    assert runs[-1] == (
        (None, "generic", 0, False),
        K.generic_args(a, sa, b, sb, out, k) + (0xABC,),
    )
