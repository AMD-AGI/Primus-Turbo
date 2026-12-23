###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host side of the tilescale FlyDSL kernels (``ts_gemm_hybrid_kernel``): the launch arguments and the compile-once path.
Host only (CPU tensors, FlyDSL's compile replaced by a recorder): no GPU is needed.

The kernels take each operand as its device address. The addresses must be those of the operand views the kernels
were written against (an FP6 operand's C0 plane [rows, K/2] then its C1 plane [rows, K/4], the scale slabs), and the kernel arguments must keep the kernarg layout of tensor arguments
(each address followed by the by-value block a layout-dynamic tensor carries) so the compiled code is unchanged.
"""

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


@pytest.mark.parametrize("bias", [False, True])
def test_generic_args_take_b_c1_as_its_own_plane(bias):
    """A B operand whose planes were gathered apart: ``b`` is its C0 plane and ``b_c1`` its C1 plane, wherever that lives;
    nothing else in the arguments moves."""
    m, n, k = 512, 768, 3072
    a, b = _u8(m * k * 3 // 4), _u8(n * k * 3 // 4)
    sa, sb = _u8(m * k // 32), _u8(n * k // 32)
    out = torch.empty(m, n, dtype=torch.bfloat16)
    bi = torch.empty(n, dtype=torch.bfloat16) if bias else None
    b0, b1 = _planes(b, n, k)
    apart = _u8(n * k // 4)  # a C1 plane in a buffer of its own
    joined = K.generic_args(a, sa, b, sb, out, k, bi)
    split = K.generic_args(a, sa, b0.reshape(-1), sb, out, k, bi, b_c1=apart)
    assert split[3] == apart.data_ptr() and split[3] != joined[3]
    assert split[:3] == joined[:3] and split[4:] == joined[4:]
    assert K.generic_args(a, sa, b, sb, out, k, bi, b_c1=None) == joined
    assert split[3] != b1.data_ptr()


def _launch_params(launch):
    return list(inspect.signature(launch.func).parameters)


@pytest.mark.parametrize("bias", [False, True])
def test_generic_launch_signature_matches_the_args(bias):
    names = _launch_params(K._generic_launch(0, bias))
    want = [nm for nm, _ in K._GENERIC_OPERANDS] + (["Bias"] if bias else []) + ["grid", "stream"]
    assert names == want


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
