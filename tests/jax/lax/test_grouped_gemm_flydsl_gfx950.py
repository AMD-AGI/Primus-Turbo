###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""BF16 grouped GEMM on the gfx950 FlyDSL kernels from JAX (``primus_turbo.jax.lax.grouped_gemm_flydsl``).

Without a GPU: the NT / NN launchers call the kernel module's compile functions and launches with the arguments
those take (read from its source, which needs FlyDSL to import), and the tile grid is whole GROUP_M super-tiles,
which is what the kernels decode. On gfx950: forward, dA and dW against the reference, with empty groups, padding
rows, partial N tiles and both NN GROUP_M choices."""

import ast
import importlib.util
import inspect
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
_KERNEL_SRC = _REPO / "primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py"
_MODULE_SRC = _REPO / "primus_turbo/jax/lax/grouped_gemm_flydsl.py"


def _module():
    """The module by its file: its package (primus_turbo.jax.lax) imports the built extension, it needs only jax."""
    spec = importlib.util.spec_from_file_location("_grouped_gemm_flydsl_under_test", _MODULE_SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _functions(path):
    return {n.name: n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef)}


def _signature(fn):
    """The call signature of a function definition (defaults stand in as None)."""
    P = inspect.Parameter
    pos = fn.args.posonlyargs + fn.args.args
    first_default = len(pos) - len(fn.args.defaults)
    params = [
        P(a.arg, P.POSITIONAL_OR_KEYWORD, default=P.empty if i < first_default else None)
        for i, a in enumerate(pos)
    ]
    params += [
        P(a.arg, P.KEYWORD_ONLY, default=P.empty if d is None else None)
        for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)
    ]
    return inspect.Signature(params)


class _Recorder:
    """Stands in for _Kernel: builds the launch and the compile arguments, compiles nothing."""

    def __init__(self, make_launch, make_args, buf_arg_idx, compile_fn=None):
        self.launch = make_launch()
        self.args = make_args(0)
        self.buf_arg_idx = buf_arg_idx


def _fake_flydsl(op, compile_signature):
    def compile_grouped(*args, **kwargs):
        compile_signature.bind(*args, **kwargs)
        return "launch"

    km = types.SimpleNamespace(
        _ab_ty=lambda dtype: dtype,
        _grid_x=lambda total, cap_cu: total if cap_cu <= 0 else min(total, cap_cu),
        **{f"_compile_grouped_bf16_{op}": compile_grouped},
    )
    torch = types.SimpleNamespace(
        bfloat16="bf16",
        int32="i32",
        zeros=lambda *shape, dtype=None, device=None: ("zeros", shape, dtype),
        cuda=types.SimpleNamespace(current_stream=lambda: "stream"),
    )
    flyc = types.SimpleNamespace(from_torch_tensor=lambda t: t)
    return flyc, torch, km


@pytest.mark.parametrize(
    "op, N, K, cap_cu",
    [("nt", 320, 512, 0), ("nt", 2048, 1408, 64), ("nn", 512, 320, 0), ("nn", 4096, 4096, 0)],
)
def test_launch_arguments_match_the_kernel(monkeypatch, op, N, K, cap_cu):
    mod = _module()
    defs = _functions(_KERNEL_SRC)
    launch_params = [a.arg for a in defs[f"launch_grouped_{op}"].args.args]
    monkeypatch.setattr(
        mod, "_flydsl", lambda: _fake_flydsl(op, _signature(defs[f"_compile_grouped_bf16_{op}"]))
    )
    monkeypatch.setattr(mod, "_Kernel", _Recorder)
    G = 8
    group_m = mod._nn_group_m(N, K) if op == "nn" else 4
    m_tiles = mod._upper(5000, 256, G, group_m)
    kernel = getattr(mod, f"_{op}_kernel").__wrapped__(m_tiles, N, K, G, GROUP_M=group_m, cap_cu=cap_cu)

    assert kernel.launch == "launch"
    assert len(kernel.args) == len(launch_params) and launch_params[-1] == "stream"
    args = dict(zip(launch_params, kernel.args))
    total = m_tiles * -(-N // 256)
    assert args["c_n"] == N and args["total_tiles"] == total
    assert args["grid_x"] == (total if cap_cu <= 0 else min(total, cap_cu))
    assert args["m_tiles"] == ("zeros", (3 * m_tiles,), "i32")
    assert args["stream"] == "stream"
    # the XLA operands a, b, the tile table, then the output
    assert [launch_params[i] for i in kernel.buf_arg_idx] == ["A", "B", "m_tiles", "C"]


def test_a_launch_of_part_of_a_super_tile_is_refused(monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "_Kernel", _Recorder)
    with pytest.raises(AssertionError, match="GROUP_M"):
        mod._nt_kernel.__wrapped__(10, 512, 512, 8, GROUP_M=4)
    with pytest.raises(AssertionError, match="GROUP_M"):
        mod._nn_kernel.__wrapped__(12, 4096, 4096, 8)  # GROUP_M 8 at this size


@pytest.mark.parametrize("group_m", [1, 2, 4, 8])
@pytest.mark.parametrize("M, G", [(1, 1), (4096, 7), (5000, 8), (300, 64)])
def test_the_tile_grid_is_whole_super_tiles(M, G, group_m):
    """Every tile of the launch decodes (as group_m_tile_decode(tile, GROUP_M, n_blocks_n, GROUP_M) does in the
    kernels) to a row of the tile table, and every row of the table is decoded."""
    up = _module()._upper(M, 256, G, group_m)
    assert up % group_m == 0 and up - group_m < -(-M // 256) + G <= up
    n_blocks_n = 3
    tiles = np.arange(up * n_blocks_n)
    in_group = tiles % (group_m * n_blocks_n)
    block_m = group_m * (tiles // (group_m * n_blocks_n)) + in_group % group_m
    assert set(block_m.tolist()) == set(range(up))


def test_the_tile_table_covers_every_row_once():
    mod = _module()
    lens = [700, 0, 1300, 0, 512, 900, 0, 588]
    up = mod._upper(4096, 256, len(lens), 8)
    table = np.asarray(mod._m_tiles(jnp.array(lens, jnp.int32), 256, up)).reshape(up, 3)
    seen = np.zeros(sum(lens), np.int32)
    offs = np.concatenate([[0], np.cumsum(lens)])
    for g, start, rows in table:
        if rows:
            assert offs[g] <= start and start + rows <= offs[g + 1]
            seen[start : start + rows] += 1
    assert (seen == 1).all()


def test_the_small_grid_is_whole_super_tiles_too(monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "ROWS_CAP_DIV", 4)
    ups = []
    mod._capped(65536, 256, 8, jnp.array([100] * 8, jnp.int32), lambda up: ups.append(up) or jnp.zeros(()), 8)
    assert len(ups) == 2 and len(set(ups)) == 2 and all(up % 8 == 0 for up in ups)


def _is_gfx950():
    try:
        kind = jax.devices()[0].device_kind.lower()
    except Exception:  # pylint: disable=broad-except
        return False
    return "gfx950" in kind or "mi355" in kind


@pytest.mark.skipif(not _is_gfx950(), reason="the BF16 FlyDSL grouped GEMM kernels are gfx950's")
@pytest.mark.parametrize("N_K", [(320, 512), (1408, 2048), (4096, 4096)])
@pytest.mark.parametrize(
    "lens, M",
    [([700, 0, 1300, 0, 512, 900, 0, 588], 4096), ([2048] * 4, 8192), ([1, 255, 257, 3000], 3600)],
)
def test_grouped_gemm_flydsl_matches_the_reference(N_K, lens, M):
    pytest.importorskip("flydsl")
    from primus_turbo.jax.lax.grouped_gemm_flydsl import grouped_gemm_flydsl
    from tests.jax.ref.gemm_ref import grouped_gemm_ref_fwd_bwd
    from tests.jax.test_utils import compute_snr

    N, K = N_K
    valid = sum(lens)
    group_lens = jnp.array(lens, dtype=jnp.int32)
    key_a, key_b = jax.random.split(jax.random.PRNGKey(0))
    a = jax.random.normal(key_a, (M, K)).astype(jnp.bfloat16)
    b = (jax.random.normal(key_b, (len(lens), K, N)) / K**0.5).astype(jnp.bfloat16)

    def fwd_bwd(a, b):
        out = grouped_gemm_flydsl(a, b, group_lens)
        grads = jax.grad(
            lambda a, b: jnp.sum(grouped_gemm_flydsl(a, b, group_lens).astype(jnp.float32)), argnums=(0, 1)
        )(a, b)
        return (out, *grads)

    out, grad_a, grad_b = jax.jit(fwd_bwd)(a, b)
    ref = grouped_gemm_ref_fwd_bwd(a[:valid], b, group_lens, trans_b=False)
    for x, x_ref in zip((out[:valid], grad_a[:valid], grad_b), ref):
        assert compute_snr(x_ref, x) > 40
    assert not jnp.any(out[valid:])
    assert not jnp.any(grad_a[valid:])
    for g, n in enumerate(lens):
        if n == 0:
            assert not jnp.any(grad_b[g])
