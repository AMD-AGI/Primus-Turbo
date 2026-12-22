###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The deferred B drain of the dense MXFP4 FlyDSL GEMM's K loop (``_MXFP4_DEFER_B_DRAIN``).

The full-tile body's phase barrier waits for the A g2s only (``s_waitcnt vmcnt(8)``); the previous phase's B g2s
stay in flight and the next phase waits for them (``vmcnt(18)`` + ``s_barrier``) right before its first B refill.
The waits are exact only because the vector-memory loads of one wave retire in issue order, so the count in each
wait is checked against the loads the kernel issues:

* ``test_deferred_drain_isa`` (compile only, no GPU): the built ISA of the K loop has, per phase, the
  ``vmcnt(18)`` + ``s_barrier`` after all of the phase's 18 loads and the ``vmcnt(8)`` + ``s_barrier`` that leaves
  the phase's youngest 8 loads (the B g2s, one buffer resource) in flight, no ``vmcnt(0)`` inside the loop, and one
  ``vmcnt(0)`` + ``s_barrier`` at the loop exit. With the flag off every phase barrier is the full drain.
* ``test_grouped_kernels_keep_the_full_vm_drain`` (compile only): the grouped kernels share the K loop but not the
  deferred drain, which only the dense GEMM's call asks for (``defer_b_drain``): with the flag on, the built ISA of
  the grouped NT and variable-K wgrad kernels is identical to the flag-off build, so they keep the full ``vmcnt``
  drain.
* ``test_dense_glu_kernels_keep_the_full_vm_drain`` (compile only): the same for the dense fused GLU / dGLU kernels
  of ``mlp_fp4``, which are built by the same builder and also leave ``defer_b_drain`` off.
* ``test_deferred_drain_bitwise`` (gfx950): the deferred drain's output equals the full drain's bit for bit, and
  both are repeatable. The two builds run in different processes, since the flag is read when the kernel is built and
  neither the launch cache nor FlyDSL's disk cache keys on it.

The two ``..._full_vm_drain`` tests pin the vector-memory side of the phase barrier only. Its ``lgkmcnt`` side, the
LDS reads, is pinned in ``test_gemm_mxfp4_flydsl_lds_order.py``.
"""

import os
import re
import subprocess
import sys
import textwrap

import pytest
import torch

pytest.importorskip("flydsl")

# The dense MXFP4 GEMM at the Flux training shapes (M, N, K): the backward's wgrad / dgrad GEMMs.
_ISA_SHAPES = [(3072, 3072, 16384), (16384, 3072, 12288)]
_BITWISE_SHAPES = [(3072, 3072, 16384), (4096, 3072, 12288), (4096, 6144, 8192)]

# One compile-only build of the prepacked 256 x 256 tile with the config and tiles per workgroup that main's pickers
# choose for the shape, as the Flux backward launches it.
_BUILD = textwrap.dedent(
    """
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as G

    class _Stream:
        cuda_stream = 0

    G._mxfp4_ncu = lambda: 256  # MI355X; no GPU here
    G._MXFP4_DEFER_B_DRAIN = sys.argv[1] == "1"
    M, N, K = map(int, sys.argv[2:5])
    gm, gn, xcd = G._mxfp4_nt_config(M, N, K)
    launch = G._compile_mxfp4_fused(
        K, gm, xcd, gn, 10, G._MXFP4_DENSE_ELGK, prepacked=True, n_tail=N % 256,
        mn=G._mxfp4_mn_specialise(M, N, 256, 256), block_n=256, block_m=256,
    )
    i8 = lambda *s: torch.zeros(*s, dtype=torch.int8)
    flyc.compile(
        launch, i8(M, K // 2), i8(N, K // 2), torch.zeros(M, N, dtype=torch.bfloat16),
        torch.zeros(M * K // 128, dtype=torch.int32), torch.zeros(N * K // 128, dtype=torch.int32), M, N, _Stream(),
    )
    """
)


# Compile-only builds of the grouped kernels (G = 8, bf16): the NT forward / dgrad and the variable-K wgrad.
_BUILD_GROUPED = textwrap.dedent(
    """
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as G
    import primus_turbo.flydsl.grouped_gemm.grouped_gemm_mxfp4_kernel as GK

    class _Stream:
        cuda_stream = 0

    G._MXFP4_DEFER_B_DRAIN = sys.argv[1] == "1"
    i8 = lambda *s: torch.zeros(*s, dtype=torch.int8)
    i32 = lambda *s: torch.zeros(*s, dtype=torch.int32)
    E, N, K, M = 8, 3072, 3072, 4096
    if sys.argv[2] == "nt":
        gm, xcd, gn, span, ntf = GK._GMXFP4_NT_CFG
        launch, _ = GK._compile_grouped_mxfp4_nt_fused(
            K, E, N, gm, xcd, gn, 10, 9, False, k_real=K, span=span, cst_nt=ntf
        )
        flyc.compile(
            launch, i8(M, K // 2), i8(E, N, K // 2), torch.zeros(M, N, dtype=torch.bfloat16),
            i32(M * K // 128), i32(E * N * K // 128), i32(1024), i32(1024), i32(2 * E + 2), M, N, 4096, 1, 1,
            _Stream(),
        )
    else:
        gm, xcd, gn, ntf, wgt = GK._GMXFP4_WGRAD_CFG
        launch, _ = GK._compile_grouped_mxfp4_wgrad_fused(N, N, E, gm, xcd, gn, ntf, wgt, 10, 0, False, False)
        Mt = 8192
        flyc.compile(
            launch, i8(N, Mt // 2), i8(N, Mt // 2), torch.zeros(E, N, N, dtype=torch.bfloat16),
            i32(N * Mt // 32 // 4), i32(N * Mt // 32 // 4), i32(1024), i32(1024), i32(2 * E + 2), Mt, _Stream(),
        )
    """
)


# The checkout under test. The builds run in child processes, some of them in a temporary directory, so put the
# checkout first on their path: otherwise they import the image's installed ``primus_turbo`` (rocm/primus:v26.10
# ships a ``gemm_mxfp4_kernel_stock`` without the deferred drain) and test that instead.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _child_env(**kw):
    env = dict(os.environ, **kw)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_REPO_ROOT, env.get("PYTHONPATH")) if p)
    return env


def _isa(tmp_path, defer, shape, build=_BUILD, args=(), all_modules=False):
    tmp_path.mkdir()
    env = _child_env()
    env.update(
        COMPILE_ONLY="1",
        FLYDSL_COMPILE_COMPILE_ONLY="1",
        ARCH="gfx950",
        FLYDSL_COMPILE_ARCH="gfx950",
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_DUMP_IR="1",
        FLYDSL_DUMP_DIR=str(tmp_path),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
    )
    subprocess.run(
        [sys.executable, "-c", build, str(int(defer)), *args, *map(str, shape)],
        env=env,
        check=True,
        cwd=tmp_path,
    )
    found = sorted(
        os.path.join(d, f) for d, _, fs in os.walk(tmp_path) for f in fs if f.endswith("_final_isa.s")
    )
    if all_modules:  # the scale preshuffle and the GEMM are separate modules
        assert found, found
        return "\n".join(open(p).read() for p in found)
    assert len(found) == 1, found
    with open(found[0]) as f:
        return f.read()


def _k_loop(isa):
    """The K loop's asm lines (label ``1:`` to its ``s_cbranch_scc0 1b``) and the two lines right after it.

    A bare ``s_waitcnt lgkmcnt(0)`` is skipped when it is one of them: whether the block ends with an LDS drain (merged
    #693 adds one at the end of the block, after the tail phases) does not change what this test pins, the B g2s
    drain (``vmcnt``) at the loop exit, so the test holds with and without it."""
    lines = [ln.strip() for ln in isa.splitlines()]
    begin = lines.index("1:")
    end = next(i for i in range(begin, len(lines)) if lines[i] == "s_cbranch_scc0 1b")
    after = [ln for ln in lines[end + 1 : end + 4] if ln != "s_waitcnt lgkmcnt(0)"]
    return lines[begin:end], after[:2]


def _phases(loop):
    """The loop body's two phases, each from the previous phase barrier's end to its own: the ``vmcnt`` waits
    (with their following ``s_barrier``) and the ``buffer_load`` lines, in order. The phase barriers are the
    waits that carry ``lgkmcnt``; the label ``7:`` between the phases is not an instruction."""
    out, cur = [], []
    for i, ln in enumerate(loop):
        m = re.match(r"s_waitcnt vmcnt\((\d+)\)", ln)
        if ln.startswith("buffer_load"):
            cur.append(ln)
        elif m:
            assert loop[i + 1] == "s_barrier", f"{ln} is not followed by s_barrier"
            cur.append((int(m.group(1)), "lgkmcnt" in ln))
            if "lgkmcnt" in ln:  # the phase barrier ends the phase
                out.append(cur)
                cur = []
    assert not cur, cur
    return out


def _resource(load):
    return re.search(r"s\[\d+:\d+\]", load).group(0)


@pytest.mark.parametrize("shape", _ISA_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_deferred_drain_isa(tmp_path, shape):
    loop, after = _k_loop(_isa(tmp_path / "defer", True, shape))
    phases = _phases(loop)
    assert len(phases) == 2, "the loop body is two K phases"
    for ph in phases:
        loads = [x for x in ph if isinstance(x, str)]
        waits = [x for x in ph if not isinstance(x, str)]
        # Each phase issues 2 scale loads + 8 A g2s + 8 B g2s, then waits twice: the previous phase's B g2s
        # (all 18 of this phase's loads are younger), and at the phase barrier all but the 8 youngest.
        assert len(loads) == 18, loads
        assert waits == [(18, False), (8, True)], waits
        # The 8 youngest loads (the ones the phase barrier leaves in flight) are one buffer resource's B g2s,
        # distinct from the A g2s before them.
        assert len({_resource(x) for x in loads[-8:]}) == 1
        assert _resource(loads[-8]) != _resource(loads[-9])
    # Loop exit: the last phase's B g2s retire once, with a barrier, before any code after the loop.
    assert after == ["s_waitcnt vmcnt(0)", "s_barrier"], after
    assert not any(re.match(r"s_waitcnt vmcnt\(0\)", ln) for ln in loop), "a full drain inside the K loop"


@pytest.mark.parametrize("shape", _ISA_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_full_drain_isa(tmp_path, shape):
    """With the flag off the phase barrier is the full drain, which is the scheme the deferred drain relaxes."""
    loop, _ = _k_loop(_isa(tmp_path / "full", False, shape))
    phases = _phases(loop)
    assert len(phases) == 2
    for ph in phases:
        assert [x for x in ph if not isinstance(x, str)] == [(0, True)], ph


@pytest.mark.parametrize("kernel", ["nt", "wgrad"])
def test_grouped_kernels_keep_the_full_vm_drain(tmp_path, kernel):
    """The grouped kernels share the dense K loop, but only the dense GEMM's call defers the B drain.

    The vm drain only: the built ISA is compared as a whole, so this says nothing about the LDS reads' ``lgkmcnt``
    (``test_gemm_mxfp4_flydsl_lds_order.py``)."""
    on = _isa(tmp_path / "on", True, (), _BUILD_GROUPED, (kernel,))
    off = _isa(tmp_path / "off", False, (), _BUILD_GROUPED, (kernel,))
    assert on == off, "the flag changed a grouped kernel"
    # the deferred drain's wait before a phase's first B refill (vmcnt(18)) is not in a grouped kernel
    assert "s_waitcnt vmcnt(18)" not in on


# Compile-only builds of the dense fused GLU (forward) and dGLU (backward) kernels of ``mlp_fp4``
# (``_glu_quant_entry``): both are built by the dense builder.
_BUILD_GLU = textwrap.dedent(
    """
    import sys
    import flydsl.compiler as flyc
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as G

    class _Stream:
        cuda_stream = 0

    G._mxfp4_ncu = lambda: 256  # MI355X; no GPU here
    G._MXFP4_DEFER_B_DRAIN = sys.argv[1] == "1"
    glu = sys.argv[2] == "glu"
    M, I, K = 4096, 1536, 3072
    gm, xcd, gn = G._mxfp4_nt_config(M, I, K)
    launch = G._compile_mxfp4_fused(
        K, gm, xcd, gn, 10, 9, n_tail=0 if glu else I % 256, mn=(M, I), glu=glu, glu_i=I, glu_act_quant=glu,
        dglu=not glu, dglu_act_quant=not glu,
    )
    i8 = lambda *s: torch.zeros(*s, dtype=torch.int8)
    i32 = lambda *s: torch.zeros(*s, dtype=torch.int32)
    bn = 2 * I if glu else I
    f32 = torch.zeros(M, dtype=torch.float32)
    args = [i8(M, K // 2), i8(bn, K // 2), torch.zeros(M, 2 * I if glu else I, dtype=torch.bfloat16), i8(M * K // 32),
            i8(bn * K // 32), i32(M * K // 128), i32(bn * K // 128), M, I, f32]
    if not glu:
        args.append(f32)
    args += [i32(M * I // 4), i8(M * I // 32), i32(M * I // 4), i8(M * I // 32), M, 0, 0, _Stream()]
    flyc.compile(launch, *args)
    """
)


@pytest.mark.parametrize("kernel", ["glu", "dglu"])
def test_dense_glu_kernels_keep_the_full_vm_drain(tmp_path, kernel):
    """The dense GLU / dGLU kernels of ``mlp_fp4`` come from the dense builder; they keep the full vm drain."""
    on = _isa(tmp_path / "on", True, (), _BUILD_GLU, (kernel,), all_modules=True)
    off = _isa(tmp_path / "off", False, (), _BUILD_GLU, (kernel,), all_modules=True)
    assert on == off, "the flag changed a dense GLU kernel"


_WORKER = textwrap.dedent(
    """
    import sys
    import torch
    import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as G

    defer, out_path = sys.argv[1] == "1", sys.argv[2]
    shapes = [tuple(map(int, s.split("x"))) for s in sys.argv[3:]]
    G._MXFP4_DEFER_B_DRAIN = defer
    E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")

    def codes(rows, K, g):
        x = torch.randn(rows, K // 32, 32, device="cuda", generator=g)
        x = x / (x.abs().amax(-1, keepdim=True) / 6.0)
        mag = (x.abs().unsqueeze(-1) - E2M1).abs().argmin(-1).to(torch.uint8)
        c = (mag | ((x < 0).to(torch.uint8) << 3)).reshape(rows, K)
        return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()

    res = {}
    for M, N, K in shapes:
        g = torch.Generator(device="cuda").manual_seed(M + N + K)
        a, b = codes(M, K, g), codes(N, K, g)
        a_s = torch.randint(118, 133, (M, K // 32), dtype=torch.uint8, device="cuda", generator=g)
        b_s = torch.randint(118, 133, (N, K // 32), dtype=torch.uint8, device="cuda", generator=g)
        a_sp, b_sp = G.preshuffle_mxfp4_scales(a_s, b_s, M, N, K)
        outs = []
        for _ in range(4):  # repeat runs of one launch must agree with each other
            o = G.gemm_mxfp4_flydsl_kernel(a, a_sp, b, b_sp, scales_prepacked=True, k=K).clone()
            torch.cuda.synchronize()
            outs.append(o)
        res[f"{M}x{N}x{K}"] = torch.stack(outs).cpu()
    torch.save(res, out_path)
    """
)


def _run_arm(tmp_path, defer):
    env = _child_env(FLYDSL_RUNTIME_ENABLE_CACHE="0")
    out = tmp_path / f"out_{int(defer)}.pt"
    subprocess.run(
        [
            sys.executable,
            "-c",
            _WORKER,
            str(int(defer)),
            str(out),
            *("x".join(map(str, s)) for s in _BITWISE_SHAPES),
        ],
        env=env,
        check=True,
    )
    return torch.load(out)


@pytest.mark.deterministic
def test_deferred_drain_bitwise(tmp_path):
    """The deferred drain's outputs equal the full drain's (the scheme of the determinism suite's fix) bit for
    bit, and repeat runs of each agree with each other."""
    # Imported here: the helper loads the C++ extension, which the compile-only tests above do not need.
    from tests.pytorch.ops.determinism_helper import require_gfx950, require_mxfp4

    require_mxfp4()
    require_gfx950("FlyDSL MXFP4 GEMM")
    deferred, full = _run_arm(tmp_path, True), _run_arm(tmp_path, False)
    assert deferred.keys() == full.keys()
    for name in deferred:
        d, f = deferred[name], full[name]
        assert torch.isfinite(f.float()).all(), name
        for i in range(1, d.shape[0]):
            assert torch.equal(d[i].view(torch.int16), d[0].view(torch.int16)), f"{name}: deferred, run {i}"
            assert torch.equal(f[i].view(torch.int16), f[0].view(torch.int16)), f"{name}: full, run {i}"
        assert torch.equal(d[0].view(torch.int16), f[0].view(torch.int16)), f"{name}: deferred != full drain"
