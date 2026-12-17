###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Host-side guards of the sign schemes (primus_turbo/pytorch/ops/scheme2.py). No GPU work.

scheme2 reads its configuration (NUMBUG_*) at import, so every scenario runs in a fresh interpreter with its own
environment. Without torch (a CPU-only checkout) the scenarios load scheme2 by path against minimal torch / triton
stubs; with torch they import the installed package.
"""

import os
import subprocess
import sys
import textwrap
import unittest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

_PRELUDE = r'''
import importlib.util, json, os, sys, types, warnings
ROOT = sys.argv[1]


class _Any(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        v = _Any(f"{self.__name__}.{name}")
        setattr(self, name, v)
        return v

    def __call__(self, *a, **k):
        return a[0] if len(a) == 1 and callable(a[0]) and not k else self


try:
    import torch
except ImportError:  # CPU-only checkout: minimal stub (scheme2 touches torch only on device paths at import)
    torch = _Any("torch")
    torch.cuda = _Any("torch.cuda")
    torch.cuda.is_available = lambda: False
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.distributed = _Any("torch.distributed")
    torch.distributed.is_available = lambda: False
    sys.modules.update({"torch": torch, "torch.cuda": torch.cuda, "torch.distributed": torch.distributed})
try:
    import triton
except ImportError:
    triton = _Any("triton")
    triton.language = _Any("triton.language")
    sys.modules.update({"triton": triton, "triton.language": triton.language})
sys.path.insert(0, ROOT)
try:
    from primus_turbo.pytorch.ops import scheme2 as s2
except Exception:  # package not importable here (no torch, or no built extension): load scheme2 by path
    for _m in [m for m in sys.modules if m == "primus_turbo" or m.startswith("primus_turbo.")]:
        del sys.modules[_m]
    pt = types.ModuleType("primus_turbo")
    pt.__path__ = []
    hooks = types.ModuleType("primus_turbo.triton_stage_hooks")
    hooks.register_llir = hooks.register_amdgcn = lambda *a, **k: None
    hooks._TTGIR = {}
    hooks.register_ttgir = hooks._TTGIR.__setitem__
    pt.triton_stage_hooks = hooks
    sys.modules.update({"primus_turbo": pt, "primus_turbo.triton_stage_hooks": hooks})
    for _pkg in ("primus_turbo.triton", "primus_turbo.triton.grouped_gemm"):  # nb_xpost (NUMBUG_S4_XPOST) by path
        _m = types.ModuleType(_pkg)
        _m.__path__ = []
        sys.modules[_pkg] = _m
    _spec = importlib.util.spec_from_file_location(
        "primus_turbo.triton.grouped_gemm.nb_xpost",
        os.path.join(ROOT, "primus_turbo", "triton", "grouped_gemm", "nb_xpost.py"))
    _nbx = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_nbx)
    sys.modules["primus_turbo.triton.grouped_gemm"].nb_xpost = _nbx
    sys.modules[_spec.name] = _nbx
    spec = importlib.util.spec_from_file_location(
        "scheme2_under_test", os.path.join(ROOT, "primus_turbo", "pytorch", "ops", "scheme2.py"))
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
s2.dseed = lambda dev=None: None  # no device tensor: host-side checks only


def raises(exc, fn, *a, match=None, **k):
    try:
        fn(*a, **k)
    except exc as e:
        assert match is None or match in str(e), (match, str(e))
        return e
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def ts_launch():
    return s2.dense_nb(0, 1024, False, True, ts=True)


class Dt:
    def __init__(self, dtype):
        self.dtype = dtype
'''


def _run(env, code):
    full_env = {k: v for k, v in os.environ.items() if not k.startswith(("NUMBUG_", "PRIMUS_TURBO_DSV4UP_"))}
    full_env.pop("PRIMUS_TURBO_GEMM_EVICT_SAFE", None)
    full_env.pop("WORLD_SIZE", None)
    full_env.update(env)
    return subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(code) + "\nprint('SCENARIO-OK')\n", _ROOT],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=600,
    )


class TestScheme2Guards(unittest.TestCase):
    def ok(self, env, code):
        r = _run(env, code)
        self.assertIn("SCENARIO-OK", r.stdout, f"env {env}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        return r

    def fails_at_import(self, env, exc, match):
        r = _run(env, "")
        self.assertNotIn("SCENARIO-OK", r.stdout)
        self.assertIn(exc, r.stderr)
        self.assertIn(match, r.stderr)

    def test_unknown_scheme_raises(self):
        self.fails_at_import({"NUMBUG_SCHEME": "S4"}, "ValueError", "NUMBUG_SCHEME='S4'")
        self.fails_at_import({"NUMBUG_SCHEME": "s5"}, "ValueError", "NUMBUG_SCHEME='s5'")

    def test_negative_controls_need_test_mode(self):
        for flag in ("NUMBUG_NEG_NO_UNSIGN", "NUMBUG_NEG_NO_EPI_SIGN", "NUMBUG_NEG_FIXED_SIGNS"):
            self.fails_at_import({flag: "1"}, "RuntimeError", flag)
        self.ok({"NUMBUG_NEG_NO_UNSIGN": "1", "NUMBUG_TEST_MODE": "1"},
                "assert s2.NEG_NO_UNSIGN and s2.provenance()['negative_controls'] == ['NUMBUG_NEG_NO_UNSIGN']")
        self.ok({"NUMBUG_NEG_FIXED_SIGNS": "0"}, "assert not s2.FIXED_SIGNS")

    def test_plain(self):
        self.ok({}, """
            assert not s2.ON and not s2.TILE
            s2.refuse("gemm_fp4")  # no-op on plain runs
            for _ in range(5):
                ts_launch()  # kernel-test mode (NB_TS without NUMBUG_SCHEME=s4): no freshness check
            p = s2.provenance()
            json.dumps(p)
            assert p["scheme"] == "plain" and p["key_version"] == s2.KEY_VERSION and p["iteration"] is None, p
            assert p["tile"]["s4_gran"] == "tile", p
            s2.set_iteration(3)
            assert s2.provenance()["iteration"] == 3 and s2.last_iteration() == 3
        """)

    def test_need_k128_and_dtypes(self):
        self.ok({}, """
            raises(ValueError, s2.need_k128, 1000, "x", match="K % 128 == 0")
            s2.need_k128(1024, "x")
            e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
            s2.need_ocp_fp8("dense", Dt(e4), Dt(e4), e4m3=True)
            s2.need_ocp_fp8("grouped", Dt(e4), Dt(e5))
            raises(ValueError, s2.need_ocp_fp8, "dense", Dt(e4), Dt(e5), e4m3=True, match="E5M2")
            for name in ("float8_e4m3fnuz", "float8_e5m2fnuz"):
                if getattr(torch, name, None) is not None:
                    raises(ValueError, s2.need_ocp_fp8, "grouped", Dt(getattr(torch, name)), match="FNUZ")
            raises(ValueError, s2.need_ocp_fp8, "grouped", Dt(torch.bfloat16), match="not an OCP FP8")
        """)

    def test_scheme4_seed_freshness(self):
        self.ok({"NUMBUG_SCHEME": "s4"}, """
            assert s2.TILE and s2.FUSED
            raises(RuntimeError, ts_launch, match="before scheme2.set_iteration")
            s2.set_iteration(5)
            s2.check_iteration(5)
            raises(RuntimeError, s2.check_iteration, 6)
            s2.set_s4_max_launches(3)
            for _ in range(3):
                ts_launch()
            raises(RuntimeError, ts_launch, match="launches since set_iteration(5)")
            s2.set_iteration(6)  # renews the seed: count restarts
            for _ in range(3):
                ts_launch()
            assert s2.last_iteration() == 6 and s2.provenance()["iteration"] == 6
            assert s2.provenance()["dseed"] == s2.dseed_value(6)
        """)

    def test_scheme4_stale_seed_escape(self):
        self.ok({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_ALLOW_STALE_SEED": "1", "NUMBUG_S4_MAX_LAUNCHES": "2"}, """
            s2.set_iteration(1)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                for _ in range(5):
                    ts_launch()
            msgs = [str(x.message) for x in w]
            assert len([m for m in msgs if "launches since set_iteration" in m]) == 1, msgs
        """)

    def test_scheme4_no_unfused_path_and_refuse(self):
        self.ok({"NUMBUG_SCHEME": "s4"}, """
            raises(RuntimeError, s2.dense_gemm, None, None, None, None, None, None, 0, fused=False,
                   match="no unfused path")
            raises(RuntimeError, s2.dense_gemm_split, None, None, None, None, None, None, None, "n", 0, fused=False,
                   match="no unfused path")
            for e in ("gemm_fp4", "grouped_gemm_fp4", "a6w4", "grouped_mlp_fp8", "flash_attn_fp8"):
                raises(RuntimeError, s2.refuse, e, match="not instrumented")
        """)
        self.ok({"NUMBUG_SCHEME": "s4", "NUMBUG_ALLOW_UNINSTRUMENTED": "gemm_fp4, a6w4"}, """
            s2.refuse("gemm_fp4")
            s2.refuse("a6w4")
            raises(RuntimeError, s2.refuse, "flash_attn_fp8")
        """)

    def test_refuse_is_first_statement(self):
        """Every uninstrumented entry refuses before doing anything else: only the docstring and imports may precede
        the scheme2 refuse() call, so no quantizer compile or launch runs ahead of the refusal (a6w4_mm and
        a6w4_mm_qa used to quantize the weight first). Static check, no GPU."""
        import ast

        def is_refuse(st):
            return (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Attribute) and st.value.func.attr == "refuse")

        ops = os.path.join(_ROOT, "primus_turbo", "pytorch", "ops")
        sites = []
        for d, _, fs in os.walk(ops):
            for f in fs:
                if not f.endswith(".py") or f == "scheme2.py":
                    continue
                path = os.path.join(d, f)
                for fn in ast.walk(ast.parse(open(path).read())):
                    if not isinstance(fn, ast.FunctionDef) or not any(is_refuse(st) for st in fn.body):
                        continue
                    sites.append(fn.name)
                    for st in fn.body:
                        if is_refuse(st):
                            break
                        doc = isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant)
                        self.assertTrue(doc or isinstance(st, (ast.Import, ast.ImportFrom)),
                                        f"{os.path.relpath(path, _ROOT)}:{st.lineno} {fn.name}: "
                                        f"'{ast.unparse(st)[:60]}' runs before refuse()")
        for name in ("a6w4_mm", "a6w4_mm_qa", "a6w4_mm_prequant_w", "gemm_fp4", "grouped_gemm_fp4",
                     "grouped_mlp_fp8", "flash_attn_fp8_func", "gemm_mxfp4_gfx1250"):
            self.assertIn(name, sites)

    def test_beta1_variable_k_and_k128_raise(self):
        self.ok({"NUMBUG_SCHEME": "s1", "NUMBUG_S3_FUSED": "1"}, """
            s2.set_iteration(0)
            s2.FUSE_NOW[0] = s2.grouped_nb(1, 2, False, True, gglob=True, ops=0)
            raises(ValueError, s2.fused_kernel_args, "_grouped_mxfp8_variable_k_gemm_kernel", K=None, beta_is_one=True,
                   match="beta = 1")
            s2.FUSE_NOW[0] = s2.grouped_nb(1, 2, False, True, glob=1, ops=0)
            raises(ValueError, s2.fused_kernel_args, "_grouped_mxfp8_persistent_gemm_kernel", K=1000,
                   match="K % 128 == 0")
            s2.FUSE_NOW[0] = s2.grouped_nb(1, 2, False, True, glob=1, ops=0)
            kw = s2.fused_kernel_args("_grouped_mxfp8_persistent_gemm_kernel", K=1024)
            assert kw["NB_ALT"] == 1 and "NB_TS" not in kw, kw
            raises(RuntimeError, s2.guard, "gemm_fp8_impl", always=True, match="hipBLASLt")
        """)

    def test_dp_rank_warning(self):
        code = """
            s2.set_iteration(0)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                s2.next_call()
                s2.next_call()
            n = len([x for x in w if "DP rank was never set" in str(x.message)])
            assert n == {n}, [str(x.message) for x in w]
        """
        self.ok({"NUMBUG_SCHEME": "s4", "WORLD_SIZE": "8"}, code.format(n=1))
        self.ok({"NUMBUG_SCHEME": "s4", "WORLD_SIZE": "8", "NUMBUG_DP_RANK": "3"}, code.format(n=0))
        self.ok({"NUMBUG_SCHEME": "s4", "WORLD_SIZE": "1"}, code.format(n=0))
        self.ok({"NUMBUG_SCHEME": "s1", "WORLD_SIZE": "8"}, code.format(n=0))  # Scheme 1 has no random keys

    def test_no_seed_write_in_graph_capture(self):
        self.ok({"NUMBUG_SCHEME": "s4"}, """
            s2.torch.cuda.is_available = lambda: True
            s2.torch.cuda.is_current_stream_capturing = lambda: True
            raises(RuntimeError, s2._no_capture, "x", match="CUDA graph capture")
            s2.torch.cuda.is_current_stream_capturing = lambda: False
            s2._no_capture("x")
        """)

    def test_s4_option_values(self):
        """NUMBUG_S4_GRAN / NUMBUG_S4_XPOST / NUMBUG_S4_XPOST_VK are validated at import (explicit raises)."""
        self.fails_at_import({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_GRAN": "tiles"}, "ValueError", "NUMBUG_S4_GRAN")
        self.fails_at_import({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_XPOST": "2"}, "ValueError", "NUMBUG_S4_XPOST")
        self.fails_at_import({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_XPOST": "1", "NUMBUG_S4_XPOST_VK": "c"}, "ValueError",
                             "NUMBUG_S4_XPOST_VK")
        self.ok({"NUMBUG_SCHEME": "s4"}, """
            assert s2.GRAN == "tile" and s2.TS_MODE == 1 and s2.XPOST and s2.XPOST_MODE == "1"
            p = s2.provenance()
            assert p["tile"]["s4_gran"] == "tile" and p["hooks"]["s4_xpost"] == "1", p
            assert p["hooks"]["tdm_vnop"] == os.environ.get("PRIMUS_TURBO_GEMM_TDM_VNOP", "1"), p
            assert p["hooks"]["tdm_dup"] == os.environ.get("PRIMUS_TURBO_GEMM_TDM_DUP", "0"), p
            assert {"s4_xpost_vk", "i8xor_i32", "tdm_vnop", "tdm_dup", "tdm_waitcap", "stage_hooks"} <= set(p["hooks"])
            json.dumps(p)
        """)
        self.ok({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_XPOST": "0"}, """
            assert not s2.XPOST and s2.provenance()["hooks"]["s4_xpost"] == "0"
        """)
        for scheme in ("s1", "s3"):
            self.ok({"NUMBUG_SCHEME": scheme}, """
                assert not s2.XPOST and s2.XPOST_MODE == "0"
            """)
        self.ok({}, """
            assert s2.SCHEME == "" and not s2.XPOST and s2.XPOST_MODE == "0"
        """)

    def test_s4_gran(self):
        """call / step: one sigma per launch / per step (NB_TS=3) on the dense kernels; the grouped kernels refuse."""
        code = """
            s2.set_iteration(7)
            nb = ts_launch()
            assert nb["NB_TS"] == 3 and nb["nb_key_a"] == s2.i32(s2.key({c}, "A")), nb
            s2.FUSE_NOW[0] = s2.grouped_nb(1, 0, False, True, glob=1, ts=True)
            raises(RuntimeError, s2.fused_kernel_args, "_grouped_mxfp8_persistent_gemm_kernel", K=1024,
                   match="tile mode only")
            assert s2.provenance()["tile"]["s4_gran"] == "{g}"
        """
        self.ok({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_GRAN": "call"}, code.format(c=0, g="call"))
        self.ok({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_GRAN": "step"}, code.format(c=-1, g="step"))
        self.ok({"NUMBUG_SCHEME": "s4"}, """
            s2.set_iteration(7)
            nb = ts_launch()
            assert nb["NB_TS"] == 1 and nb["nb_key_a"] == s2.i32(s2.key(0, "A")), nb  # tile: keys unchanged
        """)

    def test_s4_xpost_fail_closed(self):
        """NUMBUG_S4_XPOST: grouped Scheme 4 launches get NB_XPOST=1 and name the kernel the TTGIR hook must rewrite;
        a compile of that kernel the hook leaves unchanged raises instead of running with an unsigned operand."""
        self.ok({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_XPOST": "1"}, """
            nbx = sys.modules["primus_turbo.triton.grouped_gemm.nb_xpost"]
            assert s2.XPOST and s2.XPOST_EXPECT is nbx.EXPECT
            assert s2.provenance()["hooks"]["s4_xpost"] == "1"
            P, V = "_grouped_mxfp8_persistent_gemm_kernel", "_grouped_mxfp8_variable_k_gemm_kernel"
            s2.set_iteration(3)
            s2.launch_hit(P)
            s2.FUSE_NOW[0] = s2.grouped_nb(5, 0, False, True, glob=1, ts=True)
            kw = s2.fused_kernel_args(P, K=1024)
            assert kw["NB_XPOST"] == 1 and kw["NB_TS"] == 1 and nbx.EXPECT[0] == P, (kw, nbx.EXPECT)

            class Mod:
                def __init__(self, t):
                    self.t = t

                def str(self):
                    return self.t

            plain = Mod(chr(10).join(["module {", "  tt.func public @%s(%%arg0: i32) {" % P, "    tt.return", "  }",
                                      "}"]))
            raises(RuntimeError, nbx._hook, plain, match="not rewritten")
            other = Mod(plain.t.replace(P, V))
            assert nbx._hook(other) is other  # not the kernel of this launch
            s2.launch_hit(V)  # the next launch clears the expectation
            assert nbx.EXPECT[0] is None and nbx._hook(plain) is plain
            s2.FUSE_NOW[0] = s2.grouped_nb(5, 0, False, True, gglob=True, ts=True)
            kw = s2.fused_kernel_args(V)
            assert kw["NB_XPOST"] == 1 and nbx.EXPECT[0] == V, (kw, nbx.EXPECT)
            nbx.EXPECT[0] = None
            s2.FUSE_NOW[0] = s2.grouped_nb(5, 0, False, True, glob=1, ts=False)  # Scheme 1 launch: no NB_XPOST
            kw = s2.fused_kernel_args(P, K=1024)
            assert "NB_XPOST" not in kw and nbx.EXPECT[0] is None, kw
            s2._CNEG_COMPILING = 0
        """)
        self.ok({"NUMBUG_SCHEME": "s4", "NUMBUG_S4_XPOST": "1"}, """
            hooks = sys.modules["primus_turbo.triton_stage_hooks"]
            hooks._TTGIR.clear()  # the hook not registered: refuse the launch
            s2.set_iteration(3)
            s2.FUSE_NOW[0] = s2.grouped_nb(5, 0, False, True, glob=1, ts=True)
            raises(RuntimeError, s2.fused_kernel_args, "_grouped_mxfp8_persistent_gemm_kernel", K=1024,
                   match="needs the nb_xpost TTGIR hook")
        """)

    def test_cneg_hooks_fail_closed(self):
        self.ok({}, """
            W = ("  %r{i} = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v16i32.v16i32(i32 0, "
                 "<16 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %c, i32 0, i32 0, i32 %sa, i32 0, i32 0, "
                 "i32 %sb, i1 false, i1 false)")
            head = "define amdgpu_kernel void @dsv4up_gemm_kernel(ptr %p) {"
            good = "\\n".join([head, W.format(i=0), W.format(i=1), "}"])
            s2._CNEG_COMPILING = 0
            assert s2._cneg(good) == good  # plain compile: untouched
            s2._CNEG_COMPILING = 1
            out = s2._cneg(good)
            assert out.count("i16 1, ") == 2 and "i16 0, " not in out, out
            odd = good.replace("call <8 x float>", "call contract <8 x float>", 1)  # a WMMA the pattern misses
            raises(RuntimeError, s2._cneg, odd, match="1 of 2 WMMA")
            raises(RuntimeError, s2._cneg, head + "\\n}", match="0 of 0 WMMA")
            neg = "  v_wmma_scale_f32_16x16x128_f8f6f4 v[0:7], v[8:23], v[24:39], v[0:7], v40, v41 neg_lo:[0,0,1]"
            pos = "  v_wmma_scale_f32_16x16x128_f8f6f4 v[0:7], v[8:23], v[24:39], v[0:7], v40, v41"
            s2._cneg_isa_check("dsv4up_gemm_kernel", "\\n".join([neg, neg]))
            raises(RuntimeError, s2._cneg_isa_check, "dsv4up_gemm_kernel", "\\n".join([neg, pos]), match="1 of 2")
            raises(RuntimeError, s2._cneg_isa_check, "dsv4up_gemm_kernel", "s_endpgm", match="0 of 0")
            s2._CNEG_COMPILING = 0
        """)


if __name__ == "__main__":
    unittest.main()
