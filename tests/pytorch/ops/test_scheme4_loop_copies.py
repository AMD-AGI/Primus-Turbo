###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Source-only checks of the Scheme 4 sign paths (no GPU, no torch, no Triton: ast only).

1. dsv4s runs Scheme 4 as one of two copies of its main loop per tile (loop versioning); dsv4up / split run the
   single plain loop with sigma folded into its A masks, and keep the two-copy form only as the perf controls
   NB_TS 2 / 4 (whose bits must equal Scheme 4's). The copy is _nb_mainloop; the plain path inlines the same loop
   (dsv4s: under ``if NB_TS: ... else:``; dsv4up: under ``if NB_TS == 2 or NB_TS == 4: ... else:``). Both must stay
   the same code (same slots, waits and WMMA order), or the copies and the plain kernel would accumulate in a
   different order. Checked on the AST, with the Scheme 4 mask / phase arguments (dsv4s: XA) taken out.
2. The sigma = -1 and sigma = +1 calls of _nb_mainloop differ only in the A masks (dsv4up: nb_a0 / nb_a1 swapped;
   dsv4s: XA 2 / 1). dsv4up: the one-loop A masks are the Scheme 1 masks with sigma XORed in.
3. The compile-time guards of the sign paths ("sign scheme: ..." static asserts) hold for every supported
   configuration and fail for the unsupported ones (beta = 1 variable-K with output signs, masked K tail, K-block
   size, missing C-neg compile).
4. Every static_assert condition in these kernels is a real bool: Triton / Gluon evaluate ``a or b`` / ``a and b``
   on constexprs like Python and return an operand, so a bare constexpr int operand (``... or NUMBUG_CNEG``) can make
   the condition an int, which static_assert rejects ("Assertion condition could not be determined at
   compile-time"). Each operand of an and / or chain must be a comparison, a ``not``, or a nested chain of those.
"""

import ast
import copy as copy_mod
import os
import unittest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_DSV4UP = os.path.join(_ROOT, "primus_turbo", "gluon", "gemm", "gemm_fp8blk_kernel.py")
_DSV4S = os.path.join(_ROOT, "primus_turbo", "gluon", "gemm", "gemm_fp8blk_smalltile_kernel.py")
_GROUPED = os.path.join(_ROOT, "primus_turbo", "triton", "grouped_gemm", "grouped_gemm_fp8_kernel.py")


def _functions(path):
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _if_name(fn, name):
    """The first ``if <name>:`` statement in fn."""
    for node in ast.walk(fn):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == name:
            return node
    raise AssertionError(f"no 'if {name}:' in {fn.name}")


def _if_test(fn, test):
    """The first ``if <test>:`` statement in fn (test compared as source text)."""
    for node in ast.walk(fn):
        if isinstance(node, ast.If) and ast.unparse(node.test) == test:
            return node
    raise AssertionError(f"no 'if {test}:' in {fn.name}")


def _sigma_branch(ts_if):
    """``if nb_sg != 0:`` inside the NB_TS branch."""
    for node in ts_if.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and ast.unparse(node.test) == "nb_sg != 0":
            return node
    raise AssertionError("no 'if nb_sg != 0:' in the NB_TS branch")


def _mainloop_calls(stmts):
    out = []
    for s in stmts:
        for node in ast.walk(s):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_nb_mainloop":
                out.append(node)
    return out


class _DropArg(ast.NodeTransformer):
    """Remove the trailing positional argument named `arg` from calls of `funcs`."""

    def __init__(self, funcs, arg):
        self.funcs, self.arg = funcs, arg

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in self.funcs and node.args:
            last = node.args[-1]
            if isinstance(last, ast.Name) and last.id == self.arg:
                node.args = node.args[:-1]
        return node


def _dump(stmts):
    return [ast.dump(s) for s in stmts]


def _first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if ast.dump(x) != ast.dump(y):
            return f"statement {i}:\n{ast.unparse(x)}\n---\n{ast.unparse(y)}"
    return f"statement counts {len(a)} vs {len(b)}"


class TestLoopCopies(unittest.TestCase):
    def test_dsv4up_copies_identical(self):
        fns = _functions(_DSV4UP)
        copy = fns["_nb_mainloop"].body
        self.assertIsInstance(copy[-1], ast.Return)
        copy = copy[:-1]
        plain = _if_test(fns["_gemm_tile"], "NB_TS == 2 or NB_TS == 4").orelse
        self.assertEqual(_dump(copy), _dump(plain), _first_diff(copy, plain))

    def test_dsv4up_one_loop_masks(self):
        """Scheme 4 (NB_TS 1 / 3) takes the one-loop branch with the Scheme 1 masks XOR sigma; sigma is the constexpr 0
        unless NB_TS, so plain / Scheme 1 / Scheme 3 masks are unchanged."""
        body = _functions(_DSV4UP)["_gemm_tile"].body
        src = [ast.unparse(st) for st in body]
        i_sg = src.index("nb_sg = 0")
        i_ts = next(i for i, t in enumerate(src) if t.startswith("if NB_TS:\n"))
        i_a0 = src.index("nb_a0 = ((nb_ra ^ nb_sg) * 128).to(gl.uint8)")
        i_a1 = src.index("nb_a1 = ((nb_ra ^ NB_ALT ^ nb_sg) * 128).to(gl.uint8)")
        i_ctl = src.index(next(t for t in src if t.startswith("if NB_TS == 2 or NB_TS == 4:")))
        self.assertTrue(i_sg < i_ts < i_a0 < i_a1 < i_ctl, (i_sg, i_ts, i_a0, i_a1, i_ctl))
        # no other assignment of the masks in _gemm_tile (the controls pass their own constant masks)
        n = sum(1 for node in ast.walk(_functions(_DSV4UP)["_gemm_tile"]) if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in ("nb_a0", "nb_a1") for t in node.targets))
        self.assertEqual(n, 2)

    def test_dsv4s_copies_identical(self):
        fns = _functions(_DSV4S)
        copy = fns["_nb_mainloop"].body
        self.assertIsInstance(copy[-1], ast.Return)
        copy = [_DropArg(("_step", "_tail"), "XA").visit(c) for c in copy_mod.deepcopy(copy[:-1])]
        plain = _if_name(fns["dsv4s_gemm_kernel"], "NB_TS").orelse
        self.assertEqual(ast.unparse(plain[0]), "nb_sg = 0")
        plain = plain[1:]
        self.assertEqual(_dump(copy), _dump(plain), _first_diff(copy, plain))
        # every _step / _tail call of the copy passes XA (the plain loop's default XA = 0 is the unsigned path)
        n_xa = sum(
            1
            for node in ast.walk(fns["_nb_mainloop"])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("_step", "_tail")
            and isinstance(node.args[-1], ast.Name)
            and node.args[-1].id == "XA"
        )
        self.assertEqual(n_xa, 3)

    def test_dsv4up_sigma_calls_differ_in_masks_only(self):
        fns = _functions(_DSV4UP)
        sg = _sigma_branch(_if_test(fns["_gemm_tile"], "NB_TS == 2 or NB_TS == 4"))
        # sigma = -1 branch: `if NB_TS == 2:` (perf control: Scheme 1 copy) else the Scheme 4 copy
        ctl = sg.body[0]
        self.assertEqual(ast.unparse(ctl.test), "NB_TS == 2")
        (neg,) = _mainloop_calls(ctl.orelse)
        (pos,) = _mainloop_calls(sg.orelse)
        (ctl_call,) = _mainloop_calls(ctl.body)
        names = [ast.unparse(a) for a in pos.args]
        i0 = names.index("nb_z")
        self.assertEqual(names[i0 : i0 + 2], ["nb_z", "nb_x"])  # +1: XOR the odd 128-K blocks (Scheme 1)
        neg_names = [ast.unparse(a) for a in neg.args]
        self.assertEqual(neg_names[i0 : i0 + 2], ["nb_x", "nb_z"])  # -1: XOR the even blocks (Scheme 1 on -A)
        self.assertEqual(neg_names[:i0] + neg_names[i0 + 2 :], names[:i0] + names[i0 + 2 :])
        self.assertEqual([ast.unparse(a) for a in ctl_call.args], names)  # perf control = the +1 copy
        # NB_A = 1, NB_B = 0 (Scheme 4 = NB_OPS, NB_ALT, no rows), as the plain branch computes them
        self.assertEqual(names[i0 + 4 : i0 + 6], ["1", "0"])

    def test_dsv4s_sigma_calls_differ_in_xa_only(self):
        fns = _functions(_DSV4S)
        sg = _sigma_branch(_if_name(fns["dsv4s_gemm_kernel"], "NB_TS"))
        (neg,) = _mainloop_calls(sg.body)
        (pos,) = _mainloop_calls(sg.orelse)
        a, b = [ast.unparse(x) for x in neg.args], [ast.unparse(x) for x in pos.args]
        self.assertEqual((a[-1], b[-1]), ("2", "1"))
        self.assertEqual(a[:-1], b[:-1])


class _Env(dict):
    def __missing__(self, key):
        return 0


def _sign_asserts(fn):
    """(effective condition, message) of every "sign scheme" static_assert in fn; an assert under ``if X:`` only
    applies when X holds, so its condition becomes ``not X or cond`` (``X or cond`` in the else branch)."""
    out = []

    def walk(stmts, guards):
        for s in stmts:
            if isinstance(s, ast.If):
                walk(s.body, guards + [(s.test, True)])
                walk(s.orelse, guards + [(s.test, False)])
                continue
            for node in ast.walk(s):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "static_assert"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and str(node.args[1].value).startswith("sign scheme")
                ):
                    out.append((node.args[0], guards, node.args[1].value))

    walk(fn.body, [])
    return out


def _holds(fn, cfg):
    """Messages of the sign-scheme static_asserts of fn that fail for the constexprs cfg. Like Triton's
    execute_static_assert, a condition that is not an actual bool (e.g. ``not (1 or 0) or 1`` == 1: a
    Python-style and/or returns an operand) is a compile error, whatever its truthiness: raises."""
    failed = []
    for cond, guards, msg in _sign_asserts(fn):
        env = _Env(cfg)
        if all(bool(eval(compile(ast.Expression(g), "<g>", "eval"), {}, env)) == want for g, want in guards):
            r = eval(compile(ast.Expression(cond), "<c>", "eval"), {}, env)
            if not isinstance(r, bool):
                raise AssertionError(
                    f"static_assert condition is {type(r).__name__} {r!r}, not bool, for {cfg}: "
                    f"{ast.unparse(cond)} ({msg}); Triton fails the compile"
                )
            if not r:
                failed.append(msg)
    return failed


# Supported configurations (kernel constexprs as the launchers pass them).
_PLAIN = dict(EVEN_K=0, BLOCK_SIZE_K=256, NUMBUG_CNEG=0)
_S1 = dict(NB_ALT=1, NB_OUT=1, NB_OPS=0, EVEN_K=1, BLOCK_SIZE_K=128, NUMBUG_CNEG=1)
_S3 = dict(_S1, NB_ROWS=1)
_S4 = dict(NB_ALT=1, NB_TS=1, NB_OUT=1, NB_OPS=1, EVEN_K=1, BLOCK_SIZE_K=128, NUMBUG_CNEG=1)


class TestStaticAsserts(unittest.TestCase):
    def test_asserts_present(self):
        g = _functions(_GROUPED)
        self.assertEqual(len(_sign_asserts(g["_grouped_mxfp8_persistent_gemm_kernel"])), 4)
        self.assertEqual(len(_sign_asserts(g["_grouped_mxfp8_variable_k_gemm_kernel"])), 4)
        d = _functions(_DSV4UP)
        self.assertEqual(len(_sign_asserts(d["dsv4up_gemm_kernel"])), 1)
        self.assertEqual(len(_sign_asserts(d["dsv4up_split_kernel"])), 1)
        s = _functions(_DSV4S)
        self.assertEqual(len(_sign_asserts(s["dsv4s_gemm_kernel"])), 1)
        self.assertEqual(len(_sign_asserts(s["_step"])), 1)
        self.assertEqual(len(_sign_asserts(s["_tail"])), 1)

    def test_grouped_persistent(self):
        fn = _functions(_GROUPED)["_grouped_mxfp8_persistent_gemm_kernel"]
        for cfg in (_PLAIN, dict(_PLAIN, EVEN_K=1, BLOCK_SIZE_K=128), _S1, _S3, _S4, dict(_S4, NB_XPOST=1),
                    dict(NB_ROWS=1, NB_OUT=1)):
            self.assertEqual(_holds(fn, cfg), [], cfg)
        self.assertTrue(_holds(fn, dict(_S1, NB_XPOST=1)))  # sign after the LDS read: Scheme 4 launches only
        self.assertTrue(_holds(fn, dict(_S4, EVEN_K=0)))  # masked K tail would skip the K-block sign
        self.assertTrue(_holds(fn, dict(_S1, EVEN_K=0)))
        self.assertTrue(_holds(fn, dict(_S4, BLOCK_SIZE_K=256)))  # sign is per 128-K block (ki & 1)
        self.assertTrue(_holds(fn, dict(_S1, NUMBUG_CNEG=0)))  # alternation without the C-neg compile

    def test_grouped_variable_k(self):
        fn = _functions(_GROUPED)["_grouped_mxfp8_variable_k_gemm_kernel"]
        s4 = dict(_S4, NB_GGLOB=1, NB_XB=1)
        for cfg in (_PLAIN, dict(_PLAIN, BETA_IS_ONE=1), dict(_S1, NB_GGLOB=1), s4, dict(s4, NB_XPOST=1)):
            self.assertEqual(_holds(fn, cfg), [], cfg)
        self.assertTrue(_holds(fn, dict(_S1, NB_GGLOB=1, NB_XPOST=1)))
        self.assertTrue(_holds(fn, dict(s4, NB_XPOST=1, BETA_IS_ONE=1)))
        self.assertTrue(_holds(fn, dict(s4, BETA_IS_ONE=1)))  # beta = 1 would add the old C before the sign
        self.assertTrue(_holds(fn, dict(NB_ROWS=1, NB_OUT=1, BETA_IS_ONE=1)))
        self.assertTrue(_holds(fn, dict(s4, BLOCK_SIZE_K=64)))
        self.assertTrue(_holds(fn, dict(s4, NUMBUG_CNEG=0)))

    def test_dsv4up_and_dsv4s(self):
        d = _functions(_DSV4UP)
        s = _functions(_DSV4S)
        for fn in (d["dsv4up_gemm_kernel"], d["dsv4up_split_kernel"], s["dsv4s_gemm_kernel"]):
            for cfg in (_PLAIN, _S1, _S3, _S4, dict(NB_ROWS=1, NB_OUT=1)):
                self.assertEqual(_holds(fn, cfg), [], (fn.name, cfg))
            self.assertTrue(_holds(fn, dict(_S4, NUMBUG_CNEG=0)), fn.name)
        for fn in (s["_step"], s["_tail"]):
            for cfg in (dict(XA=0, BK=128), dict(XA=0, BK=256), dict(XA=1, BK=256), dict(XA=2, BK=256)):
                self.assertEqual(_holds(fn, cfg), [], (fn.name, cfg))
            self.assertTrue(_holds(fn, dict(XA=1, BK=128)), fn.name)



def _non_bool_operands(cond):
    """Operands of and / or chains (and the condition itself) that are not bool-valued expressions."""
    bad = []

    def check(node):
        if isinstance(node, ast.BoolOp):
            for v in node.values:
                check(v)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            if isinstance(node.operand, ast.BoolOp):  # `not (a or b)`: the chain inside must be bool as well
                check(node.operand)
        elif isinstance(node, ast.Compare):
            return
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return
        else:
            bad.append(ast.unparse(node))

    check(cond)
    return bad


class TestStaticAssertTypes(unittest.TestCase):
    def test_conditions_are_bool(self):
        n, bad = 0, []
        for path in (_DSV4UP, _DSV4S, _GROUPED):
            with open(path) as f:
                tree = ast.parse(f.read(), filename=path)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "static_assert"
                    and node.args
                ):
                    n += 1
                    for op in _non_bool_operands(node.args[0]):
                        bad.append(f"{os.path.basename(path)}:{node.lineno}: {op!r} in {ast.unparse(node.args[0])}")
        self.assertGreater(n, 10)
        self.assertEqual(bad, [], "\n".join(bad))

    def test_detector(self):
        bad = _non_bool_operands(ast.parse("not (NB_ALT or NB_TS) or NUMBUG_CNEG", mode="eval").body)
        self.assertIn("NUMBUG_CNEG", bad)
        self.assertIn("NB_ALT", bad)  # the chain inside `not (...)` is checked too
        self.assertEqual(_non_bool_operands(ast.parse("(A == 0 and B == 0) or C == 1", mode="eval").body), [])


if __name__ == "__main__":
    unittest.main()
