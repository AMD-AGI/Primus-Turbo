###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Print the tests under tests/pytorch to run for a PR's changed files (stdin, one path per line).

    printf '%s\\n' primus_turbo/flydsl/rope/rope_kernel.py | python3 tools/ci/select_tests.py

A test file runs when the sources it imports, transitively, include a changed file. There is no table of
operators to keep up to date: the imports are read from the source text (nothing is imported), with

  * names taken from a package that only re-exports (``FACADES``), such as ``turbo.ops.gemm_fp8``, followed
    to the module that defines them, as importing the package itself loads every operator;
  * modules, custom ops (``primus_turbo::<op>``) and child-process code named in strings.

It may select too much, never too little: whatever is not a kernel or an operator (C++, the build, shared
utilities, ...), a file that is gone and a file no test imports all select the whole suite, and a test that
reads the source tree or uses a re-exporting package as a value always runs. The reasons go to stderr.
"""

import ast
import functools
import re
import sys
import textwrap
from pathlib import Path

FULL = "tests/pytorch"
# The only files that may narrow the run, and the shared ones among them that may not.
SELECTABLE = re.compile(r"(primus_turbo/(flydsl|gluon|pytorch|triton)|tests/pytorch)/.+\.py")
SHARED = re.compile(
    r"primus_turbo/(flydsl/(autotune|utils)|pytorch/core|triton/utils)/|tests/pytorch/test_utils\.py"
)
# Packages whose __init__.py only re-exports what is below them.
FACADES = (
    "primus_turbo",
    "primus_turbo.pytorch",
    "primus_turbo.pytorch.core",
    "primus_turbo.pytorch.modules",
    "primus_turbo.pytorch.modules.moe",
    "primus_turbo.pytorch.ops",
    "primus_turbo.pytorch.ops.attention",
    "primus_turbo.pytorch.ops.moe",
)
NOT_SOURCES = ("_C", "_build_info", "_version")  # built or generated
EVERYTHING = "everything"  # the dependency of a test that always runs


class ImportGraph:
    def __init__(self, root):
        self.root = Path(root)
        # pytest does not enter a directory named dist (norecursedirs): the whole suite leaves it out too.
        tests = (self.root / FULL).rglob("test_*.py")
        self.tests = sorted(p for p in tests if "dist" not in p.relative_to(self.root).parts)
        # A test may put a directory of the tests on sys.path and import from it by the bare name.
        self.bare = {p.stem: p for p in (self.root / FULL).rglob("*.py") if p.name != "__init__.py"}
        self.ops = {}
        for path in (self.root / "primus_turbo/pytorch").rglob("*.py"):
            for op in re.findall(r"\bprimus_turbo::(\w+)", path.read_text(encoding="utf-8")):
                self.ops.setdefault(op, set()).add(path)
        for method in ("file", "nodes", "exports", "resolve"):
            setattr(self, method, functools.cache(getattr(self, method)))

        self.importers = {}  # file -> the files that import it
        seen, todo = set(), list(self.tests)
        while todo:
            path = todo.pop()
            if path not in seen:
                seen.add(path)
                for dep in self.imports(path):
                    self.importers.setdefault(dep, set()).add(path)
                    if dep != EVERYTHING:
                        todo.append(dep)
        self.always = self.dependents(EVERYTHING)

    def file(self, module):
        """The source of a dotted module name, None when the tree has none."""
        base = self.root.joinpath(*module.split("."))
        return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)

    def nodes(self, path):
        return list(ast.walk(ast.parse(path.read_bytes())))

    def exports(self, facade, name):
        """The files that define ``name`` of a re-exporting package; its own file for a name set there."""
        own, found = self.file(facade), set()
        for node in self.nodes(own):
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store):
                found.add(own)
            if not isinstance(node, ast.ImportFrom):
                continue
            source = _absolute(node, facade, True)
            for alias in node.names:
                if alias.name != "*" and name != (alias.asname or alias.name):
                    continue
                target = name if alias.name == "*" else alias.name
                if source in FACADES:
                    found |= self.exports(source, target)
                elif alias.name != "*" and self.file(f"{source}.{target}"):
                    found.add(self.file(f"{source}.{target}"))
                elif self.file(source) and (alias.name != "*" or self.binds(source, target)):
                    found.add(self.file(source))
        return frozenset(found)

    def binds(self, module, name):
        for node in self.nodes(self.file(module)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                return True
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store):
                return True
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if any((alias.asname or alias.name) == name for alias in node.names):
                    return True
        return False

    def resolve(self, name, as_value):
        """The files behind a dotted name: its module, the packages above it and, below a re-exporting
        package, the modules that define it. ``as_value``: the name is used, not only imported."""
        parts = name.split(".")
        depth = next((i for i in range(len(parts), 0, -1) if self.file(".".join(parts[:i]))), 0)
        if not depth:
            return frozenset(p for p in (self.bare.get(parts[0]),) if p)
        packages = [".".join(parts[:i]) for i in range(1, depth + 1)]
        found = {self.file(p) for p in packages if p not in FACADES and self.file(p)}
        if packages[-1] in FACADES:
            if depth == len(parts):
                found |= {EVERYTHING} if as_value else set()
            elif parts[depth] not in NOT_SOURCES:
                found |= self.exports(packages[-1], parts[depth]) or {EVERYTHING}
        return frozenset(found)

    def names(self, nodes, module, is_package):
        """(dotted name, used as a value) of everything the code imports or names in a string."""
        aliases = {}
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    aliases[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0]
                    )
                    yield alias.name, False
            elif isinstance(node, ast.ImportFrom):
                source = _absolute(node, module, is_package)
                for alias in node.names:
                    if alias.name == "*":
                        yield source, True
                    else:
                        aliases[alias.asname or alias.name] = f"{source}.{alias.name}"
                        yield f"{source}.{alias.name}", False
        inner = {id(node.value) for node in nodes if isinstance(node, ast.Attribute)}
        docstrings = {id(node.value) for node in nodes if isinstance(node, ast.Expr)}
        for node in nodes:
            if isinstance(node, (ast.Attribute, ast.Name)) and id(node) not in inner:
                attributes = []
                while isinstance(node, ast.Attribute):
                    attributes.insert(0, node.attr)
                    node = node.value
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in aliases:
                    yield ".".join([aliases[node.id], *attributes]), True
            elif (
                isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
            ):
                yield from self.names_in_string(node.value, module, is_package)

    def names_in_string(self, text, module, is_package):
        if "primus_turbo" not in text and "tests." not in text:
            return
        code = re.search(r"\bimport\b", text)
        if code:
            try:
                nodes = list(ast.walk(ast.parse(textwrap.dedent(text))))
            except SyntaxError:  # prose, or a piece of an f-string
                pass
            else:
                yield from self.names(nodes, module, is_package)
                return
        for name in re.findall(r"\b(?:primus_turbo|tests)(?:\.\w+)" + ("*" if code else "+"), text):
            path = self.file(name)
            if path and path.name == "__init__.py" and name not in FACADES:
                # Completed at run time: f"{PACKAGE}.{module}".
                for below in path.parent.rglob("*.py"):
                    yield ".".join(below.relative_to(self.root).with_suffix("").parts), True
            else:
                yield name, True

    def imports(self, path):
        parts = path.relative_to(self.root).with_suffix("").parts
        is_package = parts[-1] == "__init__"
        module = ".".join(parts[:-1] if is_package else parts)
        if module in FACADES:
            return set()
        nodes, found = self.nodes(path), set()
        for name, as_value in self.names(nodes, module, is_package):
            found |= self.resolve(name, as_value)
        for op in re.findall(r"\bprimus_turbo(?:::|\.)(\w+)", path.read_text(encoding="utf-8")):
            found |= self.ops.get(op, set())
        if parts[0] == "tests" and any(map(_joins_package_path, nodes)):
            found.add(EVERYTHING)
        return found - {path}

    def dependents(self, target):
        """The test files that import ``target``, transitively, and itself if it is one."""
        seen, todo = set(), [target]
        while todo:
            path = todo.pop()
            if path not in seen:
                seen.add(path)
                todo.extend(self.importers.get(path, ()))
        return seen.intersection(self.tests)


def _absolute(node, module, is_package):
    """The module an ``ast.ImportFrom`` in ``module`` imports from."""
    if not node.level:
        return node.module
    parts = module.split(".")
    base = parts[: len(parts) - node.level + is_package]
    return ".".join([*base, node.module] if node.module else base)


def _joins_package_path(node):
    """``root / "primus_turbo"`` or ``os.path.join(root, "primus_turbo", ...)``: the source tree as files."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        operands = (node.left, node.right)
    elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) in ("join", "joinpath"):
        operands = node.args
    else:
        return False
    return any(isinstance(o, ast.Constant) and o.value == "primus_turbo" for o in operands)


def select(files, root, log=lambda line: None):
    """The paths to give pytest: ``[FULL]`` or test files."""
    if not files:
        log("no changed files: the whole suite")
        return [FULL]
    root, graph, selected = Path(root), None, set()
    facades = {f"{f.replace('.', '/')}/__init__.py" for f in FACADES}
    for name in files:
        if not SELECTABLE.fullmatch(name) or SHARED.match(name) or name in facades:
            log(f"{name}: shared, the whole suite")
            return [FULL]
        graph = graph or ImportGraph(root)
        tests = graph.dependents(root / name)
        if not tests - graph.always and root / name not in graph.tests:  # a removed file among them
            log(f"{name}: no test imports it, the whole suite")
            return [FULL]
        log(f"{name}: {len(tests | graph.always)} test files")
        selected |= tests
    selected = sorted(p.relative_to(root).as_posix() for p in selected | graph.always)
    if not all(re.fullmatch(r"[\w./-]+", path) for path in selected):  # they go on a command line
        log("a test file has an unusual name: the whole suite")
        return [FULL]
    log(f"{len(selected)} of {len(graph.tests)} test files:")
    for path in selected:
        log(f"  {path}")
    return selected


def main():
    files = [line for line in sys.stdin.read().splitlines() if line]
    print(*select(files, Path(__file__).resolve().parents[2], lambda line: print(line, file=sys.stderr)))


if __name__ == "__main__":
    main()
