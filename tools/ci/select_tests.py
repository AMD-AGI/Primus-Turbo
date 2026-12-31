###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Print the tests under tests/pytorch or tests/jax to run for a PR's changed files (stdin, one per line).

    git diff --name-only --no-renames HEAD^1 | python3 tools/ci/select_tests.py HEAD^1 tests/pytorch

The arguments are the commit to compare with and the suite. A change is the top-level functions, classes and
variables that differ between the two versions of a file, comments and docstrings aside. Their names touch the
top-level statements that mention them, in the file and in all that import it, directly or not; those touch the
names they define, and so on up to the tests. Only words are compared, which selects too much rather than too
little.

  * Python imports are read from the source text, those in strings and child-process code included. A package
    that only re-exports (``FACADES``) stands for the modules that define what is taken from it.
  * C++ names reach the declarations of the files compiled together with theirs, and end at the operators and the
    submodules of the framework's ``_C``, which go on in the Python code that mentions them. A header (.h, .hpp)
    uses only what it includes, a fragment (.cuh) also what is included before it.
  * CI builds one framework at a time, so the code of the other one cannot be imported.
  * A changed statement that defines nothing (``sys.path.insert(...)``) selects all tests that import its file.
  * Tests that read source files, or use a re-exporting package as a value, always run.
  * A kernel cell (``primus_turbo/kernels/[<group>/]<operator>/<arch>/<cell>/``) is imported by a computed name. A
    change in it touches what names the cell, such as its operator's defaults, and the tests that let other cells run too.
  * Not followed: calls through a registry (``for t in tuners: t.clear()``) and what loading ``FACADES`` sets off.
  * In setup.py a changed macro touches the C++ that mentions it, a changed requirement what imports the package,
    and a function for one framework's extension that framework. In ci.yaml the job that changed counts.
  * The whole suite runs for any other change of the build or of how CI runs the tests, of a hook or an autouse
    fixture, of C++ that leads to no operator or cell, of a file of the package it cannot place, and after any
    error. The reasons go to stderr.
"""

import ast
import builtins
import functools
import gc
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

# What every test depends on: how the extensions are built, and how CI installs the package and runs the tests.
EVERY_TEST = re.compile(
    r"3rdparty(/.*)?|\.gitmodules|pyproject\.toml|requirements\.txt|\.github/scripts/.*"
    r"|tools/((__init__|build_ext|build_utils|patch)|ci/(run_pytest|coverage_subprocess))\.py"
)
# These two only for what changed in them.
SETUP, WORKFLOW = "setup.py", ".github/workflows/ci.yaml"
NOT_TEST_JOBS = re.compile(r"code-lint|build-multiarch-\w+|coverage-report")
# Packages whose __init__.py only re-exports what is below them.
FACADES = """
    primus_turbo primus_turbo.pytorch primus_turbo.pytorch.core primus_turbo.pytorch.modules
    primus_turbo.pytorch.modules.moe primus_turbo.pytorch.ops primus_turbo.pytorch.ops.attention
    primus_turbo.pytorch.ops.moe
""".split()
NOT_SOURCES = {"_C", "_build_info", "_version"}  # built or generated
EVERYTHING = "everything"  # the dependency of a test that always runs
# As files: their names are the operators and the submodules.
PYTORCH, JAX = "primus_turbo.pytorch._C", "primus_turbo.jax._C"
# How Python code gets at them.
USES_EXTENSION = {
    PYTORCH: r"\bprimus_turbo_cpp_extension\b|\bprimus_turbo\.pytorch(\._C\.| import _C\b)",
    JAX: r"\bprimus_turbo\.jax(\._C\b| import _C\b)|\bffi_(lowering|call)\(",
}
CPP = re.compile(r"(csrc|primus_turbo)/.*\.(h|hpp|cuh|cu|cc|cpp)")
CODE = re.compile(rf"{CPP.pattern}|(?!csrc/).*\.py")
CELL_DIR = r"primus_turbo/kernels/(?:\w+/)?\w+/(?:gfx\w+|generic)/(\w+)"
CELL = re.compile(rf"{CELL_DIR}/(?:src/.*|manifest\.yaml)")
# Files of the package that no test of the suites uses.
RECORD = re.compile(rf"{CELL_DIR}/(results\.jsonl|(tests|benchmark)/.*)|primus_turbo/(.*/)?LICENSE")
# Built by its hsaco.py, for gfx1250 only, which CI has not: just the tests that load hsaco.py use it.
HK_MLA = "csrc/kernels/attention/hipkittens/gfx1250/mla/"
CELL_CODE = re.compile(r"primus_turbo/kernels/_(cell|build)\.py")  # setup.py uses it too
COMPONENT = "component.yaml"  # describes the shared code in its directory
# The words by which a test lets cells run that are not the default.
CELL_SWITCHES = """
    discover auto_tune set_auto_tune PRIMUS_TURBO_AUTO_TUNE set_kernel_cells PRIMUS_TURBO_KERNEL_CELLS
""".split()
WHOLE = "<all of it>"  # the name of a statement that defines none: every importer of the file depends on it
READS_SOURCE = r"""\bgetsource\(|__file__\)\.read_text\(|/ "primus_turbo"|join\([^()]*"primus_turbo\""""
WORD = r"[A-Za-z_]\w*"


class Unit:
    """A top-level statement: the names it defines or changes, and the words it mentions."""

    def __init__(self, source, sets, words=()):
        self.source, self.sets, self.words = source, set(sets), set(words)
        self.is_code = self.is_call = False  # C++: a function or class; a macro call
        self.nodes = [] if isinstance(source, str) else _walk(source)
        for node in self.nodes:
            if isinstance(node, (ast.Name, ast.Attribute, ast.arg)):  # an argument may be a fixture
                self.words.add(getattr(node, "id", None) or getattr(node, "attr", None) or node.arg)
            elif isinstance(node, ast.alias):
                self.words |= {*node.name.split("."), node.asname}
            elif _is_string(node):
                if " " not in node.value or "import " in node.value:
                    self.words |= set(re.findall(WORD, node.value))
                self.sets |= set(re.findall(r"^primus_turbo::(\w+)$", node.value))  # @custom_op(...)

    def __str__(self):
        """What to compare: the statement without comments, layout and docstrings."""
        return self.source if not self.nodes else f"{sorted(map(str, self.sets))} {_dump(self.source)}"


def python_units(text):
    tree = ast.parse(text)
    imported = {(n.asname or n.name).split(".")[0] for n in _walk(tree) if isinstance(n, ast.alias)}
    serves = any(getattr(n, "name", None) == "__getattr__" for n in tree.body)

    def own(node):
        """The names of the file in a statement, WHOLE when there are none: it may then do anything."""
        found = set()
        for n in _walk(node):
            if isinstance(n, ast.alias):  # "." marks a name that counts in this file only
                name = (n.asname or n.name).split(".")[0]
                found |= {f".{name}"} | ({name} if name not in n.name and name[0] != "_" else set())
            elif isinstance(n, (ast.Name, ast.FunctionDef, ast.ClassDef)):
                found |= {getattr(n, "id", None) or n.name} - imported - {*dir(builtins), "__file__"}
        return found or {WHOLE}

    units = []
    for node in tree.body:
        value = getattr(node, "value", None)
        targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                units.append(Unit(type(node)(**{**vars(node), "names": [alias]}), own(alias)))
        elif isinstance(value, (ast.List, ast.Tuple)) and getattr(targets[0], "id", None) == "__all__":
            units += [Unit(entry, {getattr(entry, "value", WHOLE)}) for entry in value.elts]
        elif isinstance(value, ast.Dict) and serves:  # the attributes __getattr__ serves
            units += [Unit(v, {getattr(k, "value", WHOLE)}) for k, v in zip(value.keys, value.values)]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            units.append(Unit(node, {WHOLE if node.name == "__getattr__" else node.name}))
            for decorator in node.decorator_list:
                if "register" in ast.unparse(decorator):  # @op.register_fake, @register_fake(op)
                    units[-1].sets |= own(decorator) - {WHOLE}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            units.append(Unit(node, set().union(*map(own, targets))))
        elif not _is_docstring(node) and "TYPE_CHECKING" not in ast.unparse(getattr(node, "test", node)):
            units.append(Unit(node, own(node)))
    strings = {n.value for unit in units for n in unit.nodes if _is_string(n)}
    for unit in units:
        for node in unit.nodes:
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("getattr", "hasattr"):
                name = node.args[1]
                if isinstance(name, ast.JoinedStr) and _is_string(name.values[0]):  # f"launch_{kind}"
                    unit.words.add(name.values[0].value + "*")
                elif not isinstance(name, ast.Constant):  # computed: any name the file spells
                    unit.words |= strings
    return units


LITERAL = r""""(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])'"""
KEYWORDS = r"\b(auto|bool|char|class|const|constexpr|double|enum|extern|float|half|inline|int|long|namespace"
KEYWORDS += r"|short|signed|static|struct|template|typedef|typename|union|unsigned|using|void|size_t|u?int\d+_t|__[a-z_]+__)\b"


def cpp_units(text, extension=PYTORCH):
    """The top-level declarations, which clang-format starts in the first column, and the registrations."""
    text = re.sub(rf"//[^\n]*|/\*.*?\*/|({LITERAL})", lambda m: m[1] or " ", text, flags=re.S)
    # These lines define no name. As nothing mentions "#", a change of them alone runs the whole suite, or in a cell
    # the tests of the cell.
    unnamed = r"^[ \t]*#\s*(?:include|pragma|undef).*|^using namespace.*"
    units = [Unit(" ".join(line.split()), {"#"}) for line in re.findall(unnamed, text, re.M)]
    text = re.sub(rf"\\\n|{unnamed}", " ", text, flags=re.M)
    conditions = re.findall(r"^\s*#\s*(?:if|el).*", text, re.M)
    units += [Unit(line, {WHOLE}, re.findall(WORD, line)) for line in conditions]
    opening = r'^(inline )?namespace\b[^;{]*\{|^extern "C" \{|^(TORCH_\w+|PYBIND11_MODULE)\(.*\{$'
    opening += r"|^pybind11::dict Registrations\(\) \{$"
    text = re.sub(rf"^\s*#(?!\s*define).*|{opening}", ";", text, flags=re.M)
    text = re.sub(r"^\s*(#.*)", r"\1;", text, flags=re.M)
    submodules = dict(re.findall(r'(\w+)\s*=\s*\w+\.def_submodule\(\s*"(\w+)', text))
    start = (
        r"^[^\s};]|^    (?:m|\w+_m|\w+_module)\.|^    auto \w+_m(?:odule)? |^    pybind11::(?:class|enum)_"
    )
    start += r"|^    REGISTER_FFI_HANDLER\("
    pieces = [""]
    for piece in re.split(rf"(?<=[;}})])\s*\n\s*?(?={start})", text, flags=re.M):
        inside = pieces[-1].count("{") > pieces[-1].count("}")  # "private:", or a macro in a function
        pieces[-1:] = [f"{pieces[-1]} {piece}"] if inside else [pieces[-1], piece]
    pieces = [" ".join(piece.split()) for piece in pieces if not re.match(r"[;\s}]*$|static_assert", piece)]
    return units + [cpp_unit(piece, submodules, extension) for piece in pieces]


def cpp_unit(text, submodules, extension):
    code = re.sub(rf"__launch_bounds__\([^()]*\)|__attribute__\(\(.*?\)\)|{LITERAL}|{KEYWORDS}", " ", text)
    unit = Unit(text, (), re.findall(WORD, code))
    operators = set(re.findall(r'\bm\.(?:def|impl|def_submodule)\(\s*"(\w+)', text))
    operators |= {submodules[word] for word in unit.words & set(submodules)}
    operators |= set(re.findall(r'^(?:pybind11::\w+<[^"]*>\(m, "|REGISTER_FFI_HANDLER\(\w+, )(\w+)', text))
    while re.search(r"<[^<>]*>", code):  # template parameters and arguments
        code = re.sub(r"<[^<>]*>", " ", code)
    head = re.split(r"[{;=]| : ", code)[0]
    function = re.search(r"([\w:~]+) *\(", head)
    if operators:
        unit.sets = {(extension, op) for op in operators}
    elif text.startswith("#"):
        unit.sets = set(re.findall(r"^#\s*define\s+(\w+)", text)) or {WHOLE}
    elif handler := re.match(r"XLA_FFI_\w+_HANDLER_SYMBOL\((\w+)", text):
        unit.sets = {handler[1]}
    elif re.match(r"\w+\(", text):  # of a macro, to define something
        unit.sets, unit.is_call = {WHOLE}, True
    elif re.match(r"(typedef|enum)\b", text):
        unit.sets = set(unit.words)
    else:  # the last word; of Class::method both
        names = re.findall(WORD, function[1])[-2:] if function else re.findall(WORD, head)[-1:]
        unit.sets = set(names) or {WHOLE}
        unit.is_code = bool(function or re.search(r"^[^={]*\b(struct|class)\b", text))
    return unit


class Graph:
    """Who imports and who mentions what. A changed file is in it with both its versions."""

    def __init__(self, root, old, suite):
        self.root, self.old, self.suite = Path(root), old, suite
        self.extension, other = (PYTORCH, JAX) if suite == "tests/pytorch" else (JAX, PYTORCH)
        self.not_built = other[: -len("._C")]
        found = {p for top in ("primus_turbo", "tests", "tools") for p in (self.root / top).rglob("*.py")}
        self.files = {p.relative_to(self.root).as_posix() for p in found}
        # pytest does not enter a directory named dist (norecursedirs): the whole suite leaves it out too.
        in_suite = re.compile(rf"{suite}/(?!(.*/)?dist/)(.*/)?test_(?!utils\.py)[^/]*\.py")
        self.tests = set(filter(in_suite.fullmatch, self.files))
        self.files |= {f for f in old if f.endswith(".py")}
        self.files -= {f for f in self.files if f.startswith(self.not_built.replace(".", "/") + "/")}
        # A test may put a directory of the tests on sys.path and import from it by the bare name.
        self.bare = {Path(f).stem: f for f in self.files if f.startswith(suite) and "__init__" not in f}
        for method in ("texts", "units", "exports", "dependents", "namespaces", "declaring"):
            setattr(self, method, functools.cache(getattr(self, method)))

        self.ops = {}  # custom op -> the files that define it
        for file in self.files:
            if file.startswith("primus_turbo/pytorch/"):
                for op in re.findall(r"\bprimus_turbo::(\w+)", "\n".join(self.texts(file))):
                    self.ops.setdefault(op, set()).add(file)
        self.importers, self.mentions = {}, {}  # file -> the files that import it; word -> [(file, unit)]
        facades = {f"{f.replace('.', '/')}/__init__.py" for f in FACADES} & self.files
        conftests = {f for f in self.files if f.endswith("conftest.py")}
        seen, todo = set(), [*self.tests, *facades, *conftests, *filter(CELL.fullmatch, self.files)]
        while todo:
            file = todo.pop()
            if file not in seen and file not in (EVERYTHING, self.extension):
                seen.add(file)
                self.index(file)
                for dep in self.imports(file):
                    self.importers.setdefault(dep, set()).add(file)
                    todo.append(dep)
        for file in facades:  # nothing "imports" them, but anything may use their names
            self.importers[file] = seen
        for file in conftests:  # the tests below use its fixtures
            self.importers[file] = {f for f in seen if f.startswith(file[: -len("conftest.py")])}
        self.always = self.dependents(EVERYTHING) & self.tests
        setup = "\n".join(self.texts(SETUP))
        self.build_uses = set(re.findall(r"\b(?:CELL_METADATA|_cell|_build)\.(\w+)", setup))
        self.near = {}  # C++ file -> the files compiled together with it
        if any(CPP.fullmatch(f) or f.endswith(COMPONENT) or f == SETUP for f in old):
            self.add_cpp()

    def index(self, file):
        for unit in (u for units in self.units(file) for u in units):
            for word in unit.words:
                self.mentions.setdefault(word, []).append((file, unit))

    def add_cpp(self):
        found = {p for top in ("csrc", "primus_turbo") for p in (self.root / top).rglob("*")}
        found = {p.relative_to(self.root).as_posix() for p in found} | set(self.old)
        files = set(filter(CPP.fullmatch, found))
        units = [(f, u) for f in files for version in self.units(f) for u in version]
        code = {n for _, u in units if u.is_code for n in u.sets}
        macros = {n: u.words for _, u in units if u.source.startswith("#") for n in u.sets - {WHOLE}}
        for file, unit in units:
            if unit.is_call:  # it defines the functions and classes the macro expands to
                unit.sets = code & {n for word in unit.words for n in _closure(word, macros)} or {WHOLE}
            if file.startswith("primus_turbo/jax/") and file.endswith(".cc"):  # Python code compiles it
                unit.sets = {k for f, u in self.mentions.get(Path(file).stem, ()) for k in _keys(f, u.sets)}
            if re.match(rf"(csrc|primus_turbo)/{self.not_built.split('.')[1]}/", file):
                unit.sets = {(f"{self.not_built}._C", file)}
        includes, self.included = {}, {}
        for file in files:
            self.index(file)
            includes[file] = set()
            for name in re.findall(r'#\s*include\s*"([^"]+)"', "\n".join(self.texts(file))):
                paths = {
                    os.path.normpath(f"{top}/{name}")
                    for top in (os.path.dirname(file), ".", "csrc", "csrc/include")
                }
                # A kernel cell gives its compiler other directories.
                includes[file] |= paths & files or {f for f in files if f.endswith("/" + name.lstrip("./"))}
        for file in files:
            self.included[file] = _closure(file, includes)
            for seen in self.included[file]:
                self.near.setdefault(seen, set()).update(self.included[file])

    def texts(self, file):
        """The versions of a file, the new one first."""
        path, old = self.root / file, self.old.get(file)
        return [
            t for t in (path.read_text(encoding="utf-8") if path.is_file() else None, old) if t is not None
        ]

    def units(self, file):
        if CPP.fullmatch(file):
            extension = JAX if re.match("(csrc|primus_turbo)/jax/", file) else PYTORCH
            return [cpp_units(text, extension) for text in self.texts(file)]
        found = [python_units(text) for text in self.texts(file)]
        for unit in (u for units in found for u in units if file.endswith("conftest.py")):
            if any(getattr(n, "arg", None) == "autouse" for n in unit.nodes) or "pytest_" in str(unit.sets):
                if "pytest_collection_finish" in unit.sets:
                    unit.words = set()  # it sets up kernels, whose tests are found without it
                unit.sets = {WHOLE}  # an autouse fixture or a hook: it runs for every test
        for unit in (u for units in found for u in units if file == "primus_turbo/jax/__init__.py"):
            unit.sets = {WHOLE}  # JAX loads it as a plugin
        return found

    def file(self, module):
        """The source of a dotted module name, None when the tree has none."""
        base = module.replace(".", "/")
        return next((f for f in (f"{base}.py", f"{base}/__init__.py") if f in self.files), None)

    def exports(self, facade, name):
        """The files below a re-exporting package that define ``name``; its own file for a name set there."""
        own, found = self.file(facade), {self.file(f"{facade}.{name}")} - {None}
        for unit in (u for units in self.units(own) for u in units):
            for node in (n for n in unit.nodes if isinstance(n, ast.ImportFrom)):
                source = _absolute(node, facade, True)
                file = self.file(source)
                if source in FACADES:
                    found |= self.exports(source, name)
                elif file and any({name, f".{name}"} & u.sets for units in self.units(file) for u in units):
                    found.add(file)
            found |= {own} if name in unit.sets and not isinstance(unit.source, ast.Import) else set()
        return found

    def resolve(self, name, as_value):
        """The files behind a dotted name, imported or used (``as_value``): its module and the packages above it."""
        if f"{name}.".startswith(f"{self.not_built}."):
            return set()
        parts = name.split(".")
        packages = [p for p in (".".join(parts[: i + 1]) for i in range(len(parts))) if self.file(p)]
        if not packages:
            return {self.bare.get(parts[0])} - {None}
        found = {self.file(p) for p in packages if p not in FACADES}
        rest = parts[packages[-1].count(".") + 1 :]
        if packages[-1] in FACADES and (rest or as_value) and not {*rest[:1]} & NOT_SOURCES:
            found |= rest and self.exports(packages[-1], rest[0]) or {EVERYTHING}
        return found

    def names(self, nodes, module, is_package):
        """(dotted name, used as a value) of everything the code imports or names in a string."""
        aliases = {}
        for node in nodes:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                source = _absolute(node, module, is_package) + "." if isinstance(node, ast.ImportFrom) else ""
                for alias in node.names:
                    target = source + alias.name if source or alias.asname else alias.name.split(".")[0]
                    aliases.setdefault(alias.asname or target.split(".")[-1], set()).add(target)
                    yield (source[:-1], True) if alias.name == "*" else (source + alias.name, False)
        inner = {id(node.value) for node in nodes if isinstance(node, ast.Attribute)}
        for node in nodes:
            if isinstance(node, (ast.Attribute, ast.Name)) and id(node) not in inner:
                attributes = []
                while isinstance(node, ast.Attribute):
                    attributes.insert(0, node.attr)
                    node = node.value
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    yield from ((".".join([t, *attributes]), True) for t in aliases.get(node.id, ()))
            elif _is_string(node) and re.search(r"primus_turbo|tests\.", node.value):
                yield from self.names_in_string(node.value, module, is_package)
            elif isinstance(node, ast.JoinedStr) and ast.unparse(node).startswith("f'{__name__}."):
                yield from self.below(module)

    def names_in_string(self, text, module, is_package):
        code = re.search(r"\bimport\b", text)
        try:
            nodes = _walk(ast.parse(textwrap.dedent(text))) if code else []
        except SyntaxError:  # prose, or a piece of an f-string
            nodes = []
        yield from self.names(nodes, module, is_package)
        dotted = r"\b(?:primus_turbo|tests)(?:\.\w+)" + ("*" if code else "+")
        for name in re.findall(dotted, "" if nodes else text):
            if name not in FACADES and (self.file(name) or "").endswith("__init__.py"):
                yield from self.below(name)
            else:
                yield name, True

    def below(self, package):
        """The modules that a name completed at run time may mean: f"{PACKAGE}.{module}"."""
        start = package.replace(".", "/") + "/"
        files = (f for f in self.files if f.startswith(start) and not RECORD.fullmatch(f))
        return ((f[:-3].replace("/", "."), True) for f in files)

    def imports(self, file):
        module = re.sub(r"(/__init__)?\.py$", "", file).replace("/", ".")
        if module in FACADES:
            return set()
        found, text = set(), "\n".join(self.texts(file))
        for units in self.units(file):
            nodes = [n for unit in units if unit.words for n in unit.nodes]
            for name, as_value in set(self.names(nodes, module, file.endswith("__init__.py"))):
                found |= self.resolve(name, as_value)
        if not file.startswith("tests/"):  # only what a test does with the whole package counts
            found.discard(EVERYTHING)
        elif file in self.tests and re.search(READS_SOURCE, text):
            found.add(EVERYTHING)
        found.update(*(self.ops.get(op, ()) for op in re.findall(r"\bprimus_turbo(?:::|\.)(\w+)", text)))
        if re.search(USES_EXTENSION[self.extension], text):
            found.add(self.extension)
        if CELL.fullmatch(file):  # the package it is in, not code it uses
            found.discard("primus_turbo/kernels/__init__.py")
        return found - {file}

    def dependents(self, start):
        """``start`` and the files that import it, directly or through others; through a conftest.py only directly."""
        through = {f: by for f, by in self.importers.items() if f == start or "conftest" not in f}
        direct = [f for f in self.importers.get(start, ()) if "conftest" in f and start != EVERYTHING]
        return _closure(start, through).union(*(self.importers[f] for f in direct))

    def changes(self, file):
        """The names that differ between the versions of a file; None when that may concern every test."""
        if file in (SETUP, WORKFLOW):
            return self.changes_of_setup() if file == SETUP else self.changes_of_workflow()
        if file.startswith(HK_MLA):
            return {(f, WHOLE) for f in self.tests if "hsaco.py" in "".join(self.texts(f))}
        if file.endswith(f"/{COMPONENT}"):  # all names of the component
            files = [f for f in {*self.files, *self.near} if f.startswith(file[: -len(COMPONENT)])]
            return {k for f in files for units in self.units(f) for u in units for k in _keys(f, u.sets)}
        if not CODE.fullmatch(file):
            if CELL.fullmatch(file):
                return {(file, WHOLE)}
            used = re.match(rf"(csrc|primus_turbo|{self.suite})/", file) and not RECORD.fullmatch(file)
            return None if used else set()
        versions = [{str(u): u for u in units} for units in self.units(file)] + [{}]
        units, found = [*versions[0].values(), *versions[1].values()], set()
        for key in set(versions[0]) ^ set(versions[1]):
            unit = versions[0].get(key) or versions[1][key]
            names = unit.sets | self.brought_in(file, unit)
            for name in {n[1:] for n in names if n[0] == "."}:
                if not any(name in u.words and f".{name}" not in u.sets for u in units):
                    names = names | {name}  # imported only to pass it on
            found |= _keys(file, names)
        return found

    def changes_of_workflow(self):
        """None when a job that runs the suite changed, or what the jobs share."""
        versions = [re.sub(r"^\s*#.*\n", "", text, flags=re.M) for text in self.texts(WORKFLOW)] + [""]
        jobs = [dict(re.findall(r"^  ([\w-]+):\n((?:(?:    .*)?\n)+)", text, re.M)) for text in versions[:2]]
        rest = [re.sub(r"^  [\w-]+:\n(?:(?:    .*)?\n)+", "", text, flags=re.M) for text in versions[:2]]
        changed = {job for job in jobs[0].keys() | jobs[1].keys() if jobs[0].get(job) != jobs[1].get(job)}
        other = f"unittest-{self.not_built.split('.')[1]}-"
        apart = all(NOT_TEST_JOBS.fullmatch(job) or job.startswith(other) for job in changed)
        return set() if apart and rest[0] == rest[1] else None

    def changes_of_setup(self):
        """The code that the changed statements of setup.py concern: the users of a macro or of a required package,
        or nothing for a message and for the extension of the other framework."""
        versions = [list(_statements(ast.parse(text).body)) for text in self.texts(SETUP)] + [[]]
        new, old = ([(owner, _dump(head)) for owner, head, _ in version] for version in versions[:2])
        every, changed, found, seen = versions[0] + versions[1], set(new) ^ set(old), set(), set()
        if new != old and not changed:  # only their order did
            return None
        todo = [s for s in every if (s[0], _dump(s[1])) in changed]
        other = f"build_{'jax' if self.extension == PYTORCH else 'torch'}_extension"
        while todo:
            owner, head, inner = todo.pop()
            if id(head) in seen or owner == other:
                continue
            seen.add(id(head))
            text = ast.unparse(head)
            if inner:  # the condition of these statements
                todo += [s for s in every if any(s[1] is node for node in inner)]
            elif macro := re.fullmatch(r"""[^()]*\.append\(['"]-D(\w+)(=.*)?['"]\)""", text):
                found |= {k for f, u in self.mentions.get(macro[1], ()) for k in _keys(f, u.sets)}
            elif package := re.fullmatch(r"""install_requires\.append\(['"]([\w-]+).*""", text):
                using = re.compile(rf"^\s*(import|from) {package[1]}\b", re.M)
                files = {
                    f for f in self.files & set(self.importers) if using.search("\n".join(self.texts(f)))
                }
                if not files:
                    return None
                found |= {(f, WHOLE) for f in files}
            elif re.match(r"(print|warnings\.warn)\(", text):
                continue
            elif not owner or owner == "main" or owner.startswith("build_"):
                return None
            else:  # what calls the function
                todo += [s for s in every if s[0] != owner and re.search(rf"\b{owner}\(", ast.unparse(s[1]))]
        return found

    def brought_in(self, file, unit):
        """The names a changed Python statement takes from other modules without spelling them out."""
        found, module = set(), re.sub(r"(/__init__)?\.py$", "", file).replace("/", ".")
        for node in (n for n in unit.nodes if isinstance(n, (ast.Import, ast.ImportFrom))):
            is_from = isinstance(node, ast.ImportFrom)
            source = _absolute(node, module, file.endswith("__init__.py")) if is_from else ""
            if node.names[0].name == "*" and self.file(source):
                units = [u for units in self.units(self.file(source)) for u in units]
                units = [u for u in units if not isinstance(u.source, (ast.Import, ast.ImportFrom))]
                found |= {n for u in units for n in u.sets if n[0] not in "_<"}  # not WHOLE
            # What imports the code for PyTorch, or anything new, may fail where only JAX is.
            other = any(f"{source or a.name}.".startswith(f"{self.not_built}.") for a in node.names)
            shared = self.extension == JAX and not re.match("primus_turbo/jax/|tests/", file)
            if shared and (node is unit.source or other):
                found.add(WHOLE)
        return found

    def users(self, file, name):
        """The (file, unit) that a name touches."""
        if name[0] == ".":
            return [(f, u) for f, u in self.mentions.get(name[1:], ()) if f == file]
        words = [name, *(f"{name[:i]}*" for i in range(3, len(name)))]
        found = [user for word in words for user in self.mentions.get(word, ())]
        if file != self.extension:  # what sets the name again, such as @name.register_fake
            found += [(file, u) for units in self.units(file) for u in units if name in u.sets]
        if file in self.near:
            near = [(f, u) for f, u in found if f in self.near[file] and self.sees(f, u, file, name)]
            return near + [(f, u) for f, u in found if f in self.declaring(file, name) and name in u.sets]
        scope = self.importers.get(file, ()) if file == self.extension else self.dependents(file)
        return [(f, u) for f, u in found if f in scope]

    def sees(self, file, unit, other, name):
        """Whether a unit of a C++ file can mean a name of another one compiled together with it. A header that the
        other one includes can only declare the name, or be compiled with a macro."""
        if not file.endswith((".h", ".hpp")) or other in self.included[file]:
            return True
        macro = any(name in u.sets and u.source.startswith("#") for units in self.units(other) for u in units)
        return file in self.included[other] and (macro or name in unit.sets)

    def declaring(self, file, name):
        """The headers that may declare what a C++ source defines without including its declaration."""
        own = [u for units in self.units(file) for u in units if name in u.sets and (u.is_code or u.is_call)]
        names = {n for u in own for n in u.sets}  # of Class::method both
        users = [(n, f, u) for n in names for f, u in self.mentions.get(n, ()) if f != file and n in u.sets]
        if not own or file.endswith((".h", ".hpp", ".cuh")) or any(f in self.near[file] for _, f, _ in users):
            return ()
        shared = {
            f: len(self.namespaces(file) & self.namespaces(f)) for n, f, _ in users if n == name and ".h" in f
        }
        return {f for f in shared if shared[f] == max(shared.values())}

    def namespaces(self, file):
        opened = re.findall(r"^(?:inline )?namespace ([\w:]+)", "\n".join(self.texts(file)), re.M)
        return {part for name in opened for part in name.split("::")}

    def runs_cell(self, cell):
        """What names a kernel cell, and the tests that may run it without naming it."""
        users = list(self.mentions.get(cell, ()))
        for word in CELL_SWITCHES:
            users += [(f, u) for f, u in self.mentions.get(word, ()) if f.startswith("tests/")]
        return {f for f, _ in users} & self.tests | {k for f, u in users for k in _keys(f, u.sets)}

    def reach(self, seeds):
        """What the names in ``seeds`` touch, names and tests: {it: what it was reached from}."""
        origin, todo = dict.fromkeys(seeds), list(seeds)
        while todo:
            file, name = key = todo.pop()
            if cell := CELL.fullmatch(file):
                found = self.runs_cell(cell[1])
            elif name == WHOLE and file in self.near:
                found = {k for units in self.units(file) for u in units for k in _keys(file, u.sets)}
            elif name == WHOLE:
                users = self.dependents(file)
                found = users & self.tests | {(f, WHOLE) for f in users if CELL.fullmatch(f)}
            else:
                users = self.users(file, name)
                found = {f for f, _ in users} & self.tests | {k for f, u in users for k in _keys(f, u.sets)}
            if "/_harness/" in file and name.isupper():  # the dispatch reads its constants as text
                found.add(("primus_turbo/kernels/_cell.py", "harness_constants"))
            for reached in found - set(origin):
                origin[reached] = key
                if isinstance(reached, tuple):
                    todo.append(reached)
        return origin


def _statements(body, owner=""):
    """(the top-level function, the statement or its condition, the statements under the condition) of setup.py."""
    for node in (n for n in body if not _is_docstring(n)):
        if isinstance(node, ast.FunctionDef):
            yield owner or node.name, ast.Lambda(node.args, ast.Tuple(node.decorator_list, ast.Load())), ()
            yield from _statements(node.body, owner or node.name)
        elif isinstance(node, ast.If):
            is_main = ast.unparse(node.test).startswith("__name__")
            inner = [head for _, head, _ in _statements([*node.body, *node.orelse])]
            yield owner, node.test, inner
            yield from _statements([*node.body, *node.orelse], "main" if is_main else owner)
        else:
            yield owner, node, ()


def _keys(file, names):
    return {name if isinstance(name, tuple) else (file, name) for name in names}


def _closure(start, edges):
    seen, todo = set(), [start]
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            todo.extend(edges.get(node, ()))
    return seen


def _absolute(node, module, is_package):
    """The module an ``ast.ImportFrom`` in ``module`` imports from."""
    if not node.level:
        return node.module
    parts = module.split(".")
    base = parts[: len(parts) - node.level + is_package]
    return ".".join([*base, node.module] if node.module else base)


def _is_string(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_docstring(node):
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)


def _walk(node):
    """``ast.walk`` without docstrings, and faster."""
    nodes = [node]
    for node in nodes:
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, list):
                nodes.extend(v for v in value if isinstance(v, ast.AST) and not _is_docstring(v))
            elif isinstance(value, ast.AST) and name != "ctx":
                nodes.append(value)
    return nodes


def _dump(value):
    """``ast.dump`` without docstrings."""
    if isinstance(value, list):
        return "[" + ",".join(_dump(v) for v in value if not _is_docstring(v)) + "]"
    if not isinstance(value, ast.AST):
        return repr(value)
    return type(value).__name__ + _dump([getattr(value, name, None) for name in value._fields])


def select(files, root, old, suite, log=lambda line: None):
    """The paths to give pytest. ``old``: file -> its text before the change, None for a new file."""

    def full(why):
        log(f"{why}: the whole suite")
        return [suite]

    if not files:
        return full("no changed files")
    for name in files:
        if EVERY_TEST.fullmatch(name):
            return full(f"{name}: part of the build or of how CI runs the tests")
        if old[name] is None and not (Path(root) / name).is_file():
            return full(f"{name}: in neither version")
    graph, reached = Graph(root, old, suite), {}
    for name in files:
        changes = graph.changes(name)
        if changes is None:
            return full(f"{name}: it may concern every test")
        origin = graph.reach(changes)
        names = [k for k in origin if isinstance(k, tuple)]
        cell_code = {n for f, n in names if CELL_CODE.fullmatch(f)}
        if CELL_CODE.fullmatch(name) and cell_code & graph.build_uses:
            return full(f"{name}: the build uses it")
        operators = {n for f, n in names if f in (PYTORCH, JAX)}
        operators |= {cell[1] for f, _ in names if (cell := CELL.fullmatch(f))}
        if CPP.fullmatch(name) and origin and not operators and not graph.tests & set(origin):
            return full(f"{name}: leads to no operator or cell")
        log(f"{name}: {len(graph.tests & set(origin))} test files {' '.join(sorted(operators))}")
        reached = {**origin, **reached}
    for test in sorted(graph.tests & set(reached)):
        trail, key = [], reached[test]
        while key:
            trail.append(":".join(key))
            key = reached[key]
        log(f"  {test} <- {' <- '.join(trail) or 'changed'}")
    selected = sorted(graph.tests & set(reached) | graph.always)
    if len(selected) == len(graph.tests) or not re.fullmatch(r"[\w./ -]*", " ".join(selected)):
        return full("every test file, or one whose name is not safe on a command line")
    log(f"{len(selected)} of {len(graph.tests)} test files, {len(graph.always)} of them for every change")
    return selected


def main():
    gc.disable()  # syntax trees are many objects and no garbage: twice as fast without
    files = [line for line in sys.stdin.read().splitlines() if line]
    root, old = Path(__file__).resolve().parents[2], {}
    git = ["git", "-C", root, "cat-file"]
    if files:
        subprocess.run([*git, "-e", f"{sys.argv[1]}^{{commit}}"], check=True)
    for name in files:
        shown = subprocess.run([*git, "blob", f"{sys.argv[1]}:{name}"], capture_output=True)
        old[name] = shown.stdout.decode("utf-8", "replace") if shown.returncode == 0 else None
    print(*select(files, root, old, sys.argv[2], lambda line: print(line, file=sys.stderr)))


if __name__ == "__main__":
    main()
