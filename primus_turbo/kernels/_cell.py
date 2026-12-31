###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells: ``primus_turbo/kernels/<operator>/<arch>/<cell>/`` with a ``manifest.yaml``, and the
shared components a Cell may depend on (a ``component.yaml``): under ``primus_turbo/common/<path>/``, or for the
Cells of one operator under ``primus_turbo/kernels/<operator>/_common/<path>/``.

Metadata only: a Cell is read by parsing its manifest, and its code is read as text to check the
dependency boundaries. Nothing here imports a Cell, a component, torch, JAX or a kernel backend,
initializes a GPU, compiles, builds or selects a kernel. The contract is described in
``primus_turbo/kernels/README.md``.
"""

import ast
import itertools
import json
import os
import posixpath
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PACKAGE = "primus_turbo"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # the directory holding kernels/ and common/
KERNELS = "kernels"
COMMON = "common"
# kernels/<operator>/_common/<path>/: a component that implements that operator, for its Cells only. ``common_deps``
# names it by its path under kernels/, <operator>/_common/<path>. The underscore keeps the directory apart from an
# architecture and a Cell.
OPERATOR_COMMON = "_common"
FAMILY_README = "README.md"  # what an operator directory holds beside its Cells and its components
MANIFEST = "manifest.yaml"
COMPONENT = "component.yaml"
RESULTS = "results.jsonl"
# Which kernel runs a call of an operator is not here: it is the operator's, in its package
# primus_turbo/pytorch/ops/<operator>/: dispatch/, with its defaults as data in dispatch/policies/<arch>.py, on what the
# operators share of the choice, primus_turbo/pytorch/core/dispatch/. The front-end files beside it call it, so it
# imports none of them; nothing under kernels/ imports it. A library's kernels (hipBLASLt, CK, AITER) are Cells like
# any other.
OPS = ("pytorch", "ops")  # primus_turbo/pytorch/ops/<operator>/
SELECTION = ("pytorch", "core", "dispatch")  # what the operators share of the choice of a kernel
DISPATCH = "dispatch"  # of an operator: pytorch/ops/<operator>/dispatch/
# What a Cell implements is the operator's too: pytorch/ops/<operator>/contracts/<contract>.py, which the field harness
# of a manifest names. It states the words of the contract as literals (CONTRACT_CONSTANTS), which the Cells are held
# to and the dispatch words a call in, and the harness that judges a Cell for bench: the reference, the bounds, the
# shapes that its evidence includes (HARNESS_CONSTANTS) and the timing.
CONTRACTS = "contracts"
FRONT_ENDS = ("pytorch", "jax")
# What a contract may import besides the modules beside it, the standard library, components and the names
# primus_turbo.kernels offers; and what would hide an import from the check.
HARNESS_FRAMEWORKS = ("torch",)
# The words of a contract: the shape fields; the operand layouts; the precisions; the positional arguments of an entry,
# in order; the forms of a call, {field: values}, the default first. A contract whose calls take several entries that
# work together (an attention's fwd and the bwd that reads what it saved) names them in ENTRIES; its OPERANDS then
# give each entry's positional arguments, {entry: names}, and KEYWORDS the keyword arguments every Cell's entry has.
CONTRACT_CONSTANTS = ("FIELDS", "LAYOUTS", "PRECISIONS", "OPERANDS", "TAKES", "ENTRIES", "KEYWORDS")
# The shapes that the evidence of every Cell has to include, for the first form a Cell takes and for each other one.
HARNESS_CONSTANTS = ("REQUIRED", "REQUIRED_FORMS")
# The one name of a Python entry, and the field of TAKES that a manifest gives as a key of its own.
ENTRY, OPERAND_FORMAT = "run", "operand_format"
_IMPORT_MODULES = ("builtins", "importlib", "pkgutil", "runpy", "zipimport")
_IMPORT_NAMES = ("__import__", "eval", "exec", "import_module")
# A line of results.jsonl (written by primus_turbo.kernels._records.append) has these keys.
RECORD_KEYS = ("kind", "time", "kernel", "commit", "command", "shape", "environment", "result")
RECORD_KINDS = ("validate", "bench")

REQUIRED = (
    "operator",
    "arch",
    "backend",
    "precision",
    "frameworks",
    "abi",
    "shapes",
    "contract",
    "entry",
    "owner",
    "tests",
    "benchmarks",
)
OPTIONAL = (
    "archs",
    "layout",
    "build",
    "common_deps",
    "requires",
    "supports",
    "operand_format",
    "takes",
    "explain",
    "harness",
    "description",
    "status",
    "parent",
    "provenance",
)
# ``requires`` (a Cell): the libraries outside Primus-Turbo that its entry calls through the launchers the package
# builds at install, ``hipblaslt`` (the system's hipBLASLt) and ``ck`` (Composable Kernel, built with
# PRIMUS_TURBO_BUILD_CK). A Cell has no build of its own for them: where one is missing, the Cell cannot be loaded.
LIBRARIES_REQUIRED = ("hipblaslt", "ck")
COMPONENT_REQUIRED = ("owner", "description")
COMPONENT_OPTIONAL = ("common_deps", "provenance", "sources", "option")
# ``sources`` (a component): the compile units that the build of the package compiles into its kernels
# library, once each. Everything else native in the directory is a header. A component may name the
# build option without which it is left out (``option: ck``). A Cell has none: its own ``build`` alone
# compiles it.
NOT_A_CELL_KEY = {
    "sources": "sources: a Cell is compiled by its own build alone; what the package compiles is a component",
}
COMPILE_UNIT_SUFFIXES = (".cu", ".cpp", ".cc")
BUILD_OPTIONS = ("ck",)
STATUSES = ("active", "archived")
PROVENANCE_KINDS = ("new", "migrated", "external-library-adapter")
NOT_AN_OWNER = ("unconfirmed", "unknown", "none", "nobody", "tbd", "todo")

# Who can call the entry. "independent": the entry takes no framework object (raw device pointers,
# sizes, a stream), so each framework binds it in its own frontend.
FRAMEWORKS = ("pytorch", "jax", "independent")
# How the entry is called: a Python callable, an extern "C" symbol, or an XLA FFI handler symbol.
ABIS = ("python", "c", "xla_ffi")
NATIVE_ABIS = ("c", "xla_ffi")

# The architecture directory of a Cell whose source does not depend on the architecture (a Triton
# kernel, a launcher parameterized by it). Its manifest lists the architectures it was validated on.
GENERIC = "generic"

TEST_DIR, BENCHMARK_DIR = "tests", "benchmark"
NATIVE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hpp", ".cuh", ".hip", ".inc")

# Operator, arch, Cell and component names are directory names inside the primus_turbo package, so they
# are Python identifiers: a Cell is importable as primus_turbo.kernels.<operator>.<arch>.<cell>. They
# start with a letter, which keeps them apart from this package's own modules (_cell.py, __main__.py).
_IDENT = re.compile(r"[a-z][a-z0-9_]*\Z")
_ARCH = re.compile(r"gfx[0-9][0-9a-z]*\Z")
_GFX_ID = re.compile(r"gfx[0-9]", re.I)
_PRODUCT = re.compile(r"mi[0-9]{3}[a-z]?", re.I)
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")  # backend, precision, owner: attributes, never paths
_LAYOUT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_PARENT_DIR = re.compile(r"(^|[\s'\"=:/])\.\.([/\s'\"]|$)")
_BUILD_COMMON = re.compile(r"\$\{?(OPERATOR_)?COMMON\}?/([A-Za-z0-9_/]*)")
_INCLUDE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*([\"<])([^\">\n]+)[\">]", re.M)
_CELL_IN_PATH = re.compile(rf"/{KERNELS}/([a-z][a-z0-9_]*)/(gfx[0-9][0-9a-z]*|{GENERIC})/([a-z][a-z0-9_]*)/")
_MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*\Z")
_COMMON_IN_PATH = re.compile(rf"/({COMMON}|{KERNELS}/[a-z][a-z0-9_]*/{OPERATOR_COMMON})/(.+)$")


class CellError(ValueError):
    """An invalid Cell, component or reference."""


@dataclass(frozen=True)
class Cell:
    """One Kernel Cell: its directory, the package root it is under, and its manifest."""

    path: Path
    root: Path
    manifest: dict

    @property
    def name(self):
        return self.path.name

    @property
    def kernel_id(self):
        """``<operator>/<arch>/<cell>``: the Cell's path under ``kernels/``, hence unique."""
        return f"{self.manifest['operator']}/{self.manifest['arch']}/{self.name}"

    @property
    def module(self):
        """The package the Cell's files import each other by."""
        return ".".join((PACKAGE, KERNELS, self.manifest["operator"], self.manifest["arch"], self.name))

    def __getattr__(self, key):
        if key in REQUIRED or key in OPTIONAL:
            return self.manifest.get(key)
        raise AttributeError(key)

    @property
    def harness(self):
        """The name of the contract the Cell implements (``pytorch/ops/<operator>/contracts/<harness>.py``): the
        operator's own, or the one of the operator's variant the manifest names."""
        return self.manifest.get("harness") or self.manifest["operator"]

    @property
    def status(self):
        return self.manifest.get("status", "active")

    @property
    def common_deps(self):
        return list(self.manifest.get("common_deps") or [])

    @property
    def requires(self):
        """The libraries outside Primus-Turbo that the Cell calls (``LIBRARIES_REQUIRED``)."""
        return list(self.manifest.get("requires") or [])

    @property
    def archs(self):
        """The architectures the Cell is for: its own, or for a generic Cell the ones it lists."""
        return list(self.manifest["archs"]) if self.arch == GENERIC else [self.arch]

    @property
    def precisions(self):
        precision = self.manifest["precision"]
        return list(precision) if isinstance(precision, list) else [precision]

    @property
    def layouts(self):
        """The operand layouts of the Cell (empty where the operation has only one)."""
        layout = self.manifest.get("layout")
        return [] if layout is None else list(layout) if isinstance(layout, list) else [layout]

    @property
    def takes(self):
        """``{field: values}``: the forms of a call the Cell runs, for the fields of its contract's ``TAKES``: what
        ``takes`` of the manifest lists and ``operand_format``. A field that is left out stands for the first value
        the harness gives it; ``true`` for both of a flag."""
        takes = dict(self.manifest.get("takes") or {})
        formats = self.manifest.get(OPERAND_FORMAT)
        if formats is not None:
            takes = {OPERAND_FORMAT: formats if isinstance(formats, list) else [formats], **takes}
        return {field: [False, True] if values is True else list(values) for field, values in takes.items()}

    @property
    def abis(self):
        """``{entry name: abi}``."""
        abi = self.manifest["abi"]
        return dict(abi) if isinstance(abi, dict) else dict.fromkeys(self.entries, abi)

    @property
    def entries(self):
        """``{name: reference}``: one entry named ``entry``, or the named entries of a native Cell with a symbol per
        layout, or of a Cell whose kernels work together under one execution protocol."""
        entry = self.manifest["entry"]
        return dict(entry) if isinstance(entry, dict) else {"entry": entry}

    def covers(self, shape):
        """Whether ``shape`` ({field: int}) is inside an item of the Cell's declared ``shapes``.

        A prefilter for candidates and nothing more. It says nothing about strides, alignment,
        layout, divisibility, quantization format, framework or any other condition of the
        contract: a covered shape can still be one the kernel must refuse.
        """
        return any(_item_covers(item, shape) for item in self.manifest["shapes"])


def _item_covers(item, shape):
    if not isinstance(shape, dict) or set(item) != set(shape):
        return False
    for field, want in item.items():
        value = shape[field]
        if type(value) is not int:
            return False
        if isinstance(want, list):
            if not want[0] <= value <= want[1]:
                return False
        elif value != want:
            return False
    return True


def _yaml(path):
    try:
        import yaml  # needed only to read metadata, so importing this module does not need it
    except ImportError:
        raise CellError("reading Kernel Cell metadata needs PyYAML (pip install pyyaml)") from None
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError, yaml.YAMLError) as e:
        reason = " ".join(str(e).split()) or type(e).__name__
        raise CellError(f"cannot read {Path(path).name}: {reason}") from None


def _strings(value):
    return isinstance(value, list) and all(isinstance(v, str) and v for v in value)


# -- manifest -------------------------------------------------------------------------------------
def validate(manifest, path, root=PACKAGE_ROOT):
    """Check a Cell's manifest and directory against the contract; returns error strings."""
    if not isinstance(manifest, dict):
        return ["manifest must be a mapping"]
    errors = [f"missing {k}" for k in REQUIRED if k not in manifest]
    errors += [NOT_A_CELL_KEY.get(k, f"unknown key {k!r}") for k in manifest if k not in REQUIRED + OPTIONAL]
    if errors:
        return errors
    path, root = Path(path), Path(root)
    operator, arch = manifest["operator"], manifest["arch"]
    for key, value in (("operator", operator), ("cell name", path.name)):
        if not isinstance(value, str) or not _IDENT.fullmatch(value):
            errors.append(
                f"{key} must be a lowercase identifier (letters, digits, '_'; starts with a letter)"
            )
    errors += _arch_errors(manifest)
    try:
        rel = path.relative_to(root).parts
    except ValueError:
        rel = ()
    if len(rel) != 4 or rel[0] != KERNELS or rel[1] != operator or rel[2] != arch:
        errors.append(
            f"path must be {KERNELS}/{operator}/{arch}/<cell> (operator and arch name the directories)"
        )
    if not isinstance(manifest["backend"], str) or not _NAME.fullmatch(manifest["backend"]):
        errors.append("backend must be a lowercase name")
    precision = manifest["precision"]
    names = precision if isinstance(precision, list) else [precision]
    if (
        not _strings(names)
        or not names
        or not all(_NAME.fullmatch(n) for n in names)
        or len(set(names)) != len(names)
    ):
        errors.append("precision must be a lowercase name, or a nonempty list of distinct ones")
    if "layout" in manifest:
        errors += _layout_errors(manifest, _contract_entries(manifest, root))
    errors += _framework_errors(manifest) + _shapes_errors(manifest["shapes"])
    if not isinstance(manifest["contract"], str) or not manifest["contract"].strip():
        errors.append("contract must state the entry's inputs, outputs and calling convention")
    src = path / "src"
    if src.is_symlink() or not src.is_dir():
        errors.append("src/ must be a directory, not a symlink")
    for dirpath, dirnames, filenames in os.walk(path):
        errors += [
            f"symlink {Path(dirpath, n).relative_to(path).as_posix()} (a Cell holds real files only)"
            for n in dirnames + filenames
            if os.path.islink(os.path.join(dirpath, n))
        ]
        dirnames[:] = [d for d in dirnames if d != "_built"]
    errors += _entry_errors(manifest, path) + _build_errors(manifest)
    harness = manifest.get("harness")
    if "harness" in manifest and not (isinstance(harness, str) and harness.isidentifier()):
        errors.append(
            f"harness {harness!r} must be the name of a contract ({'/'.join(OPS)}/<operator>/{CONTRACTS}/<harness>.py)"
        )
    if "takes" in manifest:
        errors += _takes_errors(manifest["takes"])
    if OPERAND_FORMAT in manifest:
        formats = manifest[OPERAND_FORMAT]
        names = formats if isinstance(formats, list) else [formats]
        if not _strings(names) or not names or len(set(names)) != len(names):
            errors.append(
                f"{OPERAND_FORMAT} must be a name of the contract's TAKES, or a list of distinct ones"
            )
    requires = manifest.get("requires", [])
    if (
        not _strings(requires)
        or len(set(requires)) != len(requires)
        or set(requires) - set(LIBRARIES_REQUIRED)
    ):
        errors.append(f"requires must be a list of distinct names of {list(LIBRARIES_REQUIRED)}")
    for key in ("supports", "explain"):
        if key in manifest and _python_ref_error(manifest[key], path):
            errors.append(f"{key} " + _python_ref_error(manifest[key], path))
    for key in ("tests", "benchmarks"):
        errors += _files_errors(key, manifest[key], path)
    errors += _owner_errors(manifest["owner"]) + _deps_errors(manifest)
    if "description" in manifest and not isinstance(manifest["description"], str):
        errors.append("description must be text")
    if manifest.get("status", "active") not in STATUSES:
        errors.append(f"status must be one of {list(STATUSES)}")
    parent = manifest.get("parent")
    if parent is not None and not is_kernel_id(parent):
        errors.append("parent must be a kernel ID <operator>/<arch>/<cell>")
    provenance = manifest.get("provenance")
    if provenance is not None and not (
        isinstance(provenance, dict) and provenance.get("kind") in PROVENANCE_KINDS
    ):
        errors.append(f"provenance must be a mapping whose kind is one of {list(PROVENANCE_KINDS)}")
    return errors


def _arch_errors(manifest):
    arch, archs = manifest["arch"], manifest.get("archs")
    if arch == GENERIC:
        ok = _strings(archs) and archs and all(_ARCH.fullmatch(a) for a in archs)
        if not ok or len(set(archs)) != len(archs):
            return [f"a {GENERIC} Cell lists the gfx IDs it was validated on: archs: [gfx942, gfx950]"]
        return []
    if not isinstance(arch, str) or not _ARCH.fullmatch(arch):
        return [f"arch must be a gfx ID (for example gfx942, gfx950, gfx1250) or {GENERIC!r}"]
    if archs is not None:
        return [f"archs belongs to a {GENERIC} Cell; this one is for {arch}"]
    return []


def _contract_entries(manifest, root):
    """The ``ENTRIES`` of the contract a manifest names, or None (no such contract, or one of a single entry). Read from
    the contract's literals, as ``check`` reads them; an unreadable contract is reported there."""
    operator = manifest.get("operator")
    harness = manifest.get("harness") or operator
    if not (isinstance(operator, str) and _IDENT.fullmatch(operator) and isinstance(harness, str)):
        return None
    if not harness.isidentifier():
        return None
    constants, _ = contract_constants(root, operator, harness)
    return (constants or {}).get("ENTRIES")


def _layout_errors(manifest, entries=None):
    """``layout`` is one name, or a list of names. A Python Cell of a list has one entry, which takes the layout by
    keyword; a native one has a symbol, and so an entry, named after each (lowercase). Of several entries of a Cell of
    one layout, the one named after it is what the tools check and time; whether there may be others is said by the
    contract (``_signature_errors``). Under a contract of several ``ENTRIES`` the layout is how the operands are
    stored, which the tensors say: the entries are the contract's, whatever the layouts."""
    layout, entry = manifest["layout"], manifest.get("entry")
    names = [layout] if isinstance(layout, str) else layout
    if (
        not _strings(names)
        or not all(_LAYOUT.fullmatch(name) for name in names)
        or len(set(names)) != len(names)
        or (names is layout and len(names) < 2)
    ):
        return ["layout must be a short name (for example NT) or a list of distinct ones"]
    if entries:
        return []  # the entries are held to the contract's by _entries_signature_errors
    want = sorted(name.lower() for name in names)
    if len(names) == 1:
        if isinstance(entry, dict) and len(entry) > 1 and want[0] not in entry:
            return [f"of several entries, the one of layout {layout} is named {want[0]}"]
    elif manifest.get("abi") == "python":
        if isinstance(entry, dict):
            return [f"a Python Cell has one entry for all its layouts, not {sorted(map(str, entry))}"]
    elif not isinstance(entry, dict) or sorted(map(str, entry)) != want:
        return [
            f"a native Cell of several layouts has an entry named after each, in lowercase, and no other ({want})"
        ]
    return []


def _abis(manifest):
    """``{entry label: abi}`` of a manifest, or an error string when abi does not fit entry."""
    entry, abi = manifest["entry"], manifest["abi"]
    labels = [f"entry.{k}" for k in entry] if isinstance(entry, dict) else ["entry"]
    if isinstance(abi, dict):
        if not isinstance(entry, dict) or set(abi) != set(entry):
            return "abi is one name, or gives one for each named entry (the same names as entry)"
        values = {f"entry.{k}": v for k, v in abi.items()}
    else:
        values = dict.fromkeys(labels, abi)
    if not all(isinstance(v, str) and v in ABIS for v in values.values()):
        return f"abi must be one of {list(ABIS)}"
    return values


def _framework_errors(manifest):
    frameworks, errors = manifest["frameworks"], []
    ok = _strings(frameworks) and frameworks and len(set(frameworks)) == len(frameworks)
    if not ok or not all(f in FRAMEWORKS for f in frameworks):
        errors.append(f"frameworks must be a nonempty list of distinct names from {list(FRAMEWORKS)}")
    elif "independent" in frameworks and len(frameworks) > 1:
        errors.append("frameworks: 'independent' stands alone (the entry takes no framework object)")
    abis = _abis(manifest) if _entry_names_ok(manifest["entry"]) else {}
    if isinstance(abis, str):
        errors.append(abis)
    elif "xla_ffi" in abis.values() and frameworks != ["jax"]:
        errors.append("abi xla_ffi is JAX's: frameworks must be [jax]")
    return errors


def _entry_names_ok(entry):
    if not isinstance(entry, dict):
        return True
    return bool(entry) and all(isinstance(k, str) and _IDENT.fullmatch(k) for k in entry)


def _shapes_errors(shapes):
    if not isinstance(shapes, list) or not shapes:
        return ["shapes must be a nonempty list"]
    errors, fields = [], None
    for i, item in enumerate(shapes):
        if (
            not isinstance(item, dict)
            or not item
            or not all(isinstance(f, str) and _IDENT.fullmatch(f) for f in item)
        ):
            errors.append(f"shapes[{i}] must map shape fields (lowercase names) to values")
            continue
        if fields is None:
            fields = set(item)
        elif set(item) != fields:
            errors.append(f"shapes[{i}] must give the same fields as shapes[0]: {sorted(fields)}")
        for f, v in item.items():
            exact = type(v) is int and v >= 1
            bounds = isinstance(v, list) and len(v) == 2 and all(type(x) is int and x >= 1 for x in v)
            if not (exact or (bounds and v[0] <= v[1])):
                errors.append(f"shapes[{i}].{f}: a positive integer or [min, max]")
    return errors


def _takes_errors(takes):
    if not isinstance(takes, dict) or not takes:
        return ["takes must map fields of the contract's TAKES to the values the Cell runs"]
    errors = []
    for field, values in takes.items():
        listed = isinstance(values, list) and values and all(isinstance(v, (str, bool)) for v in values)
        if not isinstance(field, str) or not (values is True or (listed and len(set(values)) == len(values))):
            errors.append(f"takes.{field}: a nonempty list of distinct values, or true for a flag")
    return errors


def _relative_file_error(text):
    file = PurePosixPath(text)
    if file.is_absolute() or ".." in file.parts or "\\" in text:
        return "must be a relative path inside the Cell, without '..'"
    return None


def _python_ref_error(ref, path):
    """Why ``ref`` is not ``src/<file>.py:<function>`` naming a file of the Cell, or None."""
    if not isinstance(ref, str) or ref.count(":") != 1 or not all(ref.split(":")):
        return "must be 'src/<file>.py:<function>'"
    text = ref.split(":")[0]
    file = PurePosixPath(text)
    if _relative_file_error(text):
        return _relative_file_error(text)
    if file.suffix != ".py" or file.parts[0] != "src" or len(file.parts) < 2:
        return "must be a Python file under src/"
    if not (path / file).is_file():
        return f"file {file} not found"
    return None


def function_signature(file, name):
    """``(positional, keyword only)`` parameter names of the function ``name`` that a Python file defines at module
    level, read from its source, ``*args`` and ``**kwargs`` with their stars; None when it defines none (or there is no
    such file)."""
    try:
        body = ast.parse(Path(file).read_text(encoding="utf-8")).body
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    for node in body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            args = node.args
            positional = [arg.arg for arg in (*args.posonlyargs, *args.args)]
            positional += [f"*{args.vararg.arg}"] if args.vararg else []
            keywords = [arg.arg for arg in args.kwonlyargs] + ([f"**{args.kwarg.arg}"] if args.kwarg else [])
            return positional, keywords
    return None


def entry_signature(cell, name):
    """``function_signature`` of the Python entry ``name`` of a Cell; None for a native entry, which
    only the built library has."""
    file, symbol = cell.entries[name].split(":")
    return function_signature(cell.path / file, symbol) if file.endswith(".py") else None


def _signature_errors(cell, constants, where):
    """Whether the entry of a Python Cell is the one its contract defines, for a contract that states its ``OPERANDS``:
    one function, ``run``, with these by position, and by keyword the layout, if the Cell has several, and each field
    of ``TAKES`` it takes another value than the default of. A field named after an operand (``out``) is not an
    argument: the tensor says it."""
    if "ENTRIES" in constants:
        return _entries_signature_errors(cell, constants, where)
    references = list(cell.entries.values())
    file, symbol = references[0].split(":")
    if "OPERANDS" not in constants or not file.endswith(".py"):
        return []
    if len(references) > 1:
        return [f"a Cell has one entry, {ENTRY}, for every call it takes, not {sorted(cell.entries)}"]
    found = function_signature(cell.path / file, symbol)
    if found is None:
        return []  # reported by _symbol_errors
    known, operands = constants.get("TAKES") or {}, constants["OPERANDS"]
    fields = [
        f for f, values in cell.takes.items() if f in known and values != known[f][:1] and f not in operands
    ]
    want = operands, sorted((["layout"] if len(cell.layouts) > 1 else []) + fields)
    if symbol == ENTRY and (found[0], sorted(found[1])) == want:
        return []
    return [
        f"the entry is {ENTRY}({', '.join([*want[0], '*', *want[1]] if want[1] else want[0])}) as {where} and the "
        f"manifest say, not {symbol}({', '.join([*found[0], '*', *found[1]] if found[1] else found[0])})"
    ]


def _entries_signature_errors(cell, constants, where):
    """For a contract of several ``ENTRIES``: a Cell has exactly those entries, and each Python one takes the entry's
    ``OPERANDS`` by position, in order, and at least its ``KEYWORDS`` by keyword (more keywords of its own, with their
    defaults, are the Cell's). A native entry's signature is its ``src/bind.py``'s, which no text check can see."""
    names = list(constants["ENTRIES"])
    if sorted(cell.entries) != sorted(names):
        return [f"the entries are {names} as {where} says, not {sorted(cell.entries)}"]
    errors, keywords = [], constants.get("KEYWORDS") or {}
    for name in names:
        file, symbol = cell.entries[name].split(":")
        found = function_signature(cell.path / file, symbol) if file.endswith(".py") else None
        if found is None:
            continue  # native, or reported by _symbol_errors
        operands, wanted = constants["OPERANDS"][name], keywords.get(name, [])
        if found[0] != operands or not set(wanted) <= set(found[1]):
            want = ", ".join([*operands, *(["*", *wanted] if wanted else [])])
            errors.append(
                f"entry {name} is {symbol}({want}) as {where} says (more keywords of its own may follow), not "
                f"{symbol}({', '.join([*found[0], *(['*', *found[1]] if found[1] else [])])})"
            )
    return errors


def _symbol_errors(cell):
    """The Python functions the manifest names that their files do not define."""
    named = {f"entry {name}": ref for name, ref in cell.entries.items() if ref.split(":")[0].endswith(".py")}
    named.update({key: cell.manifest[key] for key in ("supports", "explain") if key in cell.manifest})
    errors = []
    for label, ref in named.items():
        file, symbol = ref.split(":")
        if _file_imports(cell.path / file)[1]:
            continue  # cannot be parsed: import_errors reports it
        if function_signature(cell.path / file, symbol) is None:
            errors.append(f"{cell.kernel_id}: {label}: {file} defines no function {symbol}")
    return errors


def _entry_errors(manifest, path):
    entry, errors = manifest["entry"], []
    if not _entry_names_ok(entry):
        return ["entry must be one reference, or a nonempty mapping of entry names to references"]
    named = [(f"entry.{k}", v) for k, v in entry.items()] if isinstance(entry, dict) else [("entry", entry)]
    abis = _abis(manifest)
    abis = {} if isinstance(abis, str) else abis  # reported by _framework_errors
    for label, ref in named:
        abi = abis.get(label)
        if not isinstance(ref, str) or ref.count(":") != 1 or not all(ref.split(":")):
            errors.append(f"{label} must be 'src/<file>.py:<function>' or '<built library>:<symbol>'")
            continue
        text = ref.split(":")[0]
        if _relative_file_error(text):
            errors.append(f"{label} " + _relative_file_error(text))
        elif PurePosixPath(text).suffix == ".py":
            if _python_ref_error(ref, path):
                errors.append(f"{label} " + _python_ref_error(ref, path))
            elif abi in NATIVE_ABIS:
                errors.append(f"{label}: abi {abi} needs a native entry '<built library>:<symbol>'")
        elif abi == "python":
            errors.append(f"{label}: abi python needs an entry 'src/<file>.py:<function>'")
        elif not manifest.get("build"):
            errors.append(f"{label}: a native entry needs a build step")
    return errors


def _build_errors(manifest):
    build = manifest.get("build")
    if build is None:
        return []
    steps = [build] if isinstance(build, str) else build
    if not (_strings(steps) and steps):
        return ["build must be a command or a list of commands"]
    errors = []
    if any(_PARENT_DIR.search(s) for s in steps):
        errors.append("build commands use files of the Cell and $COMMON/<declared component> (no '..')")
    deps = manifest.get("common_deps")
    deps = deps if _strings(deps) else []
    # $COMMON/<path> is the component <path>; $OPERATOR_COMMON/<path> is <operator>/_common/<path> of the Cell's
    found = {(m.group(1) or "", m.group(2).strip("/")) for s in steps for m in _BUILD_COMMON.finditer(s)}
    for prefix, used in sorted(found):
        own = manifest.get("operator") if prefix else None
        names = ["/".join(parts) for operator, parts in map(component_parts, deps) if operator == own]
        if not any(used == d or used.startswith(d + "/") for d in names):
            errors.append(f"build uses ${prefix}COMMON/{used} without declaring the component in common_deps")
    return errors


def _patterns(manifest):
    """The ``sources`` of a manifest, or nothing when they are not a list of strings (reported by
    the validation of that manifest)."""
    sources = manifest.get("sources")
    return sources if _strings(sources) else []


def unit_files(base, patterns):
    """The files that ``sources`` names under ``base``: paths, or glob patterns of one directory."""
    files = []
    for pattern in patterns:
        found = sorted(base.glob(pattern)) if any(c in pattern for c in "*?[") else [base / pattern]
        files += [f for f in found if f not in files]
    return files


def _sources_errors(manifest, path):
    """``sources`` of a component: its compile units, each named once."""
    sources = manifest.get("sources")
    if sources is None:
        return []
    if not _strings(sources) or not sources:
        return ["sources must be a nonempty list of compile units of the component"]
    errors, path = [], Path(path)
    for pattern in sources:
        if _relative_file_error(pattern):
            errors.append(f"sources: {pattern} " + _relative_file_error(pattern))
        elif PurePosixPath(pattern).suffix not in COMPILE_UNIT_SUFFIXES:
            errors.append(f"sources: {pattern} is not a compile unit ({', '.join(COMPILE_UNIT_SUFFIXES)})")
        elif not [f for f in unit_files(path, [pattern]) if f.is_file()]:
            errors.append(f"sources: {pattern} not found")
    return errors


def native_units(root=PACKAGE_ROOT):
    """``[(file, owner, option)]``: every compile unit that the components under ``root`` declare
    (``sources``), in a fixed order. ``owner`` is the directory of the component in the package
    (``common/<path>``, ``kernels/<operator>/_common/<path>``); ``option`` the build option of the component, or
    None. The build of the package compiles exactly these into its kernels library, so a new component joins it
    by its manifest."""
    root, units = Path(root), []

    def _yaml_or_empty(path):  # a manifest that cannot be read is reported where it is validated
        try:
            manifest = _yaml(path)
        except CellError:
            return {}
        return manifest if isinstance(manifest, dict) else {}

    for component in component_paths(root):
        directory = component_dir(component, root)
        manifest = _yaml_or_empty(directory / COMPONENT)
        for file in unit_files(directory, _patterns(manifest)):
            units.append((file, component_label(component), manifest.get("option")))
    return units


def native_include_dirs(root=PACKAGE_ROOT):
    """The directories whose headers native sources include by file name: every component that holds
    native files."""
    root = Path(root)
    return [
        component_dir(component, root)
        for component in component_paths(root)
        if any(p.suffix in NATIVE_SUFFIXES for p in component_dir(component, root).rglob("*") if p.is_file())
    ]


def package_files(root=PACKAGE_ROOT):
    """What a package of ``root`` must carry besides its Python packages, relative to ``root``: the
    files of the Cells and of the operators' components (their directories are not packages), the READMEs of the
    operators, and what a component under ``common/`` holds besides modules. File by file, because a build writes
    beside the sources: what hipify generates (``x_hip.h``, ``x.hip``), a Cell's own build (``_built``) and caches
    are not listed."""
    root = Path(root)
    files = [root / KERNELS / "README.md", root / COMMON / "README.md"]
    files += sorted((root / KERNELS).glob("*/README.md"))
    for manifest in sorted((root / KERNELS).glob(f"*/*/*/{MANIFEST}")):
        if manifest.parent.parent.name != OPERATOR_COMMON:
            files += sorted(p for p in manifest.parent.rglob("*") if p.is_file())
    files += sorted((root / KERNELS).glob(f"*/{OPERATOR_COMMON}/{FAMILY_README}"))
    for component in component_paths(root):
        # an operator is no package, as a Cell is none: the modules of its components are listed too
        modules = component_parts(component)[0] is not None
        files += sorted(
            p
            for p in component_dir(component, root).rglob("*")
            if p.is_file() and (modules or p.suffix != ".py")
        )
    return [
        f.relative_to(root).as_posix()
        for f in files
        if f.is_file()
        and not {"__pycache__", "_built"} & set(f.parts)
        and f.suffix not in (".pyc", ".so")
        and not _generated_by_hipify(f)
    ]


def native_errors(root=PACKAGE_ROOT):
    """What would make the one build ambiguous: a compile unit declared twice, and two headers of the
    include directories with one file name."""
    root, errors, seen = Path(root), [], {}
    for file, owner, _ in native_units(root):
        if file in seen:
            errors.append(
                f"{file.relative_to(root).as_posix()} is a compile unit of {seen[file]} and of {owner}"
            )
        seen[file] = owner
    names = {}
    for directory in native_include_dirs(root):
        for header in sorted(directory.iterdir()):
            if (
                header.is_file()
                and header.suffix in NATIVE_SUFFIXES
                and header.suffix not in COMPILE_UNIT_SUFFIXES
            ):
                if _generated_by_hipify(header):
                    continue
                names.setdefault(header.name, []).append(directory.relative_to(root).as_posix())
    errors += [
        f"header {name} is in {' and '.join(where)}: headers of components are included by file name"
        for name, where in sorted(names.items())
        if len(where) > 1
    ]
    return errors


def _generated_by_hipify(path):
    """Whether a build wrote ``path`` beside its source (``x_hip.h`` from ``x.h``, ``x.hip`` from ``x.cu``)."""
    if path.suffix == ".hip":
        return path.with_suffix(".cu").is_file()
    return path.stem.endswith("_hip") and path.with_name(path.name.replace("_hip.", ".")).is_file()


def _files_errors(key, value, path):
    if not _strings(value) or not value:
        return [f"{key} must be a nonempty list of files of the Cell"]
    errors = [f"{key}: {v} is listed twice" for v in sorted(set(value)) if value.count(v) > 1]
    for v in value:
        if _relative_file_error(v):
            errors.append(f"{key}: {v} " + _relative_file_error(v))
        elif not (path / v).is_file():
            errors.append(f"{key}: {v} not found")
    return errors


def _owner_errors(owner):
    if isinstance(owner, str) and _NAME.fullmatch(owner) and owner not in NOT_AN_OWNER:
        return []
    return ["owner must be the lowercase name of the team that maintains it (for example llm-team)"]


def _deps_errors(manifest):
    deps = manifest.get("common_deps", [])
    if isinstance(deps, list) and all(is_component_path(d) for d in deps) and len(set(deps)) == len(deps):
        return []
    return [
        f"common_deps must be a list of distinct component paths relative to {COMMON}/ (like flydsl/buffer_ops)"
        f", or <operator>/{OPERATOR_COMMON}/<path> for one of the Cell's operator"
    ]


def is_kernel_id(text):
    parts = text.split("/") if isinstance(text, str) else []
    return len(parts) == 3 and bool(
        _IDENT.fullmatch(parts[0])
        and (_ARCH.fullmatch(parts[1]) or parts[1] == GENERIC)
        and _IDENT.fullmatch(parts[2])
    )


def component_parts(path):
    """``(operator, parts)`` of a component path: ``(None, [hip, base])`` for hip/base of ``common/``, ``(gemm,
    [ck])`` for gemm/_common/ck, the component ck of the operator gemm."""
    parts = path.split("/")
    if parts[1:2] == [OPERATOR_COMMON]:
        return parts[0], parts[2:]
    return None, parts


def is_component_path(path):
    if not isinstance(path, str):
        return False
    operator, parts = component_parts(path)
    names = parts if operator is None else [operator, *parts]
    return bool(parts) and all(_IDENT.fullmatch(p) for p in names)


def component_label(path):
    """The directory of a component under ``primus_turbo/``, as errors and hashes name it."""
    return f"{COMMON if component_parts(path)[0] is None else KERNELS}/{path}"


def component_dir(path, root=PACKAGE_ROOT):
    return Path(root) / component_label(path)


# -- Cells ----------------------------------------------------------------------------------------
def load(path, root=PACKAGE_ROOT):
    """The Cell in directory ``path``; only its manifest is read. Raises CellError when it is invalid."""
    if Path(path).is_symlink():
        raise CellError(f"{path}: a Cell directory must not be a symlink")
    path, root = Path(path).resolve(), Path(root).resolve()
    label = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    try:
        manifest = _yaml(path / MANIFEST)
    except CellError as e:
        raise CellError(f"{label}: {e}") from None
    errors = validate(manifest, path, root)
    if errors:
        raise CellError(f"{label}: " + "; ".join(errors))
    return Cell(path, root, manifest)


def discover(root=PACKAGE_ROOT, operator=None, arch=None):
    """``(cells, errors)`` for every Cell (of an operator and arch if given), found by its
    ``kernels/<operator>/<arch>/<cell>/manifest.yaml``. There is no list of Cells to keep: a directory
    with a manifest is a Cell. An ``arch`` also selects the generic Cells validated on it. An invalid Cell is reported and does not hide the others. Files that
    are in no Cell are ``check``'s to report."""
    for part in (operator, arch):
        if part is not None and not (isinstance(part, str) and _IDENT.fullmatch(part)):
            raise CellError(f"invalid operator or arch {part!r}")
    cells, errors = [], []
    for manifest in sorted(Path(root).glob(f"{KERNELS}/{operator or '*'}/*/*/{MANIFEST}")):
        if manifest.parent.parent.name == OPERATOR_COMMON:
            continue  # the components of the operator, no Cells: `check` reports a manifest there
        if arch is not None and manifest.parent.parent.name not in (arch, GENERIC):
            continue
        try:
            cell = load(manifest.parent, root)
        except CellError as e:
            if arch is None or manifest.parent.parent.name == arch:
                errors.append(str(e))
            continue
        if arch is None or arch in (cell.arch, *cell.archs):
            cells.append(cell)
    return cells, errors


def by_id(kernel_id, root=PACKAGE_ROOT):
    """The Cell with this kernel ID; only its manifest is read."""
    if not is_kernel_id(kernel_id):
        raise CellError(f"invalid kernel ID {kernel_id!r}: expected <operator>/<arch>/<cell>")
    path = Path(root) / KERNELS / kernel_id
    if not (path / MANIFEST).is_file():
        raise CellError(f"no kernel {kernel_id}")
    return load(path, root)


def _ignored(name):
    return name == "__pycache__" or name.startswith(".")


def _children(directory):
    """(directories, files) directly in ``directory``, without caches and dot files."""
    names = sorted(n for n in os.listdir(directory) if not _ignored(n))
    dirs = [n for n in names if (directory / n).is_dir() and not (directory / n).is_symlink()]
    return dirs, [n for n in names if n not in dirs]


def _has_files(directory):
    for _, dirnames, filenames in os.walk(directory):
        dirnames[:] = [d for d in dirnames if not _ignored(d)]
        if any(not _ignored(f) for f in filenames):
            return True
    return False


def _operator_common_errors(root, directory):
    """What is in an operator's ``_common/`` without being in a component: a file with no component.yaml beside or
    above it (but the README of the directory), and the manifest of a Cell inside a component."""
    errors = []
    for dirpath, dirnames, filenames in os.walk(directory):
        at = Path(dirpath)
        if (at / COMPONENT).is_file():
            dirnames[:] = []
            errors += [
                f"{m.relative_to(root).as_posix()}: a manifest inside a component (a Cell is "
                f"{KERNELS}/<operator>/<arch>/<cell>/)"
                for m in sorted(at.rglob(MANIFEST))
            ]
            continue
        dirnames[:] = sorted(d for d in dirnames if not _ignored(d))
        errors += [
            f"{(at / f).relative_to(root).as_posix()}: in no component (no {COMPONENT} beside or above it)"
            for f in sorted(filenames)
            if not _ignored(f) and at / f != directory / FAMILY_README
        ]
    return errors


def layout_errors(root=PACKAGE_ROOT):
    """What is under ``kernels/`` without being in a Cell: a file at the operator or architecture
    level (an operator has only its README.md there), a directory there that is not named like one, a Cell directory
    without a manifest, a manifest inside a Cell, and under an operator's ``_common/`` what is in no component. Found
    by walking the tree, so code cannot avoid the checks by not having a manifest. The package's own files directly
    in ``kernels/`` are not kernels; directories that hold nothing but caches are skipped."""
    base, errors = Path(root) / KERNELS, []
    if not base.is_dir():
        return errors
    where = f"a Cell is {KERNELS}/<operator>/<arch>/<cell>/"

    def stray(directory, files):
        rel = directory.relative_to(root).as_posix()
        return [f"{rel}/{name}: not inside a Cell ({where})" for name in files]

    for operator in _children(base)[0]:
        op_dir = base / operator
        if not _has_files(op_dir):
            continue
        if not _IDENT.fullmatch(operator):
            errors.append(f"{KERNELS}/{operator}/: an operator directory is a lowercase identifier")
        arch_dirs, files = _children(op_dir)
        errors += stray(op_dir, [f for f in files if f != FAMILY_README])
        for arch in arch_dirs:
            arch_dir = op_dir / arch
            if not _has_files(arch_dir):
                continue
            if arch == OPERATOR_COMMON:
                errors += _operator_common_errors(root, arch_dir)
                continue
            if not _ARCH.fullmatch(arch) and arch != GENERIC:
                errors.append(
                    f"{KERNELS}/{operator}/{arch}/: the level below an operator is a gfx ID or "
                    f"'{GENERIC}', or '{OPERATOR_COMMON}' for its components ({where})"
                )
            cell_dirs, files = _children(arch_dir)
            errors += stray(arch_dir, files)
            for name in cell_dirs:
                cell_dir = arch_dir / name
                if not _has_files(cell_dir):
                    continue
                rel = cell_dir.relative_to(root).as_posix()
                if not (cell_dir / MANIFEST).is_file():
                    errors.append(f"{rel}: has no {MANIFEST} (every directory at this level is a Cell)")
                errors += [
                    f"{m.relative_to(root).as_posix()}: a manifest inside a Cell ({where})"
                    for m in sorted(cell_dir.rglob(MANIFEST))
                    if m.parent != cell_dir
                ]
    return errors


def naming_errors(root=PACKAGE_ROOT):
    """Names under ``kernels/`` and ``common/`` that say an architecture in a way nothing else reads. The
    build takes a compile unit for one architecture only by a directory that is the gfx ID or by an ID
    that is a whole part of the file name (``x_gfx950.cu``), so any other spelling is compiled for
    every architecture. A Python module of one architecture goes in a directory named after it."""
    errors = []
    for tree in (KERNELS, COMMON):
        for dirpath, dirnames, filenames in os.walk(Path(root) / tree):
            dirnames[:] = sorted(d for d in dirnames if not _ignored(d) and d != "_built")
            where = Path(dirpath).relative_to(root).as_posix()
            for name in [*dirnames, *sorted(f for f in filenames if not _ignored(f))]:
                parts = re.split(r"[_.]", name)
                if any(_PRODUCT.fullmatch(part) for part in parts):
                    errors.append(f"{where}/{name}: name an architecture by its gfx ID, not by a product")
                elif any(_GFX_ID.search(part) and not _ARCH.fullmatch(part) for part in parts):
                    errors.append(f"{where}/{name}: a gfx ID is a whole part of a name, between '_' or '.'")
                elif any(_ARCH.fullmatch(part) for part in parts) and (
                    name.endswith(".py") or (name in dirnames and len(parts) > 1)
                ):
                    errors.append(
                        f"{where}/{name}: the code of one architecture goes in a directory that is "
                        "exactly its gfx ID"
                    )
    return errors


# -- components -----------------------------------------------------------------------------------
def validate_component(manifest):
    if not isinstance(manifest, dict):
        return [f"{COMPONENT} must be a mapping"]
    errors = [f"missing {k}" for k in COMPONENT_REQUIRED if k not in manifest]
    errors += [f"unknown key {k!r}" for k in manifest if k not in COMPONENT_REQUIRED + COMPONENT_OPTIONAL]
    if errors:
        return errors
    if not isinstance(manifest["description"], str) or not manifest["description"].strip():
        errors.append("description must say what the component provides")
    if "option" in manifest and manifest["option"] not in BUILD_OPTIONS:
        errors.append(f"option must be one of {list(BUILD_OPTIONS)}")
    return errors + _owner_errors(manifest["owner"]) + _deps_errors(manifest)


def component_paths(root=PACKAGE_ROOT):
    """Every component (a directory with a component.yaml) as ``common_deps`` names it: those under ``common/`` by
    their path relative to it, then those of the operators, ``<operator>/_common/<path>``."""
    base, kernels = Path(root) / COMMON, Path(root) / KERNELS
    shared = (
        sorted(p.parent.relative_to(base).as_posix() for p in base.rglob(COMPONENT)) if base.is_dir() else []
    )
    of_operators = kernels.glob(f"*/{OPERATOR_COMMON}/**/{COMPONENT}")
    return shared + sorted(p.parent.relative_to(kernels).as_posix() for p in of_operators)


def load_component(path, root=PACKAGE_ROOT):
    """The manifest of a component, by its path in ``common_deps``. Raises CellError when it is missing or
    invalid."""
    if not is_component_path(path):
        raise CellError(f"invalid component path {path!r}: lowercase identifiers separated by '/'")
    label, directory = component_label(path), component_dir(path, root)
    for outer in list(directory.parents)[: len(component_parts(path)[1]) - 1][::-1]:
        if (outer / COMPONENT).exists():
            outer = outer.relative_to(root).as_posix()
            raise CellError(f"{label} is inside the component {outer}; components do not nest")
    if not (directory / COMPONENT).is_file():
        raise CellError(f"{label} is not a component (no {label}/{COMPONENT})")
    try:
        manifest = _yaml(directory / COMPONENT)
    except CellError as e:
        raise CellError(f"{label}: {e}") from None
    errors = validate_component(manifest)
    if errors:
        raise CellError(f"{label}: " + "; ".join(errors))
    return manifest


def cycle_errors(graph):
    """The dependency cycles of ``{component: [components it depends on]}``, each reported once."""
    errors, done = [], set()

    def visit(node, chain):
        if node in chain:
            cycle = list(chain[chain.index(node) :])
            start = cycle.index(min(cycle))
            cycle = cycle[start:] + cycle[:start]
            errors.append(f"common_deps cycle: {' -> '.join((*cycle, cycle[0]))}")
            return
        if node in done:
            return
        for dep in graph.get(node, ()):
            visit(dep, (*chain, node))
        done.add(node)

    for node in sorted(graph):
        visit(node, ())
    return list(dict.fromkeys(errors))


# -- dependency boundaries ------------------------------------------------------------------------
def _imports(source):
    """``(module, level)`` of every import statement of Python source, wherever it is in the file, and
    of ``import_module("...")`` / ``__import__("...")`` on a string literal. A name imported from a
    package may be a module of it, so ``from a.b import c`` yields a.b and a.b.c."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, 0
        elif isinstance(node, ast.ImportFrom):
            yield node.module or "", node.level
            for alias in node.names:
                yield f"{node.module}.{alias.name}" if node.module else alias.name, node.level
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            if name in ("import_module", "__import__") and isinstance(node.args[0].value, str):
                yield node.args[0].value, 0


def _file_imports(file):
    """(imports, error) of a Python file read as text."""
    try:
        return list(_imports(file.read_text(encoding="utf-8"))), None
    except (OSError, SyntaxError, ValueError, RecursionError) as e:
        return [], f"cannot be parsed ({type(e).__name__}: {' '.join(str(e).split())})"


def _component_of(root, parts, base=COMMON):
    """The component a path (given as its parts) under ``base``, ``common/`` or the ``_common/`` of an operator, is
    in, as ``common_deps`` names it, or None."""
    for i in range(len(parts), 0, -1):
        if (Path(root).joinpath(base, *parts[:i]) / COMPONENT).is_file():
            return "/".join((*base.split("/")[1:], *parts[:i]))
    return None


def _component_of_module(root, module):
    """The component a module of ``primus_turbo`` is in, or None."""
    parts = module.split(".")[1:]
    if parts[:1] == [COMMON]:
        return _component_of(root, parts[1:])
    if parts[:1] == [KERNELS] and parts[2:3] == [OPERATOR_COMMON]:
        return _component_of(root, parts[3:], "/".join(parts[:3]))
    return None


def _operator_errors(user, operator, deps):
    """The components of another operator among the ``common_deps`` of ``user``, which is of ``operator`` (None for
    what is under ``common/``, which depends on no operator)."""
    owners = {dep: component_parts(dep)[0] for dep in deps if is_component_path(dep)}
    return [
        f"{user}: common_deps: {component_label(dep)} is for the Cells of {KERNELS}/{owner}/ only"
        for dep, owner in owners.items()
        if owner not in (None, operator)
    ]


def role_of(rel, manifest=None):
    """``tests``, ``benchmark`` or ``src`` for a file of a Cell (a path relative to it): what is under
    ``tests/`` or ``benchmark/`` or listed as a test or benchmark in the manifest, and everything else."""
    text = PurePosixPath(rel).as_posix()
    first = text.split("/")[0]
    if first == TEST_DIR or text in ((manifest or {}).get("tests") or []):
        return TEST_DIR
    if first == BENCHMARK_DIR or text in ((manifest or {}).get("benchmarks") or []):
        return BENCHMARK_DIR
    return "src"


def import_errors(root, base, own, allowed, what, manifest=None):
    """The boundary violations of the Python files under ``base`` (a Cell or a component), whose own
    package is ``own``: a relative import that leaves the directory, a component used without being
    in ``allowed`` (its declared ``common_deps``), and for implementation code an import of another
    Cell, of the Cell tools or of any other ``primus_turbo`` code.
    A Cell's tests may import other implementations to compare with, and its benchmarks other Cells
    as baselines. Imports built from strings at run time are not seen."""
    errors, kernels = [], f"{PACKAGE}.{KERNELS}"
    for file in sorted(Path(base).rglob("*.py")):
        rel = file.relative_to(base)
        label = f"{Path(base).relative_to(root).as_posix()}/{rel.as_posix()}"
        isolated = what != "Cell" or role_of(rel, manifest) == "src"
        found, error = _file_imports(file)
        if error:
            errors.append(f"{label}: {error}")
        for module, level in found:
            if level:
                if level > len(rel.parts):
                    errors.append(f"{label}: a relative import that leaves the {what}")
            elif module == own or module.startswith(own + "."):
                continue
            elif module.startswith(PACKAGE + ".") and _component_of_module(root, module):
                component = _component_of_module(root, module)
                if component not in allowed:
                    errors.append(
                        f"{label}: uses {component_label(component)} without declaring it in common_deps"
                    )
            elif module == kernels or module.startswith(kernels + "."):
                if isolated:
                    errors.append(
                        f"{label}: imports {module} ({what} implementation code never imports a "
                        "Kernel Cell other than its own, nor the Cell tools)"
                    )
            elif what == "Cell" and isolated and module.startswith(PACKAGE + "."):
                errors.append(
                    f"{label}: imports {module} (a Cell's src/ uses its own files, the components in "
                    "common_deps and external libraries)"
                )
    return list(dict.fromkeys(errors))


def include_errors(root, base, own_id, allowed, what, manifest=None):
    """The obvious boundary violations of ``#include`` lines in the native sources under ``base``: a
    path that names another Cell, a relative path that leaves the directory for anything but a
    declared component, and a component that is not declared. It reads include lines only: include
    paths, macros and what a build links are not resolved."""
    errors, root, base = [], Path(root), Path(base)
    base_rel = base.relative_to(root).as_posix()
    for file in sorted(p for p in base.rglob("*") if p.suffix in NATIVE_SUFFIXES and p.is_file()):
        rel = file.relative_to(base)
        label = f"{base_rel}/{rel.as_posix()}"
        isolated = what != "Cell" or role_of(rel, manifest) == "src"
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            errors.append(f"{label}: cannot be read ({e})")
            continue
        for quote, include in _INCLUDE.findall(text):
            shown, target = f"#include {quote}{include}{'>' if quote == '<' else quote}", include.strip()
            if quote == '"' and posixpath.normpath(target).startswith(".."):
                # a quoted include relative to the including file: judged by where it lands
                target = posixpath.normpath(posixpath.join(file.parent.relative_to(root).as_posix(), target))
                if target.startswith(base_rel + "/"):
                    continue
                if not target.startswith((f"{KERNELS}/", f"{COMMON}/")):
                    errors.append(
                        f"{label}: {shown} leaves the {what} (reach external headers through an "
                        "include path, not a relative path)"
                    )
                    continue
            target = "/" + target.lstrip("/")
            cell = _CELL_IN_PATH.search(target)
            shared = _COMMON_IN_PATH.search(target)
            if cell:
                if "/".join(cell.groups()) != own_id and isolated:
                    errors.append(f"{label}: {shown} reaches into the Cell {'/'.join(cell.groups())}")
            elif shared:
                component = _component_of(root, shared.group(2).split("/")[:-1], shared.group(1))
                if component is not None and component not in allowed:
                    errors.append(
                        f"{label}: uses {component_label(component)} without declaring it in common_deps"
                    )
    return list(dict.fromkeys(errors))


def boundary_errors(cell):
    """A missing or invalid declared component, and the import and include violations of the Cell."""
    errors = []
    for dep in cell.common_deps:
        try:
            load_component(dep, cell.root)
        except CellError as e:
            errors.append(f"{cell.kernel_id}: common_deps: {e}")
    errors += _operator_errors(cell.kernel_id, cell.operator, cell.common_deps)
    allowed = set(cell.common_deps)
    errors += import_errors(cell.root, cell.path, cell.module, allowed, "Cell", cell.manifest)
    return errors + include_errors(cell.root, cell.path, cell.kernel_id, allowed, "Cell", cell.manifest)


def _results_errors(cell):
    path = cell.path / RESULTS
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError) as e:
        return [f"{cell.kernel_id}: {RESULTS} cannot be read ({type(e).__name__})"]
    errors = []
    for n, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            record = None
        if not isinstance(record, dict):
            errors.append(f"{cell.kernel_id}: {RESULTS} line {n} is not a JSON object")
            continue
        missing = [k for k in RECORD_KEYS if k not in record]
        if missing:
            errors.append(f"{cell.kernel_id}: {RESULTS} line {n} lacks {', '.join(missing)}")
        elif record["kind"] not in RECORD_KINDS:
            errors.append(f"{cell.kernel_id}: {RESULTS} line {n}: kind must be one of {list(RECORD_KINDS)}")
        elif record["kernel"] != cell.kernel_id:
            errors.append(f"{cell.kernel_id}: {RESULTS} line {n} is a record of {record['kernel']!r}")
    return errors


def contract_path(root, operator, contract):
    """Where the contract ``contract`` of ``operator`` is, whether or not it exists."""
    return Path(root).joinpath(*OPS, operator, CONTRACTS, f"{contract}.py")


def contract_module(operator, contract=None):
    """The module name of a contract, or of the package that holds the contracts of ``operator``."""
    return ".".join([PACKAGE, *OPS, operator, CONTRACTS, *([contract] if contract else [])])


def _contract_imports(path, operator):
    """``(modules, components, errors)`` of a contract module: the modules beside it that it imports, the components, and
    every import a contract must not have. All spellings of the import statement count, wherever they are in the
    file; imports by other means are errors, so nothing the module depends on is left out silently."""
    package, tools, common = contract_module(operator), f"{PACKAGE}.{KERNELS}", f"{PACKAGE}.{COMMON}."
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError) as e:
        return set(), set(), [f"cannot be parsed ({type(e).__name__}: {' '.join(str(e).split())})"]
    modules, components, errors = set(), set(), []
    root = path.parents[len(OPS) + 2]
    depth = len(package.split(".")) + 1  # of the name of a contract module

    def imported(name, imports_from=False):
        parts = name.split(".")
        if name.startswith(package + "."):
            module = name[len(package) + 1 :].split(".")[0]
            if (path.parent / f"{module}.py").is_file():
                modules.add(module)
            else:
                errors.append(f"imports {name}, which is no module of its {CONTRACTS}/")
        elif name == package:
            errors.append(f"imports the package {package}; import its modules")
        elif name.startswith(common) and _component_of(root, parts[2:]):
            components.add(_component_of(root, parts[2:]))
        elif parts[0] == PACKAGE:
            public = name.startswith(tools + ".") and imports_from and len(parts) == 3
            public = public and not parts[2].startswith("_") and not (root / KERNELS / parts[2]).exists()
            if name != tools and not public:
                errors.append(
                    f"imports {name}: of {PACKAGE}, a contract uses only what {tools} offers and components"
                )
        elif parts[0] in _IMPORT_MODULES:
            errors.append(f"imports {parts[0]}: a contract imports with import statements only")
        elif parts[0] not in HARNESS_FRAMEWORKS and parts[0] not in sys.stdlib_module_names:
            errors.append(f"imports {name}: not the standard library or one of {HARNESS_FRAMEWORKS}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = package.split(".")[: max(0, depth - node.level)] if node.level else []
            base = ".".join(base + ([node.module] if node.module else []))
            if any(alias.name == "*" for alias in node.names):
                errors.append(f"imports * from {base}: name what is imported")
            elif base in (PACKAGE, tools, package) or package.startswith(base + "."):
                for alias in node.names:  # a name of a package: a module of it, or what it offers
                    imported(f"{base}.{alias.name}", imports_from=True)
            else:
                imported(base)
        elif isinstance(node, (ast.Name, ast.Attribute)):
            name = getattr(node, "id", None) or getattr(node, "attr", None)
            of_sys = isinstance(node, ast.Attribute) and getattr(node.value, "id", None) == "sys"
            if (name in _IMPORT_NAMES and (isinstance(node, ast.Name) or name == "import_module")) or (
                of_sys and name == "modules"
            ):
                errors.append(f"uses {name}: a contract imports with import statements only")
    return modules, components, errors


def contract_import_errors(root):
    """The imports no contract may have: of a Cell, of the dispatch or other code of the package than components and
    the names ``primus_turbo.kernels`` offers, and any that cannot be followed. An ``__init__.py`` is a docstring
    only."""
    errors = []
    for path in sorted(Path(root).joinpath(*OPS).glob(f"*/{CONTRACTS}/*.py")):
        label = path.relative_to(root).as_posix()
        errors += [f"{label}: {e}" for e in _contract_imports(path, path.parents[1].name)[2]]
        if path.name == "__init__.py":
            try:
                body = ast.parse(path.read_text(encoding="utf-8")).body
            except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
                continue  # reported above
            if body and (len(body) > 1 or ast.get_docstring(ast.Module(body, [])) is None):
                errors.append(f"{label}: holds a docstring only; put code in a module")
    return errors


# What nothing under kernels/ imports: the choice of a kernel, what the operators share of it (pytorch/core/dispatch)
# and an operator's (pytorch/ops/<operator>/dispatch/api.py ...).
_SELECTION = ".".join((PACKAGE, *SELECTION))
_OPERATORS = re.escape(".".join((PACKAGE, *OPS)))
_CHOICE = re.compile(rf"{re.escape(_SELECTION)}(\..+)?|{_OPERATORS}\.[^.]+\.{DISPATCH}(\..+)?")
# What an operator's dispatch imports of a front end besides the shared selection code: the dispatch and the contracts
# of operators.
_OF_OPERATORS = re.compile(rf"{_OPERATORS}\.[^.]+\.({DISPATCH}|{CONTRACTS})(\..+)?")


def _absolute(module, level, file, root):
    """The absolute name of an import of ``file`` (a path under ``root``), ``level`` dots up."""
    if not level:
        return module
    parts = list(file.relative_to(root).with_suffix("").parts)
    base = [PACKAGE, *parts[: len(parts) - level]]
    return ".".join([*base, module] if module else base)


def dispatch_import_errors(root):
    """The dispatch code that imports more of a front end than the choice of a kernel. What the operators share of it
    (``pytorch/core/dispatch``) imports no operator and no other module of a front end, so that the operators depend on
    it and not it on them. An operator's (``pytorch/ops/<operator>/dispatch``) imports that, and the dispatch and the
    contracts of operators: what a training step does with the result is the front-end files' beside it, which call
    it. And the Cell tools (``kernels/*.py``) that import the choice of a kernel: they read a contract by its name,
    whoever chooses. (A Cell imports its own files, components and external libraries only; a contract is held to its
    own rule, which allows less.)"""
    base, errors = Path(root) / KERNELS, []
    shared = sorted(Path(root).joinpath(*SELECTION).rglob("*.py"))
    of_operators = sorted(Path(root).joinpath(*OPS).glob(f"*/{DISPATCH}/**/*.py"))
    kernels_side = sorted(base.glob("*.py"))
    for file in [*shared, *of_operators, *kernels_side]:
        label = file.relative_to(root).as_posix()
        found, error = _file_imports(file)
        if error:
            errors.append(f"{label}: {error}")
            continue
        used = [_absolute(m, level, file, root) for m, level in found]
        if file in kernels_side:
            hit = [m for m in used if _CHOICE.fullmatch(m)]
            if hit:
                errors.append(
                    f"{label}: imports {hit[0]}: nothing under kernels/ imports the choice of a kernel "
                    f"({'/'.join(SELECTION)}, {'/'.join(OPS)}/<operator>/{DISPATCH})"
                )
            continue
        packages = [f"{PACKAGE}.{front_end}" for front_end in FRONT_ENDS]
        hit = [m for m in used if any(m == package or m.startswith(package + ".") for package in packages)]
        hit = [m for m in hit if m != _SELECTION and not m.startswith(_SELECTION + ".")]
        if file in shared:
            if hit:
                errors.append(
                    f"{label}: imports {hit[0]}: what the operators share of the dispatch imports no operator and "
                    "no other module of a front end"
                )
            continue
        hit = [m for m in hit if not _OF_OPERATORS.fullmatch(m)]
        if hit:
            errors.append(
                f"{label}: imports {hit[0]}: of the front ends, an operator's dispatch imports only "
                f"{'/'.join(SELECTION)} and the {DISPATCH} and {CONTRACTS} of operators"
            )
    return errors


def _literals(path, root, names, detail=False):
    """``(found, tree, error)``: the module-level assignments of ``names`` in a source file, as literals, and its syntax
    tree, read without importing it; ``(None, None, None)`` when there is no such file. ``detail``: a file that cannot
    be parsed is said as ``import_errors`` says it, which reads it too."""
    if not path.is_file():
        return None, None, None
    label = path.relative_to(root).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, SyntaxError, RecursionError, MemoryError) as e:
        why = f"{type(e).__name__}: {' '.join(str(e).split())}" if detail else type(e).__name__
        return None, None, f"{label}: cannot be parsed ({why})"
    found = {}
    for node in tree.body:
        for target in node.targets if isinstance(node, ast.Assign) else []:
            if not isinstance(target, ast.Name) or target.id not in names:
                continue
            try:
                found[target.id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError, RecursionError, MemoryError):
                return None, None, f"{label}: {target.id} must be a literal"
    return found, tree, None


def contract_constants(root, operator, contract):
    """``(constants, error)`` of a contract (``contract_path``) under ``root``, read from the source without importing
    it: its words, the literals of ``CONTRACT_CONSTANTS`` (``TAKES`` as ``{field: values}``, the others as lists of
    names), and the shapes its evidence includes, ``REQUIRED`` and ``REQUIRED_FORMS`` as ``[{field: int}]`` if it states
    them. A contract assigns each a literal at its top level and binds none of them otherwise. ``(None, None)`` when
    there is no such file."""
    path = contract_path(root, operator, contract)
    names = (*CONTRACT_CONSTANTS, *HARNESS_CONSTANTS)
    found, tree, error = _literals(path, root, names, detail=True)
    if found is None:
        return None, error
    label = path.relative_to(root).as_posix()
    for node in tree.body:
        bound = (
            [a.asname or a.name for a in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else []
        )
        target = getattr(node, "target", None) if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else None
        bound += [target.id] if isinstance(target, ast.Name) else []
        if set(bound) & set(names):
            name = sorted(set(bound) & set(names))[0]
            return None, f"{label}: {name} must be a literal the contract assigns (line {node.lineno})"
    if "FIELDS" not in found:
        return None, f"{label}: a contract states the operator's shape fields as a literal FIELDS"
    constants, fields = {}, found["FIELDS"]
    entries = found.get("ENTRIES")
    for name in CONTRACT_CONSTANTS:
        value = found.get(name)
        if value is None:
            continue
        if not (isinstance(value, (tuple, list, dict)) and value) or not all(
            isinstance(n, str) for n in value
        ):
            return None, f"{label}: {name} must be a nonempty literal of names"
        if name == "TAKES" and not (
            isinstance(value, dict) and all(isinstance(v, tuple) and v for v in value.values())
        ):
            return None, f"{label}: TAKES maps each field to a tuple of values, the default first"
        if entries is not None and name in ("OPERANDS", "KEYWORDS"):
            per_entry = isinstance(value, dict) and all(
                isinstance(v, tuple) and all(isinstance(n, str) for n in v) for v in value.values()
            )
            if (
                not per_entry
                or set(value) - set(entries)
                or (name == "OPERANDS" and set(value) != set(entries))
            ):
                return None, f"{label}: {name} maps each entry of ENTRIES to a tuple of argument names"
            constants[name] = {e: list(v) for e, v in value.items()}
            continue
        if name == "KEYWORDS":
            return None, f"{label}: KEYWORDS belongs to a contract of several ENTRIES"
        constants[name] = {f: list(v) for f, v in value.items()} if name == "TAKES" else list(value)
    for name in HARNESS_CONSTANTS:
        value = found.get(name)
        if value is None:
            continue
        if not (isinstance(value, (tuple, list)) and value) or not all(
            isinstance(dims, tuple)
            and len(dims) == len(fields)
            and all(type(d) is int and d > 0 for d in dims)
            for dims in value
        ):
            return None, f"{label}: {name} lists shapes, each with a positive integer per field of FIELDS"
        constants[name] = [dict(zip(fields, dims)) for dims in value]
    return constants, None


def contract_errors(root):
    """What is wrong with every contract (``pytorch/ops/<operator>/contracts/<contract>.py``, the modules of
    ``contracts/`` whose names do not start with an underscore; see ``contract_constants``)."""
    errors = []
    for path in sorted(Path(root).joinpath(*OPS).glob(f"*/{CONTRACTS}/[!_]*.py")):
        _, error = contract_constants(root, path.parents[1].name, path.stem)
        errors += [error] if error else []
    return errors


def harness_errors(root, cells):
    """``(errors, harnesses)``: each Cell whose shape fields, layout, precisions, forms or entry are not the words of
    its contract (``contract_path``; the field ``harness`` of the manifest names it), each Cell that names no contract;
    and the ``(operator, harness)`` whose contract exists."""
    errors, with_harness = [], set()
    for operator, name in sorted({(c.operator, c.harness) for c in cells}):
        where = contract_path(root, operator, name).relative_to(root).as_posix()
        constants, error = contract_constants(root, operator, name)
        if error:
            errors.append(error)
        of_harness = sorted(
            (c for c in cells if (c.operator, c.harness) == (operator, name)), key=lambda c: c.kernel_id
        )
        if not constants:
            errors += [
                f"{c.kernel_id}: harness {name!r} names no {where}"
                for c in of_harness
                if not error and "harness" in c.manifest
            ]
            continue
        with_harness.add((operator, name))
        for cell in of_harness:
            fields = sorted(cell.manifest["shapes"][0])
            if fields != sorted(constants["FIELDS"]):
                errors.append(
                    f"{cell.kernel_id}: shapes use the fields {fields}, but {where} defines "
                    f"{sorted(constants['FIELDS'])}"
                )
            if "LAYOUTS" in constants and (
                not cell.layouts or any(name not in constants["LAYOUTS"] for name in cell.layouts)
            ):
                errors.append(
                    f"{cell.kernel_id}: layout must be one of {constants['LAYOUTS']} ({where}), not {cell.layout!r}"
                )
            unknown = [p for p in cell.precisions if p not in constants.get("PRECISIONS", cell.precisions)]
            if unknown:
                errors.append(
                    f"{cell.kernel_id}: precision {', '.join(unknown)} is not one {where} defines "
                    f"({constants['PRECISIONS']}); extend the contract first"
                )
            found = _form_errors(cell, constants.get("TAKES"), "OPERANDS" in constants)
            errors += [f"{cell.kernel_id}: {e} ({where})" for e in found]
            errors += [f"{cell.kernel_id}: {e}" for e in _signature_errors(cell, constants, where)]
    return errors, with_harness


def _form_errors(cell, known, operands=False):
    """What ``takes`` and ``operand_format`` of a Cell say that its contract (``TAKES``) does not define, and a Python
    Cell with an entry of its own for another form. Where the contract states its ``OPERANDS``, ``_signature_errors``
    says the last."""
    if known is None:
        return [
            f"{key}: the contract defines no TAKES"
            for key in ("takes", OPERAND_FORMAT)
            if key in cell.manifest
        ]
    python = all(ref.split(":")[0].endswith(".py") for ref in cell.entries.values())
    errors = []
    if python and not operands and len(cell.entries) > 1:
        errors.append(f"one entry runs every form, not {sorted(cell.entries)}")
    if OPERAND_FORMAT in (cell.manifest.get("takes") or {}):
        errors.append(f"{OPERAND_FORMAT} is a key of the manifest, not of takes")
    for field, values in cell.takes.items():
        if field not in known:
            errors.append(f"takes.{field} is not one of {list(known)}")
        elif any(not any(v is k or (v == k and type(v) is type(k)) for k in known[field]) for v in values):
            errors.append(f"takes.{field} must be from {known[field]}, not {values}")
    return errors


def form_values(cell):
    """The ``TAKES`` of a Cell's contract, ``{}`` when it defines none."""
    constants, _ = contract_constants(cell.root, cell.operator, cell.harness)
    return (constants or {}).get("TAKES") or {}


def forms(cell):
    """Every form of a call that a Cell claims, ``[{field: value}]`` over the fields of its contract's ``TAKES``. The first
    is the one its benchmark times: the default of every field the Cell takes it of, else the first value it does take.
    ``[{}]`` when the contract defines no forms."""
    known = form_values(cell)
    if not known:
        return [{}]
    values = [[v for v in known[f] if v in cell.takes.get(f, known[f][:1])] for f in known]
    return [dict(zip(known, combination)) for combination in itertools.product(*values)]


def form_name(form):
    """The name of a form in the records, ``write=add trans_c``, from the pairs that differ from the default
    form, in the order of the contract's ``TAKES``; ``""`` for the default one."""
    return " ".join(field if value is True else f"{field}={value}" for field, value in form)


def not_default(form, known):
    """The ``(field, value)`` pairs of a form that differ from the default one (``known``: the ``TAKES``)."""
    return tuple((f, form[f]) for f in known or () if f in form and form[f] != known[f][0])


def shape_field_errors(cells):
    """Cells of one operator describe shapes with the same fields, or they cannot be compared: each
    Cell whose fields differ from the ones most Cells of its operator use (on a tie, the first by
    kernel ID)."""
    errors, by_operator = [], {}
    for cell in sorted(cells, key=lambda c: c.kernel_id):
        by_operator.setdefault(cell.operator, []).append((tuple(sorted(cell.manifest["shapes"][0])), cell))
    for operator, group in by_operator.items():
        counts = {}
        for fields, _ in group:
            counts[fields] = counts.get(fields, 0) + 1
        expected = max(counts, key=lambda f: (counts[f], -[g[0] for g in group].index(f)))
        example = next(cell for fields, cell in group if fields == expected)
        errors += [
            f"{cell.kernel_id}: shapes use the fields {list(fields)}, but the Cells of operator "
            f"{operator} use {list(expected)} (as {example.kernel_id})"
            for fields, cell in group
            if fields != expected
        ]
    return errors


def check(root=PACKAGE_ROOT):
    """Every violation of the Cell and component contracts under ``root``, as error strings: files
    under ``kernels/`` that are in no Cell, Cells without a manifest, invalid manifests, functions a
    manifest names that its source does not define, architectures misspelled in names, undeclared,
    missing or cyclic components, a component of one operator used by another operator or from ``common/``,
    implementation code reaching into another Cell (Python imports and
    native includes) or into other code of the package, Cells that do not use the shape fields, layouts,
    precisions, forms and entry signature of their contract (or, without one, the shape fields of the operator's other
    Cells), contracts with an import they must not have, dispatch code that imports more of a front end than it may,
    unreadable or incomplete records, and anything under ``common/`` depending on a Cell."""
    root = Path(root).resolve()
    errors = layout_errors(root) + naming_errors(root)
    cells, invalid = discover(root)
    errors += invalid
    for cell in cells:
        errors += _symbol_errors(cell) + boundary_errors(cell) + _results_errors(cell)
    harness, with_harness = harness_errors(root, cells)
    errors += contract_errors(root) + contract_import_errors(root) + dispatch_import_errors(root)
    errors += harness + shape_field_errors([c for c in cells if (c.operator, c.harness) not in with_harness])
    components, graph = component_paths(root), {}
    for path in components:
        try:
            component = load_component(path, root)
            graph[path] = list(component.get("common_deps") or [])
            directory = component_dir(path, root)
            errors += [f"{component_label(path)}: {e}" for e in _sources_errors(component, directory)]
        except CellError as e:
            errors.append(str(e))
    for path, deps in graph.items():
        label, directory = component_label(path), component_dir(path, root)
        for dep in deps:
            if dep not in components:
                errors.append(f"{label}: common_deps: {component_label(dep)} is not a component")
        errors += _operator_errors(label, component_parts(path)[0], deps)
        own = ".".join((PACKAGE, *label.split("/")))
        errors += import_errors(root, directory, own, {path, *deps}, "component")
        errors += include_errors(root, directory, None, {path, *deps}, "component")
    errors += cycle_errors(graph)
    try:
        errors += native_errors(root)
    except CellError as e:
        errors.append(str(e))
    # the rest of common/ (the existing utilities) depends on no Cell either
    inside = tuple(f"{p}/" for p in components if component_parts(p)[0] is None)
    common = root / COMMON
    for file in sorted(common.rglob("*.py")) if common.is_dir() else []:
        rel = file.relative_to(common).as_posix()
        if (inside and rel.startswith(inside)) or "__pycache__" in rel.split("/"):
            continue
        imported = (m for m, _ in _file_imports(file)[0])
        if any(m == f"{PACKAGE}.{KERNELS}" or m.startswith(f"{PACKAGE}.{KERNELS}.") for m in imported):
            errors.append(f"{COMMON}/{rel}: {COMMON}/ never imports {KERNELS}/")
    return list(dict.fromkeys(errors))
