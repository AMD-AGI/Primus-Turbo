###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells: ``primus_turbo/kernels/<operator>/<arch>/<cell>/`` with a ``manifest.yaml``, and the
shared components under ``primus_turbo/common/<path>/`` (a ``component.yaml``) a Cell may depend on.

Metadata only: a Cell is read by parsing its manifest, and its code is read as text (``ast``) to
check the dependency boundaries. Nothing here imports a Cell, a component, torch or a kernel
backend, initializes a GPU, compiles, builds or selects a kernel. The contract is described in
``primus_turbo/kernels/README.md``.
"""

import ast
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PACKAGE = "primus_turbo"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # the directory holding kernels/ and common/
KERNELS = "kernels"
COMMON = "common"
MANIFEST = "manifest.yaml"
COMPONENT = "component.yaml"
RESULTS = "results.jsonl"

REQUIRED = (
    "operator",
    "arch",
    "backend",
    "precision",
    "shapes",
    "contract",
    "entry",
    "owner",
    "tests",
    "benchmarks",
)
OPTIONAL = ("layout", "build", "common_deps", "description", "status", "parent", "provenance")
COMPONENT_REQUIRED = ("owner", "description")
COMPONENT_OPTIONAL = ("common_deps", "provenance")
STATUSES = ("active", "archived")
PROVENANCE_KINDS = ("new", "migrated", "external-library-adapter")
NOT_AN_OWNER = ("unconfirmed", "unknown", "none", "nobody", "tbd", "todo")

# Operator, arch, Cell and component names are directory names inside the primus_turbo package, so they
# are Python identifiers: a Cell is importable as primus_turbo.kernels.<operator>.<arch>.<cell>. They
# start with a letter, which keeps them apart from this package's own modules (_cell.py, __main__.py).
_IDENT = re.compile(r"[a-z][a-z0-9_]*\Z")
_ARCH = re.compile(r"gfx[0-9][0-9a-z]*\Z")
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")  # backend, precision, owner: attributes, never paths
_LAYOUT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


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
    def status(self):
        return self.manifest.get("status", "active")

    @property
    def common_deps(self):
        return list(self.manifest.get("common_deps") or [])

    def covers(self, shape):
        """Whether the Cell claims ``shape`` ({field: int}): an item of ``shapes`` holds for every field."""
        return any(_item_covers(item, shape) for item in self.manifest["shapes"])


def _item_covers(item, shape):
    if set(item) != set(shape):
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
        import yaml  # a development dependency (requirements.txt), needed only to read metadata
    except ImportError:
        raise CellError("reading Kernel Cell metadata needs PyYAML (pip install pyyaml)") from None
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise CellError(f"cannot read {Path(path).name}: {e}") from None


# -- manifest -------------------------------------------------------------------------------------
def validate(manifest, path, root=PACKAGE_ROOT):
    """Check a Cell's manifest and directory against the contract; returns error strings."""
    if not isinstance(manifest, dict):
        return ["manifest must be a mapping"]
    errors = [f"missing {k}" for k in REQUIRED if k not in manifest]
    errors += [f"unknown key {k!r}" for k in manifest if k not in REQUIRED + OPTIONAL]
    if errors:
        return errors
    path, root = Path(path), Path(root)
    operator, arch = manifest["operator"], manifest["arch"]
    for key, value in (("operator", operator), ("cell name", path.name)):
        if not isinstance(value, str) or not _IDENT.fullmatch(value):
            errors.append(
                f"{key} must be a lowercase identifier (letters, digits, '_'; starts with a letter)"
            )
    if not isinstance(arch, str) or not _ARCH.fullmatch(arch):
        errors.append("arch must be a gfx ID (for example gfx942, gfx950, gfx1250)")
    try:
        rel = path.relative_to(root).parts
    except ValueError:
        rel = ()
    if len(rel) != 4 or rel[0] != KERNELS or rel[1] != operator or rel[2] != arch:
        errors.append(
            f"path must be {KERNELS}/{operator}/{arch}/<cell> (operator and arch name the directories)"
        )
    for key in ("backend", "precision"):
        if not isinstance(manifest[key], str) or not _NAME.fullmatch(manifest[key]):
            errors.append(f"{key} must be a lowercase name")
    if "layout" in manifest and not (
        isinstance(manifest["layout"], str) and _LAYOUT.fullmatch(manifest["layout"])
    ):
        errors.append("layout must be a short name (for example NT)")
    errors += _shapes_errors(manifest["shapes"])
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
    errors += _entry_errors(manifest, path)
    for key in ("tests", "benchmarks"):
        errors += _files_errors(key, manifest[key], path)
    errors += _owner_errors(manifest["owner"]) + _deps_errors(manifest)
    if "description" in manifest and not isinstance(manifest["description"], str):
        errors.append("description must be text")
    if manifest.get("status", "active") not in STATUSES:
        errors.append(f"status must be one of {list(STATUSES)}")
    parent = manifest.get("parent")
    if parent is not None and not (isinstance(parent, str) and is_kernel_id(parent)):
        errors.append("parent must be a kernel ID <operator>/<arch>/<cell>")
    provenance = manifest.get("provenance")
    if provenance is not None and not (
        isinstance(provenance, dict) and provenance.get("kind") in PROVENANCE_KINDS
    ):
        errors.append(f"provenance must be a mapping whose kind is one of {list(PROVENANCE_KINDS)}")
    return errors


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


def _relative_file_error(text):
    file = PurePosixPath(text)
    if file.is_absolute() or ".." in file.parts or "\\" in text:
        return "must be a relative path inside the Cell, without '..'"
    return None


def _entry_errors(manifest, path):
    entry, build = manifest["entry"], manifest.get("build")
    errors = []
    if not isinstance(entry, str) or entry.count(":") != 1 or not all(entry.split(":")):
        errors.append("entry must be 'src/<file>.py:<function>' or '<built library>:<symbol>'")
    else:
        text = entry.split(":")[0]
        file = PurePosixPath(text)
        if _relative_file_error(text):
            errors.append("entry " + _relative_file_error(text))
        elif file.suffix == ".py":
            if file.parts[0] != "src" or len(file.parts) < 2:
                errors.append("a Python entry must be a file under src/")
            elif not (path / file).is_file():
                errors.append(f"entry file {file} not found")
        elif not build:
            errors.append("a native entry needs a build step")
    steps = [build] if isinstance(build, str) else build
    if build is not None and not (
        isinstance(steps, list) and steps and all(isinstance(s, str) and s for s in steps)
    ):
        errors.append("build must be a command or a list of commands")
    elif any(re.search(r"(^|[\s'\"=:/])\.\.([/\s'\"]|$)", s) for s in steps or []):
        errors.append("build commands may only use files inside the Cell (no '..')")
    return errors


def _files_errors(key, value, path):
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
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
    ]


def is_kernel_id(text):
    parts = text.split("/") if isinstance(text, str) else []
    return len(parts) == 3 and bool(
        _IDENT.fullmatch(parts[0]) and _ARCH.fullmatch(parts[1]) and _IDENT.fullmatch(parts[2])
    )


def is_component_path(path):
    return isinstance(path, str) and all(_IDENT.fullmatch(p) for p in path.split("/"))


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
    with a manifest is a Cell. An invalid Cell is reported and does not hide the others."""
    for part in (operator, arch):
        if part is not None and not (isinstance(part, str) and _IDENT.fullmatch(part)):
            raise CellError(f"invalid operator or arch {part!r}")
    cells, errors = [], []
    for manifest in sorted(Path(root).glob(f"{KERNELS}/{operator or '*'}/{arch or '*'}/*/{MANIFEST}")):
        try:
            cells.append(load(manifest.parent, root))
        except CellError as e:
            errors.append(str(e))
    return cells, errors


def by_id(kernel_id, root=PACKAGE_ROOT):
    """The Cell with this kernel ID; only its manifest is read."""
    if not is_kernel_id(kernel_id):
        raise CellError(f"invalid kernel ID {kernel_id!r}: expected <operator>/<arch>/<cell>")
    path = Path(root) / KERNELS / kernel_id
    if not (path / MANIFEST).is_file():
        raise CellError(f"no kernel {kernel_id}")
    return load(path, root)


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
    return errors + _owner_errors(manifest["owner"]) + _deps_errors(manifest)


def component_paths(root=PACKAGE_ROOT):
    """Every component under ``common/`` (a directory with a component.yaml), as paths relative to it."""
    base = Path(root) / COMMON
    return (
        sorted(p.parent.relative_to(base).as_posix() for p in base.rglob(COMPONENT)) if base.is_dir() else []
    )


def load_component(path, root=PACKAGE_ROOT):
    """The manifest of the component ``common/<path>``. Raises CellError when it is missing or invalid."""
    label = f"{COMMON}/{path}"
    if not is_component_path(path):
        raise CellError(f"invalid component path {path!r}: lowercase identifiers separated by '/'")
    parts = path.split("/")
    for i in range(1, len(parts)):
        if (Path(root).joinpath(COMMON, *parts[:i]) / COMPONENT).exists():
            raise CellError(
                f"{label} is inside the component {COMMON}/{'/'.join(parts[:i])}; components do not nest"
            )
    if not (Path(root) / COMMON / path / COMPONENT).is_file():
        raise CellError(f"{label} is not a component (no {label}/{COMPONENT})")
    try:
        manifest = _yaml(Path(root) / COMMON / path / COMPONENT)
    except CellError as e:
        raise CellError(f"{label}: {e}") from None
    errors = validate_component(manifest)
    if errors:
        raise CellError(f"{label}: " + "; ".join(errors))
    return manifest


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


def _component_of(root, module):
    """The component path a ``primus_turbo.common...`` module is in, or None (the existing utilities)."""
    parts = module.split(".")[2:]
    for i in range(len(parts), 0, -1):
        if (Path(root).joinpath(COMMON, *parts[:i]) / COMPONENT).is_file():
            return "/".join(parts[:i])
    return None


def import_errors(root, base, own, allowed, what):
    """The boundary violations of the Python files under ``base`` (a Cell or a component), whose own
    package is ``own``: an import of a Cell or of the Cell tools, a relative import that leaves the
    directory, a component used without being in ``allowed`` (its declared ``common_deps``). Imports
    built from strings at run time are not seen."""
    errors, kernels, common = [], f"{PACKAGE}.{KERNELS}", f"{PACKAGE}.{COMMON}"
    for file in sorted(Path(base).rglob("*.py")):
        rel = file.relative_to(base)
        label = f"{Path(base).relative_to(root).as_posix()}/{rel.as_posix()}"
        try:
            found = list(_imports(file.read_text(encoding="utf-8")))
        except (SyntaxError, UnicodeDecodeError, ValueError) as e:
            errors.append(f"{label}: cannot be parsed ({e})")
            continue
        for module, level in found:
            if level:
                if level > len(rel.parts):
                    errors.append(f"{label}: a relative import that leaves the {what}")
            elif module == own or module.startswith(own + "."):
                continue
            elif module == kernels or module.startswith(kernels + "."):
                errors.append(
                    f"{label}: imports {module} ({what} code never imports a Kernel Cell other than "
                    "its own, nor the Cell tools)"
                )
            elif module.startswith(common + "."):
                component = _component_of(root, module)
                if component is not None and component not in allowed:
                    errors.append(f"{label}: uses {COMMON}/{component} without declaring it in common_deps")
    return list(dict.fromkeys(errors))


def boundary_errors(cell):
    """A missing or invalid declared component, and the import violations of the Cell's code."""
    errors = []
    for dep in cell.common_deps:
        try:
            load_component(dep, cell.root)
        except CellError as e:
            errors.append(f"{cell.kernel_id}: common_deps: {e}")
    return errors + import_errors(cell.root, cell.path, cell.module, set(cell.common_deps), "Cell")


def _results_errors(cell):
    path, errors = cell.path / RESULTS, []
    if not path.is_file():
        return errors
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            ok = isinstance(json.loads(line), dict)
        except ValueError:
            ok = False
        if not ok:
            errors.append(f"{cell.kernel_id}: {RESULTS} line {n} is not a JSON object")
    return errors


def check(root=PACKAGE_ROOT):
    """Every violation of the Cell and component contracts under ``root``, as error strings: invalid
    manifests, a manifest that is not at ``kernels/<operator>/<arch>/<cell>/``, undeclared or missing
    components, imports across Cells, and anything under ``common/`` importing a Cell."""
    root = Path(root).resolve()
    cells, errors = discover(root)
    for manifest in sorted((root / KERNELS).rglob(MANIFEST)):
        if len(manifest.relative_to(root / KERNELS).parts) != 4:
            errors.append(
                f"{manifest.relative_to(root).as_posix()}: a Cell is {KERNELS}/<operator>/<arch>/<cell>/ "
                "(no manifest above or inside a Cell)"
            )
    for cell in cells:
        errors += boundary_errors(cell) + _results_errors(cell)
    components = component_paths(root)
    for path in components:
        try:
            deps = load_component(path, root).get("common_deps") or []
            for dep in deps:
                load_component(dep, root)
        except CellError as e:
            errors.append(str(e))
            continue
        own = ".".join((PACKAGE, COMMON, *path.split("/")))
        errors += import_errors(root, root / COMMON / path, own, {path, *deps}, "component")
    # the rest of common/ (the existing utilities) depends on no Cell either
    for file in sorted((root / COMMON).glob("*.py")) if (root / COMMON).is_dir() else []:
        try:
            found = list(_imports(file.read_text(encoding="utf-8")))
        except (SyntaxError, UnicodeDecodeError, ValueError):
            continue
        if any(m == f"{PACKAGE}.{KERNELS}" or m.startswith(f"{PACKAGE}.{KERNELS}.") for m, _ in found):
            errors.append(f"{COMMON}/{file.name}: {COMMON}/ never imports {KERNELS}/")
    return list(dict.fromkeys(errors))
